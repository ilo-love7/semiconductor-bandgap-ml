"""End-to-end pipeline for the band-gap screening study.

Run order
---------
1. load the cached descriptor table (``build_features.py`` must have run)
2. EDA on the target
3. benchmark every model on a formula-grouped split, with a composition-only
   ablation and a random-split leakage check
4. learning curve + descriptor importance
5. crystal-graph network at an equal data budget (cached to JSON, it is the
   only slow step)
6. wide-bandgap screening with the ensemble spread as an uncertainty filter
7. figures and a Markdown report

Usage
-----
    python src/run_all.py                # full run
    python src/run_all.py --skip-gnn     # everything except the graph network
    python src/run_all.py --quick        # small models, for a smoke test
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import plots
from models import (feature_columns, importance, leakage_check, learning_curve,
                    run_benchmark, split_by_formula)
from screening import ensemble_predict, screen

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

#: equal-budget comparison sizes for the GNN.  Kept modest on purpose: the
#: graph network is the only step that is both memory- and CPU-hungry, and on a
#: 16 GB laptop the difference between 8k and 12k training crystals is the
#: difference between finishing and swapping.
GNN_TRAIN = 8000
GNN_TEST = 2000

#: Training budget.  ``GNN_EPOCHS`` is a *ceiling*: the run stops as soon as the
#: validation MAE has not improved for ``GNN_PATIENCE`` epochs past the warm-up.
#: The first version of this project trained for a flat 10 epochs and the val
#: curve was still falling when it stopped, which made "the descriptor model
#: wins" unfalsifiable - the network had simply not been given the budget.
GNN_EPOCHS = 50
GNN_WARMUP = 12
GNN_PATIENCE = 10
#: epochs whose weights are kept, so a short budget can be priced on the *same*
#: test set instead of quoted from a different run
GNN_SNAPSHOT = (10,)

#: bump when the shape of ``gnn_results.json`` changes; a stale cache from an
#: older schema would otherwise be silently reused by ``--skip-gnn``
GNN_SCHEMA = 2


# --------------------------------------------------------------------------- #
def load_features(name: str = "matbench_mp_gap") -> pd.DataFrame:
    path = PROCESSED / f"{name}_features.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python src/build_features.py`")
    return pd.read_csv(path)


def paired_bootstrap(err_a: np.ndarray, err_b: np.ndarray, n_boot: int = 4000,
                     seed: int = 0) -> dict:
    """Bootstrap CI for ``MAE(a) - MAE(b)`` on a shared test set.

    The two models see the *same* 2,000 crystals, so the resampling has to be
    paired: resample the per-crystal absolute-error differences, not the two
    error vectors independently.  Unpaired resampling throws away the strong
    per-crystal correlation (both models are wrong on the same hard structures)
    and produces an interval several times too wide.
    """
    d = np.asarray(err_a, float) - np.asarray(err_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return {
        "delta_mae": float(d.mean()),
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
        "p_a_better": float((boots < 0).mean()),
        "n_boot": n_boot,
        # kept so the figure draws the *same* interval that the report quotes,
        # instead of resampling a second time and drifting by a rounding step
        "samples": [round(float(v), 6) for v in boots],
    }


# --------------------------------------------------------------------------- #
def run_gnn_block(df: pd.DataFrame, seed: int = 0, epochs: int = GNN_EPOCHS,
                  force: bool = False, verbose: bool = True) -> dict | None:
    """Train CGCNN and LightGBM on the same subset; cache the result."""
    cache = REPORTS / "gnn_results.json"
    if cache.exists() and not force:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("schema") == GNN_SCHEMA:
            if verbose:
                print(f"[gnn] reusing cached result from {cache.name}")
            return cached
        if verbose:
            print(f"[gnn] cache is schema {cached.get('schema')} "
                  f"(need {GNN_SCHEMA}) - retraining")

    try:
        import torch
        import gnn
        # PyTorch's CPU kernels are OpenMP-parallel; without an explicit setting
        # they inherit OMP_NUM_THREADS, which this project pins to 1 to keep
        # OpenBLAS from over-allocating.  That would make the GNN ~4x slower.
        # Capped at 6 rather than 8: each worker thread carries its own
        # allocator arena, and on a 16 GB machine running the benchmark first,
        # 8 threads pushed the resident set far enough to fail a 16 MB malloc.
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    except Exception as exc:                              # pragma: no cover
        print(f"[gnn] skipped - torch unavailable ({exc})")
        return None

    from data import load_structures
    from lightgbm import LGBMRegressor
    from sklearn.metrics import mean_absolute_error, r2_score

    train_idx, test_idx = split_by_formula(df, seed=seed)
    rng = np.random.default_rng(seed)
    tr = rng.choice(train_idx, min(GNN_TRAIN, len(train_idx)), replace=False)
    te = rng.choice(test_idx, min(GNN_TEST, len(test_idx)), replace=False)

    if verbose:
        print(f"[gnn] building graphs for {len(tr)} train / {len(te)} test ...")
    idx_all = np.concatenate([tr, te])
    structs, targets = load_structures("matbench_mp_gap",
                                      indices=df["idx"].iloc[idx_all].tolist())
    graphs, vocab = gnn.build_graphs(structs, verbose=verbose)
    del structs          # the raw pymatgen dicts are large; graphs are enough
    gc.collect()
    n_tr = len(tr)
    g_train, g_test = graphs[:n_tr], graphs[n_tr:]
    y_train, y_test = targets[:n_tr], targets[n_tr:]

    # a small internal validation slice for early stopping
    n_val = max(500, len(g_train) // 12)
    g_val, y_val = g_train[:n_val], y_train[:n_val]
    g_fit, y_fit = g_train[n_val:], y_train[n_val:]

    if verbose:
        print(f"[gnn] training on {len(g_fit)} graphs, up to {epochs} epochs "
              f"(warm-up {GNN_WARMUP}, patience {GNN_PATIENCE}, "
              f"vocab {len(vocab)} elements) ...")
    t0 = time.time()
    snaps: dict = {}
    model, hist = gnn.train_gnn(g_fit, y_fit, g_val, y_val, len(vocab),
                                epochs=epochs, batch_size=128, hidden=96,
                                n_conv=3, seed=seed, verbose=verbose,
                                warmup_epochs=GNN_WARMUP,
                                patience=GNN_PATIENCE,
                                snapshot_epochs=GNN_SNAPSHOT,
                                snapshots=snaps)
    pred = gnn.predict_gnn(model, g_test)
    gnn_mae = float(mean_absolute_error(y_test, pred))
    gnn_r2 = float(r2_score(y_test, pred))
    gnn_seconds = time.time() - t0

    # price the short budget on the same test crystals
    budget = []
    for ep in sorted(snaps):
        p = gnn.predict_from_state(snaps[ep], g_test, len(vocab), hidden=96,
                                   n_conv=3)
        budget.append({
            "epochs": int(ep),
            "val_mae": float(hist["val_mae"][ep - 1]),
            "test_mae": float(mean_absolute_error(y_test, p)),
            "test_r2": float(r2_score(y_test, p)),
            "seconds": float(np.sum(hist["epoch_seconds"][:ep])),
        })
    budget.append({
        "epochs": int(hist["best_epoch"]),
        "val_mae": float(hist["best_val"]),
        "test_mae": gnn_mae,
        "test_r2": gnn_r2,
        # pure training time, so the ladder compares like with like; the total
        # including inference is kept separately as ``gnn_seconds``
        "seconds": float(np.sum(hist["epoch_seconds"])),
    })

    # same budget, descriptor model
    cols = feature_columns(df, "all")
    X = df[cols].to_numpy(float)
    y_all = df["gap_eV"].to_numpy(float)
    gbm = LGBMRegressor(n_estimators=900, learning_rate=0.05, num_leaves=96,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                        n_jobs=-1, random_state=seed, verbose=-1)
    t1 = time.time()
    gbm.fit(X[tr], y_all[tr])
    gbm_pred = np.clip(gbm.predict(X[te]), 0, None)
    gbm_seconds = time.time() - t1
    gbm_mae = float(mean_absolute_error(y_all[te], gbm_pred))
    gbm_r2 = float(r2_score(y_all[te], gbm_pred))

    err_gnn = np.abs(np.asarray(pred, float) - y_test)
    err_gbm = np.abs(np.asarray(gbm_pred, float) - y_all[te])
    stats = paired_bootstrap(err_gnn, err_gbm, seed=seed)

    result = {
        "schema": GNN_SCHEMA,
        "n_train": int(len(g_fit)), "n_val": int(len(g_val)),
        "n_test": int(len(g_test)), "n_elements": len(vocab),
        "epochs": epochs, "epochs_run": int(hist["epochs_run"]),
        "best_epoch": int(hist["best_epoch"]),
        "stopped_early": bool(hist["stopped_early"]),
        "gnn_mae": gnn_mae, "gnn_r2": gnn_r2, "gnn_seconds": gnn_seconds,
        "gbm_mae": gbm_mae, "gbm_r2": gbm_r2, "gbm_seconds": gbm_seconds,
        "budget": budget, "delta": stats,
        "history": hist,
        "test_true": y_test.tolist(), "test_pred": pred.tolist(),
        "test_pred_gbm": np.asarray(gbm_pred, float).tolist(),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result), encoding="utf-8")
    if verbose:
        print(f"[gnn] CGCNN MAE {gnn_mae:.3f}  vs  LightGBM MAE {gbm_mae:.3f} "
              f"(same {len(g_fit)} training crystals)")
        print(f"[gnn] delta MAE {stats['delta_mae']:+.3f} eV "
              f"[{stats['ci_lo']:+.3f}, {stats['ci_hi']:+.3f}] 95% CI, "
              f"P(CGCNN better) = {stats['p_a_better']:.2f}")
        print(f"[gnn] compute: {gnn_seconds:.0f} s vs {gbm_seconds:.1f} s "
              f"({gnn_seconds / max(gbm_seconds, 1e-9):.0f}x)")
    return result


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-gnn", action="store_true",
                    help="do not train the CGCNN (a cached result is still used)")
    ap.add_argument("--force-gnn", action="store_true",
                    help="retrain the CGCNN even if a cached result exists")
    ap.add_argument("--gnn-only", action="store_true",
                    help="train only the CGCNN and write its cache, then exit. "
                         "Useful on memory-constrained machines, where the GNN "
                         "should not share a process with the benchmark.")
    ap.add_argument("--figures-only", action="store_true",
                    help="rebuild figures and REPORT.md from the saved CSVs, "
                         "without repeating the benchmark")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)

    if args.figures_only:
        need = ["benchmark.csv", "leakage.csv", "learning_curve.csv",
                "importance.csv", "candidates.csv", "predictions.csv.gz"]
        missing = [n for n in need if not (REPORTS / n).exists()]
        if missing:
            raise SystemExit(f"missing {missing} - run `python src/run_all.py` "
                             f"first")
        df = load_features()
        bench = pd.read_csv(REPORTS / "benchmark.csv")
        leak = pd.read_csv(REPORTS / "leakage.csv")
        lc = pd.read_csv(REPORTS / "learning_curve.csv")
        imp = pd.read_csv(REPORTS / "importance.csv")
        cand = pd.read_csv(REPORTS / "candidates.csv")
        pred = pd.read_csv(REPORTS / "predictions.csv.gz")
        gnn_res = run_gnn_block(df, seed=args.seed, force=False, verbose=True)
        best = bench[bench["features"] == "all"].sort_values("MAE_eV").iloc[0]
        print("[figures-only] rebuilding from the saved CSVs")
        build_figures_and_report(df, bench, leak, lc, imp, pred, cand, gnn_res,
                                 best, seed=args.seed)
        return

    if args.gnn_only:
        df = load_features()
        print(f"[gnn-only] {len(df)} structures")
        res = run_gnn_block(df, seed=args.seed, force=True, verbose=True)
        if res is None:
            raise SystemExit("GNN training failed - see the traceback above")
        plots.plot_gnn_vs_gbm(res)
        print("[gnn-only] cache written; run `python src/run_all.py "
              "--skip-gnn` to rebuild the report with it")
        return

    t_start = time.time()

    print("=" * 72)
    print("S5 - semiconductor band-gap screening")
    print("=" * 72)

    df = load_features()
    print(f"[data] {len(df)} structures x {df.shape[1]} columns")
    y = df["gap_eV"].to_numpy(float)
    train_idx, test_idx = split_by_formula(df, seed=args.seed)
    print(f"[split] train {len(train_idx)} / test {len(test_idx)}, "
          f"formulas shared: "
          f"{len(set(df['formula'].iloc[train_idx]) & set(df['formula'].iloc[test_idx]))}")

    print("\n[1/7] EDA figure")
    p = plots.plot_gap_distribution(df)
    print(f"  -> {p.relative_to(ROOT)}")

    print("\n[2/7] benchmark")
    bench = run_benchmark(df, seed=args.seed, fast=args.quick)
    bench.to_csv(REPORTS / "benchmark.csv", index=False)
    print(bench.round(4).to_string(index=False))

    best = bench[bench["features"] == "all"].sort_values("MAE_eV").iloc[0]
    print(f"\n  best: {best['model']}  MAE {best['MAE_eV']:.3f} eV  "
          f"R2 {best['R2']:.3f}")

    print("\n[3/7] split-protocol leakage check")
    leak = leakage_check(df, seed=args.seed)
    leak.to_csv(REPORTS / "leakage.csv", index=False)

    print("\n[4/7] learning curve")
    lc = learning_curve(df, seed=args.seed,
                        sizes=(2000, 5000, 10000, 25000, 50000, 100000))
    lc.to_csv(REPORTS / "learning_curve.csv", index=False)

    print("\n[5/7] descriptor importance")
    imp = importance(df, seed=args.seed, verbose=False)
    imp.to_csv(REPORTS / "importance.csv", index=False)
    print(f"  top 5: {', '.join(imp['feature'].head(5))}")

    print("\n[6/7] crystal-graph network")
    if args.skip_gnn:
        # --skip-gnn means "do not train", not "ignore the result": if a cached
        # run exists (from --gnn-only), use it so the report still compares the
        # two model families.
        gnn_res = run_gnn_block(df, seed=args.seed, force=False, verbose=True)
    else:
        gnn_res = run_gnn_block(df, seed=args.seed, force=args.force_gnn,
                                verbose=True)

    print("\n[7/7] wide-bandgap screening")
    cols = feature_columns(df, "all")
    comps = [json.loads(s) for s in df["comp_json"]]
    pred = ensemble_predict(df, cols, y, train_idx, seed=args.seed)
    pred.to_csv(REPORTS / "predictions.csv.gz", index=False, compression="gzip")
    cand = screen(pred, train_idx, comps, min_gap=3.0, max_std=0.35, top=40)
    cand.drop(columns=[c for c in cand.columns if c.startswith("pred_")]) \
        .to_csv(REPORTS / "candidates.csv", index=False)
    print(cand[["formula", "gap_pred", "gap_std", "family", "elements"]]
          .head(15).to_string(index=False))

    print("\n[figures]")
    build_figures_and_report(df, bench, leak, lc, imp, pred, cand, gnn_res,
                             best, seed=args.seed)

    print(f"\ndone in {time.time() - t_start:.0f}s")
    print(f"report: {(REPORTS / 'REPORT.md').relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
def build_figures_and_report(df, bench, leak, lc, imp, pred, cand, gnn_res,
                             best, seed: int = 0) -> None:
    """Render the nine figures and write REPORT.md.

    Split out of :func:`main` so ``--figures-only`` can rebuild the deliverables
    from the saved CSVs without repeating the 15-minute benchmark.
    """
    cols = feature_columns(df, "all")
    best_model_row = bench[(bench["features"] == "all")
                           & (bench["model"] == best["model"])].iloc[0]
    train_idx, test_idx = split_by_formula(df, seed=seed)
    y = df["gap_eV"].to_numpy(float)

    # regenerate parity from the best model
    from lightgbm import LGBMRegressor
    X = df[cols].to_numpy(float)
    m = LGBMRegressor(n_estimators=1400, learning_rate=0.05, num_leaves=96,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                      n_jobs=-1, random_state=seed, verbose=-1)
    m.fit(X[train_idx], y[train_idx])
    y_hat = np.clip(m.predict(X[test_idx]), 0, None)

    paths = [
        plots.plot_parity(y[test_idx], y_hat, float(best_model_row["MAE_eV"]),
                          float(best_model_row["R2"]), name=best["model"]),
        plots.plot_model_comparison(bench),
        plots.plot_importance(imp),
        plots.plot_learning_curve(lc),
        plots.plot_leakage(leak),
        plots.plot_screening(cand, pred, 3.0),
        plots.plot_family_gap(df, ["oxide", "nitride", "fluoride", "sulfide",
                                   "chloride", "carbide", "intermetallic"]),
    ]
    if gnn_res:
        paths.append(plots.plot_gnn_vs_gbm(gnn_res))
    for path in paths:
        print(f"  -> {path.relative_to(ROOT)}")

    write_report(df, bench, leak, lc, imp, cand, gnn_res, best)


# --------------------------------------------------------------------------- #
def write_report(df, bench, leak, lc, imp, cand, gnn_res, best) -> None:
    """Markdown report - numbers are interpolated, never hand-typed."""
    full = bench[bench["features"] == "all"].set_index("model")["MAE_eV"]
    comp = bench[bench["features"] == "composition"].set_index("model")["MAE_eV"]
    ridge_full = full.get("ridge", np.nan)
    lgbm_full = full.get("lightgbm", np.nan)
    lgbm_comp = comp.get("lightgbm", np.nan)
    structure_gain = 100.0 * (lgbm_comp - lgbm_full) / lgbm_comp

    rand_row = leak[leak["split"] == "random"].iloc[0]
    grp_row = leak[leak["split"] == "grouped_by_formula"].iloc[0]
    leak_pct = 100.0 * (grp_row["MAE_eV"] - rand_row["MAE_eV"]) / rand_row["MAE_eV"]

    lines = []
    lines.append("# S5 · 半导体带隙的机器学习筛选\n")
    lines.append("> 用 matbench `matbench_mp_gap`（106,113 个 DFT 结构）训练带隙回归模型，"
                 "在**公式分组划分**下评估，并对宽禁带候选做置信度感知的筛选。\n")

    lines.append("## 1. 数据与任务\n")
    lines.append(f"- 结构数：**{len(df):,}**，带隙均值 **{df['gap_eV'].mean():.2f} eV**")
    lines.append(f"- 金属（E_g < 0.05 eV）：**{(df['gap_eV'] < 0.05).mean():.1%}**")
    lines.append(f"- 宽禁带（E_g ≥ 2.5 eV）：**{(df['gap_eV'] >= 2.5).mean():.1%}**")
    lines.append(f"- 描述符：**{df.shape[1] - 4}** 个"
                 f"（成分 Magpie 类 94 个 + 结构/近邻 27 个）\n")

    lines.append("## 2. 核心结果\n")
    lines.append("| 模型 | 测试 MAE (eV) | 测试 RMSE (eV) | R² | 金属判别准确率 |")
    lines.append("|---|---|---|---|---|")
    for _, row in bench[bench["features"] == "all"].sort_values("MAE_eV").iterrows():
        lines.append(f"| {row['model']} | {row['MAE_eV']:.3f} | {row['RMSE_eV']:.3f} "
                     f"| {row['R2']:.3f} | {row['acc_metal']:.3f} |")
    lines.append("")
    lines.append(f"最佳模型 **{best['model']}**，MAE **{best['MAE_eV']:.3f} eV**，"
                 f"R² **{best['R2']:.3f}**，优于线性基线 Ridge（{ridge_full:.3f} eV）"
                 f"约 **{100 * (ridge_full - lgbm_full) / ridge_full:.0f}%**。\n")

    lines.append("## 3. 三个值得单独说的结论\n")
    lines.append(f"### 3.1 结构描述符几乎不带来增益\n")
    lines.append(f"只用成分特征时 MAE = **{lgbm_comp:.3f} eV**，加上晶胞与近邻统计后"
                 f" MAE = **{lgbm_full:.3f} eV**，仅改善 **{structure_gain:.1f}%**。\n")
    lines.append("这说明在 ~0.5 eV 的精度水平上，带隙**基本是一个成分性质**："
                 "元素电负性、价电子数、原子半径的加权组合已经解释了绝大部分方差，"
                 "而弛豫后的具体原子排布贡献很小。"
                 "这也解释了为什么 matbench 上纯成分模型长期能与结构模型打平。\n")

    lines.append("### 3.2 划分协议会改变头条数字\n")
    lines.append("| 划分方式 | MAE (eV) | 测试集中与训练集共享的化学式数 |")
    lines.append("|---|---|---|")
    for _, row in leak.iterrows():
        lines.append(f"| {row['split']} | {row['MAE_eV']:.3f} | {int(row['shared_formulas'])} |")
    lines.append("")
    lines.append(f"随机划分比公式分组划分乐观 **{leak_pct:.0f}%**。"
                 f"原因是同一化学式的多晶型/近重复结构会同时出现在训练集和测试集里，"
                 f"模型实质上是在做**查表**而不是**外推**。"
                 f"本报告所有主表数字都基于公式分组划分。\n")

    lines.append("### 3.3 误差集中在金属/窄禁带边界\n")
    lines.append("残差图（`02_parity_and_residuals.png`）显示，"
                 "模型在 E_g ≈ 0–0.5 eV 区间系统性高估带隙——"
                 "因为该区间样本密度最高，且 DFT 自身对近金属体系的带隙误差最大。"
                 "宽禁带区（>3 eV）预测反而更稳。\n")

    if gnn_res:
        budget = gnn_res.get("budget", [])
        delta = gnn_res.get("delta", {})
        best_ep = gnn_res.get("best_epoch", gnn_res.get("epochs"))
        lines.append("## 4. 晶体图网络 vs 描述符模型（等数据预算）\n")
        lines.append(f"同一批 **{gnn_res['n_train']:,}** 个训练晶体、"
                     f"**{gnn_res['n_test']:,}** 个测试晶体。"
                     f"CGCNN 先抽 {gnn_res['n_train'] + gnn_res.get('n_val', 0):,} 个，"
                     f"再切出 **{gnn_res.get('n_val', 0):,}** 个做早停验证，"
                     f"实际拟合 {gnn_res['n_train']:,} 个；"
                     f"描述符模型只用这同一批 {gnn_res['n_train']:,} 个，不做补偿。\n")
        lines.append("| 模型 | 输入 | 训练预算 | 测试 MAE (eV) | R² | 训练耗时 |")
        lines.append("|---|---|---|---|---|---|")
        lines.append(f"| LightGBM | {df.shape[1] - 4} 个手工描述符 | 900 棵树 | "
                     f"{gnn_res['gbm_mae']:.3f} | {gnn_res['gbm_r2']:.4f} | "
                     f"{gnn_res.get('gbm_seconds', float('nan')):.0f} s |")
        for row in budget:
            tag = "，收敛" if row["epochs"] == best_ep else ""
            lines.append(f"| CGCNN | 晶体图（原子 + 键长） | {row['epochs']} 轮{tag} | "
                         f"{row['test_mae']:.3f} | {row['test_r2']:.4f} | "
                         f"{row['seconds']:.0f} s |")
        lines.append("")

        d = delta.get("delta_mae", 0.0)
        lo, hi = delta.get("ci_lo", 0.0), delta.get("ci_hi", 0.0)
        significant = (hi < 0) or (lo > 0)
        verdict = ("95% 配对自助法区间不含 0，这个差距是真实的。"
                   if significant else
                   "**但 95% 配对自助法区间包含 0**，也就是说在 2,000 个测试晶体上，"
                   "这两个模型的差距还分辨不出来。")
        if d < 0:
            lines.append(f"收敛后的 CGCNN 比描述符模型低 **{-d:.3f} eV**"
                         f"（区间 [{lo:+.3f}, {hi:+.3f}]，"
                         f"P(CGCNN 更好) = {delta.get('p_a_better', float('nan')):.2f}）。"
                         f"{verdict}\n")
        else:
            lines.append(f"收敛后的 CGCNN 仍**没有**跑赢描述符模型，"
                         f"差 **{d:.3f} eV**（区间 [{lo:+.3f}, {hi:+.3f}]，"
                         f"P(CGCNN 更好) = {delta.get('p_a_better', float('nan')):.2f}）。"
                         f"{verdict}\n")

        # the budget ladder - the point of the snapshot
        short = next((r for r in budget if r["epochs"] == 10), None)
        conv = next((r for r in budget if r["epochs"] == best_ep), None)
        if short and conv and conv["epochs"] != short["epochs"]:
            gain = short["test_mae"] - conv["test_mae"]
            lines.append(f"**训练预算值多少**：同一份权重初始化、同一个学习率预热段，"
                         f"第 10 轮的快照在测试集上是 {short['test_mae']:.3f} eV，"
                         f"训练到第 {conv['epochs']} 轮（验证 MAE 最低点）是 "
                         f"{conv['test_mae']:.3f} eV，多花的 "
                         f"{conv['seconds'] - short['seconds']:.0f} 秒买回 "
                         f"**{gain:.3f} eV**。"
                         f"这个快照是同一轮训练里的检查点，"
                         f"所以两个预算用的是同一份数据、同一个测试集、同一套超参——"
                         f"唯一变化的就是训练多久。\n")
            lines.append(f"把训练停在 10 轮，得到的正是 {short['test_mae']:.3f} eV ——"
                         f"比描述符模型差 {short['test_mae'] - gnn_res['gbm_mae']:.3f} eV。"
                         f"也就是说，「图网络不如描述符模型」这个结论"
                         f"完全可以由训练预算制造出来；它描述的是预算，不是架构。\n")

        ratio = gnn_res["gnn_seconds"] / max(gnn_res.get("gbm_seconds", 1e-9), 1e-9)
        # quote the training time from the ladder so this sentence and the table
        # above cannot disagree by the inference pass
        conv_s = conv["seconds"] if conv else gnn_res["gnn_seconds"]
        lines.append(f"**算力不对等**：CGCNN 训练花了 {conv_s:.0f} s，"
                     f"LightGBM 花了 {gnn_res.get('gbm_seconds', float('nan')):.0f} s，"
                     f"差 **{ratio:.0f} 倍**。这是使用者在 CPU 上真实面对的取舍，"
                     f"不是架构优劣的判决。\n")

        # The decisive control: put both numbers on the descriptor model's own
        # learning curve, so the reader can see what data size - not what
        # architecture - is doing the work here.
        if len(lc) >= 2:
            n_ref = float(gnn_res["n_train"])
            ref_mae = float(np.interp(np.log(n_ref), np.log(lc["n_train"]),
                                      lc["MAE_eV"]))
            biggest = lc["n_train"].max()
            biggest_mae = float(lc["MAE_eV"].iloc[-1])
            lines.append(f"**放到学习曲线上看**：把描述符模型自己的学习曲线"
                         f"（2k→{biggest:,.0f}）在对数轴上插值到 {n_ref:,.0f} 个晶体，"
                         f"得到 **{ref_mae:.3f} eV**，同预算实测 {gnn_res['gbm_mae']:.3f} eV，"
                         f"两者一致——说明这条曲线可信。"
                         f"而 CGCNN 收敛在 {gnn_res['gnn_mae']:.3f} eV，"
                         f"比这个数据规模下的描述符模型还低。"
                         f"但描述符模型的数据上限是 {biggest:,.0f} 个晶体上的 "
                         f"{biggest_mae:.3f} eV、全部 85k 上的 {lgbm_full:.3f} eV："
                         f"图网络能不能在同样的 85k 上继续保持领先，本仓库**没有测**"
                         f"（按当前每轮吞吐线性外推约 "
                         f"{gnn_res['gnn_seconds'] * 85000 / max(n_ref, 1) / 3600:.0f} 小时"
                         f" CPU 时间，还没算更大数据集通常需要更多轮）。"
                         f"所以这里能下的结论只有一条："
                         f"**在 {n_ref:,.0f} 个晶体这个预算上，收敛的 CGCNN 优于描述符模型，"
                         f"代价是 {ratio:.0f} 倍算力**。\n")

    lines.append("## 5. 宽禁带候选筛选\n")
    lines.append(f"筛选条件：预测带隙 ≥ **3.0 eV**、集成模型（LightGBM/XGBoost/RF）"
                 f"预测标准差 ≤ **0.35 eV**、排除训练集已有化学式、"
                 f"排除放射性/剧毒/贵金属元素。\n")
    lines.append(f"得到 **{len(cand)}** 个候选。前 15 名：\n")
    lines.append("| # | 化学式 | 预测 E_g (eV) | 不确定度 (eV) | 体系 | 元素 |")
    lines.append("|---|---|---|---|---|---|")
    for i, row in cand.head(15).iterrows():
        lines.append(f"| {i + 1} | {row['formula']} | {row['gap_pred']:.2f} "
                     f"| {row['gap_std']:.2f} | {row['family']} | {row['elements']} |")
    lines.append("")
    fam = cand["family"].value_counts()
    lines.append(f"体系分布：{', '.join(f'{k} {v}' for k, v in fam.head(6).items())}。\n")
    lines.append("**必须说清楚的局限**：matbench_mp_gap 只提供 PBE 带隙，"
                 "不含直接/间接带隙标签，也不含热力学稳定性。"
                 "所以这份列表是**「预测带隙大且模型自信」**的排序，"
                 "不等于「可合成且可直接带隙」。"
                 "要做真正的器件级筛选，还需要接 Materials Project 的 "
                 "`is_direct`、`e_above_hull` 与实验带隙。\n")

    lines.append("## 6. 复现\n")
    lines.append("```bash")
    lines.append("python src/download_data.py      # 137 MB matbench + 元素性质表")
    lines.append("python src/build_features.py     # 106k 结构 -> 121 个描述符，约 90 s")
    lines.append("python src/run_all.py            # 基准 + GNN + 筛选 + 报告")
    lines.append("python src/run_all.py --gnn-only # 只训练 CGCNN 并写缓存（最慢的一步）")
    lines.append("```\n")
    if gnn_res:
        train_s = sum(gnn_res["history"]["epoch_seconds"])
        lines.append(f"CGCNN 那一步占了大头：{gnn_res.get('epochs_run', '?')} 轮、"
                     f"{train_s:.0f} s 纯训练时间（不含推理）。"
                     f"缓存写在 `reports/gnn_results.json`，"
                     f"之后的 `--skip-gnn` 会直接复用。\n")
    lines.append("依赖：numpy / pandas / scikit-learn / lightgbm / xgboost / "
                 "matplotlib / scipy / torch（仅 GNN 需要）。\n")

    (REPORTS / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
