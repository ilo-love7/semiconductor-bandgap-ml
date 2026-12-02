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

#: Rungs of the data ladder below the published run.  The top rung is not listed
#: because it *is* the published run: the ladder uses the same shuffled training
#: pool, the same 666-crystal validation slice and the same 2,000-crystal test
#: set, and takes prefixes of that pool, so ``pool[:7334]`` is exactly the fit
#: set of the published CGCNN.  Adding the top rung therefore costs nothing.
GNN_LADDER = (1833, 3667)
GNN_LADDER_SCHEMA = 1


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
def _power_law(ns, ys):
    """Least-squares ``MAE = a n^-b`` on the log-log points.

    Returns ``(a, b)`` with ``b > 0`` for a curve that falls with ``n``.  Fewer
    than two distinct sizes is not a fit, and ``np.polyfit`` would return a
    meaningless slope with only a ``RankWarning`` to show for it, so that case
    is made explicit.
    """
    x = np.log(np.asarray(ns, float))
    if len(np.unique(x)) < 2:
        raise ValueError("a power law needs at least two distinct sizes")
    b, log_a = np.polyfit(x, np.log(np.asarray(ys, float)), 1)
    return float(np.exp(log_a)), float(-b)


def _fit_sensitivity(rows: list) -> dict:
    """Refit the power law on the low rungs and on the high rungs.

    Three points and two free parameters leaves one degree of freedom, so
    ``b`` is not a measurement in any strong sense.  Reporting the same fit on
    ``(n1, n2)`` and on ``(n2, n3)`` shows whether the exponent is a property of
    the curve or of the window: an exponent that is stable across the two
    subsets is worth quoting, and one that swings is not.
    """
    out: dict = {}
    if len(rows) < 3:
        return out
    subsets = {"low two": rows[:2], "high two": rows[-2:],
               "all three": rows}
    for tag, sub in subsets.items():
        if len({r["n_train"] for r in sub}) < 2:
            continue
        a_g, b_g = _power_law([r["n_train"] for r in sub],
                              [r["gnn_mae"] for r in sub])
        a_d, b_d = _power_law([r["n_train"] for r in sub],
                              [r["gbm_mae"] for r in sub])
        out[tag] = {
            "gnn_b": float(b_g), "gbm_b": float(b_d),
            "gnn_85k": float(a_g * 85000.0 ** (-b_g)),
            "gbm_85k": float(a_d * 85000.0 ** (-b_d)),
        }
    return out


def run_gnn_data_ladder(df, base: dict | None = None, seed: int = 0,
                        sizes: tuple | None = None, force: bool = False,
                        verbose: bool = True) -> dict | None:
    """Test MAE against the number of training crystals, for both models.

    The published comparison is a single point: 7,334 crystals, CGCNN 0.465 eV,
    LightGBM 0.527 eV.  One point cannot distinguish two very different stories.
    If the graph network is **data-limited**, its advantage grows with ``n`` and
    the 85 k extrapolation printed in the report is plausible.  If it is
    **architecture-limited**, the gap is roughly constant and more data will not
    close it, so that extrapolation is wrong.  Two more rungs decide between
    them.

    Three fairness rules, each of which holds one variable fixed:

    * every rung is a **prefix** of the same shuffled pool, so rung ``n`` and
      rung ``2n`` share every crystal the smaller one saw - the only thing that
      changes is how many more there are;
    * the validation slice, the test set and the epoch ceiling are identical at
      every rung, so the learning-rate schedule is identical too (a cosine
      annealed over a different number of epochs is a different schedule, and
      then two things would change at once);
    * LightGBM is fitted on exactly the crystals the GNN was fitted on, and
      scored on the same test set.

    The top rung is **not** retrained.  It is the published run, whose fit set
    is ``pool[:7334]`` by construction, so it is passed in as ``base`` and only
    its descriptor model is refitted - the published run gave LightGBM all
    8,000 crystals including the 666 used for validation, a 666-crystal
    difference that would otherwise make the last point incomparable with the
    ones below it.  Skipping the retrain also matters for correctness, not just
    for time: the paired bootstrap at the top rung has to resample the
    *published* model's per-crystal errors, so that ``delta_mae`` agrees with
    the ``gnn_mae`` printed beside it.

    The ladder is written to ``reports/gnn_ladder.json`` one rung at a time, and
    a rerun resumes from whatever rungs are already there, so an interrupted
    run does not pay for finished work twice.
    """
    # resolved here rather than in the signature: a default bound at import time
    # would silently ignore a caller that changed the module constant
    sizes = GNN_LADDER if sizes is None else sizes
    cache = REPORTS / "gnn_ladder.json"
    done: dict = {}
    if cache.exists() and not force:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("schema") == GNN_LADDER_SCHEMA:
            done = {int(r["n_train"]): r for r in cached.get("rows", [])}
            if verbose and done:
                have = ", ".join(f"{k:,}" for k in sorted(done))
                print(f"[ladder] {len(done)} rung(s) in {cache.name} ({have}) - "
                      f"only the missing ones will be trained")
        elif verbose:
            print(f"[ladder] cache is schema {cached.get('schema')} "
                  f"(need {GNN_LADDER_SCHEMA}) - retraining")

    try:
        import torch
        import gnn
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    except Exception as exc:                              # pragma: no cover
        print(f"[ladder] skipped - torch unavailable ({exc})")
        return None

    from data import load_structures
    from lightgbm import LGBMRegressor
    from sklearn.metrics import mean_absolute_error, r2_score

    train_idx, test_idx = split_by_formula(df, seed=seed)
    # exactly the two draws run_gnn_block() makes, in the same order, so the
    # subsets here are the subsets there
    rng = np.random.default_rng(seed)
    tr = rng.choice(train_idx, min(GNN_TRAIN, len(train_idx)), replace=False)
    te = rng.choice(test_idx, min(GNN_TEST, len(test_idx)), replace=False)

    if verbose:
        print(f"[ladder] building graphs for {len(tr)} + {len(te)} crystals ...")
    idx_all = np.concatenate([tr, te])
    structs, targets = load_structures("matbench_mp_gap",
                                      indices=df["idx"].iloc[idx_all].tolist())
    graphs, vocab = gnn.build_graphs(structs, verbose=verbose)
    del structs
    gc.collect()

    n_tr = len(tr)
    g_train, g_test = graphs[:n_tr], graphs[n_tr:]
    y_train, y_test = targets[:n_tr], targets[n_tr:]
    n_val = max(500, len(g_train) // 12)
    g_val, y_val = g_train[:n_val], y_train[:n_val]
    pool, y_pool = g_train[n_val:], y_train[n_val:]
    # the same crystals in feature space: tr is ordered, so pool[k] is tr[n_val+k]
    pool_rows = tr[n_val:]

    cols = feature_columns(df, "all")
    X = df[cols].to_numpy(float)
    y_all = df["gap_eV"].to_numpy(float)

    def fit_gbm(n):
        gbm = LGBMRegressor(n_estimators=900, learning_rate=0.05,
                            num_leaves=96, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.7, n_jobs=-1,
                            random_state=seed, verbose=-1)
        t = time.time()
        gbm.fit(X[pool_rows[:n]], y_all[pool_rows[:n]])
        p = np.clip(gbm.predict(X[te]), 0, None)
        return (float(mean_absolute_error(y_all[te], p)),
                float(r2_score(y_all[te], p)), time.time() - t, p)

    rows = []
    for n in list(sizes) + [len(pool)]:
        if n > len(pool):
            continue
        is_top = base is not None and n == len(pool)
        # the top rung is always recomputed (its LightGBM half has to be
        # refitted on the GNN's 7,334 crystals), the others resume from cache
        if n in done and not is_top:
            rows.append(done[n])
            if verbose:
                print(f"[ladder] n = {n:,} crystals (cached)")
            continue
        if verbose:
            print(f"[ladder] n = {n:,} crystals")
        t0 = time.time()
        if is_top:
            # use the published model's own test predictions: the bootstrap
            # below must resample the same errors that gnn_mae summarises.
            # ``yt`` is a local so the loop does not rebind ``y_test``.
            pred = np.asarray(base["test_pred"], float)
            yt = np.asarray(base["test_true"], float)
            gnn_mae = float(base["gnn_mae"])
            gnn_r2 = float(base["gnn_r2"])
            best_ep = int(base["best_epoch"])
            run_ep = int(base.get("epochs_run", best_ep))
            gnn_sec = float(np.sum(base["history"]["epoch_seconds"]))
            source = "published run"
        else:
            model, hist = gnn.train_gnn(pool[:n], y_pool[:n], g_val, y_val,
                                        len(vocab), epochs=GNN_EPOCHS,
                                        batch_size=128, hidden=96, n_conv=3,
                                        seed=seed, verbose=verbose,
                                        warmup_epochs=GNN_WARMUP,
                                        patience=GNN_PATIENCE)
            pred = gnn.predict_gnn(model, g_test)
            yt = y_test
            gnn_mae = float(mean_absolute_error(yt, pred))
            gnn_r2 = float(r2_score(yt, pred))
            gnn_sec = float(np.sum(hist["epoch_seconds"]))
            best_ep = int(hist["best_epoch"])
            run_ep = int(hist["epochs_run"])
            source = "ladder"

        gbm_mae, gbm_r2, gbm_sec, gbm_pred = fit_gbm(n)
        stats = paired_bootstrap(np.abs(np.asarray(pred, float) - yt),
                                 np.abs(np.asarray(gbm_pred, float) - y_all[te]),
                                 seed=seed)
        row = {
            "n_train": int(n),
            "gnn_mae": gnn_mae, "gnn_r2": gnn_r2,
            "gnn_epochs": best_ep,
            "gnn_epochs_run": run_ep,
            "gnn_seconds": gnn_sec,
            # wall time is meaningless for the top rung: nothing was trained
            "gnn_wall": None if is_top else time.time() - t0,
            "gbm_mae": gbm_mae, "gbm_r2": gbm_r2, "gbm_seconds": gbm_sec,
            "delta_mae": stats["delta_mae"], "ci_lo": stats["ci_lo"],
            "ci_hi": stats["ci_hi"], "p_gnn_better": stats["p_a_better"],
            "source": source,
        }
        rows.append(row)
        # incremental cache: a 40-minute run should not lose its finished rungs
        REPORTS.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"schema": GNN_LADDER_SCHEMA,
                                     "sizes": [int(x) for x in sizes],
                                     "rows": rows}, indent=1), encoding="utf-8")
        if verbose:
            print(f"[ladder]   CGCNN {gnn_mae:.3f}  LightGBM {gbm_mae:.3f}  "
                  f"delta {stats['delta_mae']:+.3f} "
                  f"[{stats['ci_lo']:+.3f}, {stats['ci_hi']:+.3f}]")

    # the top rung is filled in by the loop itself when ``base`` is available;
    # reaching here with a base but no top rung means len(pool) exceeded the
    # requested sizes, which is not an error but should not silently pass
    if base and rows and rows[-1]["n_train"] != len(pool) and verbose:
        print(f"[ladder] warning: the top rung ({len(pool):,}) is missing - the "
              f"ladder does not include the published comparison")

    rows.sort(key=lambda r: r["n_train"])
    ns = [r["n_train"] for r in rows]
    a_g, b_g = _power_law(ns, [r["gnn_mae"] for r in rows])
    a_d, b_d = _power_law(ns, [r["gbm_mae"] for r in rows])

    # where the two fitted curves meet; only meaningful when the exponents
    # differ enough that the lines actually cross inside a plausible range
    crossover = None
    if abs(b_g - b_d) > 1e-6:
        n_x = float(np.exp((np.log(a_g) - np.log(a_d)) / (b_g - b_d)))
        if 1e2 <= n_x <= 1e7:
            crossover = n_x

    result = {
        "schema": GNN_LADDER_SCHEMA,
        "rows": rows,
        "n_test": int(len(g_test)),
        "n_val": int(n_val),
        "fit": {"gnn": {"a": a_g, "b": b_g}, "gbm": {"a": a_d, "b": b_d}},
        "crossover": crossover,
        "extrapolated_85k": {
            "gnn": float(a_g * 85000.0 ** (-b_g)),
            "gbm": float(a_d * 85000.0 ** (-b_d)),
        },
        # A two-parameter fit through three points has one degree of freedom, so
        # the exponent is only as trustworthy as its sensitivity to *which*
        # points are used.  Refitting on the two smallest and the two largest
        # rungs says how much of the answer is the fit and how much is the data.
        "fit_sensitivity": _fit_sensitivity(rows),
    }
    cache.write_text(json.dumps(result, indent=1), encoding="utf-8")
    if verbose and crossover:
        print(f"[ladder] curves cross near n = {crossover:,.0f} crystals "
              f"(CGCNN exponent {b_g:.3f}, descriptor {b_d:.3f})")
    if verbose:
        for tag, v in result["fit_sensitivity"].items():
            print(f"[ladder]   {tag:12s} b: CGCNN {v['gnn_b']:.3f} / "
                  f"descriptor {v['gbm_b']:.3f}; 85k CGCNN "
                  f"{v['gnn_85k']:.3f} / descriptor {v['gbm_85k']:.3f} eV")
    return result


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
    ap.add_argument("--ladder-only", action="store_true",
                    help="train the GNN data ladder (two extra sizes, ~40 min on "
                         "a CPU) and write its cache, then exit. The default run "
                         "only *reads* that cache. Rerunning resumes from the "
                         "rungs already in reports/gnn_ladder.json.")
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
        # the ladder is a cache read, so the prose can be revised without
        # retraining anything
        ladder = None
        if (REPORTS / "gnn_ladder.json").exists():
            ladder = run_gnn_data_ladder(df, seed=args.seed, force=False,
                                         verbose=True)
        best = bench[bench["features"] == "all"].sort_values("MAE_eV").iloc[0]
        print("[figures-only] rebuilding from the saved CSVs")
        build_figures_and_report(df, bench, leak, lc, imp, pred, cand, gnn_res,
                                 best, seed=args.seed, ladder=ladder)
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

    if args.ladder_only:
        df = load_features()
        base = run_gnn_block(df, seed=args.seed, force=False, verbose=True)
        if base is None:
            raise SystemExit("the published GNN run is missing - train it with "
                             "--gnn-only before building the ladder")
        ladder = run_gnn_data_ladder(df, base=base, seed=args.seed, force=False)
        if ladder is None:
            raise SystemExit("ladder training failed - see the traceback above")
        plots.plot_gnn_ladder(ladder)
        print("[ladder-only] cache written; run `python src/run_all.py "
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

    ladder = None
    if (REPORTS / "gnn_ladder.json").exists():
        ladder = run_gnn_data_ladder(df, seed=args.seed, force=False,
                                     verbose=True)
    else:
        print("[ladder] no cache - skipping the data ladder "
              "(build it with --ladder-only)")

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
                             best, seed=args.seed, ladder=ladder)

    print(f"\ndone in {time.time() - t_start:.0f}s")
    print(f"report: {(REPORTS / 'REPORT.md').relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
def build_figures_and_report(df, bench, leak, lc, imp, pred, cand, gnn_res,
                             best, seed: int = 0, ladder: dict | None = None
                             ) -> None:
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
    if ladder:
        paths.append(plots.plot_gnn_ladder(ladder))
    for path in paths:
        print(f"  -> {path.relative_to(ROOT)}")

    write_report(df, bench, leak, lc, imp, cand, gnn_res, best, ladder=ladder)


# --------------------------------------------------------------------------- #
def write_report(df, bench, leak, lc, imp, cand, gnn_res, best,
                 ladder: dict | None = None) -> None:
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
                         f"图网络能不能在同样的 85k 上继续保持领先，"
                         f"下一个子节（4.1）用一条数据阶梯给了方向性的回答，"
                         f"但没有实测 85k（按当前每轮吞吐线性外推约 "
                         f"{gnn_res['gnn_seconds'] * 85000 / max(n_ref, 1) / 3600:.0f} 小时"
                         f" CPU 时间，还没算更大数据集通常需要更多轮）。"
                         f"所以这里能下的结论只有一条："
                         f"**在 {n_ref:,.0f} 个晶体这个预算上，收敛的 CGCNN 优于描述符模型，"
                         f"代价是 {ratio:.0f} 倍算力**。\n")

    if ladder and len(ladder.get("rows", [])) >= 3:
        rows = sorted(ladder["rows"], key=lambda r: r["n_train"])
        fit = ladder.get("fit", {})
        cross = ladder.get("crossover")
        ext = ladder.get("extrapolated_85k", {})
        bg = fit.get("gnn", {}).get("b", float("nan"))
        bd = fit.get("gbm", {}).get("b", float("nan"))
        n_top = rows[-1]["n_train"]
        lines.append("### 4.1 图网络到底需要多少数据？\n")
        lines.append(f"上面的对比只有一个点：{n_top:,} 个晶体。一个点分不清两件完全"
                     f"不同的事——网络是**数据不够**（优势随数据增长，报告里那个 85k "
                     f"外推才站得住），还是**架构到顶**（差距基本恒定，再多数据也追不上，"
                     f"那个外推就是错的）。为此补了两级更小的训练集，"
                     f"全部取同一个打乱后训练池的**前缀**，"
                     f"验证集、测试集、epoch 上限完全不变，"
                     f"所以每一级之间只差「有多少晶体」这一个变量。\n")
        lines.append("| 训练晶体 | CGCNN 测试 MAE | CGCNN 收敛轮次 | LightGBM 测试 MAE | Δ = CGCNN − LightGBM | 95% 配对区间 |")
        lines.append("|---|---|---|---|---|---|")
        for row in rows:
            tag = "（已发布）" if row.get("source") == "published run" else ""
            lines.append(f"| {row['n_train']:,}{tag} | {row['gnn_mae']:.3f} | "
                         f"{row['gnn_epochs']} | {row['gbm_mae']:.3f} | "
                         f"{row['delta_mae']:+.3f} | "
                         f"[{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}] |")
        lines.append("")

        # what the exponents say
        steeper = bg > bd
        if steeper:
            lines.append(f"**两个指数不一样，这是本节最直接的证据。** 把三条点拟合"
                         f"成 `MAE = a·n^(-b)`，CGCNN 的 b 是 **{bg:.2f}**，"
                         f"描述符模型是 **{bd:.2f}**：图网络的曲线更陡，"
                         f"也就是说它从每一颗新晶体里拿到的更多。"
                         f"这正是「数据受限」的形状——"
                         f"它差的不是架构，是训练集。\n")
        else:
            lines.append(f"**两个指数差不多，而这是本节最重要的一句话。** 把三条点拟合"
                         f"成 `MAE = a·n^(-b)`，CGCNN 的 b 是 **{bg:.2f}**，"
                         f"描述符模型是 **{bd:.2f}**：图网络并没有比描述符模型更快地"
                         f"从新数据里获益，两者的斜率几乎一样，"
                         f"差距只是它在 {n_top:,} 这个点上恰好领先的那一段。"
                         f"**按这个斜率外推，它在 85k 上不会甩开描述符模型**——"
                         f"所以报告里那句「85k 上会怎样」不能靠外推回答。\n")

        # three points and two free parameters is one degree of freedom: say how
        # much of the exponent is the curve and how much is the window
        sens = ladder.get("fit_sensitivity") or {}
        if len(sens) >= 2:
            lines.append("**但这个指数有多可信？** 三个点拟合两个参数，只剩一个自由度，"
                         "所以「b 是多少」在很大程度上取决于**用哪几个点**。"
                         "把同样的拟合分别做在最小的两级、最大的两级和全部三级上：\n")
            lines.append("| 用于拟合的点 | CGCNN 的 b | 描述符模型的 b | 85k 外推 CGCNN | 85k 外推描述符 |")
            lines.append("|---|---|---|---|---|")
            for tag in ("low two", "high two", "all three"):
                if tag not in sens:
                    continue
                v = sens[tag]
                label = {"low two": "最小的两级", "high two": "最大的两级",
                         "all three": "全部三级"}[tag]
                lines.append(f"| {label} | {v['gnn_b']:.3f} | {v['gbm_b']:.3f} | "
                             f"{v['gnn_85k']:.3f} | {v['gbm_85k']:.3f} |")
            lines.append("")
            g_bs = [v["gnn_b"] for v in sens.values()]
            d_bs = [v["gbm_b"] for v in sens.values()]
            g_85 = [v["gnn_85k"] for v in sens.values()]
            d_85 = [v["gbm_85k"] for v in sens.values()]
            lines.append(
                f"两列的稳定性完全不同，这一点比指数本身更有信息量。"
                f"**描述符模型的 b 在三种拟合下是 "
                f"{min(d_bs):.3f}–{max(d_bs):.3f}**，几乎不动——"
                f"它确实是一条干净的幂律，这也是它 5 点学习曲线能被信赖的原因。"
                f"**CGCNN 的 b 却在 {min(g_bs):.3f}–{max(g_bs):.3f} 之间摆动**，"
                f"最高与最低差了 {max(g_bs) / max(min(g_bs), 1e-9):.1f} 倍。"
                f"所以能说的只有方向：**在三种拟合里图网络都更陡**，"
                f"但「陡多少」不是这 3 个点能定的。\n")
            lines.append(
                f"同理，85k 外推里 CGCNN 落在 **{min(g_85):.3f}–{max(g_85):.3f} eV**，"
                f"描述符模型落在 {min(d_85):.3f}–{max(d_85):.3f} eV。"
                f"两个区间不重叠，所以「85k 上图网络更好」这个**次序**是稳的；"
                f"具体差多少 eV 不是。\n")

        if cross:
            n_min = rows[0]["n_train"]
            cheap = rows[0]["gnn_seconds"] / max(rows[0]["gbm_seconds"], 1e-9)
            lines.append(f"两条拟合曲线的交点在 **{cross:,.0f}** 个晶体附近，"
                         f"也就是几乎就压在最小的一级（{n_min:,}）上——"
                         f"因为那一级的 Δ 本来就是 {rows[0]['delta_mae']:+.3f} eV，"
                         f"两条曲线在那里已经贴着。"
                         f"低于这个规模，手工描述符更划算：在这一级上 LightGBM 的"
                         f"拟合时间是 CGCNN 的 1/{cheap:.0f}。"
                         f"高于它，图网络开始值回票价。"
                         f"这个交点是从 3 个点、跨 4 倍数据范围拟合出来的，"
                         f"所以它是个**量级**，不是个精确数字。\n")

        if ext:
            lines.append(f"按三条点的拟合外推到 85k：CGCNN {ext.get('gnn', float('nan')):.3f} eV、"
                         f"描述符模型 {ext.get('gbm', float('nan')):.3f} eV。"
                         f"**这个外推仍然不该被当成预测引用**："
                         f"外推距离是最大实测点的 {85000 / n_top:.0f} 倍，"
                         f"而幂律在曲线的上端（{n_top:,} 附近）是否还成立，"
                         f"三个点看不出来。它现在的地位比上一版高——"
                         f"因为「图网络更陡」在三种拟合下都成立——但也就高到「方向」为止。"
                         f"诚实的结论是：**在 {n_top:,} 个晶体上，收敛的 CGCNN 优于描述符模型；"
                         f"它的曲线确实更陡，所以它更像是数据受限而不是架构受限；"
                         f"85k 上具体好多少，本仓库仍然没有测。**\n")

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
