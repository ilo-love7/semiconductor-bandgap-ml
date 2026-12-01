"""Figures for the band-gap screening study.

All figures are written to ``reports/figures/*.png`` at 160 dpi and are meant to
be readable at a glance: one message per panel, direct labelling instead of a
legend where possible, and no chartjunk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "reports" / "figures"

C_MAIN = "#2c5f8a"
C_ALT = "#c8553d"
C_ACCENT = "#e0a458"
C_GREY = "#8a8f96"
C_GREEN = "#4a8c5c"

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.autolayout": True,
})


def _save(fig, name: str) -> Path:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    path = FIGDIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
def plot_gap_distribution(df: pd.DataFrame) -> Path:
    """How the target is distributed, and why the problem is bimodal."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))

    ax = axes[0]
    ax.hist(df["gap_eV"], bins=120, color=C_MAIN, alpha=0.85, edgecolor="none")
    ax.set_yscale("log")
    ax.set_xlabel("DFT band gap (eV)")
    ax.set_ylabel("structures (log)")
    ax.set_title("Target distribution (n = %d)" % len(df))
    metals = (df["gap_eV"] < 0.05).mean()
    wide = (df["gap_eV"] >= 2.5).mean()
    ax.annotate(f"metals {metals:.1%}", xy=(0.05, 0.92), xycoords="axes fraction",
                color=C_ALT, fontsize=8)
    ax.annotate(f"wide gap >= 2.5 eV: {wide:.1%}", xy=(0.45, 0.80),
                xycoords="axes fraction", color=C_GREEN, fontsize=8)
    ax.axvline(2.5, color=C_GREEN, ls="--", lw=1)

    ax = axes[1]
    n_el = df.groupby("n_elements")["gap_eV"].agg(["mean", "count"])
    n_el = n_el[n_el["count"] > 100]
    ax.bar(n_el.index, n_el["mean"], color=C_ACCENT, edgecolor="none")
    ax.set_xlabel("elements in the composition")
    ax.set_ylabel("mean gap (eV)")
    ax.set_title("Gap vs chemical complexity")
    fig.suptitle("matbench_mp_gap: what the model is being asked to learn",
                 fontsize=10.5, y=1.03)
    return _save(fig, "01_gap_distribution.png")


def plot_parity(y_true: np.ndarray, y_pred: np.ndarray, mae: float, r2: float,
                name: str = "LightGBM") -> Path:
    """Predicted vs true gap, with the residual structure visible."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))

    ax = axes[0]
    ax.scatter(y_true, y_pred, s=3, alpha=0.18, color=C_MAIN, edgecolors="none",
               rasterized=True)
    lim = [0, max(y_true.max(), y_pred.max()) * 1.02]
    ax.plot(lim, lim, color=C_ALT, lw=1, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("DFT gap (eV)"); ax.set_ylabel("predicted gap (eV)")
    ax.set_title(f"{name}: MAE {mae:.3f} eV, R² {r2:.3f}")

    ax = axes[1]
    resid = y_pred - y_true
    bins = np.linspace(0, 6, 25)
    which = np.digitize(y_true, bins) - 1
    mid, mean_r, p16, p84 = [], [], [], []
    for b in range(len(bins) - 1):
        m = which == b
        if m.sum() < 50:
            continue
        mid.append(0.5 * (bins[b] + bins[b + 1]))
        mean_r.append(np.mean(resid[m]))
        p16.append(np.percentile(resid[m], 16))
        p84.append(np.percentile(resid[m], 84))
    ax.fill_between(mid, p16, p84, color=C_MAIN, alpha=0.18, label="16-84%")
    ax.plot(mid, mean_r, color=C_MAIN, lw=1.6, label="mean residual")
    ax.axhline(0, color=C_ALT, lw=1, ls="--")
    ax.set_xlabel("DFT gap (eV)"); ax.set_ylabel("predicted − true (eV)")
    ax.set_title("Where the model is biased")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "02_parity_and_residuals.png")


def plot_model_comparison(res: pd.DataFrame) -> Path:
    """MAE per model, composition-only vs composition+structure."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    order = ["mean", "ridge", "random_forest", "lightgbm", "xgboost"]
    order = [m for m in order if m in set(res["model"])]
    comp = res[res["features"] == "composition"].set_index("model")["MAE_eV"]
    full = res[res["features"] == "all"].set_index("model")["MAE_eV"]

    x = np.arange(len(order))
    w = 0.38
    ax.bar(x - w / 2, [comp.get(m, np.nan) for m in order], w,
           label="composition only", color=C_GREY, edgecolor="none")
    ax.bar(x + w / 2, [full.get(m, np.nan) for m in order], w,
           label="composition + structure", color=C_MAIN, edgecolor="none")
    for i, m in enumerate(order):
        if m in full.index:
            ax.text(i + w / 2, full[m] + 0.015, f"{full[m]:.3f}", ha="center",
                    fontsize=7.5, color=C_MAIN)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=12)
    ax.set_ylabel("test MAE (eV)")
    ax.set_title("Model comparison on a formula-grouped split")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "03_model_comparison.png")


def plot_importance(imp: pd.DataFrame, top: int = 22) -> Path:
    """LightGBM gain importance - which descriptors actually carry the signal."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    sub = imp.head(top).iloc[::-1]
    colors = [C_ALT if f.startswith("el_") else C_MAIN for f in sub["feature"]]
    ax.barh(sub["feature"], sub["share"], color=colors, edgecolor="none")
    ax.set_xlabel("share of total gain")
    ax.set_title("Top descriptors (orange = composition, blue = structure)")
    ax.tick_params(axis="y", labelsize=7.5)
    return _save(fig, "04_feature_importance.png")


def plot_learning_curve(lc: pd.DataFrame) -> Path:
    """Test MAE vs training-set size."""
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(lc["n_train"], lc["MAE_eV"], "o-", color=C_MAIN, lw=1.6, ms=4)
    for _, row in lc.iterrows():
        ax.annotate(f"{row['MAE_eV']:.3f}", (row["n_train"], row["MAE_eV"]),
                    textcoords="offset points", xytext=(0, 7), ha="center",
                    fontsize=7, color=C_MAIN)
    ax.set_xscale("log")
    ax.set_xlabel("training structures")
    ax.set_ylabel("test MAE (eV)")
    ax.set_title("Learning curve (LightGBM)")
    return _save(fig, "05_learning_curve.png")


def plot_leakage(leak: pd.DataFrame) -> Path:
    """Random split vs grouped split - the size of the memorisation effect."""
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    colors = [C_ALT, C_MAIN]
    bars = ax.bar(leak["split"], leak["MAE_eV"], color=colors, edgecolor="none",
                  width=0.55)
    for b, (_, row) in zip(bars, leak.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, row["MAE_eV"] + 0.008,
                f"{row['MAE_eV']:.3f}\n({int(row['shared_formulas'])} shared)",
                ha="center", fontsize=7.5)
    ax.set_ylabel("test MAE (eV)")
    ax.set_title("Split protocol changes the headline number")
    ax.set_ylim(0, leak["MAE_eV"].max() * 1.28)
    return _save(fig, "06_split_leakage.png")


def plot_gnn_vs_gbm(gnn_hist: Dict[str, List[float]], gnn_mae: float,
                    gbm_mae: float, n_train: int) -> Path:
    """GNN training curve plus the equal-budget head-to-head."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))

    ax = axes[0]
    ax.plot(gnn_hist["epoch"], gnn_hist["train_mae"], color=C_MAIN, lw=1.5,
            label="train")
    ax.plot(gnn_hist["epoch"], gnn_hist["val_mae"], color=C_ALT, lw=1.5,
            label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("MAE (eV)")
    ax.set_title("Crystal-graph network training")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    names = ["LightGBM\n(descriptors)", "CGCNN\n(crystal graph)"]
    vals = [gbm_mae, gnn_mae]
    bars = ax.bar(names, vals, color=[C_MAIN, C_ACCENT], edgecolor="none", width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                ha="center", fontsize=9)
    ax.set_ylabel("test MAE (eV)")
    ax.set_title(f"Equal data budget: {n_train:,} training crystals")
    ax.set_ylim(0, max(vals) * 1.25)
    return _save(fig, "07_gnn_vs_gbm.png")


def plot_screening(cand: pd.DataFrame, all_pred: pd.DataFrame,
                   min_gap: float) -> Path:
    """Predicted gap vs ensemble spread, candidates highlighted."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))

    ax = axes[0]
    sub = all_pred.sample(min(len(all_pred), 20000), random_state=0)
    ax.scatter(sub["gap_pred"], sub["gap_std"], s=3, alpha=0.12, color=C_GREY,
               edgecolors="none", rasterized=True, label="all structures")
    ax.scatter(cand["gap_pred"], cand["gap_std"], s=18, color=C_ALT,
               edgecolors="white", linewidths=0.4, label="candidates", zorder=3)
    ax.axhline(0.35, color=C_MAIN, ls="--", lw=1)
    ax.axvline(min_gap, color=C_MAIN, ls="--", lw=1)
    ax.set_xlabel("predicted gap (eV)"); ax.set_ylabel("ensemble spread (eV)")
    ax.set_title("Confidence-aware screening box")
    ax.legend(frameon=False, fontsize=8, markerscale=2)
    ax.set_ylim(0, 1.2)

    ax = axes[1]
    fam = cand["family"].value_counts().head(8)
    ax.barh(fam.index[::-1], fam.values[::-1], color=C_ACCENT, edgecolor="none")
    ax.set_xlabel("candidates")
    ax.set_title("Chemistry of the shortlist")
    return _save(fig, "08_screening.png")


def plot_family_gap(df: pd.DataFrame, families: Sequence[str]) -> Path:
    """Mean gap per chemistry family - a sanity check on the model's world view."""
    from screening import ANION_FAMILY, family_of
    import json

    comps = [json.loads(s) for s in df["comp_json"]] if "comp_json" in df else None
    if comps is None:
        return _save(plt.figure(), "09_family_gap.png")
    fam = np.array([family_of(c) for c in comps])
    keep = [f for f in families if (fam == f).sum() > 200]
    data = [df["gap_eV"].to_numpy()[fam == f] for f in keep]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    # matplotlib 3.9 renamed `labels` to `tick_labels`; support both so the
    # figure does not depend on which side of that change is installed.
    try:
        bp = ax.boxplot(data, tick_labels=keep, patch_artist=True,
                        showfliers=False, widths=0.6)
    except TypeError:                                     # matplotlib < 3.9
        bp = ax.boxplot(data, labels=keep, patch_artist=True,
                        showfliers=False, widths=0.6)
    for patch in bp["boxes"]:
        patch.set_facecolor(C_MAIN); patch.set_alpha(0.55); patch.set_edgecolor(C_MAIN)
    for med in bp["medians"]:
        med.set_color(C_ALT); med.set_linewidth(1.4)
    ax.set_ylabel("DFT gap (eV)")
    ax.set_title("Gap by dominant-anion family")
    ax.tick_params(axis="x", rotation=20)
    return _save(fig, "09_family_gap.png")
