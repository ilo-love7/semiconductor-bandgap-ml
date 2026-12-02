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


def plot_gnn_vs_gbm(res: Dict) -> Path:
    """Training curve, the budget ladder, and the paired bootstrap interval.

    Three panels because the original two-panel version invited a misreading:
    it compared one CGCNN number against one LightGBM number with no error bar,
    while the training curve beside it showed the network was still improving.
    """
    hist = res["history"]
    budget = res.get("budget", [])
    delta = res.get("delta", {})
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.5),
                             gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})

    # (a) training curve, with the two budgets marked
    ax = axes[0]
    ep = hist["epoch"]
    ax.plot(ep, hist["train_mae"], color=C_MAIN, lw=1.5, label="train")
    ax.plot(ep, hist["val_mae"], color=C_ALT, lw=1.6, label="validation")
    best_ep = res.get("best_epoch", ep[-1])
    best_val = hist["val_mae"][best_ep - 1]
    ax.scatter([best_ep], [best_val], s=26, color=C_ALT, zorder=5,
               edgecolors="white", linewidths=0.6)
    ax.axvline(10, color=C_GREY, ls="--", lw=1)
    ax.annotate("10-epoch budget", xy=(10, ax.get_ylim()[1]),
                xytext=(4, -12), textcoords="offset points",
                fontsize=7.5, color=C_GREY, rotation=90, va="top")
    ax.annotate(f"best val {best_val:.3f} eV\nat epoch {best_ep}",
                xy=(best_ep, best_val), xytext=(10, -26),
                textcoords="offset points", fontsize=7.5, color=C_ALT)
    ax.set_xlabel("epoch")
    ax.set_ylabel("MAE (eV)")
    ax.set_title(f"CGCNN converged in {res.get('epochs_run', len(ep))} epochs "
                 f"(of {res.get('epochs', len(ep))})")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # (b) the budget ladder
    ax = axes[1]
    names = [f"LightGBM\n(descriptors)\n{res.get('gbm_seconds', float('nan')):.0f} s"]
    vals = [res["gbm_mae"]]
    colors = [C_MAIN]
    for row in budget:
        names.append(f"CGCNN\n{row['epochs']} ep\n{row['seconds']:.0f} s")
        vals.append(row["test_mae"])
        colors.append(C_ACCENT if row["epochs"] == best_ep else C_GREY)
    bars = ax.bar(names, vals, color=colors, edgecolor="none", width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", fontsize=8.5)
    ax.set_ylabel("test MAE (eV)")
    ax.set_title(f"Equal data: {res['n_train']:,} training crystals")
    ax.set_ylim(0, max(vals) * 1.30)
    ax.tick_params(axis="x", labelsize=7.2)

    # (c) paired bootstrap of the difference
    ax = axes[2]
    if delta.get("samples"):
        ax.hist(delta["samples"], bins=60, color=C_MAIN, alpha=0.75,
                edgecolor="none")
        ax.axvline(0, color=C_ALT, lw=1.2, ls="--")
        ax.axvline(delta["delta_mae"], color=C_ACCENT, lw=1.6)
        for v in (delta["ci_lo"], delta["ci_hi"]):
            ax.axvline(v, color=C_GREY, lw=0.9, ls=":")
        ax.set_xlabel("MAE(CGCNN) − MAE(LightGBM)   (eV)")
        ax.set_ylabel("bootstrap draws")
        ax.set_title(f"Δ = {delta['delta_mae']:+.3f} eV "
                     f"[{delta['ci_lo']:+.3f}, {delta['ci_hi']:+.3f}]")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.32)
        ax.annotate(f"P(CGCNN better) = {delta['p_a_better']:.2f}",
                    xy=(0.97, 0.95), xycoords="axes fraction", fontsize=8,
                    color=C_ALT, va="top", ha="right")
    else:
        ax.axis("off")
    return _save(fig, "07_gnn_vs_gbm.png")


def plot_gnn_ladder(ladder: Dict) -> Path:
    """Test MAE against the number of training crystals, and the gap between them.

    Panel (a) is the measurement; panel (b) is the claim that follows from it.
    A single point (7,334 crystals) cannot tell a data-limited network from an
    architecture-limited one, and the difference matters: only the first makes
    the 85 k extrapolation in the report worth quoting.
    """
    rows = sorted(ladder["rows"], key=lambda r: r["n_train"])
    ns = np.array([r["n_train"] for r in rows], float)
    g = np.array([r["gnn_mae"] for r in rows], float)
    d = np.array([r["gbm_mae"] for r in rows], float)
    delta = np.array([r["delta_mae"] for r in rows], float)
    lo = np.array([r["ci_lo"] for r in rows], float)
    hi = np.array([r["ci_hi"] for r in rows], float)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) the two learning curves
    ax = axes[0]
    fit = ladder.get("fit", {})
    grid = np.logspace(np.log10(ns.min() * 0.85), np.log10(ns.max() * 1.15), 60)
    for key, ys, colour, label in (("gbm", d, C_MAIN, "LightGBM (descriptors)"),
                                   ("gnn", g, C_ALT, "CGCNN (crystal graph)")):
        ax.plot(ns, ys, "o", color=colour, ms=6.5, mec="white", mew=0.7,
                zorder=5, label=label)
        if key in fit:
            a, b = fit[key]["a"], fit[key]["b"]
            ax.plot(grid, a * grid ** (-b), "-", color=colour, lw=1.4, alpha=0.85,
                    label=f"fit: MAE ∝ n$^{{-{b:.2f}}}$")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{int(v):,}" for v in ns])
    ax.minorticks_off()
    ax.set_xlabel("training crystals")
    ax.set_ylabel("test MAE (eV)")
    ax.set_title("(a)  Accuracy against the size of the training set")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # The 85 k extrapolation is deliberately *not* drawn.  A dashed line running
    # off the right edge would read as a measurement, and the report argues that
    # it should not be quoted at all; the numbers stay in the JSON and the text.
    lo_y = min(d.min(), g.min())
    hi_y = max(d.max(), g.max())
    ax.set_ylim(lo_y - 0.10 * (hi_y - lo_y), hi_y + 0.32 * (hi_y - lo_y))

    # annotate only after the y-limits are fixed, otherwise the label lands
    # outside the axes and silently disappears
    cross = ladder.get("crossover")
    if cross and ns.min() <= cross <= ns.max():
        ax.axvline(cross, color=C_GREY, ls="--", lw=1.0)
        # label the line at the top of the axes, where no curve or tick lives;
        # #8a8f96 at 7 pt in the bottom-left corner was too faint to read
        ax.annotate(f"curves meet near {cross:,.0f}", xy=(cross, hi_y + 0.24 * (hi_y - lo_y)),
                    xytext=(4, 0), textcoords="offset points", fontsize=7.2,
                    color="0.30", ha="left", va="center")

    # (b) the gap, with its paired-bootstrap interval
    ax = axes[1]
    ax.axhline(0, color="0.35", lw=1.0)
    ax.errorbar(ns, delta, yerr=[delta - lo, hi - delta], fmt="o", ms=6.5,
                color=C_MAIN, ecolor=C_MAIN, elinewidth=1.1, capsize=3,
                mec="white", mew=0.7, zorder=5)
    # label above the upper end of the interval, so it can never sit on the
    # zero line or on the error bar it belongs to
    for n, v, h in zip(ns, delta, hi):
        ax.annotate(f"{v:+.3f}", xy=(n, h), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.5, color="0.25")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{int(v):,}" for v in ns])
    ax.minorticks_off()
    ax.set_xlabel("training crystals")
    ax.set_ylabel("MAE(CGCNN) − MAE(LightGBM)   (eV)")
    ax.set_title("(b)  Which way the gap moves as data grows")
    span = max(abs(np.concatenate([delta, lo, hi]))) * 1.55
    ax.set_ylim(-span, span)
    ax.text(0.5, 0.06, "below zero = CGCNN better", transform=ax.transAxes,
            ha="center", fontsize=7.5, color="0.4")
    return _save(fig, "08_gnn_data_ladder.png")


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
    return _save(fig, "09_screening.png")


def plot_family_gap(df: pd.DataFrame, families: Sequence[str]) -> Path:
    """Mean gap per chemistry family - a sanity check on the model's world view."""
    from screening import ANION_FAMILY, family_of
    import json

    comps = [json.loads(s) for s in df["comp_json"]] if "comp_json" in df else None
    if comps is None:
        return _save(plt.figure(), "10_family_gap.png")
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
    return _save(fig, "10_family_gap.png")
