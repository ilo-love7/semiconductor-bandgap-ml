"""Gap-regression models: baselines, tree ensembles, and the evaluation protocol.

The evaluation uses a **grouped split keyed on the reduced formula**.  This
matters: matbench_mp_gap contains many polymorphs / near-duplicate compositions
of the same formula, and a random split lets the model memorise a composition
in train and look it up in test.  Grouping by formula removes that leak and is
the reason the reported MAE here is higher (and more honest) than a naive
random-split number.

Public API
----------
``split_by_formula``   - GroupShuffleSplit on the formula column
``make_models``        - dict of untrained estimators
``evaluate``           - fit/predict/metrics for one model
``run_benchmark``      - all models, composition-only vs +structure ablation
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

#: gap below which a material is treated as a metal for classification metrics
METAL_THRESHOLD = 0.05

META_COLS = ("idx", "formula", "gap_eV", "comp_json")


@dataclass
class Result:
    name: str
    feature_set: str
    mae: float
    rmse: float
    r2: float
    acc_metal: float
    seconds: float
    y_true: np.ndarray = field(repr=False, default=None)
    y_pred: np.ndarray = field(repr=False, default=None)
    model: object = field(repr=False, default=None)

    def as_row(self) -> Dict[str, float]:
        return {"model": self.name, "features": self.feature_set,
                "MAE_eV": self.mae, "RMSE_eV": self.rmse, "R2": self.r2,
                "acc_metal": self.acc_metal, "seconds": self.seconds}


# --------------------------------------------------------------------------- #
# data splitting
# --------------------------------------------------------------------------- #
def feature_columns(df: pd.DataFrame, kind: str = "all") -> List[str]:
    """Column names for a feature block.

    ``kind`` is ``"composition"`` (Magpie only), ``"structure"`` (cell +
    neighbour only) or ``"all"``.
    """
    cols = [c for c in df.columns if c not in META_COLS]
    if kind == "composition":
        return [c for c in cols if c.startswith("el_") or c in (
            "n_elements", "frac_max", "frac_min", "mix_entropy", "frac_l2",
            "en_spread", "en_mean_abs_dev", "valence_mean", "p_frac")]
    if kind == "structure":
        return [c for c in cols if not (c.startswith("el_") or c in (
            "n_elements", "frac_max", "frac_min", "mix_entropy", "frac_l2",
            "en_spread", "en_mean_abs_dev", "valence_mean", "p_frac"))]
    return cols


def split_by_formula(df: pd.DataFrame, test_size: float = 0.2,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Train/test indices with no formula shared across the split."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    groups = df["formula"].to_numpy()
    train, test = next(gss.split(df, groups=groups))
    return train, test


def split_random(df: pd.DataFrame, test_size: float = 0.2,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Naive random split - kept only to *measure* the leakage it introduces."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(df))
    train, test = train_test_split(idx, test_size=test_size, random_state=seed)
    return np.asarray(train), np.asarray(test)


def leakage_check(df: pd.DataFrame, seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Same model, two splits - the gap between them is the leakage effect."""
    from lightgbm import LGBMRegressor

    cols = feature_columns(df, "all")
    X = df[cols].to_numpy(float)
    y = df["gap_eV"].to_numpy(float)
    rows = []
    for split_name, splitter in (("grouped_by_formula", split_by_formula),
                                 ("random", split_random)):
        tr, te = splitter(df, seed=seed)
        shared = len(set(df["formula"].iloc[tr]) & set(df["formula"].iloc[te]))
        model = LGBMRegressor(n_estimators=900, learning_rate=0.05, num_leaves=96,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                              n_jobs=-1, random_state=seed, verbose=-1)
        model.fit(X[tr], y[tr])
        pred = np.clip(model.predict(X[te]), 0, None)
        rows.append({
            "split": split_name,
            "n_train": len(tr), "n_test": len(te),
            "shared_formulas": shared,
            "MAE_eV": float(mean_absolute_error(y[te], pred)),
            "RMSE_eV": float(np.sqrt(mean_squared_error(y[te], pred))),
            "R2": float(r2_score(y[te], pred)),
        })
        if verbose:
            print(f"  {split_name:20s} shared formulas in test: {shared:5d}  "
                  f"MAE {rows[-1]['MAE_eV']:.3f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
def make_models(seed: int = 0, fast: bool = False) -> Dict[str, Callable[[], object]]:
    """Untrained estimators, ordered from cheapest to most expensive."""
    from lightgbm import LGBMRegressor

    models: Dict[str, Callable[[], object]] = {
        "mean": lambda: _MeanRegressor(),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=120 if fast else 300, min_samples_leaf=2,
            max_features=0.5, n_jobs=-1, random_state=seed),
        "lightgbm": lambda: LGBMRegressor(
            n_estimators=400 if fast else 1400, learning_rate=0.05,
            num_leaves=96, min_child_samples=20, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
            n_jobs=-1, random_state=seed, verbose=-1),
    }
    try:
        from xgboost import XGBRegressor
        models["xgboost"] = lambda: XGBRegressor(
            n_estimators=400 if fast else 1200, learning_rate=0.05,
            max_depth=8, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=1.0, n_jobs=-1, random_state=seed,
            tree_method="hist", verbosity=0)
    except Exception:
        pass
    return models


class _MeanRegressor:
    """Predict the training mean - the floor any model must beat."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def evaluate(model, X_train, y_train, X_test, y_test, name: str,
             feature_set: str = "all") -> Result:
    t0 = time.time()
    model.fit(X_train, y_train)
    pred = np.asarray(model.predict(X_test), float)
    dt = time.time() - t0

    pred_clip = np.clip(pred, 0.0, None)      # gaps cannot be negative
    metal_true = y_test < METAL_THRESHOLD
    metal_pred = pred_clip < METAL_THRESHOLD
    return Result(
        name=name, feature_set=feature_set,
        mae=float(mean_absolute_error(y_test, pred_clip)),
        rmse=float(np.sqrt(mean_squared_error(y_test, pred_clip))),
        r2=float(r2_score(y_test, pred_clip)),
        acc_metal=float((metal_true == metal_pred).mean()),
        seconds=dt, y_true=y_test, y_pred=pred_clip, model=model)


def run_benchmark(df: pd.DataFrame, seed: int = 0, fast: bool = False,
                  verbose: bool = True) -> pd.DataFrame:
    """All models on the full feature set, plus the composition-only ablation."""
    train_idx, test_idx = split_by_formula(df, seed=seed)
    y = df["gap_eV"].to_numpy(float)
    y_train, y_test = y[train_idx], y[test_idx]

    if verbose:
        print(f"[split] train {len(train_idx)} / test {len(test_idx)} "
              f"({len(df['formula'].unique())} unique formulas)")

    results: List[Result] = []
    for fset in ("all", "composition"):
        cols = feature_columns(df, fset)
        X = df[cols].to_numpy(float)
        X_train, X_test = X[train_idx], X[test_idx]
        if verbose:
            print(f"\n[features={fset}] {len(cols)} columns")
        for name, factory in make_models(seed=seed, fast=fast).items():
            res = evaluate(factory(), X_train, y_train, X_test, y_test,
                           name=name, feature_set=fset)
            results.append(res)
            if verbose:
                print(f"  {name:16s} MAE {res.mae:.3f}  RMSE {res.rmse:.3f}  "
                      f"R2 {res.r2:.4f}  metal-acc {res.acc_metal:.3f}  "
                      f"({res.seconds:.1f}s)")
    return pd.DataFrame([r.as_row() for r in results])


def learning_curve(df: pd.DataFrame, seed: int = 0,
                   sizes: Sequence[int] = (2000, 5000, 10000, 25000, 50000,
                                           100000),
                   verbose: bool = True) -> pd.DataFrame:
    """Test MAE vs number of training structures (LightGBM)."""
    from lightgbm import LGBMRegressor

    train_idx, test_idx = split_by_formula(df, seed=seed)
    cols = feature_columns(df, "all")
    X = df[cols].to_numpy(float)
    y = df["gap_eV"].to_numpy(float)
    rng = np.random.default_rng(seed)

    rows = []
    for n in sizes:
        if n > len(train_idx):
            continue
        sub = rng.choice(train_idx, n, replace=False)
        model = LGBMRegressor(n_estimators=700, learning_rate=0.06,
                              num_leaves=96, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, n_jobs=-1,
                              random_state=seed, verbose=-1)
        model.fit(X[sub], y[sub])
        pred = np.clip(model.predict(X[test_idx]), 0, None)
        mae = float(mean_absolute_error(y[test_idx], pred))
        rows.append({"n_train": n, "MAE_eV": mae,
                     "RMSE_eV": float(np.sqrt(mean_squared_error(y[test_idx], pred)))})
        if verbose:
            print(f"  n_train {n:6d}  MAE {mae:.3f} eV")
    return pd.DataFrame(rows)


def importance(df: pd.DataFrame, seed: int = 0, top: int = 25,
               verbose: bool = True) -> pd.DataFrame:
    """LightGBM gain importance on the full training split."""
    from lightgbm import LGBMRegressor

    train_idx, _ = split_by_formula(df, seed=seed)
    cols = feature_columns(df, "all")
    X = df[cols].to_numpy(float)
    y = df["gap_eV"].to_numpy(float)
    model = LGBMRegressor(n_estimators=900, learning_rate=0.05, num_leaves=96,
                          subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, n_jobs=-1,
                          random_state=seed, verbose=-1)
    model.fit(X[train_idx], y[train_idx])
    gain = model.booster_.feature_importance(importance_type="gain")
    out = (pd.DataFrame({"feature": cols, "gain": gain})
           .sort_values("gain", ascending=False).reset_index(drop=True))
    out["share"] = out["gain"] / out["gain"].sum()
    if verbose:
        print("top features by gain:")
        for _, row in out.head(top).iterrows():
            print(f"  {row['feature']:28s} {row['share']:.3f}")
    return out
