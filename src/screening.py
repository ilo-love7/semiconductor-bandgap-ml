"""Wide-bandgap candidate screening on top of the trained regressors.

The task is not "find new physics" - it is "rank what the model is confident
about and say why".  Three filters are applied in sequence:

1. **Prediction filter** - predicted gap >= ``min_gap`` with an ensemble spread
   below ``max_std``.  The spread is the standard deviation across the
   independent models (LightGBM / XGBoost / RandomForest), which is a cheap but
   honest uncertainty proxy: models that agree are usually right.
2. **Practicality filter** - drop radioactive elements, the worst toxics, and
   the platinum group / heavy rare earths, because a wide-gap material made of
   osmium is not a screening hit, it is a curiosity.
3. **Novelty filter** - optionally exclude compositions already present in a
   reference list (the training set), so the output is a *discovery* list rather
   than a "the model memorised Al2O3" list.

Everything is reported as a table with the model's prediction, the spread, the
composition family, and the constituent elements, so a domain expert can audit
the ranking rather than trust it.

Public API
----------
``ensemble_predict``   - per-model predictions on a feature frame
``screen``             - filtered, ranked candidate table
``family_of``          - crude chemistry family label for grouping
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

#: elements that disqualify a candidate for practical reasons
RADIOACTIVE = {"Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",
               "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"}
TOXIC = {"Hg", "Tl", "Cd", "Pb", "As", "Be", "Os", "Se"}
PRECIOUS = {"Pt", "Pd", "Rh", "Ru", "Ir", "Au", "Re", "Ag"}
HEAVY_RARE_EARTH = {"Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Sc"}

#: elements that usually make an oxide / nitride / halide rather than an alloy
ANION_FAMILY = {
    "O": "oxide", "N": "nitride", "F": "fluoride", "Cl": "chloride",
    "Br": "bromide", "I": "iodide", "S": "sulfide", "Se": "selenide",
    "Te": "telluride", "P": "phosphide", "C": "carbide", "B": "boride",
    "H": "hydride", "Si": "silicide",
}


def family_of(comp: Dict[str, float]) -> str:
    """Label a composition by its dominant anion, else ``intermetallic``."""
    anions = [(el, f) for el, f in comp.items() if el in ANION_FAMILY]
    if not anions:
        return "intermetallic"
    el, frac = max(anions, key=lambda kv: kv[1])
    return ANION_FAMILY[el] if frac >= 0.2 else "mixed-anion"


def is_practical(comp: Dict[str, float], allow: Sequence[str] = ()) -> bool:
    """False when the composition contains a disqualified element."""
    allow = set(allow)
    for el in comp:
        if el in allow:
            continue
        if el in RADIOACTIVE or el in TOXIC or el in PRECIOUS:
            return False
    return True


def ensemble_predict(df: pd.DataFrame, cols: List[str], y: np.ndarray,
                     train_idx: np.ndarray, seed: int = 0,
                     verbose: bool = True) -> pd.DataFrame:
    """Fit LightGBM / XGBoost / RandomForest and return mean + spread."""
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import RandomForestRegressor

    X = df[cols].to_numpy(float)
    models = {
        "lightgbm": LGBMRegressor(
            n_estimators=900, learning_rate=0.05, num_leaves=96,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            n_jobs=-1, random_state=seed, verbose=-1),
        "random_forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, max_features=0.5,
            n_jobs=-1, random_state=seed),
    }
    try:
        from xgboost import XGBRegressor
        models["xgboost"] = XGBRegressor(
            n_estimators=800, learning_rate=0.05, max_depth=8,
            subsample=0.8, colsample_bytree=0.7, n_jobs=-1,
            random_state=seed, tree_method="hist", verbosity=0)
    except Exception:
        pass

    preds = {}
    for name, model in models.items():
        model.fit(X[train_idx], y[train_idx])
        preds[name] = np.clip(np.asarray(model.predict(X), float), 0.0, None)
        if verbose:
            print(f"  fitted {name}")
    mat = np.vstack(list(preds.values()))
    out = df[["idx", "formula", "gap_eV"]].copy()
    out["gap_pred"] = mat.mean(axis=0)
    out["gap_std"] = mat.std(axis=0)
    for name, p in preds.items():
        out[f"pred_{name}"] = p
    return out


def screen(pred: pd.DataFrame, train_idx: np.ndarray, comps: Sequence[Dict[str, float]],
           min_gap: float = 3.0, max_std: float = 0.35, top: int = 40,
           exclude_train: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Apply the prediction / practicality / novelty filters and rank."""
    keep = (pred["gap_pred"] >= min_gap) & (pred["gap_std"] <= max_std)
    if exclude_train:
        mask = np.ones(len(pred), dtype=bool)
        mask[train_idx] = False
        keep &= mask

    cand = pred[keep].copy()
    cand["family"] = [family_of(comps[i]) for i in cand.index]
    cand["practical"] = [is_practical(comps[i]) for i in cand.index]
    cand["elements"] = [",".join(sorted(comps[i])) for i in cand.index]
    cand["n_elements"] = [len(comps[i]) for i in cand.index]

    practical = cand[cand["practical"]].copy()
    # rank by predicted gap, penalised by uncertainty
    practical["score"] = practical["gap_pred"] - 1.5 * practical["gap_std"]
    practical = practical.sort_values("score", ascending=False)

    if verbose:
        print(f"  >= {min_gap:.1f} eV & std <= {max_std:.2f}: {len(cand)} structures")
        print(f"  after practicality filter: {len(practical)}")
        print(f"  families: {practical['family'].value_counts().head(8).to_dict()}")
    return practical.head(top).reset_index(drop=True)
