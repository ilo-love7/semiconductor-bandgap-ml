"""Descriptor generation for the band-gap model.

Two feature blocks are produced:

1. **Composition (Magpie-style)** - element properties weighted by atomic
   fraction, aggregated with mean / std / min / max / range.  These are the
   features that made composition-only models competitive on matbench, and they
   need nothing but the chemical formula.

2. **Structure** - cell metrics plus a real neighbour analysis (periodic
   minimum-image distances via a 3x3x3 supercell) giving bond-length and
   coordination statistics.  This is what separates a formula-only baseline
   from a structure-aware model.

The element property table is read from ``data/raw/PeriodicTableJSON.json``
(Bowserinator's public periodic-table dataset, 119 elements, no pymatgen
needed).  Properties that are absent for an element are imputed with the
median over the elements actually present in the dataset, so no row is ever
dropped for a missing electronegativity.

Public API
----------
``ElementTable``        - element symbol -> property vector
``composition_features``- DataFrame of Magpie descriptors
``structure_features``  - DataFrame of cell + neighbour descriptors
``build_dataset``       - the two blocks joined, ready for a model
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

#: max atoms used in the neighbour analysis; larger cells are subsampled
MAX_SITES_FOR_NEIGHBOURS = 48

#: neighbour shell used for the coordination number (x nearest distance)
COORD_SHELL = 1.2

#: non-feature columns carried alongside the descriptors
META_OUT = ("idx", "formula", "gap_eV", "comp_json")

#: element properties that get aggregated into composition features
ELEMENT_PROPS: Tuple[str, ...] = (
    "Z", "mass", "electronegativity", "r_covalent", "r_metallic",
    "period", "group", "melt", "boil", "density", "electron_affinity",
    "ionization_energy", "n_s", "n_p", "n_d", "n_f", "n_valence",
)

_BLOCK_CODE = {"s": 0, "p": 1, "d": 2, "f": 3}

_ORBITAL_RE = re.compile(r"(\d)([spdf])(\d+)")


# --------------------------------------------------------------------------- #
# element table
# --------------------------------------------------------------------------- #
def _first(value) -> float:
    """First finite entry of a possibly-nested radius field."""
    if value is None:
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple)):
        for v in value:
            if v is not None:
                return float(v)
        return np.nan
    if isinstance(value, dict):
        for key in ("covalent_single", "metallic", "empirical", "calculated",
                    "van_der_waals"):
            if key in value:
                got = _first(value[key])
                if np.isfinite(got):
                    return got
    return np.nan


def _valence_counts(config: str) -> Tuple[float, float, float, float]:
    """Magpie-style valence s/p/d/f counts from a full configuration string.

    The outermost shell is the largest principal quantum number appearing with
    an s or p orbital; d electrons are counted from ``n_max - 1`` and f from
    ``n_max - 2``, which reproduces the standard Magpie definition.
    """
    parsed = [(int(n), orb, int(c)) for n, orb, c in _ORBITAL_RE.findall(config)]
    if not parsed:
        return np.nan, np.nan, np.nan, np.nan
    n_max = max(n for n, orb, _ in parsed if orb in ("s", "p"))
    acc = {"s": 0.0, "p": 0.0, "d": 0.0, "f": 0.0}
    for n, orb, c in parsed:
        target = n_max if orb in ("s", "p") else (n_max - 1 if orb == "d" else n_max - 2)
        if n == target:
            acc[orb] += c
    return acc["s"], acc["p"], acc["d"], acc["f"]


class ElementTable:
    """Element symbol -> property dictionary, with median imputation."""

    def __init__(self, path: Path | None = None):
        path = path or (RAW / "PeriodicTableJSON.json")
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing - run `python src/download_data.py --elements`")
        blob = json.loads(path.read_text(encoding="utf-8"))
        raw: Dict[str, Dict[str, float]] = {}
        for el in blob["elements"]:
            sym = el["symbol"]
            s, p, d, f = _valence_counts(el.get("electron_configuration", ""))
            ie = el.get("ionization_energies") or []
            raw[sym] = {
                "Z": float(el.get("number", np.nan)),
                "mass": float(el.get("atomic_mass") or np.nan),
                "electronegativity": _num(el.get("electronegativity_pauling")),
                "r_covalent": _first(el.get("atomic_radii")),
                "r_metallic": _first((el.get("atomic_radii") or {}).get("metallic")),
                "period": _num(el.get("period")),
                "group": _num(el.get("group")),
                "melt": _num(el.get("melt")),
                "boil": _num(el.get("boil")),
                "density": _num(el.get("density")),
                "electron_affinity": _num(el.get("electron_affinity")),
                "ionization_energy": _num(ie[0] if ie else None),
                "n_s": s, "n_p": p, "n_d": d, "n_f": f,
                "n_valence": s + p,
                "block": float(_BLOCK_CODE.get(el.get("block", "p"), 1)),
            }
        self.raw = raw
        # median imputation over the elements that have a finite value
        self.median: Dict[str, float] = {}
        for key in list(ELEMENT_PROPS) + ["block"]:
            vals = [v[key] for v in raw.values() if np.isfinite(v.get(key, np.nan))]
            self.median[key] = float(np.median(vals)) if vals else 0.0
        for v in raw.values():
            for key, med in self.median.items():
                if not np.isfinite(v.get(key, np.nan)):
                    v[key] = med
        self.symbols: List[str] = sorted(raw)

    def get(self, symbol: str) -> Dict[str, float]:
        return self.raw.get(symbol, self.raw["Si"])

    def vector(self, symbol: str) -> np.ndarray:
        rec = self.get(symbol)
        return np.array([rec[k] for k in ELEMENT_PROPS], float)

    @property
    def matrix(self) -> Tuple[List[str], np.ndarray]:
        return self.symbols, np.array([[self.raw[s][k] for k in ELEMENT_PROPS]
                                       for s in self.symbols], float)


def _num(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out if np.isfinite(out) else np.nan


@lru_cache(maxsize=1)
def element_table() -> ElementTable:
    return ElementTable()


# --------------------------------------------------------------------------- #
# composition features
# --------------------------------------------------------------------------- #
def _aggregate(frac: np.ndarray, values: np.ndarray) -> List[float]:
    """Weighted mean / std / min / max / range of one element property."""
    w = frac / frac.sum()
    mean = float((w * values).sum())
    var = float((w * (values - mean) ** 2).sum())
    return [mean, float(np.sqrt(max(var, 0.0))), float(values.min()),
            float(values.max()), float(values.max() - values.min())]


def composition_features(comps: Sequence[Dict[str, float]],
                         table: ElementTable | None = None) -> pd.DataFrame:
    """Magpie descriptors from a list of element-fraction dictionaries."""
    table = table or element_table()
    syms, mat = table.matrix
    lookup = {s: i for i, s in enumerate(syms)}
    prop_names = list(ELEMENT_PROPS)

    rows = []
    for comp in comps:
        els = [e for e in comp if e in lookup]
        if not els:
            rows.append({})
            continue
        idx = np.array([lookup[e] for e in els])
        frac = np.array([comp[e] for e in els], float)
        frac = frac / frac.sum()
        sub = mat[idx]                      # (n_el, n_props)

        feats: Dict[str, float] = {}
        for j, pname in enumerate(prop_names):
            for stat, val in zip(("mean", "std", "min", "max", "range"),
                                 _aggregate(frac, sub[:, j])):
                feats[f"el_{pname}_{stat}"] = val

        # composition-only descriptors
        feats["n_elements"] = float(len(els))
        feats["frac_max"] = float(frac.max())
        feats["frac_min"] = float(frac.min())
        feats["mix_entropy"] = float(-(frac * np.log(frac + 1e-12)).sum())
        feats["frac_l2"] = float(np.sqrt((frac ** 2).sum()))
        # electronegativity spread drives ionicity, hence the gap
        en = sub[:, prop_names.index("electronegativity")]
        feats["en_spread"] = float(en.max() - en.min())
        feats["en_mean_abs_dev"] = float((frac * np.abs(en - (frac * en).sum())).sum())
        # average valence electron count and the s/p balance
        feats["valence_mean"] = float((frac * sub[:, prop_names.index("n_valence")]).sum())
        feats["p_frac"] = float((frac * sub[:, prop_names.index("n_p")]).sum())
        rows.append(feats)

    out = pd.DataFrame(rows)
    return out.fillna(0.0)


# --------------------------------------------------------------------------- #
# structure features (neighbour analysis)
# --------------------------------------------------------------------------- #
def _neighbour_stats(struct: dict, rng: np.random.Generator) -> Dict[str, float]:
    """Bond-length and coordination statistics from a pymatgen structure dict."""
    sites = struct.get("sites", [])
    lat = struct.get("lattice", {})
    matrix = np.asarray(lat.get("matrix", np.eye(3)), float)
    n = len(sites)
    if n == 0:
        return {}

    frac = np.array([s["abc"] for s in sites], float)
    if n > MAX_SITES_FOR_NEIGHBOURS:
        keep = rng.choice(n, MAX_SITES_FOR_NEIGHBOURS, replace=False)
        frac = frac[keep]
        n = MAX_SITES_FOR_NEIGHBOURS

    # 3x3x3 periodic images: gives minimum-image distances for any cell shape
    shifts = np.array([[i, j, k] for i in (-1, 0, 1)
                       for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    images = (frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    cart = images @ matrix                       # (27*n, 3)
    center = frac @ matrix                       # (n, 3)

    tree = cKDTree(cart)
    k = min(13, len(cart))
    dist, _ = tree.query(center, k=k)
    dist = np.sort(dist, axis=1)
    # drop the self image (distance ~ 0)
    dist = dist[:, 1:]

    nn = dist[:, 0]
    shell = dist <= (nn[:, None] * COORD_SHELL)
    coord = shell.sum(axis=1).astype(float)

    # bond-length statistics over the first coordination shell
    bond = dist[shell]
    # bond-angle proxy: deviation of the 2nd-neighbour distance from the
    # ideal 2*sin(theta/2)*r for a 109.47 deg tetrahedron (1.633*r)
    r2 = dist[:, 1] if dist.shape[1] > 1 else nn
    angle_dev = np.abs(r2 / np.maximum(nn, 1e-9) - 1.633)

    vol = abs(float(np.linalg.det(matrix)))
    # packing fraction using covalent radii
    table = element_table()
    radii = []
    for site in sites:
        for sp in site.get("species", []):
            radii.append(table.get(sp.get("element", "Si"))["r_covalent"])
    radii = np.array(radii, float)
    sphere_vol = (4.0 / 3.0 * np.pi * (radii * 1e-2) ** 3).sum()   # pm -> Angstrom

    return {
        "nn_mean": float(nn.mean()),
        "nn_std": float(nn.std()),
        "nn_min": float(nn.min()),
        "nn_max": float(nn.max()),
        "coord_mean": float(coord.mean()),
        "coord_std": float(coord.std()),
        "coord_max": float(coord.max()),
        "bond_mean": float(bond.mean()),
        "bond_std": float(bond.std()),
        "bond_min": float(bond.min()),
        "angle_dev_mean": float(angle_dev.mean()),
        "packing_fraction": float(sphere_vol / vol),
        "radius_mean": float(radii.mean()),
        "radius_std": float(radii.std()),
    }


def structure_features(structs: Sequence[dict], seed: int = 0,
                       verbose: bool = False) -> pd.DataFrame:
    """Cell metrics + neighbour statistics for each structure dict."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, struct in enumerate(structs):
        lat = struct.get("lattice", {})
        matrix = np.asarray(lat.get("matrix", np.eye(3)), float)
        vol = abs(float(np.linalg.det(matrix)))
        sites = struct.get("sites", [])
        n = max(len(sites), 1)
        a = float(lat.get("a", np.linalg.norm(matrix[0])))
        b = float(lat.get("b", np.linalg.norm(matrix[1])))
        c = float(lat.get("c", np.linalg.norm(matrix[2])))

        # density from the composition masses
        table = element_table()
        mass = 0.0
        for site in sites:
            for sp in site.get("species", []):
                mass += table.get(sp.get("element", "Si"))["mass"] * float(sp.get("occu", 1.0))
        # 1 amu / A^3 = 1.66054 g/cm^3
        density = mass * 1.66053906660 / vol if vol > 0 else np.nan

        row = {
            "n_sites": float(n),
            "volume_A3": vol,
            "vol_per_atom": vol / n,
            "density_g_cm3": density,
            "lat_a": a, "lat_b": b, "lat_c": c,
            "lat_alpha": float(lat.get("alpha", 90.0)),
            "lat_beta": float(lat.get("beta", 90.0)),
            "lat_gamma": float(lat.get("gamma", 90.0)),
            "aniso_ba": b / a if a > 0 else np.nan,
            "aniso_ca": c / a if a > 0 else np.nan,
            "ortho_dev": (abs(float(lat.get("alpha", 90.0)) - 90.0)
                          + abs(float(lat.get("beta", 90.0)) - 90.0)
                          + abs(float(lat.get("gamma", 90.0)) - 90.0)),
        }
        row.update(_neighbour_stats(struct, rng))
        rows.append(row)
        if verbose and (i + 1) % 10000 == 0:
            print(f"  neighbours {i + 1}/{len(structs)}", flush=True)
    return pd.DataFrame(rows).fillna(0.0)


# --------------------------------------------------------------------------- #
# dataset assembly
# --------------------------------------------------------------------------- #
def build_dataset(name: str = "matbench_mp_gap", limit: int | None = None,
                  seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Composition + structure descriptors joined with the target."""
    from data import cached, load_structures

    frame = cached(name)
    if limit is not None and limit < len(frame):
        frame = frame.sample(limit, random_state=seed).reset_index(drop=True)

    comps = [json.loads(s) for s in frame["comp_json"]]
    if verbose:
        print(f"[features] composition block for {len(comps)} structures ...", flush=True)
    comp_df = composition_features(comps)

    if verbose:
        print(f"[features] neighbour analysis for {len(comps)} structures ...", flush=True)
    structs, targets = load_structures(name, indices=frame["idx"].tolist())
    if len(structs) != len(frame):
        raise RuntimeError(f"structure count {len(structs)} != frame {len(frame)}")
    # guard against silent row misalignment between structures and labels
    if not np.allclose(targets, frame["gap_eV"].to_numpy(float)):
        raise RuntimeError("structure/target order mismatch - check load_structures")
    str_df = structure_features(structs, seed=seed, verbose=verbose)

    out = pd.concat([frame[["idx", "formula", "gap_eV", "comp_json"]].reset_index(drop=True),
                     comp_df.reset_index(drop=True),
                     str_df.reset_index(drop=True)], axis=1)
    if verbose:
        print(f"[features] done: {out.shape[0]} rows x {out.shape[1]} cols")
    return out


if __name__ == "__main__":
    import time

    t0 = time.time()
    tab = element_table()
    print(f"element table: {len(tab.symbols)} elements, {len(ELEMENT_PROPS)} props")

    sample = build_dataset(limit=2000, seed=0)
    n_feat = sample.shape[1] - len(META_OUT)
    print(f"sample build: {time.time() - t0:.1f}s for 2000 rows "
          f"({n_feat} features)")
    print("\nfeature columns:")
    cols = [c for c in sample.columns if c not in META_OUT]
    for i in range(0, len(cols), 6):
        print("  " + ", ".join(cols[i:i + 6]))
    print("\ncorrelation with gap (top 12 by |r|):")
    corr = (sample[cols + ["gap_eV"]].corr()["gap_eV"]
            .drop("gap_eV").abs().sort_values(ascending=False).head(12))
    for k, v in corr.items():
        print(f"  {k:28s} {v:.3f}")
    print("\nhead:")
    print(sample[["formula", "gap_eV", "n_elements", "nn_mean", "coord_mean",
                  "packing_fraction"]].head(6).to_string())
