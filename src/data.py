"""Load matbench band-gap data without requiring pymatgen at runtime.

The matbench ``.json.gz`` files are dictionaries with three parallel arrays::

    {"columns": ["structure", "gap pbe"],
     "index":   [0, 1, 2, ...],
     "data":    [[{...pymatgen Structure dict...}, 1.23], ...]}

``structure`` is a pymatgen ``Structure`` serialised to a plain dict, and the
lattice block already carries ``a``/``b``/``c``/``alpha``/``beta``/``gamma``/
``volume``, so every descriptor this project needs can be read straight out of
the JSON.  Nothing here imports pymatgen, which keeps the environment small and
makes the parser reproducible on a bare numpy/pandas install.

Public API
----------
``load_matbench(name)``  -> tidy DataFrame of scalar structure descriptors
``cached(name)``         -> same, but memoised to ``data/processed/``
``load_compositions(name)`` -> per-structure element fractions (list of dicts)
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

#: matbench task name -> column holding the target
TARGET_COLUMN = {
    "matbench_mp_gap": "gap pbe",
    "matbench_expt_gap": "gap expt",
    "matbench_mp_e_form": "e_form",
}


# --------------------------------------------------------------------------- #
# formula helpers
# --------------------------------------------------------------------------- #
def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def composition(sites: List[dict]) -> Dict[str, float]:
    """Element -> fractional occupancy (sums to 1) from a pymatgen site list."""
    counts: Dict[str, float] = {}
    for site in sites:
        for sp in site.get("species", []):
            el = sp.get("element", "X")
            counts[el] = counts.get(el, 0.0) + float(sp.get("occu", 1.0))
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {el: v / total for el, v in counts.items()}


def formula_from_composition(comp: Dict[str, float], n_sites: int) -> str:
    """Reduced formula string such as ``Si2O4 -> SiO2``."""
    if not comp:
        return "X"
    ints = {el: int(round(f * n_sites)) for el, f in comp.items()}
    g = 0
    for v in ints.values():
        g = _gcd(g, v)
    g = max(g, 1)
    parts = []
    for el, v in sorted(ints.items(), key=lambda kv: (-kv[1], kv[0])):
        n = v // g
        parts.append(el if n == 1 else f"{el}{n}")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _read_blob(name: str) -> dict:
    path = RAW / f"{name}.json.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing - run `python src/download_data.py --dataset {name}`")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def load_matbench(name: str = "matbench_mp_gap") -> pd.DataFrame:
    """Parse a matbench ``.json.gz`` into a tidy DataFrame of descriptors.

    Columns
    -------
    idx, formula, n_sites, volume_A3, vol_per_atom, density, a, b, c,
    alpha, beta, gamma, n_elements, gap_eV, comp_json
    """
    blob = _read_blob(name)
    columns = blob["columns"]
    target = TARGET_COLUMN.get(name, columns[1])
    t_idx = columns.index(target)
    s_idx = columns.index("structure")

    rows = []
    for i, entry in enumerate(blob["data"]):
        struct = entry[s_idx]
        gap = entry[t_idx]
        if gap is None or (isinstance(gap, float) and not np.isfinite(gap)):
            continue

        lat = struct.get("lattice", {})
        matrix = np.asarray(lat.get("matrix", np.eye(3)), float)
        vol = abs(float(np.linalg.det(matrix)))
        sites = struct.get("sites", [])
        n_sites = len(sites)
        if n_sites == 0 or vol <= 0:
            continue

        comp = composition(sites)
        # total atomic mass for density: masses come from the periodic table
        # table cached by features.py; here we only need a dimensionless proxy
        rows.append({
            "idx": int(blob["index"][i]),
            "formula": formula_from_composition(comp, n_sites),
            "n_sites": n_sites,
            "volume_A3": vol,
            "vol_per_atom": vol / n_sites,
            "a": float(lat.get("a", np.linalg.norm(matrix[0]))),
            "b": float(lat.get("b", np.linalg.norm(matrix[1]))),
            "c": float(lat.get("c", np.linalg.norm(matrix[2]))),
            "alpha": float(lat.get("alpha", 90.0)),
            "beta": float(lat.get("beta", 90.0)),
            "gamma": float(lat.get("gamma", 90.0)),
            "n_elements": len(comp),
            "gap_eV": float(gap),
            "comp_json": json.dumps({k: round(v, 6) for k, v in comp.items()}),
        })

    df = pd.DataFrame(rows)
    return df.reset_index(drop=True)


def load_structures(name: str = "matbench_mp_gap",
                    indices: List[int] | None = None
                    ) -> Tuple[List[dict], np.ndarray]:
    """Return raw pymatgen structure dicts and targets.

    When ``indices`` is given the result is returned **in that order**, so it
    stays row-aligned with a DataFrame that was filtered or shuffled by ``idx``.
    Entries whose target is missing are skipped, which means the caller must
    filter its frame the same way (``load_matbench`` already does).
    """
    blob = _read_blob(name)
    columns = blob["columns"]
    t_idx = columns.index(TARGET_COLUMN.get(name, columns[1]))
    s_idx = columns.index("structure")

    order = list(range(len(blob["data"]))) if indices is None else [int(i) for i in indices]
    structs, targets = [], []
    for i in order:
        entry = blob["data"][i]
        gap = entry[t_idx]
        if gap is None or (isinstance(gap, float) and not np.isfinite(gap)):
            continue
        structs.append(entry[s_idx])
        targets.append(float(gap))
    return structs, np.asarray(targets, float)


def cached(name: str = "matbench_mp_gap") -> pd.DataFrame:
    """Load from the processed cache, building it on first use."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED / f"{name}_parsed.csv"
    if cache.exists():
        return pd.read_csv(cache)
    df = load_matbench(name)
    df.to_csv(cache, index=False)
    return df


if __name__ == "__main__":
    frame = cached()
    print(f"rows={len(frame)}  cols={len(frame.columns)}")
    print(frame[["formula", "n_sites", "vol_per_atom", "gap_eV"]].head(8).to_string())
    print("\ngap stats:")
    print(frame["gap_eV"].describe().to_string())
    print("\nmetal (gap<0.05):", int((frame["gap_eV"] < 0.05).sum()),
          f"({(frame['gap_eV'] < 0.05).mean():.1%})")
    print("wide gap (>=2.5):", int((frame["gap_eV"] >= 2.5).sum()),
          f"({(frame['gap_eV'] >= 2.5).mean():.1%})")
