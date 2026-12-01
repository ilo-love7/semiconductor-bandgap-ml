"""Build and cache the full descriptor table for a matbench task.

Usage
-----
    python src/build_features.py                 # full matbench_mp_gap
    python src/build_features.py --limit 20000   # quick subset
    python src/build_features.py --name matbench_expt_gap

The result is written to ``data/processed/<task>_features.csv.gz`` and is what
``models.py`` / ``run_all.py`` consume.  Building it is the only slow step
(minutes, single core); everything downstream is seconds.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from features import build_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="matbench_mp_gap")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else (
        PROCESSED / (f"{args.name}_features"
                     + (f"_n{args.limit}" if args.limit else "") + ".csv.gz"))

    t0 = time.time()
    df = build_dataset(args.name, limit=args.limit, seed=args.seed, verbose=True)
    df.to_csv(out, index=False, compression="gzip")
    dt = time.time() - t0

    print(f"\nsaved {out}  ({df.shape[0]} rows x {df.shape[1]} cols)")
    print(f"elapsed {dt:.1f}s ({1000 * dt / len(df):.2f} ms/structure)")
    print(f"gap mean {df['gap_eV'].mean():.3f} eV, "
          f"metals {(df['gap_eV'] < 0.05).mean():.1%}, "
          f"wide-gap {(df['gap_eV'] >= 2.5).mean():.1%}")


if __name__ == "__main__":
    main()
