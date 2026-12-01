# Band-Gap Screening with Composition and Crystal-Graph Models

<p align="center">
  <b>English</b> · <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/dataset-matbench%20mp__gap-1f6feb" alt="dataset">
  <img src="https://img.shields.io/badge/structures-106%2C113-c8553d" alt="structures">
  <img src="https://img.shields.io/badge/MAE-0.355%20eV-4a8c5c" alt="MAE">
  <img src="https://img.shields.io/badge/license-MIT-8a8f96" alt="license">
</p>

Predicting DFT band gaps for 106,113 inorganic crystals from composition and
structure descriptors, with a formula-grouped split, an explicit measurement of
the leakage a naive random split introduces, and a CGCNN trained from scratch for
comparison.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [What it does](#what-it-does)
- [Install](#install)
- [Quick start](#quick-start)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Why this exists

Band-gap regression on matbench is a solved benchmark — published models sit around
0.25–0.30 eV MAE, and every paper reports a number. Three things are usually left
out of those numbers, and this repository measures all three:

1. **The split protocol changes the headline.** matbench contains many
   polymorphs and re-computed duplicates of the same formula. A random split
   scatters them across train and test, so the model is scored on compositions it
   has already seen. Grouping by reduced formula removes that, and the measured
   cost is about 11 % of the reported MAE.
2. **Structure descriptors often add less than they cost.** Computing
   neighbour statistics for 106 k crystals takes 90 s and 27 extra columns. The
   ablation shows they buy **0.015 eV** — a 4 % relative improvement, which is
   far less than the effort implies.
3. **A GNN is not automatically better.** A CGCNN trained from scratch on 8,000
   crystals is compared against gradient-boosted trees on the same data, so the
   "graph networks win" claim is tested rather than assumed.

## What it does

- **Data**: the real `matbench_mp_gap` task, 106,113 structures, parsed directly
  from the matbench JSON without `pymatgen`.
- **Features**: 121 descriptors — 94 composition-only (85 Magpie statistics: 17
  element properties × mean/std/min/max/range, plus 9 composition-level terms such
  as mixing entropy, fraction statistics and electronegativity spread) and 27
  structural ones from a 3×3×3 supercell neighbour analysis (lattice parameters,
  coordination number, nearest-neighbour distance, bond lengths, packing fraction).
- **Models**: mean baseline, ridge, random forest, LightGBM, XGBoost, and a
  from-scratch CGCNN.
- **Protocol**: `GroupShuffleSplit` on the reduced formula, plus a paired random
  split used only to quantify the leak.
- **Output**: a ranked shortlist of wide-gap (≥ 3 eV) candidates, filtered for
  practicality (no radioactive, toxic or precious elements), with an ensemble
  uncertainty gate.

## Install

```bash
git clone https://github.com/ilo-love7/semiconductor-bandgap-ml.git
cd semiconductor-bandgap-ml
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dataset is not committed. Fetch it, then build the feature table:

```bash
python src/download_data.py --all          # matbench JSON + element properties
python src/build_features.py               # -> data/processed/*_features.csv.gz
```

`build_features.py` takes about 90 s for the full 106,113 structures.

## Quick start

```bash
python src/run_all.py
```

A full run is roughly 20 minutes on 8 CPU cores, most of it the CGCNN. Drop
`--skip-gnn` for a ~4 minute run, or `--quick` for a smoke test:

```bash
python src/run_all.py --skip-gnn
python src/run_all.py --quick --skip-gnn
```

On a memory-constrained machine, train the GNN in its own process and reuse the
cache — the benchmark and the graph network do not have to share a process:

```bash
python src/run_all.py --gnn-only      # trains CGCNN, writes reports/gnn_results.json
python src/run_all.py --skip-gnn      # benchmark + report, picks the cache up
python src/run_all.py --figures-only  # rebuild figures/REPORT.md from saved CSVs
```

Expected output (abridged):

```
[data] 106113 structures x 125 columns
[split] train 85035 / test 21078, formulas shared: 0

[2/7] benchmark
  mean             MAE 1.327  RMSE 1.586  R2 -0.0004  metal-acc 0.529
  ridge            MAE 0.766  RMSE 1.071  R2  0.5440  metal-acc 0.697
  random_forest    MAE 0.401  RMSE 0.686  R2  0.8129  metal-acc 0.824
  lightgbm         MAE 0.355  RMSE 0.620  R2  0.8474  metal-acc 0.827
  xgboost          MAE 0.354  RMSE 0.623  R2  0.8458  metal-acc 0.836
```

## Results

### Composition vs composition + structure

| model | MAE (eV) | R² | metal accuracy |
|---|---|---|---|
| mean baseline | 1.327 | −0.000 | 0.529 |
| ridge | 0.766 | 0.544 | 0.697 |
| random forest | 0.401 | 0.813 | 0.824 |
| LightGBM | **0.355** | **0.847** | 0.827 |
| XGBoost | **0.354** | 0.846 | 0.836 |

The same models restricted to the 94 composition-only columns:

| model | MAE (eV) | R² | metal accuracy |
|---|---|---|---|
| ridge | 0.788 | 0.528 | 0.692 |
| random forest | 0.411 | 0.805 | 0.828 |
| LightGBM | 0.370 | 0.836 | 0.823 |
| XGBoost | 0.379 | 0.832 | 0.828 |

**Structure descriptors are worth 0.015 eV** (0.370 → 0.355 for LightGBM; 0.025 eV
for XGBoost). That is a 4 % relative improvement for 27 extra columns and 90 s of
neighbour analysis. It is real, it is consistent across both boosters, and it is
much smaller than "add structure, get accuracy" narratives suggest — the band gap
of an inorganic crystal is dominated by which elements are present, and only
secondarily by how they are arranged.

### The split protocol is worth ~11 %

| split | MAE (eV) | formulas shared between train and test |
|---|---|---|
| grouped by formula | 0.368 | 0 |
| random | 0.328 | 4,971 |

Same model, same features, same data — only the split differs. The random split
looks 11 % better because it is scored on polymorphs of compositions it has
already memorised. The mechanism is plain in the counts: 106,113 structures
collapse to only **78,164 unique formulas**, so a random split necessarily puts
same-formula structures on both sides. **Any matbench band-gap number quoted
without the split protocol is not comparable.**

### Learning curve

| training crystals | MAE (eV) |
|---|---|
| 2,000 | 0.624 |
| 5,000 | 0.534 |
| 10,000 | 0.493 |
| 25,000 | 0.431 |
| 50,000 | 0.395 |

The curve is still descending at 50 k, which is the honest reason published
models reach 0.25 eV: they train on all 106 k and often add unlabelled
pre-training. Extrapolating a 2 k-crystal result to "we solved band-gap
prediction" is not supported by this curve.

### Where the error lives

Errors concentrate at the metal/non-metal boundary and in the narrow-gap region,
not uniformly across the range. A model with 0.355 eV MAE is useful for
**screening** — separating likely wide-gap candidates from likely metals — and is
not a substitute for a DFT calculation on any individual candidate.

### Crystal-graph network vs descriptors

Same data budget, same split, same test set — 7,334 training crystals and 2,000
held-out crystals:

| model | MAE (eV) | R² | training time |
|---|---|---|---|
| LightGBM on 121 descriptors | **0.527** | **0.714** | ~30 s |
| CGCNN, 10 epochs, from scratch | 0.579 | 0.649 | 1,034 s |

**The graph network loses here**, by 0.052 eV, at roughly 35× the training cost.
That is not an argument that GNNs are bad — it is an argument about data scale.
The CGCNN learns its representation from scratch and has 7 k crystals to do it
with; the descriptor model is handed 121 physically motivated features that were
tuned on the whole periodic table. Published CGCNN results that beat descriptors
use the full 106 k set plus longer training.

Two honest caveats on this comparison:

- **The CGCNN had not converged.** Validation MAE was still falling at the last
  epoch (0.563 at epoch 10, from 0.835 at epoch 1). More epochs would narrow the
  gap; this run reports what a fixed CPU budget buys, not the architecture's
  ceiling.
- **The comparison is not compute-matched.** 1,034 s of CGCNN against 30 s of
  LightGBM is the practical trade-off a user faces, not a fair fight between
  architectures.

### Wide-gap screening — and why the ranking is a warning, not a discovery

Filters: predicted gap ≥ 3.0 eV, ensemble spread ≤ 0.35 eV, composition absent
from the training set, and no radioactive / toxic / precious elements.

| stage | structures |
|---|---|
| predicted gap ≥ 3 eV and spread ≤ 0.35 eV | 2,395 |
| after the practicality filter | 2,124 |
| ranked shortlist written to `candidates.csv` | 40 |

The pool is dominated by oxides (1,304) and fluorides (231), which is chemically
sensible. But the **top 40 is 35 fluorides and 5 hydrides, all with predicted gaps
between 6.2 and 7.5 eV** — and that is the interesting part.

A model with 0.355 eV global MAE cannot justify a 7.5 eV prediction for a
compound it has never seen. What has happened is that the shortlist ranks by
predicted gap with only a weak uncertainty penalty, and the model extrapolates
most confidently upward on F-rich compositions — precisely the region where the
training data is thinnest. LiBF₄-type fluorides are genuinely wide-gap, so the
*ordering* is not nonsense, but the *absolute values* are inflated.

Two conclusions follow, and they are the honest output of this stage:

1. **Ranking by prediction alone finds the extrapolation, not the candidate.**
   Tightening the spread gate does change the mix, but only when it is tightened
   a lot — measured on the same pool:

   | spread gate | top-40 composition |
   |---|---|
   | ≤ 0.35 eV | 35 fluoride, 5 hydride |
   | ≤ 0.15 eV | 33 fluoride, 7 hydride |
   | ≤ 0.08 eV | 22 fluoride, 12 oxide, 6 hydride |

   A gate loose enough to keep 2,000 candidates barely constrains the ranking;
   only a tight one starts to surface oxides. That is the trade-off this stage
   exposes rather than solves.
2. **This is a screening tool for hypotheses, not a materials-discovery claim.**
   `matbench_mp_gap` carries PBE gaps only — no direct/indirect character and no
   thermodynamic stability. A real device-level screen needs `is_direct` and
   `e_above_hull` from Materials Project plus an experimental gap, none of which
   this dataset provides.

### Figures

| | |
|---|---|
| ![Band-gap distribution](./reports/figures/01_gap_distribution.png) | ![Parity and residuals](./reports/figures/02_parity_and_residuals.png) |
| The target distribution: 45.8 % metals, 21.5 % wide-gap | Parity and residual structure for the best model |
| ![Model comparison](./reports/figures/03_model_comparison.png) | ![Feature importance](./reports/figures/04_feature_importance.png) |
| MAE by model and feature set | Top descriptors |
| ![Learning curve](./reports/figures/05_learning_curve.png) | ![Split leakage](./reports/figures/06_split_leakage.png) |
| MAE versus training-set size | **Grouped vs random split**, same model |
| ![CGCNN vs LightGBM](./reports/figures/07_gnn_vs_gbm.png) | ![Screening](./reports/figures/08_screening.png) |
| CGCNN training curves against the descriptor model | Predicted gap vs ensemble spread for the candidate pool |
| ![Gap by family](./reports/figures/09_family_gap.png) | |
| Predicted gap distribution by chemistry family | |

The full set (9 figures) is in [`reports/figures/`](./reports/figures).

## Repository layout

```
src/
  download_data.py    matbench JSON + Periodic-Table-JSON, verified
  data.py             matbench parser (no pymatgen), structure/composition helpers
  features.py         Magpie composition stats + supercell neighbour descriptors
  build_features.py   CLI: raw JSON -> feature table
  models.py           split protocols, benchmark harness, leakage check, curves
  gnn.py              CGCNN: graph builder, gated message passing, trainer
  screening.py        ensemble predictions, practicality filters, candidate ranking
  plots.py            9 figures
  run_all.py          7-stage pipeline + generated report
data/                 raw/ and processed/ (not committed)
reports/              REPORT.md, CSVs, figures/
```

## Limitations

- **This is a screening tool, not a predictor.** 0.355 eV MAE is larger than the
  gap difference between many interesting candidate pairs. Use it to rank, then
  verify with DFT or experiment.
- **`matbench_mp_gap` is PBE, not experimental.** PBE underestimates gaps
  systematically; the model inherits that bias exactly. Nothing here transfers to
  optical gaps without a correction.
- **The CGCNN is deliberately small.** 8,000 training crystals, 10 epochs, 8 Å
  cutoff, ≤ 12 neighbours per atom — sized for a CPU-only machine. Published
  CGCNN results use far more compute; this is a controlled comparison, not a
  reproduction.
- **Candidate filtering is heuristic.** The radioactive/toxic/precious lists are
  judgement calls, and "practical" here means "not obviously impractical", not
  "synthesizable".
- **Structure descriptors need a structure.** The 0.355 eV model requires relaxed
  coordinates, so it cannot screen hypothetical compositions that have no
  structure yet — for those, use the composition-only model (0.370 eV).

## Contributing

Issues and pull requests are welcome. If you change the split protocol or the
feature set, please re-run `python src/run_all.py` and include the new
`reports/benchmark.csv` in the PR — the numbers in this README are generated, not
typed.

## License

MIT. See [`LICENSE`](./LICENSE).
