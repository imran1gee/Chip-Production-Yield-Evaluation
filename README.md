# semiyield: semiconductor yield monitoring and root-cause screening

An end-to-end Python project on public datasets. It covers statistical process control (SPC)
screening, multivariate monitoring, leakage-free failure prediction, stability checks, wafer-pattern
classification on WM-811K, and a Streamlit dashboard.

## Status

| Phase | Content | Status |
|---|---|---|
| 0 | Scaffold, checksum-verified SECOM download, loader | Done, tested |
| 1 | Quality screen, I/MR + Western Electric + EWMA, fail association, family-wise p-values | Done |
| 2 | PCA with parallel analysis, T² and Q | Done; no separation of fails |
| 3 | Pipelines, repeated CV, time holdout, cost threshold | Done; weak out-of-time signal |
| 4 | Fold stability, label-shuffle placebo, correlation grouping | Done |
| 5 | WM-811K geometric features and classifier | Done: macro-F1 0.63 |
| 6 | Streamlit dashboard, GitHub Actions CI | Done |
| 7 | Documentation | This README and `docs/model_card.md` |

## Setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
make install          # installs the package with dev and app extras
make test             # expect 30 passed
```

## Data

### SECOM (automatic)

```bash
make data-secom
```

This downloads `secom.zip` from the UCI Machine Learning Repository into `data/raw/secom/`. The file
is checked against a pinned SHA-256 fingerprint, and the download stops if it doesn't match.

### WM-811K (manual, needs a free Kaggle account)

WM-811K is distributed on Kaggle, so it cannot be downloaded by script.

1. Open https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map and click **Download**.
2. Unzip `archive.zip`. It contains `LSWMD.pkl` (about 2.1 GB).
3. Place the file here:
   ```bash
   mkdir -p data/raw/wm811k
   mv /path/to/LSWMD.pkl data/raw/wm811k/
   ```
4. Convert it once. The original file was saved with an old pandas version, so this step needs
   pandas 1.x. Create a separate environment for it:
   ```bash
   conda create -n wmold python=3.9 pandas=1.3 numpy=1.21 -y
   conda activate wmold
   make wm811k-convert
   conda deactivate
   ```
   This writes `data/raw/wm811k/labeled_wafers.pkl` (172,950 labeled wafers). The conversion only
   needs to run once. The main project environment can then read the converted file.

Data files are never committed to the repository. The `.gitignore` excludes `data/`.

## Run

```bash
make phase1
make phase2
make phase3
make phase4
make phase5          # needs labeled_wafers.pkl from the conversion step
make app             # opens the dashboard at http://localhost:8501
```

Each phase writes its outputs to `reports/phaseN/`. The dashboard reads those files, so re-running a
phase updates the dashboard after a browser refresh.

## Findings

- Eight single sensors pass BH q < 0.05 on SECOM. Six pass a time-block direction check. Three of
  those six (f205, f341, f477) are highly correlated and probably reflect one signal. Treat them as
  candidates for engineering review, not confirmed causes.
- Multivariate PCA does not separate fails from passes on the later data. About 41 percent of
  passing lots exceed the Q limit, which indicates the process changed between the two periods.
- Out-of-time prediction is near chance (ROC-AUC about 0.56), while random cross-validation reaches
  about 0.72. Random splits overstate performance on time-ordered data.
- WM-811K defect patterns: macro-F1 0.63. Large patterns (Near-full, Center, Edge-Ring) are
  recognized well. Thin Scratch and localized Loc patterns are often missed.

For the full write-up see `docs/model_card.md`. For a guided explanation of the whole project see `docs/exposition.md`.

## Layout

```
src/semiyield/      package: data, eda, spc, multivariate, models, rca, wafer
app/                Streamlit dashboard
configs/            dataset configs (checksums, expected sizes)
docs/               model card and data cards
reports/            outputs written by each phase
tests/              30 tests
```

## Limitations

SECOM sensors are anonymized, so an association identifies a candidate, not a physical cause.
Multiple-testing control covers the screening step. The time-block checks are descriptive. See
`docs/model_card.md` for the full list.
