# SBA loan default prediction

Predict whether an SBA-guaranteed loan is charged off (`default` = 1) or paid in full, using only
information known at approval. Compares logistic regression, XGBoost, LightGBM, a random forest and
the tabular in-context learners TabPFN and TabICL on a time-based split, then explains the gap
between validation and the crisis-era test years with SHAP and shift diagnostics.

- Loan scorer and results dashboard: open `dashboard/index.html` in a browser (one self-contained file).
  Enter a loan to get a decision, its rank among FY2006-10 loans, and a TreeSHAP breakdown.
- Findings on the performance gap: `analysis/shift_findings.md`

- Pipeline reasoning (leakage checks, cleaning, features): `Pipeline_Notes.md`
- Experiments and results: `Experiments_Notes.md`

## Data

The dataset is not in the repo (171 MB, over GitHub's limit). Download `SBAnational.csv` from
https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied
and put it at `archive/SBAnational.csv`.

## Setup

The virtual environments are not committed. There are two, because the tabular models need a newer Python.

```bash
# 1. cleaning, features, split, XGBoost / logistic baselines (Python 3.9+)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. TabPFN / TabICL and the experiments (Python 3.10+)
python3.12 -m venv .venv-icl
.venv-icl/bin/pip install -r requirements-icl.txt
```

TabPFN on CPU is capped at 5,000 context rows, so use a GPU (CUDA or Apple Silicon `mps`) for
the 10,000-row runs used here.

## Run order

Scripts read and write the current folder, and all generated files go in `data/` (git-ignored):

```bash
mkdir -p data && cd data
../.venv/bin/python ../code/clean_sba.py ../archive/SBAnational.csv sba_clean.csv
../.venv/bin/python ../code/features.py sba_clean.csv sba_features.csv
../.venv/bin/python ../code/split_data.py sba_features.csv sba_clean.csv   # train/val/test.csv
../.venv/bin/python ../code/baselines.py                                    # logistic + XGBoost
../.venv-icl/bin/python ../code/tabular_icl.py --model tabpfn               # optional, GPU
cd ..
zsh experiments/run_all.sh                                                  # TabPFN / TabICL experiments
.venv-icl/bin/python experiments/classic.py                                 # other models and ablations
.venv-icl/bin/python experiments/shift_analysis.py                          # SHAP and shift diagnostics
.venv-icl/bin/python experiments/evaluate.py                                # metrics, bootstrap, calibration
.venv-icl/bin/python dashboard/export_model.py                              # scorer models, parity fixture
.venv-icl/bin/python dashboard/build.py                                     # dashboard/index.html
.venv-icl/bin/python -m pytest tests -q                                     # leakage and scorer parity tests
```

TabPFN's weights are gated. Accept the license at https://ux.priorlabs.ai, then save your API key to
`~/.cache/tabpfn/auth_token`. `run_all.sh` sets `SSL_CERT_FILE` because python.org builds of Python
ship without root certificates.

Leakiness check (single-column XGBoost AUCs): `../.venv/bin/python ../code/leakiness_testing.py sba_clean.csv`

## Layout

| Path | What |
|---|---|
| `code/` | cleaning, features, split, baselines, tabular ICL, leakiness test |
| `experiments/` | ICL harness, classic models, shift analysis, evaluation; per-run predictions in `results/` (not committed) |
| `analysis/` | committed aggregates: metrics, bootstrap intervals, calibration, SHAP and shift tables, findings |
| `dashboard/` | `export_model.py` exports the scorer's XGBoost models to `model/scorer.json`; `scorer.js` scores and explains a loan in the browser; `build.py` turns `analysis/` and the model into the static `index.html` |
| `tests/` | leakage tests (out-of-fold encodings, category handling, split boundaries) and a parity test of `scorer.js` against xgboost (needs node) |
| `data/`, `archive/` | generated and raw data (not committed) |
