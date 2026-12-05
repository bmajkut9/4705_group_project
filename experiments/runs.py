"""
Where every run's per-loan predictions live, and how to read them back.

A run is a folder experiments/results/<name>/ holding predictions_val.csv and
predictions_test.csv. Each file has one row per scored loan: the KEEP columns
plus p_mean, the predicted default probability. harness.py runs also carry
p_draw0..p_drawK and p_std; classic.py runs carry only p_mean.

Aggregates small enough to commit (metrics, bootstrap intervals, SHAP
summaries, figures) go in analysis/, which is tracked. results/ is not.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "experiments" / "results"
ANALYSIS = ROOT / "analysis"

KEEP = ["LoanNr_ChkDgt", "ApprovalFY", "is_new_business", "default"]
SPLITS = ("val", "test")


def save_predictions(name, split, frame):
    """frame: KEEP columns plus p_mean (extra columns are kept)."""
    missing = set(KEEP + ["p_mean"]) - set(frame.columns)
    if missing:
        raise ValueError(f"{name}/{split} predictions lack {sorted(missing)}")
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / f"predictions_{split}.csv", index=False)


def load_predictions(split, runs=None):
    """Long table: one row per (run, loan) with columns run, KEEP..., p.

    runs: names to load; None loads every run folder that has this split.
    """
    names = runs or sorted(p.parent.name for p in RESULTS.glob(f"*/predictions_{split}.csv"))
    frames = [pd.read_csv(RESULTS / n / f"predictions_{split}.csv",
                          usecols=KEEP + ["p_mean"])
              .rename(columns={"p_mean": "p"})
              .assign(run=n)
              for n in names]
    return pd.concat(frames, ignore_index=True)[["run"] + KEEP + ["p"]]
