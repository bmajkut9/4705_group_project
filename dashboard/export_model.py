"""Exports the scorer's models and reference tables to dashboard/model/scorer.json,
and a parity fixture to tests/fixtures/scorer_parity.json. Run from the project root:
.venv-icl/bin/python dashboard/export_model.py

Each model is refit with the settings classic.py used, and the export stops unless
the refit reproduces that run's saved test predictions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "experiments"))
import baselines  # noqa: E402
import classic  # noqa: E402
import runs  # noqa: E402
import split_data  # noqa: E402
from features import SECTOR_GROUPS, SIZE_BINS, SIZE_LABELS, VALID_SECTORS  # noqa: E402

OUT = ROOT / "dashboard" / "model" / "scorer.json"
FIXTURE = ROOT / "tests" / "fixtures" / "scorer_parity.json"
MODELS = {"c_xgboost_no_sba_share": classic.NO_SBA_SHARE, "c_xgboost": classic.FEATURES}
RAW = ["GrAppv", "SBA_Appv", "NoEmp", "CreateJob", "RetainedJob", "NewExist", "UrbanRural",
       "FranchiseCode", "RevLineCr", "LowDoc", "State", "BankState", "NAICS", "Bank"]
SCORE_QUANTILES = 1000
EXAMPLES_PER_YEAR_AND_OUTCOME = 30
PARITY_ROWS = 600


def fit(data, features):
    model, cats = baselines.fit_xgb(data.train, data.val, False, features)
    booster = model.get_booster()[: model.best_iteration + 1]
    return booster, cats


def matrix(frame, cats, features):
    return xgb.DMatrix(baselines.to_xgb(frame, cats, features), enable_categorical=True)


def compact_trees(booster):
    """Per tree: children, split feature, threshold or leaf value (null on categorical
    splits), default direction, cover, and for categorical splits the codes that go right."""
    model = json.loads(booster.save_raw("json"))["learner"]
    trees = []
    for t in model["gradient_booster"]["model"]["trees"]:
        right_cats = {}
        for node, start, size in zip(t["categories_nodes"], t["categories_segments"],
                                     t["categories_sizes"]):
            right_cats[str(node)] = t["categories"][start:start + size]
        trees.append({"left": t["left_children"], "right": t["right_children"],
                      "feature": t["split_indices"], "value": [None if np.isnan(v) else v for v in t["split_conditions"]],
                      "default_left": t["default_left"], "cover": t["sum_hessian"],
                      "categorical": t["split_type"], "right_cats": right_cats})
    return float(model["learner_model_param"]["base_score"]), trees


def score_table(p, y):
    """Quantiles of the test scores with the share of loans and of defaults at or below each."""
    order = np.argsort(p)
    p, y = p[order], y[order]
    idx = np.linspace(0, len(p) - 1, SCORE_QUANTILES).round().astype(int)
    return {"default_rate": y.mean(), "score": p[idx].round(6).tolist(),
            "loans_below": ((idx + 1) / len(p)).round(6).tolist(),
            "defaults_below": (np.cumsum(y)[idx] / y.sum()).round(6).tolist()}


def raw_rows(frame):
    out = frame[RAW + ["ApprovalFY", "default"]].astype(object)
    return out.where(out.notna(), None).to_dict("records")


def main():
    data = classic.load_data()
    clean = pd.read_csv(runs.DATA / "sba_clean.csv", dtype={"NAICS": str})
    test = data.test.merge(clean[["LoanNr_ChkDgt"] + [c for c in RAW if c not in data.test]],
                           on="LoanNr_ChkDgt", how="left")
    train_banks = data.train.merge(clean[["LoanNr_ChkDgt", "BankState"]], on="LoanNr_ChkDgt")
    n, rate = split_data.bank_stats(data.train)
    bank_state = train_banks.groupby("Bank")["BankState"].agg(lambda s: s.mode().iat[0])
    banks = pd.DataFrame({"loans": n, "rate": rate, "state": bank_state}).sort_values(
        "loans", ascending=False)

    rng = np.random.default_rng(baselines.SEED)
    parity = test.iloc[rng.choice(len(test), PARITY_ROWS, replace=False)]
    examples = test.groupby(["ApprovalFY", "default"]).sample(
        EXAMPLES_PER_YEAR_AND_OUTCOME, random_state=baselines.SEED)

    models, expected = {}, {}
    for name, features in MODELS.items():
        booster, cats = fit(data, features)
        saved = runs.load_predictions("test", runs=[name])["p"].to_numpy()
        p_test = booster.predict(matrix(data.test, cats, features))
        gap = np.abs(p_test - saved).max()
        if gap > 1e-6:
            raise SystemExit(f"{name}: refit differs from saved predictions by {gap:.2g}")
        base_score, trees = compact_trees(booster)
        models[name] = {"features": features, "base_score": base_score, "trees": trees,
                        "test_scores": score_table(p_test, data.test["default"].to_numpy())}
        X = matrix(parity, cats, features)
        expected[name] = {"p": booster.predict(X).tolist(),
                          "contribs": booster.predict(X, pred_contribs=True).tolist()}
        print(f"{name}: {len(trees)} trees, max refit gap {gap:.1e}")

    meta = {
        "categories": cats,
        "size_bins": [b if np.isfinite(b) else None for b in SIZE_BINS],
        "size_labels": SIZE_LABELS,
        "sector_groups": SECTOR_GROUPS,
        "valid_sectors": sorted(VALID_SECTORS),
        "banks": {b: [int(r.loans), r.rate, r.state] for b, r in banks.iterrows()},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"meta": meta, "models": models, "examples": raw_rows(examples)},
                              separators=(",", ":")))
    FIXTURE.parent.mkdir(exist_ok=True)
    parity_features = parity[classic.FEATURES].astype(object)
    FIXTURE.write_text(json.dumps({
        "raw": raw_rows(parity),
        "features": parity_features.where(parity_features.notna(), None).to_dict("records"),
        "expected": expected}))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) and {FIXTURE}")


if __name__ == "__main__":
    main()
