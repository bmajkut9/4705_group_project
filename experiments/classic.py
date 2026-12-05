"""
Non-ICL models on the time-based split, scored on every val and test loan.

Each run in RUNS is a name -> (description, fit function). A run writes
predictions through runs.save_predictions and adds a row to
analysis/classic_runs.csv.

Usage (needs .venv-icl), from the project root:
    python experiments/classic.py
"""
import json
import sys
import time
from typing import Callable, NamedTuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import runs
import harness

sys.path.insert(0, str(runs.ROOT / "code"))
import baselines  # noqa: E402
import split_data  # noqa: E402

TARGET = baselines.TARGET
FEATURES = baselines.FEATURES
CATEGORICAL = baselines.CATEGORICAL
NO_BANK = [f for f in FEATURES if f not in ("log_bank_loans", "bank_default_rate")]
NO_SBA_SHARE = [f for f in FEATURES if f != "sba_share"]
CTX_SIZE = 10_000
CTX_DRAWS = 3
SHALLOW_GRID = [(depth, weight) for depth in (2, 3, 4) for weight in (20, 200)]
RELABEL_CUTOFF = pd.Timestamp("2005-10-01")
N_JOBS = 6


class Data(NamedTuple):
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


class Fitted(NamedTuple):
    predict: Callable[[pd.DataFrame], np.ndarray]
    params: dict
    n_train: int


def load_data():
    read = lambda name: pd.read_csv(runs.DATA / f"{name}.csv",
                                    dtype={c: str for c in CATEGORICAL})
    train, val, test = read("train"), read("val"), read("test")
    banks = pd.read_csv(runs.DATA / "sba_clean.csv", usecols=["LoanNr_ChkDgt", "Bank"])
    raw = pd.read_csv(runs.ROOT / "archive" / "SBAnational.csv",
                      usecols=["LoanNr_ChkDgt", "ChgOffDate"])
    raw["ChgOffDate"] = pd.to_datetime(raw["ChgOffDate"], format="%d-%b-%y")
    train = train.merge(banks, on="LoanNr_ChkDgt", how="left") \
                 .merge(raw, on="LoanNr_ChkDgt", how="left")
    return Data(train,
                val.merge(banks, on="LoanNr_ChkDgt", how="left"),
                test.merge(banks, on="LoanNr_ChkDgt", how="left"))


def fit_logistic(d):
    model = baselines.fit_logistic(d.train, weighted=False)
    return Fitted(lambda df: baselines.predict_logistic(model, df), {}, len(d.train))


def fit_xgboost(d, features=FEATURES, **params):
    model, cats = baselines.fit_xgb(d.train, d.val, False, features, **params)
    predict = lambda df: model.predict_proba(baselines.to_xgb(df, cats, features))[:, 1]
    return Fitted(predict, {"n_trees": model.best_iteration + 1, **params}, len(d.train))


def fit_xgboost_no_bank(d):
    return fit_xgboost(d, NO_BANK)


def fit_xgboost_no_sba_share(d):
    return fit_xgboost(d, NO_SBA_SHARE)


def fit_xgboost_shallow(d):
    candidates = [fit_xgboost(d, max_depth=depth, min_child_weight=weight)
                  for depth, weight in SHALLOW_GRID]
    return max(candidates, key=lambda f: roc_auc_score(d.val[TARGET], f.predict(d.val)))


def fit_lightgbm(d):
    cats = {c: sorted(d.train[c].dropna().astype(str).unique()) for c in CATEGORICAL}
    model = lgb.LGBMClassifier(
        n_estimators=3000, learning_rate=0.05, num_leaves=63, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=baselines.SEED, n_jobs=N_JOBS, verbose=-1)
    model.fit(baselines.to_xgb(d.train, cats), d.train[TARGET],
              eval_X=baselines.to_xgb(d.val, cats), eval_y=d.val[TARGET],
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    predict = lambda df: model.predict_proba(baselines.to_xgb(df, cats))[:, 1]
    return Fitted(predict, {"n_trees": model.best_iteration_}, len(d.train))


def fit_random_forest(d):
    numeric = baselines.NUMERIC + baselines.BINARY
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CATEGORICAL),
    ])
    params = dict(n_estimators=200, min_samples_leaf=50, max_features=0.5, max_samples=0.5)
    model = Pipeline([
        ("prep", prep),
        ("rf", RandomForestClassifier(**params, random_state=baselines.SEED, n_jobs=N_JOBS)),
    ])
    as_object = lambda df: df[FEATURES].astype({c: "object" for c in CATEGORICAL})
    model.fit(as_object(d.train), d.train[TARGET])
    return Fitted(lambda df: model.predict_proba(as_object(df))[:, 1], params, len(d.train))


def fit_bank_rate_only(d):
    prior = d.train[TARGET].mean()
    return Fitted(lambda df: df["bank_default_rate"].fillna(prior).values, {}, len(d.train))


def fit_relabeled(d):
    train, val, test = (part.copy() for part in d)
    flipped = (train[TARGET] == 1) & (train["ChgOffDate"] >= RELABEL_CUTOFF)
    train.loc[flipped, TARGET] = 0
    split_data.add_bank_features(train, val, test)
    fitted = fit_xgboost(Data(train, val, test))
    counts = {"train_defaults": int(d.train[TARGET].sum()), "labels_flipped": int(flipped.sum())}
    return fitted._replace(params={**fitted.params, **counts})


def on_contexts(fit):
    def fit_draws(d):
        fits = [fit(d._replace(train=harness.draw_context(d.train, CTX_SIZE, baselines.SEED + i)))
                for i in range(CTX_DRAWS)]
        predict = lambda df: np.mean([f.predict(df) for f in fits], axis=0)
        return Fitted(predict, {"ctx": CTX_SIZE, "draws": CTX_DRAWS}, CTX_SIZE)
    return fit_draws


RUNS = {
    "c_logistic": ("Logistic regression, baselines.py settings", fit_logistic),
    "c_xgboost": ("XGBoost, baselines.py settings", fit_xgboost),
    "c_lightgbm": ("LightGBM, native categoricals, early stopping on val", fit_lightgbm),
    "c_random_forest": ("Random forest, ordinal categoricals, median imputation", fit_random_forest),
    "c_bank_rate_only": ("bank_default_rate alone as the score", fit_bank_rate_only),
    "c_xgboost_no_bank": ("XGBoost without the two bank features", fit_xgboost_no_bank),
    "c_xgboost_no_sba_share": ("XGBoost without sba_share", fit_xgboost_no_sba_share),
    "c_xgboost_shallow": ("XGBoost, depth x min_child_weight grid picked by val AUC", fit_xgboost_shallow),
    "c_xgboost_ctx10k": ("XGBoost on 3 stratified 10k contexts, averaged", on_contexts(fit_xgboost)),
    "c_logistic_ctx10k": ("Logistic regression on 3 stratified 10k contexts, averaged", on_contexts(fit_logistic)),
    "c_xgboost_relabel": ("XGBoost with train charge-offs from 2005-10-01 on relabeled 0, bank features recomputed", fit_relabeled),
}


def fy_auc(test, p, fy):
    rows = (test["ApprovalFY"] == fy).values
    return roc_auc_score(test.loc[rows, TARGET], p[rows])


def run(name, description, fit, data):
    t0 = time.time()
    fitted = fit(data)
    seconds = time.time() - t0
    p = {split: fitted.predict(getattr(data, split)) for split in runs.SPLITS}
    for split in runs.SPLITS:
        frame = getattr(data, split)[runs.KEEP].assign(p_mean=p[split])
        runs.save_predictions(name, split, frame)
    row = {"name": name, "description": description,
           "val_auc": roc_auc_score(data.val[TARGET], p["val"]),
           "test_auc": roc_auc_score(data.test[TARGET], p["test"]),
           "params": json.dumps(fitted.params), "n_train": fitted.n_train,
           "fit_seconds": round(seconds, 1)}
    print(f"{name:<20} val {row['val_auc']:.3f}  test {row['test_auc']:.3f}  "
          f"FY2009 {fy_auc(data.test, p['test'], 2009):.3f}  "
          f"FY2010 {fy_auc(data.test, p['test'], 2010):.3f}  "
          f"mean {p['test'].mean():.3f}  {seconds:.0f}s  {row['params']}", flush=True)
    return row


def main():
    data = load_data()
    rows = [run(name, description, fit, data) for name, (description, fit) in RUNS.items()]
    runs.ANALYSIS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(runs.ANALYSIS / "classic_runs.csv", index=False)


if __name__ == "__main__":
    main()
