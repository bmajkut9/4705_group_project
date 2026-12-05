"""
Metrics, paired-bootstrap AUC differences and calibration for every run.

Reads all runs through runs.load_predictions and writes tidy CSVs to analysis/:
metrics.csv, bootstrap.csv, calibration.csv, reliability.csv.

Run from the project root:
    .venv-icl/bin/python experiments/evaluate.py [--reference c_xgboost]

The prior-shift methods act on Platt-calibrated probabilities, because the
Saerens et al. correction assumes the scores are posteriors under the source
prior, here the FY2005 default rate.

Bins for ECE and reliability are equal-count (quantile): predictions sit far
below 0.5, so equal-width bins would leave most of them empty.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

import runs

N_BINS = 10
EPS = 1e-6
METHODS = ("none", "platt", "isotonic", "prior_shift_em", "prior_shift_oracle")


def segments(frame):
    yield "all", frame
    yield "new_business", frame[frame.is_new_business == 1]
    yield "existing_business", frame[frame.is_new_business == 0]
    for fy, part in frame.groupby("ApprovalFY"):
        yield f"FY{fy}", part


def tie_groups(p):
    return rankdata(p, method="dense").astype(int) - 1


def weighted_auc(groups, y, w):
    pos = np.bincount(groups, w * y)
    neg = np.bincount(groups, w * (1 - y), minlength=len(pos))
    below = np.cumsum(neg) - neg
    return (pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum())


def roc_auc(p, y):
    return weighted_auc(tie_groups(p), y, np.ones(len(y)))


def bin_ids(p):
    order = np.argsort(p, kind="stable")
    ids = np.empty(len(p), dtype=int)
    ids[order] = np.arange(len(p)) * N_BINS // len(p)
    return ids


def reliability_table(p, y):
    table = pd.DataFrame({"bin": bin_ids(p), "p": p, "y": y}).groupby("bin")
    return table.agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean")).reset_index()


def ece(p, y):
    table = reliability_table(p, y)
    return (table.n * (table.mean_pred - table.obs_rate).abs()).sum() / len(p)


def score(p, y):
    return {"mean_pred": p.mean(), "roc_auc": roc_auc(p, y),
            "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "ece": ece(p, y)}


def metric_rows(frame, split, full_size):
    for run, loans in frame.groupby("run"):
        eval_kind = "full" if loans.LoanNr_ChkDgt.nunique() == full_size else "sample"
        for segment, part in segments(loans):
            p, y = part.p.to_numpy(), part.default.to_numpy()
            yield {"run": run, "split": split, "segment": segment, "eval": eval_kind,
                   "n_loans": len(loans), "loans": len(part), "default_rate": y.mean(),
                   **score(p, y)}


def metrics(preds):
    rows = [r for split, frame in preds.items()
            for r in metric_rows(frame, split, frame.groupby("run").size().max())]
    cols = ["run", "split", "segment", "eval", "n_loans", "loans", "default_rate", "mean_pred",
            "roc_auc", "pr_auc", "brier", "ece"]
    return pd.DataFrame(rows)[cols]


def resample_counts(strata, reps, rng):
    sizes = np.bincount(strata)
    starts = np.cumsum(sizes) - sizes
    n = len(strata)
    for _ in range(reps):
        idx = starts[strata] + (rng.random(n) * sizes[strata]).astype(int)
        yield np.bincount(idx, minlength=n).astype(float)


def paired_bootstrap(a, b, y, strata, reps, seed):
    ga, gb = tie_groups(a), tie_groups(b)
    diffs = np.array([weighted_auc(ga, y, w) - weighted_auc(gb, y, w)
                      for w in resample_counts(strata, reps, np.random.default_rng(seed))])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return lo, hi


def bootstrap_rows(test, reference, reps, seed):
    ref = test[test.run == reference][["LoanNr_ChkDgt", "p"]].rename(columns={"p": "p_ref"})
    for run in sorted(set(test.run) - {reference}):
        both = test[test.run == run].merge(ref, on="LoanNr_ChkDgt").sort_values("ApprovalFY")
        for segment, part in segments(both):
            y = part.default.to_numpy()
            strata = pd.factorize(part.ApprovalFY, sort=True)[0]
            a, b = part.p.to_numpy(), part.p_ref.to_numpy()
            auc_run, auc_ref = roc_auc(a, y), roc_auc(b, y)
            lo, hi = paired_bootstrap(a, b, y, strata, reps, seed)
            yield {"run": run, "reference": reference, "segment": segment, "n": len(part),
                   "auc_run": auc_run, "auc_ref": auc_ref, "diff": auc_run - auc_ref,
                   "lo": lo, "hi": hi}


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def reweight(p, prior_src, prior_tgt):
    pos = p * prior_tgt / prior_src
    neg = (1 - p) * (1 - prior_tgt) / (1 - prior_src)
    return pos / (pos + neg)


def em_prior(p, prior_src, tol=1e-9, max_iter=1000):
    prior = p.mean()
    for _ in range(max_iter):
        new = reweight(p, prior_src, prior).mean()
        if abs(new - prior) < tol:
            return new
        prior = new
    return prior


def platt(p_val, y_val, p_test):
    fit = LogisticRegression(C=1e6).fit(logit(p_val)[:, None], y_val)
    return fit.predict_proba(logit(p_test)[:, None])[:, 1]


def calibrated(method, p_val, y_val, p_test, y_test):
    if method == "none":
        return p_test, np.nan
    if method == "platt":
        return platt(p_val, y_val, p_test), np.nan
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val).predict(p_test), np.nan
    base = platt(p_val, y_val, p_test)
    prior = em_prior(base, y_val.mean()) if method == "prior_shift_em" else y_test.mean()
    return reweight(base, y_val.mean(), prior), prior


def calibration_rows(val, test):
    for run, loans in test.groupby("run"):
        v = val[val.run == run]
        p_val, y_val = v.p.to_numpy(), v.default.to_numpy()
        p_test, y_test = loans.p.to_numpy(), loans.default.to_numpy()
        for method in METHODS:
            q, prior = calibrated(method, p_val, y_val, p_test, y_test)
            scores = score(q, y_test)
            summary = {"run": run, "method": method, "n_loans": len(loans),
                       "default_rate": y_test.mean(), "est_prior": prior,
                       **{k: scores[k] for k in ("brier", "ece", "mean_pred", "roc_auc")}}
            table = reliability_table(q, y_test).assign(run=run, method=method)
            yield summary, table


def calibration(val, test):
    pairs = list(calibration_rows(val, test))
    summary = pd.DataFrame([s for s, _ in pairs])
    reliability = pd.concat([t for _, t in pairs], ignore_index=True)
    return summary, reliability[["run", "method", "bin", "n", "mean_pred", "obs_rate"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="c_xgboost")
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    preds = {split: runs.load_predictions(split) for split in runs.SPLITS}
    runs.ANALYSIS.mkdir(exist_ok=True)
    metrics(preds).to_csv(runs.ANALYSIS / "metrics.csv", index=False)
    boot = bootstrap_rows(preds["test"], args.reference, args.reps, args.seed)
    pd.DataFrame(boot).to_csv(runs.ANALYSIS / "bootstrap.csv", index=False)
    summary, reliability = calibration(preds["val"], preds["test"])
    summary.to_csv(runs.ANALYSIS / "calibration.csv", index=False)
    reliability.to_csv(runs.ANALYSIS / "reliability.csv", index=False)


if __name__ == "__main__":
    main()
