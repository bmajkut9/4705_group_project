"""
Why the models lose ranking and calibration on the crisis-era test years.

Fits the XGBoost and logistic baselines exactly as code/baselines.py does and
writes tidy tables to analysis/ (run from the project root with .venv-icl):

    shap_importance.csv      mean |SHAP| and mean SHAP per model x period x feature
    shap_dependence.csv      binned value vs mean SHAP and observed default
                             rate, top numeric features, per period group
    shap_ablation_auc.csv    AUC per FY with one feature's SHAP removed from
                             the margin (XGBoost: also with all interactions removed,
                             and a refit with sba_share held constant)
    feature_shift.csv        PSI vs train, blank and unseen shares per FY
    single_feature_auc.csv   univariate AUC per feature per FY, direction from train
    default_rate_by_year.csv loans, default rate, mean prediction and AUC per FY,
                             all loans and split by whether the bank was seen in train
    chargeoff_timing.csv     share of each vintage's defaults by charge-off year
    chargeoff_months.csv     months from approval to charge-off per vintage
    vintage_coverage.csv     loans, default rate and observation window per FY
                             2001-2014, from the raw archive
    sba_share_population.csv loans, default rate, term and share of loans at or
                             under $35,000 per guarantee share, FY2001-08 vs FY2009-10
    guarantee_by_quarter.csv approvals and share of loans at or under $35,000 at a
                             90% and a 100% guarantee per calendar quarter

The $35,000 columns test for America's Recovery Capital loans (13 CFR 120.398):
100% guaranteed, at most $35,000, guaranteed from June 15, 2009.

SHAP is exact: TreeSHAP from the XGBoost booster, and coef * (x - train mean)
on the logistic model's transformed matrix. Both are checked to sum to the
model's margin. The logistic model is the control: it survives FY2009-10, so
a feature that hurts XGBoost there but not logistic points at the learned
shape rather than at the data.
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from baselines import (CATEGORICAL, FEATURES, NUMERIC, SEED, TARGET,  # noqa: E402
                       fit_logistic, fit_xgb, predict_logistic, to_xgb)

DATA = ROOT / "data"
ANALYSIS = ROOT / "analysis"
ARCHIVE = ROOT / "archive" / "SBAnational.csv"
YEARS = range(2001, 2011)
INTERACTION_ROWS_PER_PERIOD = 10_000
TOP_DEPENDENCE = 4
BIN_BY_EXACT_VALUE = ["sba_share"]
EPS = 1e-4
MIN_LOANS_PER_BIN = 100
ARC_MAX_LOAN = 35_000


def load():
    parts = [pd.read_csv(DATA / f"{n}.csv", dtype={c: str for c in CATEGORICAL})
             for n in ["train", "val", "test"]]
    train, val = parts[0], parts[1]
    loans = pd.concat(parts, ignore_index=True)
    fy = loans["ApprovalFY"]
    loans["split"] = np.select([fy <= 2004, fy == 2005], ["train", "val"], "test")
    loans["period"] = np.where(fy <= 2004, "train", "FY" + fy.astype(str))
    loans["group"] = np.select([fy <= 2004, fy == 2005, fy <= 2008],
                               ["train", "val", "test FY06-08"], "test FY09-10")
    return train, val, loans


def auc(y, score):
    return roc_auc_score(y, score) if y.nunique() == 2 else np.nan


def xgb_shap(model, cats, df):
    dm = xgb.DMatrix(to_xgb(df, cats), enable_categorical=True)
    phi = model.get_booster().predict(dm, pred_contribs=True,
                                      iteration_range=(0, model.best_iteration + 1))
    p = model.predict_proba(to_xgb(df, cats))[:, 1]
    assert np.allclose(phi.sum(axis=1), np.log(p / (1 - p)), atol=1e-3)
    return pd.DataFrame(phi[:, :-1], columns=FEATURES, index=df.index), phi[:, -1]


def xgb_main_effects(model, cats, df):
    dm = xgb.DMatrix(to_xgb(df, cats), enable_categorical=True)
    inter = model.get_booster().predict(dm, pred_interactions=True,
                                        iteration_range=(0, model.best_iteration + 1))
    return np.einsum("nii->n", inter)


def lr_feature_of(name):
    kind, col = name.split("__", 1)
    col = col.removeprefix("missingindicator_")
    return col if kind == "num" else next(c for c in CATEGORICAL if col.startswith(c + "_"))


def lr_matrix(prep, df):
    return prep.transform(df[FEATURES].astype({c: "object" for c in CATEGORICAL})).toarray()


def lr_shap(model, train, df):
    prep, clf = model["prep"], model["clf"]
    mu = lr_matrix(prep, train).mean(0)
    xt = lr_matrix(prep, df)
    phi = (xt - mu) * clf.coef_[0]
    bias = clf.intercept_[0] + clf.coef_[0] @ mu
    assert np.allclose(phi.sum(axis=1) + bias, clf.decision_function(xt), atol=1e-6)
    names = [lr_feature_of(n) for n in prep.get_feature_names_out()]
    out = pd.DataFrame(phi, index=df.index).T.groupby(names).sum().T
    return out[FEATURES], np.full(len(df), bias)


def importance(phi, loans):
    period = loans.loc[phi.index, "period"]
    return (phi.abs().groupby(period).mean().stack().rename("mean_abs_shap").to_frame()
            .join(phi.groupby(period).mean().stack().rename("mean_shap"))
            .rename_axis(["period", "feature"]).reset_index())


def ablation(phi, bias, loans, main=None):
    margin = phi.sum(axis=1) + bias
    rows = []
    for fy, idx in phi.groupby(loans.loc[phi.index, "ApprovalFY"]).groups.items():
        y, m = loans.loc[idx, TARGET], margin.loc[idx]
        terms = {"nothing": m, **{f: m - phi.loc[idx, f] for f in FEATURES}}
        if main is not None:
            terms["all interactions"] = main.reindex(idx).dropna()
        for removed, s in terms.items():
            a = auc(y.loc[s.index], s)
            rows.append({"fy": fy, "removed": removed, "loans": len(s), "auc": a,
                         "auc_change": a - auc(y.loc[s.index], m.loc[s.index])})
    return pd.DataFrame(rows)


def dependence(phi, loans, features):
    train = loans[loans.split == "train"]
    rows = []
    for f in features:
        d = pd.DataFrame({"group": loans["group"], "bin": labels(loans[f], train[f]),
                          "x": loans[f], "shap": phi[f], "y": loans[TARGET]})
        rate = d.groupby("group")["y"].transform("mean")
        d["base_logit"] = np.log(rate / (1 - rate))
        g = d.groupby(["group", "bin"]).agg(loans=("y", "size"), x_min=("x", "min"),
                                            x_max=("x", "max"), x_mean=("x", "mean"),
                                            mean_shap=("shap", "mean"),
                                            default_rate=("y", "mean"),
                                            base_logit=("base_logit", "first")).reset_index()
        r = g["default_rate"].clip(EPS, 1 - EPS)
        g["observed_logit_shift"] = np.log(r / (1 - r)) - g.pop("base_logit")
        rows.append(g[g.loans >= MIN_LOANS_PER_BIN].assign(feature=f))
    return pd.concat(rows, ignore_index=True)


def shap_column_auc(phi, loans):
    fy = loans["ApprovalFY"]
    return pd.DataFrame([{"fy": y, "feature": f, "auc_shap": auc(loans.loc[fy == y, TARGET],
                                                                 phi.loc[fy == y, f])}
                         for y in YEARS for f in FEATURES])


def refit_with_constant(feature, train, val, loans):
    const = {feature: train[feature].median()}
    model, cats = fit_xgb(train.assign(**const), val.assign(**const), False)
    p = pd.Series(model.predict_proba(to_xgb(loans.assign(**const), cats))[:, 1], index=loans.index)
    return pd.DataFrame([{"fy": fy, "removed": "nothing", "loans": len(g),
                          "auc": auc(g[TARGET], p[g.index]), "auc_change": 0.0}
                         for fy, g in loans.groupby("ApprovalFY")])


def shap_tables(loans, train, val):
    lr = fit_logistic(train, False)
    xm, cats = fit_xgb(train, val, False)
    phi_x, bias_x = xgb_shap(xm, cats, loans)
    phi_l, bias_l = lr_shap(lr, train, loans)
    sample = (loans.groupby("period", group_keys=False)
              .apply(lambda d: d.sample(min(len(d), INTERACTION_ROWS_PER_PERIOD), random_state=SEED)))
    main = pd.Series(xgb_main_effects(xm, cats, sample), index=sample.index)
    imp = pd.concat([importance(phi_x, loans).assign(model="xgboost"),
                     importance(phi_l, loans).assign(model="logistic")])
    abl = pd.concat([ablation(phi_x, bias_x, loans, main).assign(model="xgboost"),
                     ablation(phi_l, bias_l, loans).assign(model="logistic"),
                     refit_with_constant("sba_share", train, val, loans)
                     .assign(model="xgboost refit, sba_share constant")])
    top = (imp[(imp.model == "xgboost") & (imp.period == "train") & imp.feature.isin(NUMERIC)]
           .nlargest(TOP_DEPENDENCE, "mean_abs_shap")["feature"].tolist())
    dep = pd.concat([dependence(phi_x, loans, top).assign(model="xgboost"),
                     dependence(phi_l, loans, top).assign(model="logistic")])
    preds = pd.DataFrame({"p_xgb": xm.predict_proba(to_xgb(loans, cats))[:, 1],
                          "p_lr": predict_logistic(lr, loans)}, index=loans.index)
    shap_auc = pd.concat([shap_column_auc(phi_x, loans).assign(model="xgboost"),
                          shap_column_auc(phi_l, loans).assign(model="logistic")])
    return imp, dep, abl, preds, shap_auc


def labels(s, ref):
    if s.name in BIN_BY_EXACT_VALUE:
        out = s.round(2).astype(str)
    elif s.name in NUMERIC:
        edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, 11)))[1:-1]
        out = pd.Series(np.digitize(s, edges).astype(str), index=s.index)
    elif s.name in CATEGORICAL:
        out = s.astype(str).where(s.isin(set(ref.dropna())), "unseen")
    else:
        out = s.astype(str)
    return out.where(s.notna(), "missing")


def psi(expected, actual):
    e, a = expected.value_counts(normalize=True), actual.value_counts(normalize=True)
    e, a = e.align(a, fill_value=0)
    e, a = e.clip(lower=EPS), a.clip(lower=EPS)
    return float(((a - e) * np.log(a / e)).sum())


def shift_tables(loans):
    train = loans[loans.split == "train"]
    shift, single = [], []
    for f in FEATURES:
        lab = labels(loans[f], train[f])
        tr_lab, y_tr = lab[train.index], train[TARGET]
        rate = y_tr.groupby(tr_lab).mean()
        binned = lab.map(rate).fillna(y_tr.mean())
        sign = (np.sign(auc(y_tr[train[f].notna()], train[f].dropna()) - 0.5)
                if f not in CATEGORICAL else np.nan)
        for fy, d in loans.groupby("ApprovalFY"):
            seen = d[f].notna()
            shift.append({"fy": fy, "split": d.split.iat[0], "feature": f,
                          "psi": psi(tr_lab, lab[d.index]),
                          "share_missing": 1 - seen.mean(),
                          "share_unseen": (lab[d.index] == "unseen").mean()})
            single.append({"fy": fy, "split": d.split.iat[0], "feature": f,
                           "auc_train_bins": auc(d[TARGET], binned[d.index]),
                           "auc_train_sign": auc(d.loc[seen, TARGET], sign * d.loc[seen, f])
                           if f not in CATEGORICAL else np.nan,
                           "default_rate_missing": d.loc[~seen, TARGET].mean()})
    return pd.DataFrame(shift), pd.DataFrame(single)


def by_year(loans, preds):
    d = loans.join(preds)
    held_out = d[d.split != "train"]
    seen = np.where(held_out["bank_default_rate"].notna(), "bank seen", "bank unseen")
    rows = []
    for seg, part in [("all", d), *held_out.groupby(seen)]:
        for fy, g in part.groupby("ApprovalFY"):
            rows.append({"fy": fy, "split": g.split.iat[0], "segment": seg,
                         "in_sample": fy <= 2004, "loans": len(g),
                         "default_rate": g[TARGET].mean(),
                         "mean_pred_xgb": g.p_xgb.mean(), "mean_pred_lr": g.p_lr.mean(),
                         "auc_xgb": auc(g[TARGET], g.p_xgb), "auc_lr": auc(g[TARGET], g.p_lr)})
    return pd.DataFrame(rows)


def archive():
    a = pd.read_csv(ARCHIVE, usecols=["LoanNr_ChkDgt", "ApprovalDate", "ApprovalFY", "Term",
                                      "ChgOffDate", "MIS_Status"], dtype=str)
    a["fy"] = pd.to_numeric(a["ApprovalFY"].str.strip("A"), errors="coerce")
    a["approved"] = pd.to_datetime(a["ApprovalDate"], format="%d-%b-%y")
    a["chgoff"] = pd.to_datetime(a["ChgOffDate"], format="%d-%b-%y", errors="coerce")
    a = a[a["fy"].between(2001, 2014) & a["MIS_Status"].isin(["CHGOFF", "P I F"])]
    a = a.astype({"LoanNr_ChkDgt": "int64", "Term": "int64"})
    a["chgoff"] = a["chgoff"].where(a["chgoff"].dt.year <= 2014)
    a["months"] = (a["chgoff"] - a["approved"]).dt.days / 30.44
    return a


def default_shares(d, key):
    t = d.groupby(["ApprovalFY", key]).size().rename("defaults").reset_index()
    t["share"] = t.defaults / t.groupby("ApprovalFY").defaults.transform("sum")
    t["cum_share"] = t.groupby("ApprovalFY").share.cumsum()
    return t


def chargeoff_tables(loans, a):
    d = (loans.loc[loans[TARGET] == 1, ["LoanNr_ChkDgt", "ApprovalFY"]]
         .merge(a[["LoanNr_ChkDgt", "chgoff", "months"]], on="LoanNr_ChkDgt")
         .dropna(subset=["chgoff"]))
    d["chgoff_year"] = d["chgoff"].dt.year
    d["months_bin"] = (d["months"] // 12 * 12).clip(lower=0).astype(int)
    return default_shares(d, "chgoff_year"), default_shares(d, "months_bin")


def coverage(a):
    end = a["chgoff"].max()
    window = ((end - a.groupby("fy")["approved"].median()).dt.days / 30.44).rename("months_observed")
    cov = a.groupby("fy").agg(loans=("MIS_Status", "size"),
                              default_rate=("MIS_Status", lambda m: (m == "CHGOFF").mean()),
                              median_months_to_chgoff=("months", "median"),
                              p90_months_to_chgoff=("months", lambda m: m.quantile(0.9))).join(window)
    months = a.dropna(subset=["months"]).groupby("fy")["months"]
    for ref in (2009, 2010):
        w = cov.at[ref, "months_observed"]
        cov[f"share_defaults_within_fy{ref}_window"] = months.apply(lambda m: (m <= w).mean())
    return cov.rename_axis("fy").reset_index().assign(data_end=end.date())


def sba_share_population(loans, a):
    """Term is outcome-affected, so read it as descriptive only."""
    d = loans.merge(a[["LoanNr_ChkDgt", "Term"]], on="LoanNr_ChkDgt")
    d["period"] = np.where(d["ApprovalFY"] <= 2008, "FY2001-08", "FY2009-10")
    d["sba_share"] = d["sba_share"].round(2)
    g = d.groupby(["period", "sba_share"]).agg(
        loans=("Term", "size"), default_rate=(TARGET, "mean"), median_term=("Term", "median"),
        share_term_under_36=("Term", lambda t: (t < 36).mean()),
        share_at_most_35k=("GrAppv", lambda x: (x <= ARC_MAX_LOAN).mean()),
        share_exactly_35k=("GrAppv", lambda x: (x == ARC_MAX_LOAN).mean()))
    return g[g.loans >= MIN_LOANS_PER_BIN].reset_index()


def guarantee_by_quarter(loans):
    d = loans.assign(quarter=pd.to_datetime(loans["ApprovalDate"]).dt.to_period("Q").astype(str),
                     sba_share=loans["sba_share"].round(2),
                     at_most_35k=loans["GrAppv"] <= ARC_MAX_LOAN)
    return (d[d.sba_share.isin([0.9, 1.0])].groupby(["quarter", "sba_share"])
            .agg(loans=("at_most_35k", "size"), share_at_most_35k=("at_most_35k", "mean"))
            .reset_index())


def main():
    ANALYSIS.mkdir(exist_ok=True)
    train, val, loans = load()
    imp, dep, abl, preds, shap_auc = shap_tables(loans, train, val)
    shift, single = shift_tables(loans)
    single = single.merge(shap_auc.pivot_table(index=["fy", "feature"], columns="model",
                                               values="auc_shap")
                          .add_prefix("auc_shap_").reset_index(), on=["fy", "feature"])
    a = archive()
    loans = loans.merge(pd.read_csv(DATA / "sba_clean.csv", usecols=["LoanNr_ChkDgt", "GrAppv"]),
                        on="LoanNr_ChkDgt", how="left", validate="one_to_one")
    timing, months = chargeoff_tables(loans, a)
    out = {"shap_importance": imp, "shap_dependence": dep, "shap_ablation_auc": abl,
           "feature_shift": shift, "single_feature_auc": single,
           "default_rate_by_year": by_year(loans, preds), "chargeoff_timing": timing,
           "chargeoff_months": months, "vintage_coverage": coverage(a),
           "sba_share_population": sba_share_population(loans, a),
           "guarantee_by_quarter": guarantee_by_quarter(loans)}
    for name, df in out.items():
        df.to_csv(ANALYSIS / f"{name}.csv", index=False, float_format="%.5g")
        print(f"wrote analysis/{name}.csv  {len(df):,} rows")


if __name__ == "__main__":
    main()
