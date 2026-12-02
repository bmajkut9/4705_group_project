"""Builds dashboard/index.html from analysis/*.csv. Run from the project root:
.venv-icl/bin/python dashboard/build.py

Every number in page.html's prose is a {{key}} filled from facts(); an unknown key stops the build."""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from palette import DARK, LIGHT

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent / "analysis"
SCORER = HERE / "model" / "scorer.json"
PARITY = HERE.parent / "tests" / "fixtures" / "scorer_parity.json"
RESULTS = HERE.parent / "experiments" / "results"

RUNS = {
    "c_logistic": ("Logistic regression", "linear"),
    "c_logistic_ctx10k": ("Logistic regression, 10k contexts", "linear"),
    "c_xgboost": ("XGBoost", "boosted"),
    "c_xgboost_shallow": ("XGBoost, depth 4", "boosted"),
    "c_xgboost_ctx10k": ("XGBoost, 10k contexts", "boosted"),
    "c_xgboost_no_bank": ("XGBoost, no bank features", "boosted"),
    "c_xgboost_no_sba_share": ("XGBoost, no sba_share", "boosted"),
    "c_xgboost_relabel": ("XGBoost, relabeled train", "other"),
    "c_lightgbm": ("LightGBM", "boosted"),
    "c_random_forest": ("Random forest", "other"),
    "c_bank_rate_only": ("Bank default rate alone", "other"),
    "00_baseline": ("TabPFN, random 10k context", "in_context"),
    "10_recent_fy2003": ("TabPFN, context from FY2003+", "in_context"),
    "11_recent_fy2004": ("TabPFN, context from FY2004+", "in_context"),
    "12_balanced_50": ("TabPFN, 50% defaults in context", "in_context"),
    "20_order_shuffle": ("TabPFN, shuffled context", "in_context"),
    "30_ctx_2000": ("TabPFN, 2k context", "in_context"),
    "31_ctx_20000": ("TabPFN, 20k context", "in_context"),
    "40_naics4": ("TabPFN, 4-digit NAICS", "in_context"),
    "41_no_bank": ("TabPFN, no bank features", "in_context"),
    "50_tabicl": ("TabICL, random 10k context", "in_context"),
    "60_tabpfn_full": ("TabPFN, random 10k context", "in_context"),
    "61_tabicl_full": ("TabICL, random 10k context", "in_context"),
    "62_tabpfn_full_no_sba_share": ("TabPFN, no sba_share", "in_context"),
}
TABLES = ["bootstrap", "calibration", "chargeoff_months", "classic_runs", "default_rate_by_year",
          "feature_shift", "guarantee_by_quarter", "metrics", "reliability",
          "sba_share_population", "shap_ablation_auc", "shap_dependence", "shap_importance",
          "single_feature_auc", "vintage_coverage"]
# FY2010 AUC separating the runs that hold up from those that fall. The nearest full-test runs
# score 0.61 (XGBoost without sba_share) and 0.64 (XGBoost on 10k contexts).
HOLDS_IN_FY2010 = 0.62


def read(name):
    return pd.read_csv(ANALYSIS / f"{name}.csv")


def records(name):
    df = read(name).round(4)
    return df.astype(object).where(df.notna(), None).to_dict("records")


def css_vars(palette):
    return "".join(f"--{k}:{v};" for k, v in palette.items())


def a2(v):
    return f"{v:.2f}"


def a3(v):
    return f"{v:.3f}"


def signed(v, digits=2):
    return f"{v:+.{digits}f}".replace("-", "−")


def pct(v, digits=1):
    return f"{100 * v:.{digits}f}%"


def span(lo, hi, f):
    return f"{f(lo)}-{f(hi)}"


def draw_aucs(run):
    p = pd.read_csv(RESULTS / run / "predictions_test.csv")
    return [roc_auc_score(p["default"], p[c]) for c in p.columns if c.startswith("p_draw")]


def facts(scorer_trees):
    m = read("metrics")
    full = m[m["eval"] == "full"]
    test = full[full.split == "test"].pivot(index="run", columns="segment", values="roc_auc")
    val = full[(full.split == "val") & (full.segment == "all")].set_index("run").roc_auc
    test_all = full[(full.split == "test") & (full.segment == "all")].set_index("run")
    drop = val - test["all"]
    real_labels = test_all.drop("c_xgboost_relabel")
    fy10 = test.FY2010.drop("c_xgboost_relabel")
    falls = fy10[fy10 < HOLDS_IN_FY2010]
    cal = read("calibration").query("run == 'c_xgboost'").set_index("method")
    boot = read("bootstrap").set_index(["run", "segment"])
    year = read("default_rate_by_year").query("segment == 'all'").set_index("fy")
    test_years = year[year.split == "test"]
    pop = read("sba_share_population").set_index(["period", "sba_share"])
    quarter = read("guarantee_by_quarter").set_index(["quarter", "sba_share"])
    full_by_quarter = quarter.xs(1.0, level="sba_share")
    dep = read("shap_dependence").query("feature == 'sba_share' and model == 'xgboost'")
    dep = dep.set_index(["group", "bin"])
    psi = read("feature_shift").query("feature == 'sba_share'").set_index("fy").psi
    imp = read("shap_importance").query("model == 'xgboost' and feature == 'sba_share'")
    imp = imp.set_index("period").mean_abs_shap
    abl = read("shap_ablation_auc")
    xgb_abl = abl[abl.model == "xgboost"]
    removed = lambda f: xgb_abl[xgb_abl.removed == f].set_index("fy")
    others = xgb_abl[(xgb_abl.fy >= 2006) & ~xgb_abl.removed.isin(["nothing", "sba_share",
                                                                    "all interactions"])]
    refit = abl[abl.model == "xgboost refit, sba_share constant"].set_index("fy").auc
    sfa = read("single_feature_auc").query("feature == 'sba_share'").set_index("fy").auc_train_bins
    vint = read("vintage_coverage").set_index("fy")
    early_full = pop.loc[("FY2001-08", 1.0)]
    late_full = pop.loc[("FY2009-10", 1.0)]
    draws = draw_aucs("60_tabpfn_full")
    trees = drop[["c_xgboost", "c_lightgbm", "c_random_forest"]]
    icl = drop[["60_tabpfn_full", "61_tabicl_full"]]
    p90 = vint.p90_months_to_chgoff.loc[2001:2004]
    return {
        "test_loans": f"{int(test_all.n_loans['c_xgboost']):,}",
        "xgb_2009": a2(test.FY2009["c_xgboost"]), "xgb_2010": a2(test.FY2010["c_xgboost"]),
        "lgbm_2010": a2(test.FY2010["c_lightgbm"]), "rf_2010": a2(test.FY2010["c_random_forest"]),
        "lr_2009": a2(test.FY2009["c_logistic"]), "lr_2010": a2(test.FY2010["c_logistic"]),
        "tree_drop": span(trees.min(), trees.max(), a3),
        "icl_drop": span(icl.min(), icl.max(), a3),
        "best_test_auc": a3(test["all"].max()),
        "meanpred_range": span(real_labels.mean_pred.min(), real_labels.mean_pred.max(),
                               lambda v: f"{100 * v:.0f}") + "%",
        "test_rate": pct(test_all.default_rate["c_xgboost"], 0),
        "test_rate1": pct(test_all.default_rate["c_xgboost"]),
        "relabel_mean": pct(test_all.mean_pred["c_xgboost_relabel"], 0),
        "ece_none": a2(cal.ece["none"]), "ece_platt": a2(cal.ece["platt"]),
        "em_prior": pct(cal.est_prior["prior_shift_em"]),
        "peak_rate": pct(test_years.default_rate.max(), 0),
        "peak_fy": f"FY{test_years.default_rate.idxmax()}",
        "pred_year_range": span(year[["mean_pred_xgb", "mean_pred_lr"]].min().min(),
                                year[["mean_pred_xgb", "mean_pred_lr"]].max().max(),
                                lambda v: f"{100 * v:.0f}") + "%",
        "lr_lead_2009": a2(boot.loc[("c_logistic", "FY2009"), "diff"]),
        "lr_lead_2010": a2(boot.loc[("c_logistic", "FY2010"), "diff"]),
        "full_loans_early": f"{int(early_full.loans):,}",
        "full_defaults_early": f"{round(early_full.loans * early_full.default_rate):,}",
        "full_loans_late": f"{int(late_full.loans):,}",
        "full_rate_late": pct(late_full.default_rate),
        "full_35k_early": pct(early_full.share_at_most_35k),
        "full_35k_late": pct(late_full.share_at_most_35k),
        "full_exact_35k_late": pct(late_full.share_exactly_35k),
        "q_full_2009Q1": f"{quarter.loans[('2009Q1', 1.0)]:,}",
        "q_full_2009Q2": f"{quarter.loans[('2009Q2', 1.0)]:,}",
        "q_full_2009Q3": f"{quarter.loans[('2009Q3', 1.0)]:,}",
        "q_full_35k_2009Q3": pct(quarter.share_at_most_35k[("2009Q3", 1.0)]),
        "full_35k_max_before": pct(full_by_quarter.share_at_most_35k[:"2009Q1"].max()),
        "q_ninety_2009Q1": f"{quarter.loans[('2009Q1', 0.9)]:,}",
        "q_ninety_2009Q2": f"{quarter.loans[('2009Q2', 0.9)]:,}",
        "ninety_loans_early": f"{int(pop.loc[('FY2001-08', 0.9)].loans):,}",
        "ninety_loans_late": f"{int(pop.loc[('FY2009-10', 0.9)].loans):,}",
        "shap_full_late": signed(dep.loc[("test FY09-10", "1.0"), "mean_shap"], 1),
        "obs_full_late": signed(dep.loc[("test FY09-10", "1.0"), "observed_logit_shift"], 1),
        "psi_2009": f"{psi[2009]:.1f}", "psi_2010": f"{psi[2010]:.1f}",
        "imp_train": a2(imp["train"]), "imp_2010": a2(imp["FY2010"]),
        "abl_sba_2010": a2(removed("sba_share").auc[2010]),
        "abl_other_max": a2(others.auc_change.max()),
        "abl_bank_cost": a2(-removed("bank_default_rate").auc_change.loc[2006:].min()),
        "refit_2010": a3(refit[2010]),
        "sfa_2004": a2(sfa[2004]), "sfa_2010": a2(sfa[2010]),
        "fy2010_holds": span(fy10[fy10 >= HOLDS_IN_FY2010].min(), fy10.max(), a2),
        "fy2010_falls": span(falls.min(), falls.max(), a2),
        "tabpfn_2009": a3(test.FY2009["60_tabpfn_full"]),
        "tabpfn_2010": a3(test.FY2010["60_tabpfn_full"]),
        "nosba_2009": a3(test.FY2009["62_tabpfn_full_no_sba_share"]),
        "nosba_2010": a3(test.FY2010["62_tabpfn_full_no_sba_share"]),
        "tabpfn_all": a3(test["all"]["60_tabpfn_full"]),
        "nosba_all": a3(test["all"]["62_tabpfn_full_no_sba_share"]),
        "xgb_all": a3(test["all"]["c_xgboost"]),
        "xgb_nosba_all": a2(test["all"]["c_xgboost_no_sba_share"]),
        "xgb_all2": a2(test["all"]["c_xgboost"]),
        "xgb_nosba_2010": a2(test.FY2010["c_xgboost_no_sba_share"]),
        "xgb_nosba_2010_3": a3(test.FY2010["c_xgboost_no_sba_share"]),
        "scorer_trees": str(scorer_trees),
        "parity_loans": f"{len(json.loads(PARITY.read_text())['raw']):,}",
        "tabpfn_lead": signed(boot.loc[("60_tabpfn_full", "all"), "diff"], 3),
        "tabpfn_draws": ", ".join(a3(v) for v in draws[:-1]) + " and " + a3(draws[-1]),
        "data_end": vint.data_end.iloc[0],
        "months_2009": f"{vint.months_observed[2009]:.0f}",
        "months_2010": f"{vint.months_observed[2010]:.0f}",
        "p90_train": span(p90.min(), p90.max(), lambda v: f"{v:.0f}"),
    }


def main():
    data = {name: records(name) for name in TABLES}
    present = {r["run"] for r in data["metrics"]}
    data["runs"] = {r: dict(zip(("label", "family"), RUNS.get(r, (r, "other")))) for r in sorted(present)}
    scorer = json.loads(SCORER.read_text())
    numbers = facts(len(scorer["models"]["c_xgboost_no_sba_share"]["trees"]))
    page = re.sub(r"\{\{(\w+)\}\}", lambda t: numbers[t[1]], (HERE / "page.html").read_text())
    out = (page
           .replace("/*STYLE*/", (HERE / "style.css").read_text()
                    .replace("/*LIGHT*/", css_vars(LIGHT)).replace("/*DARK*/", css_vars(DARK)))
           .replace("/*DATA*/", "const DATA=" + json.dumps(data, separators=(",", ":")) + ";\n"
                    + "const SCORER=" + SCORER.read_text() + ";")
           .replace("/*SCRIPT*/", "\n".join((HERE / f).read_text()
                                             for f in ("scorer.js", "app.js", "product.js"))))
    (HERE / "index.html").write_text(out)
    print(f"wrote {HERE / 'index.html'} ({len(out) // 1024} KB, {len(present)} runs)")


main()
