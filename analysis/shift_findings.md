# Why the models lose ground on FY2006-10

Source: `experiments/shift_analysis.py`, which writes the CSVs in this folder. Both models are refit exactly as in `code/baselines.py`, and the refit reproduces the saved test predictions to within 3e-8. SHAP is exact and covers every loan. The "all interactions" rows use 10,000 loans per period.

## Measured

1. The XGBoost collapse in FY2009-10 comes from `sba_share`: subtracting that feature's SHAP from the margin lifts AUC from 0.606 to 0.660 in FY2009 and from 0.508 to 0.643 in FY2010, while in FY2005-08 the same removal changes AUC by -0.001 to -0.006 (`shap_ablation_auc.csv`).
2. A refit of XGBoost with `sba_share` held constant scores 0.668 in FY2009 and 0.645 in FY2010, at or near logistic regression's 0.679 and 0.656, and keeps validation at 0.720 and FY2006-08 within 0.002 of the original.
3. Through FY2008 a 100% guarantee meant no default, with 0 defaults among 25,993 such loans (13,267 in train), and XGBoost learned a SHAP of -3.59 log-odds for that value (`sba_share_population.csv`, `shap_dependence.csv`).
4. In FY2009-10 the same values carry real risk: 3,541 loans at 1.0 default at 23.6% and 9,716 loans at 0.90 default at 21.0%, yet XGBoost still gives them -3.55 and -0.78 log-odds.
5. In FY2009-10 `sba_share` has the largest shift of any feature, with PSI 1.54 in FY2009 and 1.75 in FY2010 against at most 0.38 in FY2005-08. `is_low_doc` shifts earlier (PSI 0.96-1.13 from FY2006 on), but removing its SHAP changes AUC by at most 0.002. The mean |SHAP| of `sba_share` more than doubles from 0.28 in train to 0.65 in FY2010 (`feature_shift.csv`, `shap_importance.csv`).
6. The feature's relationship to default reverses: scored with train-period default rates it ranks at AUC 0.589 in FY2004 but 0.511 in FY2009 and 0.450 in FY2010 (`single_feature_auc.csv`).
7. Logistic regression's `sba_share` term is linear and small (-0.29 at 1.0), so removing it gains only 0.022 and 0.048 AUC in FY2009-10, against 0.054 and 0.135 for XGBoost.
8. Interactions do not cause the collapse: with every pairwise SHAP interaction removed, XGBoost still scores 0.609 in FY2009 and 0.516 in FY2010.
9. Interactions do explain part of the gap between validation and test: they add 0.105-0.142 AUC on the training years (in-sample), 0.038 on FY2005 and 0.037 on FY2006, and nothing by FY2008.
10. Unseen banks do not cause the collapse, because on loans from banks seen in train XGBoost scores 0.468 in FY2010 (logistic regression 0.594), but they are a secondary weakness: they rise from 1.3% of loans in FY2006 to 13.5% in FY2010, XGBoost scores 0.56 on them against 0.65-0.69 for logistic regression, and it predicts about 10% default where 32-47% occur (`default_rate_by_year.csv`).
11. `bank_default_rate` weakens but still ranks, with a train-binned AUC of 0.658 in FY2009 and 0.617 in FY2010 against 0.689 in FY2004.
12. The calibration gap is a level shift: XGBoost's mean prediction matches the training years (0.170 against 0.180 in FY2004) but stays near 0.18 in FY2006-08 while 0.35-0.43 of loans default.
13. FY2010 loans had about 53 months before the data ends on 2014-08-29; within that window FY2001-04 vintages showed only 27-45% of their eventual defaults and FY2006-08 vintages 64-81% (`vintage_coverage.csv`, `chargeoff_months.csv`).

14. TabPFN learned the same rule, less sharply. Run `62_tabpfn_full_no_sba_share` repeats the full-test TabPFN run without `sba_share`. Its FY2009 AUC rises from 0.672 to 0.698 and its FY2010 AUC from 0.644 to 0.692, while its FY2006-10 AUC moves from 0.697 to 0.695. Dropping the feature gains TabPFN 0.026 and 0.048 in FY2009-10, against 0.061 and 0.138 for the XGBoost refit in finding 2. Without the feature TabPFN scores higher in FY2009 and FY2010 than any other run (`metrics.csv`; intervals exist only against XGBoost, `bootstrap.csv`).

## Measured and cited

15. The guarantee levels changed meaning because SBA policy changed in 2009. America's Recovery Capital (ARC) loans were 100% guaranteed, capped at $35,000, and made to viable small businesses in immediate financial hardship to pay existing debt ([13 CFR 120.398](https://www.law.cornell.edu/cfr/text/13/120.398)). Section 502 of the Recovery Act let SBA guarantee up to 90% of 7(a) loans, for applications from 16 March 2009 until 17 February 2010 or until funds ran out ([Federal Register, 8 June 2009, E9-13307](https://www.govinfo.gov/content/pkg/FR-2009-06-08/html/E9-13307.htm)).
16. The data match both programs. Among 100%-guaranteed loans, 0.0% (1 of 25,993) were $35,000 or less in FY2001-08 and 64.5% in FY2009-10, and 49.6% were exactly $35,000. By calendar quarter that share goes from 0.0% in 2009Q1 to 26.6% in 2009Q2 and 80.1% in 2009Q3, when 100% approvals rise from 229 to 1,066. Approvals at 100% ran 600-1,100 per quarter through 2007 and fell to 132 in 2009Q1, so the count alone is not the signal. Loans at 90% grow from 1,180 in FY2001-08 to 9,716 in FY2009-10, and from 353 approvals in 2009Q1 to 2,177 in 2009Q2. They continue past the notice's end date (1,258 in 2010Q2), which is not traced (`sba_share_population.csv`, `guarantee_by_quarter.csv`).
17. Through FY2008 a 100% guarantee had exactly zero defaults across 25,993 loans, while the 90% level defaulted at 3.6%. What those earlier 100% guarantees covered is not known.

## Inferred

18. The archive appears to hold only resolved loans (71,649 in FY2007, 16,828 in FY2010, 268 in FY2014). Selection on early resolution may add to the policy change, and this analysis does not separate the two. Term moves with the policy (1.0 loans from a median 240-month term to 78 months, 0.90 loans from 98% under 36 months to 6%), but Term is outcome-affected, so this is descriptive only.
19. Censoring lowers the observed FY2009-10 default rates for every model. The fix that is measured to work is dropping `sba_share` or treating it as a policy variable rather than a risk signal.
