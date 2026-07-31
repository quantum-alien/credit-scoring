# Credit scoring: "Should we issue the loan?"

Pet project inspired by the Kaggle competition [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit).

> **Important note.** I do not have access to kaggle.com from this environment,
> so the entire pipeline below is run on a **synthetic dataset** that is
> statistically similar to the original: same 11 columns, default rate ~7%,
> ~20% missing values in `MonthlyIncome`, "dirty" codes `96/98` in delinquency
> fields, and extreme outliers in `DebtRatio` and `RevolvingUtilization`.
> To run this on the real data, place `cs-training.csv` into
> `data/credit_data.csv` (with original column names) and rerun scripts
> `01`–`05` in order. The code is not tied to the synthetic data, only to
> the column schema.

---

## 1. Problem statement

Binary classification: predict `SeriousDlqin2yrs` — whether a customer will
hit serious delinquency (90+ days) within the next 2 years. The problem is
imbalanced (the "default" class is the minority), so the priority is not
accuracy but risk ranking (ROC-AUC / PR-AUC) — the bank needs to rank
applications by risk, not just predict the majority class.

## 2. EDA — key findings

![Class imbalance](../figures/01_target_balance.png)

- The target variable is highly imbalanced: **default ~7%** of the sample.
  This immediately drives modeling requirements: `class_weight="balanced"`,
  ROC-AUC / PR-AUC metrics instead of accuracy, and stratified splits.
- **Missingness is not random**: `MonthlyIncome` is missing in ~20% of cases,
  `NumberOfDependents` in ~2.6%. The hypothesis is that the missing income
  itself correlates with risk (self-employed / informal income), so the
  missing indicator is used as a separate binary feature rather than simply
  imputed with the median.
- **Dirty 96/98 codes** appear in delinquency columns — a known dataset
  anomaly that looks like a technical data collection artifact rather than
  a real count of late payments. These are handled with a dedicated flag
  plus cleaned versions of the original values.
- `DebtRatio` and `RevolvingUtilization` contain extreme outliers (values in
  the thousands or tens when the physical meaning is a ratio or share).
  These are clipped at the 99.5th percentile and log-transformed.

![Late payments vs default rate](../figures/05_default_by_late90.png)

- The strongest risk signal is late payment history: default rate rises
  almost monotonically with the number of 90+ day delinquencies (see plot
  above).

![Correlations](../figures/04_corr_heatmap.png)

- There is no obvious multicollinear "duplication" among the three types of
  late payment features — they provide different information, so the
  aggregate `total_late_events` is added **in addition** to the original
  features rather than replacing them.

## 3. Feature engineering — hypotheses and outcomes

| Hypothesis | Implementation |
|---|---|
| Missing income is a signal by itself | `income_missing`, `dependents_missing` (binary flags) |
| 96/98 codes are not real late payments | `has_dirty_late_code` + cleaned `*_clean` versions |
| Aggregate late payment history is stronger than individual counts | `total_late_events`, `has_any_late`, `has_severe_late` |
| Leverage relative to customer profile | `credit_lines_per_age`, `income_per_dependent`, `real_estate_ratio` |
| DebtRatio/Utilization outliers break linear models | clipping at the 99.5th percentile + `log1p` + `util_over_limit` flag |

Result: 23 features instead of the original 10, with no missing values left after processing.

## 4. Baseline: logistic regression

![ROC/PR curves LogReg](../figures/07_logreg_curves.png)

| Metric | Value |
|---|---|
| CV ROC-AUC (5-fold) | 0.795 ± 0.003 |
| Test ROC-AUC | **0.800** |
| Test PR-AUC | 0.326 |
| Brier score | 0.172 |

The model coefficients are interpretable and align with intuition
(risk rises with the number of late payments and `RevolvingUtilization`, and
falls with age and income):

![LogReg coefficients](../figures/06_logreg_coefs.png)

## 5. Model comparison

Trained models: Random Forest, Gradient Boosting (XGBoost), KNN. All were
trained on the same train/test splits and features as the baseline.

| Model | ROC-AUC | PR-AUC | Brier | Training time |
|---|---|---|---|---|
| **LogReg (baseline)** | **0.800** | **0.326** | 0.172 | 0.03 sec |
| Random Forest | 0.796 | 0.319 | 0.153 | 59 sec |
| Gradient Boosting (XGBoost) | 0.793 | 0.314 | 0.163 | 3.3 sec |
| KNN (k=35) | 0.755 | 0.272 | **0.059** | 4.9 sec |

![ROC comparison](../figures/08_roc_comparison.png)
![Calibration](../figures/09_calibration.png)

**Observation:** on this dataset, tree-based models did not beat linear
regression by ROC-AUC — the difference is within 0.5 percentage points,
so it is not statistically significant. This is expected because the hidden
signal in the synthetic data was generated close to a logit-linear form.
**On the real Kaggle dataset, gradient boosting typically outperforms
logistic regression by 0.5–1.5 percentage points in ROC-AUC** due to true
nonlinearities and feature interactions — this should be re-verified when
the pipeline is run on the original data. Meanwhile, Random Forest and
XGBoost are noticeably better calibrated (lower Brier score) — their
predicted probabilities are closer to actual frequencies, which matters if
the model is used not only for ranking but also for expected loss
calculation in monetary units.

The most important features in XGBoost are late payments,
`RevolvingUtilization`, and age, which agrees with logistic regression
coefficients:

![Feature importance XGBoost](../figures/10_xgb_feature_importance.png)

## 6. Business threshold analysis

The following economic assumptions were used: profit from one "good"
approved loan is 1500 monetary units, and the loss from one default is
12000 monetary units (a typical credit scoring ratio of roughly 1:8,
since the cost of a false negative is much higher than a false positive).

![Profit vs threshold](../figures/11_profit_vs_threshold.png)

Under these assumptions, the optimal cutoff threshold is **not 0.5** but
about **0.59–0.60** for default probability: it is more profitable for the
bank to approve slightly more applications than at the naive 0.5 threshold,
since defaults are rare and the lost profit from good customers accumulates
faster than the loss from infrequent defaults. This illustrates a general
principle: **the classification threshold in credit scoring should be
chosen based on business metrics (P&L), not set to a technical default of
0.5.**

## 7. A/B test: LogReg (A) vs XGBoost (B)

This simulates a 50/50 traffic split on the test sample. To keep the
comparison fair, both models approve **the same share of applications
(90%)** — otherwise one could "win" simply by being more conservative.

![A/B result](../figures/12_ab_test_result.png)

| | Group A (LogReg) | Group B (XGBoost) |
|---|---|---|
| Approved applications | 13,549 | 13,450 |
| Default rate among approved | 4.44% | 4.22% |
| Conditional profit | 12,210,000 | 12,520,500 |

Z-test for the difference in proportions: **z = 0.89, p-value = 0.374** → the
difference is **not statistically significant** at this sample size. Although
XGBoost appears slightly better in terms of profit and default rate, the
test lacks power to detect an effect of this size with 95% confidence — a
much larger sample would be required
(condition: the rarer the default event, the more observations an A/B test
needs to distinguish signal from noise). Practical takeaway: **deploying
XGBoost instead of LogReg based on this single A/B sample is risky** — it
is safer to extend the test or compute the required sample size (power
analysis) for the expected effect before starting.

## 8. Final conclusions

1. All three data quality hypotheses (missingness is not random, 96/98 codes
   are an artifact, outliers should be clipped) were confirmed and improved
   model interpretability without hurting metrics.
2. The baseline (logistic regression) with sound feature engineering is a
   very strong reference: 0.80 ROC-AUC without complex models. This is
   typical in credit scoring, where features are already heavily business-
   engineered and linear relationships dominate.
3. Tree-based models provide better probability calibration — important if
   default probability is used directly in P&L calculation rather than only
   for ranking/scoring.
4. The cutoff threshold should be chosen based on a business metric,
   not set mechanically to 0.5.
5. A/B testing is a required step before replacing a model in production:
   a historical metric improvement does not guarantee a statistically
   significant effect on real traffic, especially for rare events like
   default.

## 9. What can be improved next

- Run the pipeline on the real `cs-training.csv` from Kaggle.
- Hyperparameter tuning (Optuna / GridSearch) for RF / XGBoost.
- SHAP analysis to explain predictions at the individual customer level.
- Account for time dynamics (if date information becomes available) — test
  on an out-of-time sample, not just out-of-sample.
- Do proper power analysis before a real A/B test instead of post-hoc
  p-value interpretation.
