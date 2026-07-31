"""
Generate a synthetic dataset approximating the structure and statistics of the
Kaggle "Give Me Some Credit" competition (https://www.kaggle.com/competitions/GiveMeSomeCredit).

IMPORTANT: this is NOT the real competition data, but a statistical imitation
(the same column schema, similar distributions, default rate ~6.7%, missing values
in MonthlyIncome/NumberOfDependents, "dirty" codes 96/98 in delinquency fields).
If you have the real cs-training.csv, just put it in data/credit_data.csv with the
same column names, and the rest of the pipeline (01-05) will work unchanged.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 120_000

# --- Hidden "true" risk score that determines default probability ---
age = np.clip(rng.normal(52, 14, N), 21, 104).round().astype(int)

revol_util = rng.beta(0.6, 2.0, N) * 1.3  # resembles a real distribution (peak at 0, long tail, values >1)
# add extreme outliers like in the original dataset (some >> 1)
outlier_mask = rng.random(N) < 0.01
revol_util[outlier_mask] = rng.uniform(2, 50, outlier_mask.sum())

debt_ratio = rng.gamma(1.2, 0.4, N)
debt_extreme = rng.random(N) < 0.02
debt_ratio[debt_extreme] = rng.uniform(1000, 100000, debt_extreme.sum())  # known anomaly in the original dataset

monthly_income = np.clip(rng.lognormal(mean=8.6, sigma=0.6, size=N), 0, None)
income_missing_mask = rng.random(N) < 0.198  # ~19.8% missing values, as in the original
monthly_income_raw = monthly_income.copy()
monthly_income_raw[income_missing_mask] = np.nan

n_dependents = rng.poisson(0.76, N)
n_dependents = np.clip(n_dependents, 0, 10)
dep_missing_mask = rng.random(N) < 0.026
n_dependents_raw = n_dependents.astype(float)
n_dependents_raw[dep_missing_mask] = np.nan

open_credit_lines = np.clip(rng.poisson(8.5, N), 0, 58)
re_loans = np.clip(rng.poisson(1.0, N), 0, 54)

# Delinquencies: most are 0, some small counts, and ~2.5% have "dirty" codes 96/98
def make_late_counts(lam, dirty_prob=0.008):
    vals = rng.poisson(lam, N)
    vals = np.clip(vals, 0, 13)
    dirty = rng.random(N) < dirty_prob
    vals = vals.astype(float)
    vals[dirty] = rng.choice([96, 98], dirty.sum())
    return vals

late_30_59 = make_late_counts(0.25)
late_60_89 = make_late_counts(0.12)
late_90 = make_late_counts(0.15)

# --- True latent risk logic for target generation ---
util_clip = np.clip(revol_util, 0, 3)
debt_clip = np.clip(debt_ratio, 0, 5)
income_for_risk = np.where(np.isnan(monthly_income_raw), np.nanmedian(monthly_income_raw), monthly_income_raw)
late_total = np.where(late_30_59 >= 96, 0, late_30_59) + \
             np.where(late_60_89 >= 96, 0, late_60_89) + \
             np.where(late_90 >= 96, 0, late_90)

logit = (
    -4.35
    + 1.35 * util_clip
    + 0.55 * np.log1p(debt_clip)
    - 0.028 * (age - 52)
    + 0.62 * np.log1p(late_total)
    + 1.9 * (late_90.clip(0, 13) > 0)
    - 0.00002 * (income_for_risk - income_for_risk.mean())
    + 0.05 * n_dependents.astype(float)
    + rng.normal(0, 0.55, N)  # noise
)
proba = 1 / (1 + np.exp(-logit))
target = (rng.random(N) < proba).astype(int)

df = pd.DataFrame({
    "SeriousDlqin2yrs": target,
    "RevolvingUtilizationOfUnsecuredLines": revol_util,
    "age": age,
    "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
    "DebtRatio": debt_ratio,
    "MonthlyIncome": monthly_income_raw,
    "NumberOfOpenCreditLinesAndLoans": open_credit_lines,
    "NumberOfTimes90DaysLate": late_90,
    "NumberRealEstateLoansOrLines": re_loans,
    "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
    "NumberOfDependents": n_dependents_raw,
})

df.to_csv("/home/claude/project/data/credit_data.csv", index=False)
print("Shape:", df.shape)
print("Default rate:", df["SeriousDlqin2yrs"].mean().round(4))
print(df.isna().mean().round(3))
