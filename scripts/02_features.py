"""
Feature engineering.

Hypotheses tested with features:
1. Dirty codes 96/98 in delinquency fields are not real counts, but markers
   of a separate client group (likely data collection issues or bankruptcy).
   Create a binary flag and clean the raw counts.
2. Clients without income (NaN in MonthlyIncome) differ statistically from
   others -> the missingness flag itself carries information.
3. Total delinquency count (30-59 + 60-89 + 90+) may be more predictive than
   each individual delinquency feature.
4. Ratios such as credit lines per age and income per dependent can capture
   nonlinear indebtedness effects.
5. DebtRatio for missing income in the original dataset often represents an
   absolute monthly payment rather than a true ratio -> it differs dramatically
   in scale, so we treat it with clipping + log transform.
6. RevolvingUtilization > 1 is physically nonsensical (used more than the limit)
   -> add a separate over-limit flag.
"""
import pandas as pd
import numpy as np

RAW_PATH = "/home/claude/project/data/credit_data.csv"
OUT_PATH = "/home/claude/project/data/credit_features.csv"

df = pd.read_csv(RAW_PATH)

late_cols = ["NumberOfTime30-59DaysPastDueNotWorse",
             "NumberOfTime60-89DaysPastDueNotWorse",
             "NumberOfTimes90DaysLate"]

# 1) Dirty late code flag 96/98 + clean raw counts (replace with cleaned median)
df["has_dirty_late_code"] = (df[late_cols] >= 96).any(axis=1).astype(int)
for c in late_cols:
    clean_median = df.loc[df[c] < 96, c].median()
    df[c + "_clean"] = np.where(df[c] >= 96, clean_median, df[c])

# 2) Missing income and dependents flags (missingness itself is a feature)
df["income_missing"] = df["MonthlyIncome"].isna().astype(int)
df["dependents_missing"] = df["NumberOfDependents"].isna().astype(int)

# Imputation: median (robust to outliers), while preserving missingness flags
df["MonthlyIncome_imp"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
df["NumberOfDependents_imp"] = df["NumberOfDependents"].fillna(df["NumberOfDependents"].median())

# 3) Total late events
df["total_late_events"] = df["NumberOfTime30-59DaysPastDueNotWorse_clean"] + \
                           df["NumberOfTime60-89DaysPastDueNotWorse_clean"] + \
                           df["NumberOfTimes90DaysLate_clean"]
df["has_any_late"] = (df["total_late_events"] > 0).astype(int)
df["has_severe_late"] = (df["NumberOfTimes90DaysLate_clean"] > 0).astype(int)

# 4) Ratios
df["credit_lines_per_age"] = df["NumberOfOpenCreditLinesAndLoans"] / df["age"].clip(lower=1)
df["income_per_dependent"] = df["MonthlyIncome_imp"] / (df["NumberOfDependents_imp"] + 1)
df["real_estate_ratio"] = df["NumberRealEstateLoansOrLines"] / df["NumberOfOpenCreditLinesAndLoans"].clip(lower=1)

# 5) DebtRatio: cap extreme outliers + log transform
debt_cap = df["DebtRatio"].quantile(0.995)
df["DebtRatio_capped"] = df["DebtRatio"].clip(upper=debt_cap)
df["DebtRatio_log"] = np.log1p(df["DebtRatio_capped"])
df["MonthlyIncome_log"] = np.log1p(df["MonthlyIncome_imp"])

# 6) Revolving utilization: over-limit flag + capping + log transform
util_cap = df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.995)
df["util_over_limit"] = (df["RevolvingUtilizationOfUnsecuredLines"] > 1).astype(int)
df["util_capped"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=util_cap)
df["util_log"] = np.log1p(df["util_capped"])

# 7) Age bins (nonlinear age risk effects)
df["age_bin"] = pd.cut(df["age"], bins=[0, 25, 35, 45, 55, 65, 120],
                        labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"])

feature_cols = [
    "SeriousDlqin2yrs",
    "util_capped", "util_log", "util_over_limit",
    "age",
    "DebtRatio_capped", "DebtRatio_log",
    "MonthlyIncome_imp", "MonthlyIncome_log", "income_missing",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents_imp", "dependents_missing",
    "NumberOfTime30-59DaysPastDueNotWorse_clean",
    "NumberOfTime60-89DaysPastDueNotWorse_clean",
    "NumberOfTimes90DaysLate_clean",
    "has_dirty_late_code", "total_late_events", "has_any_late", "has_severe_late",
    "credit_lines_per_age", "income_per_dependent", "real_estate_ratio",
]

out = df[feature_cols].copy()
out.to_csv(OUT_PATH, index=False)
print("Final feature set:", out.shape)
print(out.columns.tolist())
print("\nNaN check after processing:")
print(out.isna().sum().sum(), "missing values left")
