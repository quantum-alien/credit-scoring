import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

df = pd.read_csv("/home/claude/project/data/credit_data.csv")

log = []
log.append(f"Dataset size: {df.shape[0]} rows, {df.shape[1]} columns")
log.append(f"Default rate (target=1): {df['SeriousDlqin2yrs'].mean():.4f}")
log.append("\nMissing values by column:")
log.append(str(df.isna().mean().round(4)))
log.append("\nDescriptive statistics:")
log.append(str(df.describe().T))

# --- Data anomalies typical for this dataset ---
n_age0 = (df["age"] < 18).sum()
n_late_dirty = ((df[["NumberOfTime30-59DaysPastDueNotWorse",
                     "NumberOfTime60-89DaysPastDueNotWorse",
                     "NumberOfTimes90DaysLate"]] >= 96).any(axis=1)).sum()
n_debt_extreme = (df["DebtRatio"] > 10).sum()
n_util_extreme = (df["RevolvingUtilizationOfUnsecuredLines"] > 2).sum()

log.append(f"\nAnomalies:")
log.append(f"  Age < 18: {n_age0}")
log.append(f"  Rows with dirty late codes 96/98: {n_late_dirty} ({n_late_dirty/len(df):.2%})")
log.append(f"  DebtRatio > 10 (extreme outliers): {n_debt_extreme} ({n_debt_extreme/len(df):.2%})")
log.append(f"  RevolvingUtilization > 2 (util should not exceed 100% by a wide margin): {n_util_extreme} ({n_util_extreme/len(df):.2%})")

with open("/home/claude/project/reports/eda_summary.txt", "w") as f:
    f.write("\n".join(log))

print("\n".join(log[:6]))

# ---------- Charts ----------
# 1. Class imbalance
fig, ax = plt.subplots(figsize=(5, 4))
df["SeriousDlqin2yrs"].value_counts().sort_index().plot(kind="bar", ax=ax, color=["#4C72B0", "#C44E52"])
ax.set_xticklabels(["Non-default (0)", "Default (1)"], rotation=0)
ax.set_title("Target class imbalance")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("/home/claude/project/figures/01_target_balance.png")
plt.close()

# 2. Age distribution by target
fig, ax = plt.subplots(figsize=(6, 4))
sns.kdeplot(data=df, x="age", hue="SeriousDlqin2yrs", common_norm=False, ax=ax)
ax.set_title("Age density by target class")
plt.tight_layout()
plt.savefig("/home/claude/project/figures/02_age_dist.png")
plt.close()

# 3. RevolvingUtilization (clipped for readability) by target
fig, ax = plt.subplots(figsize=(6, 4))
clip_util = df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 1.5)
sns.histplot(x=clip_util, hue=df["SeriousDlqin2yrs"], bins=50, stat="density", common_norm=False, ax=ax)
ax.set_title("Revolving Utilization (clipped to 1.5) by target class")
plt.tight_layout()
plt.savefig("/home/claude/project/figures/03_util_dist.png")
plt.close()

# 4. Correlations (numeric, after clipping extreme outliers for clarity)
df_corr = df.copy()
df_corr["DebtRatio"] = df_corr["DebtRatio"].clip(upper=df_corr["DebtRatio"].quantile(0.99))
df_corr["RevolvingUtilizationOfUnsecuredLines"] = df_corr["RevolvingUtilizationOfUnsecuredLines"].clip(upper=2)
for c in ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]:
    df_corr[c] = df_corr[c].clip(upper=13)

corr = df_corr.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation matrix (after clipping outliers)")
plt.tight_layout()
plt.savefig("/home/claude/project/figures/04_corr_heatmap.png")
plt.close()

# 5. Default rate by 90-day late count bins
late90_bin = pd.cut(df["NumberOfTimes90DaysLate"].clip(upper=13), bins=[-1, 0, 1, 2, 3, 13], labels=["0", "1", "2", "3", "4+"])
rate_by_late = df.groupby(late90_bin, observed=True)["SeriousDlqin2yrs"].mean()
fig, ax = plt.subplots(figsize=(6, 4))
rate_by_late.plot(kind="bar", ax=ax, color="#DD8452")
ax.set_title("Default rate by 90+ days late count")
ax.set_ylabel("Default rate")
plt.tight_layout()
plt.savefig("/home/claude/project/figures/05_default_by_late90.png")
plt.close()

print("EDA ready, figures saved in figures/")
