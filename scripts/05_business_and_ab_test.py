import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("/home/claude/project/data/test_predictions.csv")
y_true = df["y_true"].values

# =========================================================
# PART 1. Business analysis: choose probability threshold by profit
# =========================================================
# Business assumptions (typical for credit scoring):
#   - if we approve a loan for a good client, the bank earns AVG_PROFIT
#   - if we approve a loan for a client who defaults, the bank loses AVG_LOSS
#   - if we reject a client (good or bad), profit is 0 (foregone profit not modeled)
AVG_PROFIT_GOOD = 1500   # assumed profit from a good approved loan
AVG_LOSS_BAD = 12000     # assumed loss from a defaulted loan

def expected_profit(proba, y_true, threshold):
    approve = proba < threshold  # approve credit when risk is below threshold
    good_approved = approve & (y_true == 0)
    bad_approved = approve & (y_true == 1)
    profit = good_approved.sum() * AVG_PROFIT_GOOD - bad_approved.sum() * AVG_LOSS_BAD
    approval_rate = approve.mean()
    default_rate_among_approved = bad_approved.sum() / max(approve.sum(), 1)
    return profit, approval_rate, default_rate_among_approved

thresholds = np.linspace(0.01, 0.95, 150)
model_col = "Gradient Boosting (XGBoost)"  # use GB as the candidate new model

profits = [expected_profit(df[model_col], y_true, t)[0] for t in thresholds]
best_idx = int(np.argmax(profits))
best_threshold = thresholds[best_idx]
best_profit, best_appr, best_def = expected_profit(df[model_col], y_true, best_threshold)

# same process for baseline logreg at its optimal threshold
profits_lr = [expected_profit(df["LogReg (baseline)"], y_true, t)[0] for t in thresholds]
best_idx_lr = int(np.argmax(profits_lr))
best_threshold_lr = thresholds[best_idx_lr]
best_profit_lr, best_appr_lr, best_def_lr = expected_profit(df["LogReg (baseline)"], y_true, best_threshold_lr)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(thresholds, profits, label=f"{model_col}")
ax.plot(thresholds, profits_lr, label="LogReg (baseline)")
ax.axvline(best_threshold, ls="--", color="C0", alpha=0.6)
ax.axvline(best_threshold_lr, ls="--", color="C1", alpha=0.6)
ax.set_xlabel("Default probability threshold")
ax.set_ylabel("Expected profit on test set (arbitrary units)")
ax.set_title("Select optimal threshold by business profit")
ax.legend()
plt.tight_layout()
plt.savefig("/home/claude/project/figures/11_profit_vs_threshold.png")
plt.close()

biz_report = []
biz_report.append(f"Candidate model: {model_col}")
biz_report.append(f"  Optimal threshold: {best_threshold:.3f}")
biz_report.append(f"  Expected profit: {best_profit:,.0f}")
biz_report.append(f"  Approval rate: {best_appr:.2%}")
biz_report.append(f"  Default rate among approved: {best_def:.2%}\n")
biz_report.append(f"Baseline: LogReg")
biz_report.append(f"  Optimal threshold: {best_threshold_lr:.3f}")
biz_report.append(f"  Expected profit: {best_profit_lr:,.0f}")
biz_report.append(f"  Approval rate: {best_appr_lr:.2%}")
biz_report.append(f"  Default rate among approved: {best_def_lr:.2%}")
print("\n".join(biz_report))

# =========================================================
# PART 2. A/B test simulation: LogReg (A, current system)
# vs XGBoost (B, candidate), at the SAME approval rate
# =========================================================
# Logic: to compare fairly, both strategies approve the same share of applicants
# (for example, the top 90% lowest risk by each model) —
# this makes the A/B test answer "which model selects customers better at the same
# level of business activity" rather than "which model is simply more conservative".
TARGET_APPROVAL_RATE = 0.90

def approve_at_rate(proba, rate):
    thr = np.quantile(proba, rate)  # approve the most reliable applicants (low proba)
    return proba <= thr

rng = np.random.default_rng(123)
n = len(df)
# Randomly split the test set into two groups (simulate a 50/50 traffic split)
group = rng.choice(["A", "B"], size=n, p=[0.5, 0.5])

mask_A = group == "A"
mask_B = group == "B"

approve_A = approve_at_rate(df.loc[mask_A, "LogReg (baseline)"].values, TARGET_APPROVAL_RATE)
approve_B = approve_at_rate(df.loc[mask_B, model_col].values, TARGET_APPROVAL_RATE)

y_A = y_true[mask_A]
y_B = y_true[mask_B]

default_rate_A = y_A[approve_A].mean()
default_rate_B = y_B[approve_B].mean()
n_approved_A = approve_A.sum()
n_approved_B = approve_B.sum()
n_defaults_A = y_A[approve_A].sum()
n_defaults_B = y_B[approve_B].sum()

profit_A = (approve_A & (y_A == 0)).sum() * AVG_PROFIT_GOOD - (approve_A & (y_A == 1)).sum() * AVG_LOSS_BAD
profit_B = (approve_B & (y_B == 0)).sum() * AVG_PROFIT_GOOD - (approve_B & (y_B == 1)).sum() * AVG_LOSS_BAD

# Z-test for difference in proportions (default rate among approved)
count = np.array([n_defaults_A, n_defaults_B])
nobs = np.array([n_approved_A, n_approved_B])
p_pool = count.sum() / nobs.sum()
se = np.sqrt(p_pool * (1 - p_pool) * (1 / nobs[0] + 1 / nobs[1]))
z = (default_rate_A - default_rate_B) / se
p_value = 2 * (1 - stats.norm.cdf(abs(z)))

ab_report = []
ab_report.append(f"\n=== A/B test: LogReg (A, group {mask_A.sum()} users) vs {model_col} (B, group {mask_B.sum()} users) ===")
ab_report.append(f"Approval rate fixed at: {TARGET_APPROVAL_RATE:.0%}")
ab_report.append(f"\nGroup A (LogReg):")
ab_report.append(f"  Approved: {n_approved_A}")
ab_report.append(f"  Defaults among approved: {n_defaults_A} ({default_rate_A:.2%})")
ab_report.append(f"  Profit (units): {profit_A:,.0f}")
ab_report.append(f"\nGroup B (XGBoost):")
ab_report.append(f"  Approved: {n_approved_B}")
ab_report.append(f"  Defaults among approved: {n_defaults_B} ({default_rate_B:.2%})")
ab_report.append(f"  Profit (units): {profit_B:,.0f}")
ab_report.append(f"\nZ statistic: {z:.3f}, p-value: {p_value:.4f}")
ab_report.append("Conclusion: " + (
    "the difference in default rate between groups is statistically significant (p<0.05)."
    if p_value < 0.05 else
    "the difference in default rate between groups is NOT statistically significant (p>=0.05) "
    "— with this sample size, we cannot confidently say that one model is better than the other."
))
print("\n".join(ab_report))

with open("/home/claude/project/reports/business_and_ab_test.txt", "w") as f:
    f.write("\n".join(biz_report))
    f.write("\n")
    f.write("\n".join(ab_report))

# Visualize the A/B result
fig, ax = plt.subplots(figsize=(6, 4.5))
bars = ax.bar(["A: LogReg", "B: XGBoost"], [default_rate_A, default_rate_B],
              color=["#4C72B0", "#55A868"])
for b, v in zip(bars, [default_rate_A, default_rate_B]):
    ax.text(b.get_x() + b.get_width()/2, v + 0.001, f"{v:.2%}", ha="center")
ax.set_ylabel("Default rate among approved")
ax.set_title(f"A/B test at fixed approval rate={TARGET_APPROVAL_RATE:.0%}\np-value={p_value:.3f}")
plt.tight_layout()
plt.savefig("/home/claude/project/figures/12_ab_test_result.png")
plt.close()
