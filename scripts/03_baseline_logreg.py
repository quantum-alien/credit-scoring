import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                              precision_recall_curve, classification_report,
                              confusion_matrix, brier_score_loss)
import joblib

df = pd.read_csv("/home/claude/project/data/credit_features.csv")
y = df["SeriousDlqin2yrs"]
X = df.drop(columns=["SeriousDlqin2yrs"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(logreg, X_train_s, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"CV ROC-AUC (5-fold): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

logreg.fit(X_train_s, y_train)
proba = logreg.predict_proba(X_test_s)[:, 1]
pred = (proba >= 0.5).astype(int)

roc_auc = roc_auc_score(y_test, proba)
pr_auc = average_precision_score(y_test, proba)
brier = brier_score_loss(y_test, proba)

report = classification_report(y_test, pred, digits=3)
cm = confusion_matrix(y_test, pred)

print(f"\nTest ROC-AUC: {roc_auc:.4f}")
print(f"Test PR-AUC:  {pr_auc:.4f}")
print(f"Brier score:  {brier:.4f}")
print("\n", report)
print("Confusion matrix:\n", cm)

# Coefficients (interpretability is the main advantage of LR)
coefs = pd.Series(logreg.coef_[0], index=X.columns).sort_values()
fig, ax = plt.subplots(figsize=(7, 8))
coefs.plot(kind="barh", ax=ax, color=np.where(coefs > 0, "#C44E52", "#4C72B0"))
ax.set_title("Logistic regression coefficients (after standardization)")
ax.axvline(0, color="black", lw=0.8)
plt.tight_layout()
plt.savefig("/home/claude/project/figures/06_logreg_coefs.png")
plt.close()

# ROC / PR curves
fpr, tpr, _ = roc_curve(y_test, proba)
prec, rec, _ = precision_recall_curve(y_test, proba)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].plot(fpr, tpr, label=f"LogReg (AUC={roc_auc:.3f})", color="#4C72B0")
axes[0].plot([0, 1], [0, 1], "--", color="grey")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC curve"); axes[0].legend()

axes[1].plot(rec, prec, label=f"LogReg (PR-AUC={pr_auc:.3f})", color="#DD8452")
axes[1].axhline(y_test.mean(), ls="--", color="grey", label="baseline (class 1 rate)")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall curve"); axes[1].legend()
plt.tight_layout()
plt.savefig("/home/claude/project/figures/07_logreg_curves.png")
plt.close()

# Save the model, scaler, and data splits for later stages
joblib.dump({"model": logreg, "scaler": scaler}, "/home/claude/project/data/logreg_model.joblib")
X_train.to_csv("/home/claude/project/data/X_train.csv", index=False)
X_test.to_csv("/home/claude/project/data/X_test.csv", index=False)
y_train.to_csv("/home/claude/project/data/y_train.csv", index=False)
y_test.to_csv("/home/claude/project/data/y_test.csv", index=False)

with open("/home/claude/project/reports/baseline_metrics.txt", "w") as f:
    f.write(f"CV ROC-AUC (5-fold): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}\n")
    f.write(f"Test ROC-AUC: {roc_auc:.4f}\n")
    f.write(f"Test PR-AUC:  {pr_auc:.4f}\n")
    f.write(f"Brier score:  {brier:.4f}\n\n")
    f.write(report)
    f.write(f"\nConfusion matrix:\n{cm}\n")
