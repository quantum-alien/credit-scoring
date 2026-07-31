import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                              brier_score_loss)
from sklearn.calibration import calibration_curve
import xgboost as xgb

X_train = pd.read_csv("/home/claude/project/data/X_train.csv")
X_test = pd.read_csv("/home/claude/project/data/X_test.csv")
y_train = pd.read_csv("/home/claude/project/data/y_train.csv").iloc[:, 0]
y_test = pd.read_csv("/home/claude/project/data/y_test.csv").iloc[:, 0]

bundle = joblib.load("/home/claude/project/data/logreg_model.joblib")
logreg, scaler = bundle["model"], bundle["scaler"]
proba_logreg = logreg.predict_proba(scaler.transform(X_test))[:, 1]

results = {}
proba_store = {"LogReg (baseline)": proba_logreg}

def evaluate(name, proba, t0):
    auc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)
    brier = brier_score_loss(y_test, proba)
    results[name] = {"ROC-AUC": auc, "PR-AUC": pr, "Brier": brier, "train_time_sec": time.time() - t0}
    proba_store[name] = proba
    print(f"{name}: ROC-AUC={auc:.4f}  PR-AUC={pr:.4f}  Brier={brier:.4f}")

evaluate("LogReg (baseline)", proba_logreg, time.time())

# --- Random Forest ---
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=400, max_depth=10, min_samples_leaf=20,
    class_weight="balanced_subsample", n_jobs=-1, random_state=42
)
rf.fit(X_train, y_train)
proba_rf = rf.predict_proba(X_test)[:, 1]
evaluate("Random Forest", proba_rf, t0)

# --- Gradient Boosting (XGBoost) ---
t0 = time.time()
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
gb = xgb.XGBClassifier(
    n_estimators=400, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight, eval_metric="auc",
    random_state=42, n_jobs=-1
)
gb.fit(X_train, y_train)
proba_gb = gb.predict_proba(X_test)[:, 1]
evaluate("Gradient Boosting (XGBoost)", proba_gb, t0)

# --- KNN (on a subsample because full training is expensive for ~90k examples) ---
t0 = time.time()
knn_sample_idx = X_train.sample(n=20000, random_state=42).index
scaler_knn = StandardScaler()
X_train_knn = scaler_knn.fit_transform(X_train.loc[knn_sample_idx])
X_test_knn = scaler_knn.transform(X_test)
knn = KNeighborsClassifier(n_neighbors=35, weights="distance", n_jobs=-1)
knn.fit(X_train_knn, y_train.loc[knn_sample_idx])
proba_knn = knn.predict_proba(X_test_knn)[:, 1]
evaluate("KNN (k=35, train subsample=20k)", proba_knn, t0)

# ---------- Summary table ----------
res_df = pd.DataFrame(results).T.sort_values("ROC-AUC", ascending=False)
print("\n=== Model comparison ===")
print(res_df.round(4))
res_df.to_csv("/home/claude/project/reports/model_comparison.csv")

# ---------- ROC curves for all models ----------
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for name, proba in proba_store.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "--", color="grey")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curves: model comparison")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("/home/claude/project/figures/08_roc_comparison.png")
plt.close()

# ---------- Calibration curves ----------
fig, ax = plt.subplots(figsize=(6, 5.5))
for name, proba in proba_store.items():
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac_pos, marker="o", ms=3, label=name)
ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed default rate")
ax.set_title("Model calibration")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("/home/claude/project/figures/09_calibration.png")
plt.close()

# ---------- Feature importance for the best model (XGBoost) ----------
fi = pd.Series(gb.feature_importances_, index=X_train.columns).sort_values()
fig, ax = plt.subplots(figsize=(7, 8))
fi.plot(kind="barh", ax=ax, color="#55A868")
ax.set_title("Feature importance — XGBoost")
plt.tight_layout()
plt.savefig("/home/claude/project/figures/10_xgb_feature_importance.png")
plt.close()

joblib.dump({"rf": rf, "gb": gb, "knn": knn, "scaler_knn": scaler_knn},
            "/home/claude/project/data/advanced_models.joblib")

# Save test-set predictions for the A/B test
proba_df = pd.DataFrame(proba_store)
proba_df["y_true"] = y_test.values
proba_df.to_csv("/home/claude/project/data/test_predictions.csv", index=False)

print("\nDone. Models, metrics, and figures have been saved.")
