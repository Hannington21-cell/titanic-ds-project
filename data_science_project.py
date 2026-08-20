"""
=============================================================================
END-TO-END DATA SCIENCE MINI-PROJECT
=============================================================================
Dataset    : Titanic (loaded via seaborn — no external download needed)
Objective  : Predict passenger survival using classification models
Pipeline   : Data Cleaning → EDA → Feature Engineering → Modelling → Evaluation
Author     : Hannington (CIT-223-084/2024)
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# Evaluation
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)

# Matplotlib style
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#e6edf3",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#e6edf3",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "monospace",
    "figure.dpi":       110,
})

ACCENT   = "#58a6ff"   # blue
SUCCESS  = "#3fb950"   # green
WARN     = "#f0883e"   # orange
DANGER   = "#f85149"   # red
MUTED    = "#8b949e"   # grey

print("=" * 65)
print("  END-TO-END DATA SCIENCE MINI-PROJECT  |  Titanic Survival")
print("=" * 65)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/6]  Loading dataset …")

df = sns.load_dataset("titanic")

print(f"       Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"       Target : 'survived'  (0 = No, 1 = Yes)")
print("\n       First 5 rows:")
print(df.head().to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DATA CLEANING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/6]  Data Cleaning …")

# 2a. Missing value audit
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_report = pd.DataFrame({"Missing": missing, "Pct %": missing_pct})
missing_report = missing_report[missing_report["Missing"] > 0].sort_values("Pct %", ascending=False)
print("\n       Missing Values:")
print(missing_report.to_string())

# 2b. Drop columns with excessive missingness or redundant info
DROP_COLS = ["deck", "embark_town", "alive", "class", "who", "adult_male", "alone"]
df.drop(columns=DROP_COLS, inplace=True, errors="ignore")
print(f"\n       Dropped columns: {DROP_COLS}")

# 2c. Impute 'age' with median (robust to outliers)
age_median = df["age"].median()
df["age"].fillna(age_median, inplace=True)
print(f"       Imputed 'age' nulls with median = {age_median}")

# 2d. Impute 'embarked' with mode
embarked_mode = df["embarked"].mode()[0]
df["embarked"].fillna(embarked_mode, inplace=True)
print(f"       Imputed 'embarked' nulls with mode = '{embarked_mode}'")

# 2e. Remove duplicates
before = len(df)
df.drop_duplicates(inplace=True)
print(f"       Duplicates removed: {before - len(df)}")

# 2f. Validate target
assert df["survived"].isnull().sum() == 0, "Target column has nulls!"
print(f"\n       Clean dataset shape: {df.shape}")
print(f"       Remaining nulls: {df.isnull().sum().sum()}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  EXPLORATORY DATA ANALYSIS  (EDA)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/6]  Exploratory Data Analysis …")

# Descriptive statistics
print("\n       Descriptive Statistics (numeric):")
print(df.describe().round(2).to_string())

# ── Figure 1 : Overview dashboard ────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Titanic  |  Exploratory Data Analysis", fontsize=15,
             color=ACCENT, fontweight="bold", y=1.01)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# 3a. Survival count
ax0 = fig.add_subplot(gs[0, 0])
counts = df["survived"].value_counts()
bars = ax0.bar(["Perished", "Survived"], counts.values,
               color=[DANGER, SUCCESS], edgecolor="#0d1117", linewidth=0.8)
ax0.bar_label(bars, fmt="%d", color="#e6edf3", fontsize=10)
ax0.set_title("Survival Count", color=ACCENT, fontsize=11)
ax0.set_ylabel("Passengers")

# 3b. Survival by sex
ax1 = fig.add_subplot(gs[0, 1])
surv_sex = df.groupby("sex")["survived"].mean().reset_index()
ax1.bar(surv_sex["sex"], surv_sex["survived"] * 100,
        color=[ACCENT, WARN], edgecolor="#0d1117")
ax1.set_title("Survival Rate by Sex (%)", color=ACCENT, fontsize=11)
ax1.set_ylabel("Survival Rate (%)")
ax1.set_ylim(0, 100)

# 3c. Survival by passenger class
ax2 = fig.add_subplot(gs[0, 2])
surv_pclass = df.groupby("pclass")["survived"].mean() * 100
ax2.bar([f"Class {p}" for p in surv_pclass.index], surv_pclass.values,
        color=[SUCCESS, WARN, DANGER], edgecolor="#0d1117")
ax2.set_title("Survival Rate by Class (%)", color=ACCENT, fontsize=11)
ax2.set_ylabel("Survival Rate (%)")
ax2.set_ylim(0, 100)

# 3d. Age distribution by survival
ax3 = fig.add_subplot(gs[1, 0])
for val, col, lbl in zip([0, 1], [DANGER, SUCCESS], ["Perished", "Survived"]):
    ax3.hist(df[df["survived"] == val]["age"].dropna(),
             bins=25, alpha=0.7, color=col, label=lbl, edgecolor="#0d1117")
ax3.set_title("Age Distribution", color=ACCENT, fontsize=11)
ax3.set_xlabel("Age")
ax3.set_ylabel("Count")
ax3.legend(fontsize=8)

# 3e. Fare distribution (log scale)
ax4 = fig.add_subplot(gs[1, 1])
ax4.hist(df["fare"].dropna(), bins=40, color=ACCENT, edgecolor="#0d1117", alpha=0.85)
ax4.set_title("Fare Distribution", color=ACCENT, fontsize=11)
ax4.set_xlabel("Fare (£)")
ax4.set_ylabel("Count")
ax4.set_yscale("log")

# 3f. Correlation heatmap (numeric only)
ax5 = fig.add_subplot(gs[1, 2])
num_df = df.select_dtypes(include=np.number)
corr = num_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax5, cmap="coolwarm", annot=True,
            fmt=".2f", linewidths=0.5, linecolor="#0d1117",
            annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
ax5.set_title("Correlation Matrix", color=ACCENT, fontsize=11)

plt.savefig("/mnt/user-data/outputs/eda_dashboard.png",
            bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("       EDA dashboard saved → eda_dashboard.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/6]  Feature Engineering …")

# 4a. Encode categorical features
le = LabelEncoder()
df["sex_enc"]      = le.fit_transform(df["sex"])          # male=1, female=0
df["embarked_enc"] = le.fit_transform(df["embarked"])     # C=0, Q=1, S=2

# 4b. Bin age into life stages
df["age_group"] = pd.cut(df["age"],
                          bins=[0, 12, 18, 35, 60, 100],
                          labels=[0, 1, 2, 3, 4])          # child → senior
df["age_group"] = df["age_group"].astype("object").fillna(2).astype(int)

# 4c. Family size feature
df["family_size"] = df["sibsp"] + df["parch"] + 1
df["is_alone"]    = (df["family_size"] == 1).astype(int)

# 4d. Log-transform fare (reduces right-skew)
df["fare_log"] = np.log1p(df["fare"])

print("       New features created: sex_enc, embarked_enc, age_group,")
print("                             family_size, is_alone, fare_log")

# Select final feature set
FEATURES = [
    "pclass", "sex_enc", "age", "age_group",
    "sibsp", "parch", "family_size", "is_alone",
    "fare_log", "embarked_enc"
]
TARGET = "survived"

X = df[FEATURES]
y = df[TARGET]

print(f"\n       Feature matrix shape : {X.shape}")
print(f"       Target class balance  : {dict(y.value_counts())}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MODELLING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/6]  Modelling …")

# Train / test split  (stratified to preserve class ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"       Train size : {len(X_train)}   Test size : {len(X_test)}")

# Scaler shared across models
scaler = StandardScaler()

# ── Define four candidate models ─────────────────────────────────────────────
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     RandomForestClassifier(n_estimators=200, max_depth=8,
                                           random_state=42, n_jobs=-1))
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                               max_depth=4, random_state=42))
    ]),
    "SVM (RBF)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     SVC(kernel="rbf", probability=True, random_state=42))
    ]),
}

# ── Cross-validated training ──────────────────────────────────────────────────
cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n       5-Fold Cross-Validation Results:")
print(f"       {'Model':<25} {'CV Acc (mean±std)':<22} {'Test Acc'}")
print("       " + "─" * 55)

for name, pipe in models.items():
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    results[name] = {
        "pipeline":  pipe,
        "cv_mean":   cv_scores.mean(),
        "cv_std":    cv_scores.std(),
        "test_acc":  accuracy_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_proba),
        "y_pred":    y_pred,
        "y_proba":   y_proba,
        "report":    classification_report(y_test, y_pred, target_names=["Perished","Survived"]),
    }
    print(f"       {name:<25} {cv_scores.mean():.4f} ± {cv_scores.std():.4f}      "
          f"{results[name]['test_acc']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/6]  Evaluation …")

# Pick best model by test accuracy
best_name = max(results, key=lambda k: results[k]["test_acc"])
best      = results[best_name]
print(f"\n       ★  Best Model  : {best_name}")
print(f"          Test Acc    : {best['test_acc']:.4f}")
print(f"          ROC-AUC     : {best['roc_auc']:.4f}")
print(f"\n       Classification Report ({best_name}):")
print(best["report"])

# ── Figure 2 : Evaluation dashboard ──────────────────────────────────────────
fig2, axes = plt.subplots(2, 2, figsize=(14, 10))
fig2.suptitle(f"Model Evaluation  |  Best: {best_name}",
              fontsize=14, color=ACCENT, fontweight="bold")
fig2.patch.set_facecolor("#0d1117")

# 6a. Model comparison bar chart
ax = axes[0, 0]
model_names = list(results.keys())
test_accs   = [results[m]["test_acc"]  for m in model_names]
roc_aucs    = [results[m]["roc_auc"]   for m in model_names]
x = np.arange(len(model_names))
w = 0.35
bars1 = ax.bar(x - w/2, test_accs, width=w, label="Test Accuracy", color=ACCENT,  alpha=0.85)
bars2 = ax.bar(x + w/2, roc_aucs,  width=w, label="ROC-AUC",       color=SUCCESS, alpha=0.85)
ax.bar_label(bars1, fmt="%.3f", fontsize=7, color="#e6edf3", padding=2)
ax.bar_label(bars2, fmt="%.3f", fontsize=7, color="#e6edf3", padding=2)
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" ", "\n") for m in model_names], fontsize=8)
ax.set_ylim(0.5, 1.05)
ax.set_title("Model Comparison", color=ACCENT)
ax.legend(fontsize=8)
ax.set_ylabel("Score")

# 6b. Confusion matrix (best model)
ax = axes[0, 1]
cm = confusion_matrix(y_test, best["y_pred"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=["Perished", "Survived"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix\n{best_name}", color=ACCENT)
ax.set_facecolor("#161b22")

# 6c. ROC curves for all models
ax = axes[1, 0]
palette = [ACCENT, SUCCESS, WARN, DANGER]
for (name, res), col in zip(results.items(), palette):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax.plot(fpr, tpr, color=col, lw=1.8,
            label=f"{name}  (AUC={res['roc_auc']:.3f})")
ax.plot([0,1],[0,1], color=MUTED, linestyle="--", lw=1)
ax.set_title("ROC Curves", color=ACCENT)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=7, loc="lower right")

# 6d. Feature importance (Random Forest)
ax = axes[1, 1]
rf_pipe = results["Random Forest"]["pipeline"]
importances = rf_pipe.named_steps["clf"].feature_importances_
feat_series = pd.Series(importances, index=FEATURES).sort_values(ascending=True)
colors = [ACCENT if v >= feat_series.median() else MUTED for v in feat_series.values]
ax.barh(feat_series.index, feat_series.values, color=colors)
ax.set_title("Feature Importances\n(Random Forest)", color=ACCENT)
ax.set_xlabel("Importance")

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/evaluation_dashboard.png",
            bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("\n       Evaluation dashboard saved → evaluation_dashboard.png")

# ── Cross-validation summary across all models ────────────────────────────────
print("\n       Full CV + Test Summary:")
print(f"       {'Model':<25} {'CV Acc':>8}  {'CV Std':>7}  {'Test Acc':>9}  {'ROC-AUC':>8}")
print("       " + "─" * 65)
for name, res in results.items():
    marker = "  ★" if name == best_name else ""
    print(f"       {name:<25} {res['cv_mean']:>8.4f}  {res['cv_std']:>7.4f}"
          f"  {res['test_acc']:>9.4f}  {res['roc_auc']:>8.4f}{marker}")

print("\n" + "=" * 65)
print("  Pipeline complete.  Two figures saved to outputs/")
print("=" * 65)