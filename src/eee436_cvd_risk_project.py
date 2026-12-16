# -*- coding: utf-8 -*-
"""EEE436_CVD_risk_project.ipynb
"""

# ============================================================
# 1. Import All Required Libraries & Set Reproducibility Seed
# ============================================================
import os
import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
os.environ["PYTHONHASHSEED"] = str(RANDOM_STATE)

# ============================================================
# 2. Data Integrity Audit, Cleaning & Clinical Transformer
# ============================================================
class ClinicalDomainTransformer(BaseEstimator, TransformerMixin):
  """Applies deterministic domain-range rules (converting impossible clinical

  values to NaN for train-fitted imputation) and adds derived features.
  """

  def fit(self, X, y=None):
    return self

  def transform(self, X):
    X_out = X.copy()

    range_rules = {
        "Age": (18, 100),
        "BMI": (10.0, 70.0),
        "Systolic BP": (70.0, 250.0),
        "Diastolic BP": (40.0, 150.0),
        "Fasting Blood Sugar (mg/dL)": (40.0, 500.0),
        "Estimated LDL (mg/dL)": (0.0, 400.0),
    }
    for col, (low, high) in range_rules.items():
      if col in X_out.columns:
        s = pd.to_numeric(X_out[col], errors="coerce")
        X_out[col] = s.where((s >= low) & (s <= high), np.nan)

    if "Systolic BP" in X_out.columns and "Diastolic BP" in X_out.columns:
      X_out["Pulse_Pressure"] = X_out["Systolic BP"] - X_out["Diastolic BP"]

    if "Age" in X_out.columns and "BMI" in X_out.columns:
      X_out["Age_x_BMI"] = (X_out["Age"] * X_out["BMI"]) / 100.0

    return X_out


dataset_path = "CVD Dataset.csv"
if not os.path.exists(dataset_path):
  raise FileNotFoundError(
      f"Dataset not found at '{dataset_path}'. Place 'CVD Dataset.csv' in the"
      " working directory."
  )

df_raw = pd.read_csv(dataset_path)
dup_count_raw = int(df_raw.duplicated().sum())
missing_by_col = df_raw.isnull().sum()

df_clean = df_raw.dropna().copy()
for col in df_clean.select_dtypes(include="object").columns:
  df_clean[col] = df_clean[col].astype(str).str.strip()

print("\n" + "=" * 60)
print("DATA INTEGRITY AUDIT & CLEANING SUMMARY")
print("=" * 60)
print("Raw shape             :", df_raw.shape)
print("Exact duplicates (raw):", dup_count_raw)
print("Missing values (raw)  :", int(df_raw.isnull().sum().sum()))
print("Cols with missingness :", missing_by_col[missing_by_col > 0].to_dict())
print("Cleaned shape         :", df_clean.shape)
print("Missing values (clean):", int(df_clean.isnull().sum().sum()))

if "CVD Risk Level" in df_clean.columns:
  class_counts = df_clean["CVD Risk Level"].value_counts()
  class_pcts = (df_clean["CVD Risk Level"].value_counts(normalize=True) * 100).round(2)
  print("\nTarget Class Distribution (Cleaned Data):")
  for lbl in class_counts.index:
    print(f"  {lbl:<14}: {class_counts[lbl]:>4} rows ({class_pcts[lbl]:>5.2f}%)")

# ============================================================
# 3. Define Independent (X) and Dependent (y) Variables
# ============================================================
target_col = "CVD Risk Level"
drop_cols = [
    target_col,
    "CVD Risk Score",
    "Blood Pressure (mmHg)",
    "Height (m)",
]
drop_cols = [c for c in drop_cols if c in df_clean.columns]

X_base = df_clean.drop(columns=drop_cols).copy()
y_raw = df_clean[target_col].copy()

label_encoder = LabelEncoder()
y = pd.Series(label_encoder.fit_transform(y_raw), index=df_clean.index)
class_names = label_encoder.classes_.tolist()

print("\n" + "=" * 60)
print("INDEPENDENT & DEPENDENT VARIABLE DEFINITIONS")
print("=" * 60)
print("Excluded columns           :", drop_cols)
print("Raw Features (X_base) shape:", X_base.shape)
print("Target (y) shape           :", y.shape)
print(
    "Label mapping              :",
    dict(zip(class_names, range(len(class_names)))),
)

# ============================================================
# 4. Stratified Train-Test Split & Train-Only Preprocessor Setup
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_base, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

# Infer column types from X_train only (never X_test or full X_base)
X_train_preview = ClinicalDomainTransformer().fit_transform(X_train)
num_cols = X_train_preview.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()
cat_cols = X_train_preview.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "onehot",
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    ),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ],
    remainder="drop",
)

print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT & PREPROCESSOR SUMMARY")
print("=" * 60)
print("Training samples       :", len(X_train))
print("Testing samples        :", len(X_test))
print(
    "Train/Test index overlap:",
    len(set(X_train.index).intersection(set(X_test.index))),
)
print("Numeric features (train):", len(num_cols), "->", num_cols)
print("Categor features (train):", len(cat_cols), "->", cat_cols)

# ============================================================
# 5. Create and Train the Naive Bayes (GaussianNB) Baseline Model
# ============================================================
nb_model = Pipeline([
    ("domain", ClinicalDomainTransformer()),
    ("prep", preprocessor),
    ("clf", GaussianNB()),
])
nb_model.fit(X_train, y_train)


# ============================================================
# 6. Extract Naive Bayes Model Parameters
# ============================================================
feature_names = nb_model.named_steps["prep"].get_feature_names_out()
nb_clf = nb_model.named_steps["clf"]

print("\n" + "=" * 60)
print("NAIVE BAYES (GAUSSIAN NB) MODEL PARAMETERS")
print("=" * 60)
print("Classes          :", nb_clf.classes_)
print("Class priors     :", np.round(nb_clf.class_prior_, 4))
print("Theta shape      :", nb_clf.theta_.shape)
print("Variance shape   :", nb_clf.var_.shape)

# ============================================================
# 7. Create and Train the Random Forest Model
# ============================================================
rf_model = Pipeline([
    ("domain", ClinicalDomainTransformer()),
    ("prep", preprocessor),
    (
        "clf",
        RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
        ),
    ),
])
rf_model.fit(X_train, y_train)


# ============================================================
# 8. Extract Random Forest Model Parameters
# ============================================================
rf_clf = rf_model.named_steps["clf"]
rf_importances = rf_clf.feature_importances_

print("\n" + "=" * 60)
print("RANDOM FOREST MODEL PARAMETERS")
print("=" * 60)
print("Number of trees   :", rf_clf.n_estimators)
print("Max depth         :", rf_clf.max_depth)
top_rf_idx = np.argsort(rf_importances)[::-1][:5]
for idx in top_rf_idx:
  print(f"  {feature_names[idx]:<42} importance: {rf_importances[idx]:.4f}")

# ============================================================
# 9. Create and Train the XGBoost Model
# ============================================================
xgb_model = Pipeline([
    ("domain", ClinicalDomainTransformer()),
    ("prep", preprocessor),
    (
        "clf",
        XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.5,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
        ),
    ),
])
xgb_model.fit(X_train, y_train)


# ============================================================
# 10. Extract XGBoost Model Parameters
# ============================================================
xgb_clf = xgb_model.named_steps["clf"]
xgb_importances = xgb_clf.feature_importances_

print("\n" + "=" * 60)
print("XGBOOST MODEL PARAMETERS")
print("=" * 60)
print("Number of trees   :", xgb_clf.n_estimators)
print("Max depth         :", xgb_clf.max_depth)
print("Learning rate     :", xgb_clf.learning_rate)
top_xgb_idx = np.argsort(xgb_importances)[::-1][:5]
for idx in top_xgb_idx:
  print(f"  {feature_names[idx]:<42} importance: {xgb_importances[idx]:.4f}")

# ============================================================
# 11. 5-Fold Stratified Cross-Validation Across All Models
# ============================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
}

cv_models = {
    "Baseline (Naive Bayes)": nb_model,
    "Complex (Random Forest)": rf_model,
    "Complex (XGBoost)": xgb_model,
}

cv_rows = []
for name, pipe in cv_models.items():
  scores = cross_validate(pipe, X_base, y, cv=cv, scoring=scoring, n_jobs=-1)
  cv_rows.append({
      "Model": name,
      "5-Fold Acc Mean": round(scores["test_accuracy"].mean(), 4),
      "5-Fold Acc Std": round(scores["test_accuracy"].std(), 4),
      "5-Fold Bal Acc": round(scores["test_balanced_accuracy"].mean(), 4),
      "5-Fold Macro F1": round(scores["test_f1_macro"].mean(), 4),
      "5-Fold Macro Prec": round(scores["test_precision_macro"].mean(), 4),
      "5-Fold Macro Rec": round(scores["test_recall_macro"].mean(), 4),
  })

cv_comparison_df = pd.DataFrame(cv_rows)
print("\n" + "=" * 60)
print("5-FOLD CV COMPARISON: NAIVE BAYES VS. COMPLEX MODELS")
print("=" * 60)
display(cv_comparison_df)

# ============================================================
# 12. Hyperparameter Optimization (Train CV Only)
# ============================================================
tuning_metric = "f1_macro"

rf_param_grid = {
    "clf__n_estimators": [150, 300],
    "clf__max_depth": [5, 10, None],
    "clf__min_samples_split": [2, 5, 10],
    "clf__class_weight": [None, "balanced_subsample"],
}

rf_grid_search = GridSearchCV(
    estimator=Pipeline([
        ("domain", ClinicalDomainTransformer()),
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE)),
    ]),
    param_grid=rf_param_grid,
    cv=cv,
    scoring=tuning_metric,
    n_jobs=-1,
    refit=True,
)
rf_grid_search.fit(X_train, y_train)
best_rf_model = rf_grid_search.best_estimator_

xgb_param_dist = {
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth": [3, 4, 6],
    "clf__learning_rate": [0.02, 0.05, 0.1],
    "clf__subsample": [0.7, 0.85, 1.0],
    "clf__colsample_bytree": [0.7, 0.85, 1.0],
    "clf__min_child_weight": [1, 3, 5],
}

xgb_random_search = RandomizedSearchCV(
    estimator=Pipeline([
        ("domain", ClinicalDomainTransformer()),
        ("prep", preprocessor),
        (
            "clf",
            XGBClassifier(eval_metric="mlogloss", random_state=RANDOM_STATE),
        ),
    ]),
    param_distributions=xgb_param_dist,
    n_iter=15,
    cv=cv,
    scoring=tuning_metric,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    refit=True,
)
xgb_random_search.fit(X_train, y_train)
best_xgb_model = xgb_random_search.best_estimator_

print("\n" + "=" * 60)
print("HYPERPARAMETER OPTIMIZATION SUMMARY (TRAIN CV ONLY)")
print("=" * 60)
print("Scoring Metric  :", tuning_metric)
print("RF Search Grid  :", rf_param_grid)
print("RF Best Params  :", rf_grid_search.best_params_)
print(f"RF Best CV F1   : {rf_grid_search.best_score_:.4f}")
print("XGB Search Dist :", xgb_param_dist)
print("XGB Best Params :", xgb_random_search.best_params_)
print(f"XGB Best CV F1  : {xgb_random_search.best_score_:.4f}")

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from sklearn.inspection import permutation_importance

# ============================================================
# 13. All Performance Metrics, Model Selection, Plots & Outputs
# ============================================================
# Resolve repo root cleanly whether run from repo root, notebooks/, or src/
cwd = Path.cwd().resolve()
if (cwd / "requirements.txt").exists() or (cwd / "data").exists():
    repo_root = cwd
elif cwd.name in {"notebooks", "src"} and (
    (cwd.parent / "requirements.txt").exists() or (cwd.parent / "data").exists()
):
    repo_root = cwd.parent
else:
    repo_root = cwd

outputs_dir = repo_root / "outputs"
outputs_dir.mkdir(parents=True, exist_ok=True)


def _slugify(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


summary_lines = []


def _log(line: str = "") -> None:
    print(line)
    summary_lines.append(line)


_log("\n" + "=" * 60)
_log("VALIDATION DESIGN SUMMARY (SECTION 4.6)")
_log("=" * 60)
_log("Approach : Stratified 80/20 Train-Test Split + 5-Fold Stratified CV")
_log("Note     : No patient/subject ID column present; rows treated as IID.")

all_eval_models = {
    "Baseline (Naive Bayes)": nb_model,
    "Complex (Random Forest - Untuned)": rf_model,
    "Complex (Random Forest - Tuned)": best_rf_model,
    "Complex (XGBoost - Untuned)": xgb_model,
    "Complex (XGBoost - Tuned)": best_xgb_model,
}

y_test_true_str = label_encoder.inverse_transform(y_test)
all_metrics_rows = []
per_class_records = []

_log("\n" + "=" * 60)
_log("1 & 2. DETAILED TEST PERFORMANCE & CONFUSION MATRICES")
_log("=" * 60)

for model_label, fitted_pipe in all_eval_models.items():
    y_test_pred = fitted_pipe.predict(X_test)
    y_test_pred_str = label_encoder.inverse_transform(y_test_pred)

    acc = accuracy_score(y_test, y_test_pred)
    bal_acc = balanced_accuracy_score(y_test, y_test_pred)

    prec_macro = precision_score(
        y_test, y_test_pred, average="macro", zero_division=0
    )
    rec_macro = recall_score(
        y_test, y_test_pred, average="macro", zero_division=0
    )
    f1_macro = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
    f2_macro = fbeta_score(
        y_test, y_test_pred, beta=2, average="macro", zero_division=0
    )

    prec_weighted = precision_score(
        y_test, y_test_pred, average="weighted", zero_division=0
    )
    rec_weighted = recall_score(
        y_test, y_test_pred, average="weighted", zero_division=0
    )
    f1_weighted = f1_score(
        y_test, y_test_pred, average="weighted", zero_division=0
    )
    f2_weighted = fbeta_score(
        y_test, y_test_pred, beta=2, average="weighted", zero_division=0
    )

    roc_auc_macro_ovr = np.nan
    if hasattr(fitted_pipe, "predict_proba"):
        y_proba = fitted_pipe.predict_proba(X_test)
        try:
            roc_auc_macro_ovr = roc_auc_score(
                y_test, y_proba, multi_class="ovr", average="macro"
            )
        except ValueError:
            roc_auc_macro_ovr = np.nan

    all_metrics_rows.append({
        "Model": model_label,
        "Accuracy": round(acc, 4),
        "Balanced Acc": round(bal_acc, 4),
        "Macro Prec": round(prec_macro, 4),
        "Macro Rec": round(rec_macro, 4),
        "Macro F1": round(f1_macro, 4),
        "Macro F2": round(f2_macro, 4),
        "Weighted Prec": round(prec_weighted, 4),
        "Weighted Rec": round(rec_weighted, 4),
        "Weighted F1": round(f1_weighted, 4),
        "Weighted F2": round(f2_weighted, 4),
        "ROC-AUC (OvR Macro)": (
            round(float(roc_auc_macro_ovr), 4)
            if pd.notna(roc_auc_macro_ovr)
            else None
        ),
    })

    cls_report_dict = classification_report(
        y_test_true_str,
        y_test_pred_str,
        labels=class_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    # Compute per-class F2 explicitly
    f2_per_class = fbeta_score(
        y_test_true_str,
        y_test_pred_str,
        beta=2,
        labels=class_names,
        average=None,
        zero_division=0,
    )
    for idx, lbl in enumerate(class_names):
        per_class_records.append({
            "Model": model_label,
            "Class": lbl,
            "Precision": round(cls_report_dict[lbl]["precision"], 4),
            "Recall": round(cls_report_dict[lbl]["recall"], 4),
            "F1-Score": round(cls_report_dict[lbl]["f1-score"], 4),
            "F2-Score": round(float(f2_per_class[idx]), 4),
            "Support": int(cls_report_dict[lbl]["support"]),
        })

    _log("\n" + "-" * 60)
    _log(f"MODEL: {model_label}")
    _log("-" * 60)
    _log(f"Accuracy          : {acc:.4f}")
    _log(f"Balanced Accuracy : {bal_acc:.4f}")
    _log(f"Macro Precision   : {prec_macro:.4f}")
    _log(f"Macro Recall      : {rec_macro:.4f}")
    _log(f"Macro F1-Score    : {f1_macro:.4f}")
    _log(f"Macro F2-Score    : {f2_macro:.4f}")
    _log(f"Weighted Precision: {prec_weighted:.4f}")
    _log(f"Weighted Recall   : {rec_weighted:.4f}")
    _log(f"Weighted F1-Score : {f1_weighted:.4f}")
    _log(f"Weighted F2-Score : {f2_weighted:.4f}")
    if pd.notna(roc_auc_macro_ovr):
        _log(f"ROC-AUC (OvR)     : {roc_auc_macro_ovr:.4f}")
    _log("\nPer-Class Classification Report:")
    report_text = classification_report(
        y_test_true_str,
        y_test_pred_str,
        labels=class_names,
        digits=4,
        zero_division=0,
    )
    _log(report_text)

    # 1. Confusion Matrix (CSV + PNG)
    cm_model = confusion_matrix(y_test, y_test_pred)
    cm_df = pd.DataFrame(cm_model, index=class_names, columns=class_names)
    _log("Confusion Matrix (rows = True, cols = Pred):")
    _log(cm_df.to_string())

    cm_csv_path = outputs_dir / f"cm_{_slugify(model_label)}.csv"
    cm_df.to_csv(cm_csv_path)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm_model, display_labels=class_names
    )
    disp.plot(cmap="Blues")
    plt.title(f"Test Confusion Matrix - {model_label}")
    plt.tight_layout()
    cm_png_path = outputs_dir / f"cm_{_slugify(model_label)}.png"
    plt.savefig(cm_png_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

# 2. Model Performance Comparison Table & CSV
metrics_summary_df = pd.DataFrame(all_metrics_rows)
per_class_df = pd.DataFrame(per_class_records)
metrics_summary_df.to_csv(
    outputs_dir / "all_models_test_metrics.csv", index=False
)
per_class_df.to_csv(outputs_dir / "per_class_test_metrics.csv", index=False)

_log("\n" + "=" * 60)
_log("ALL MODELS TEST METRICS COMPARISON TABLE")
_log("=" * 60)
_log(metrics_summary_df.to_string(index=False))
display(metrics_summary_df)

# Select best model by Macro F1 (tie-break: Balanced Acc, Accuracy)
best_metric_row = max(
    all_metrics_rows,
    key=lambda r: (r["Macro F1"], r["Balanced Acc"], r["Accuracy"]),
)
final_model_name = best_metric_row["Model"]
final_model = all_eval_models[final_model_name]

y_test_final_pred = final_model.predict(X_test)
y_test_base_pred = nb_model.predict(X_test)

# 3. Classification Plot (Precision, Recall, F1, F2 across models & classes)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

macro_plot_df = metrics_summary_df.melt(
    id_vars="Model",
    value_vars=["Macro Prec", "Macro Rec", "Macro F1", "Macro F2"],
    var_name="Metric",
    value_name="Score",
)
sns.barplot(data=macro_plot_df, x="Model", y="Score", hue="Metric", ax=axes[0])
axes[0].set_title("Macro Precision, Recall, F1 & F2 by Model")
axes[0].set_ylim(0, 1.05)
axes[0].tick_params(axis="x", rotation=20)
axes[0].legend(loc="upper right")

final_cls_df = per_class_df[per_class_df["Model"] == final_model_name].melt(
    id_vars="Class",
    value_vars=["Precision", "Recall", "F1-Score", "F2-Score"],
    var_name="Metric",
    value_name="Score",
)
sns.barplot(data=final_cls_df, x="Class", y="Score", hue="Metric", ax=axes[1])
axes[1].set_title(f"Per-Class Precision, Recall, F1 & F2 ({final_model_name})")
axes[1].set_ylim(0, 1.05)
axes[1].legend(loc="upper right")

plt.tight_layout()
cls_plot_path = outputs_dir / "classification_metrics_prf2_plot.png"
plt.savefig(cls_plot_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# Binary diagnostic check: HIGH vs. Non-HIGH
binary_acc = None
if "HIGH" in class_names:
    high_idx = class_names.index("HIGH")
    y_bin_true = (y_test == high_idx).astype(int)
    y_bin_pred = (y_test_final_pred == high_idx).astype(int)
    binary_acc = round(float(accuracy_score(y_bin_true, y_bin_pred)), 4)
    _log("\n" + "=" * 60)
    _log("BINARY DIAGNOSTIC CHECK (HIGH RISK VS. NON-HIGH RISK)")
    _log("=" * 60)
    _log(f"Binary (HIGH vs Rest) Test Accuracy : {binary_acc:.4f}")

_log("\n" + "=" * 60)
_log("FINAL SELECTED MODEL VS. BASELINE (NAIVE BAYES)")
_log("=" * 60)
_log("Selection Rule       : Highest Macro F1 (tie-break: Bal Acc, Acc)")
_log(f"Final Selected Model : {final_model_name}")
_log(
    "Baseline (Naive Bayes)-> Acc:"
    f" {accuracy_score(y_test, y_test_base_pred):.4f} | Bal Acc:"
    f" {balanced_accuracy_score(y_test, y_test_base_pred):.4f} | Macro F1:"
    f" {f1_score(y_test, y_test_base_pred, average='macro'):.4f} | Weighted F1:"
    f" {f1_score(y_test, y_test_base_pred, average='weighted'):.4f}"
)
_log(
    "Final Selected Model  -> Acc:"
    f" {accuracy_score(y_test, y_test_final_pred):.4f} | Bal Acc:"
    f" {balanced_accuracy_score(y_test, y_test_final_pred):.4f} | Macro F1:"
    f" {f1_score(y_test, y_test_final_pred, average='macro'):.4f} | Weighted F1:"
    f" {f1_score(y_test, y_test_final_pred, average='weighted'):.4f}"
)

# 4. Feature Importance Table, CSV & Plot (Permutation Importance on Train Set)
perm_res = permutation_importance(
    final_model,
    X_train,
    y_train,
    n_repeats=10,
    random_state=RANDOM_STATE,
    scoring="f1_macro",
    n_jobs=-1,
)
perm_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance Mean": perm_res.importances_mean,
    "Importance Std": perm_res.importances_std,
}).sort_values("Importance Mean", ascending=False)

perm_df.round(4).to_csv(
    outputs_dir / "final_model_permutation_importance.csv", index=False
)

_log("\n" + "=" * 60)
_log(f"4. TOP FEATURE DRIVERS (TRAIN PERMUTATION F1_MACRO): {final_model_name}")
_log("=" * 60)
_log(perm_df.head(10).round(4).to_string(index=False))
display(perm_df.head(10).round(4))
_log("Note: Feature importance reflects predictive association, not causation.")

top_perm = perm_df.head(10).iloc[::-1]
plt.figure(figsize=(9, 5.5))
plt.barh(
    top_perm["Feature"],
    top_perm["Importance Mean"],
    xerr=top_perm["Importance Std"],
    color="steelblue",
    alpha=0.9,
)
plt.xlabel("Mean Decrease in Macro F1 (Train Permutation)")
plt.title(f"Top 10 Permutation Feature Importances — {final_model_name}")
plt.tight_layout()
fi_png_path = outputs_dir / "final_model_feature_importance.png"
plt.savefig(fi_png_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 5. Cross-Validation Performance Plot (5-Fold Stratified CV on X_train, y_train)
cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_plot_rows = []
for model_label, fitted_pipe in all_eval_models.items():
    cv_out = cross_validate(
        fitted_pipe,
        X_train,
        y_train,
        cv=cv_splitter,
        scoring={
            "acc": "accuracy",
            "bal_acc": "balanced_accuracy",
            "f1_macro": "f1_macro",
        },
        n_jobs=-1,
    )
    for metric_key, metric_title in [
        ("f1_macro", "5-Fold CV Macro F1"),
        ("bal_acc", "5-Fold CV Balanced Acc"),
        ("acc", "5-Fold CV Accuracy"),
    ]:
        cv_plot_rows.append({
            "Model": model_label,
            "Metric": metric_title,
            "Mean": float(cv_out[f"test_{metric_key}"].mean()),
            "Std": float(cv_out[f"test_{metric_key}"].std()),
        })

cv_plot_df = pd.DataFrame(cv_plot_rows)
cv_plot_df.round(4).to_csv(
    outputs_dir / "cv_performance_summary.csv", index=False
)

fig, ax = plt.subplots(figsize=(10, 5.5))
metrics_order = ["5-Fold CV Macro F1", "5-Fold CV Balanced Acc", "5-Fold CV Accuracy"]
models_order = list(all_eval_models.keys())
x = np.arange(len(models_order))
width = 0.25

for idx, m_title in enumerate(metrics_order):
    sub = cv_plot_df[cv_plot_df["Metric"] == m_title].set_index("Model").loc[models_order]
    ax.bar(
        x + (idx - 1) * width,
        sub["Mean"],
        width,
        yerr=sub["Std"],
        capsize=4,
        label=m_title,
    )

ax.set_xticks(x)
ax.set_xticklabels(models_order, rotation=20, ha="right")
ax.set_ylabel("Score (Mean ± SD across 5 Folds)")
ax.set_ylim(0, 0.95)
ax.set_title("5-Fold Stratified Cross-Validation Performance (Training Set)")
ax.legend()
plt.tight_layout()
cv_png_path = outputs_dir / "cv_performance_plot.png"
plt.savefig(cv_png_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 6. ROC Curve Plot (Multi-Class One-vs-Rest on Held-Out Test Set)
n_classes = len(class_names)
y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Left panel: OvR ROC curves for the final selected model across each class
if hasattr(final_model, "predict_proba"):
    y_final_proba = final_model.predict_proba(X_test)
    for c_idx, c_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_test_bin[:, c_idx], y_final_proba[:, c_idx])
        roc_val = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, lw=2, label=f"{c_name} (AUC = {roc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title(f"OvR ROC Curves by Class ({final_model_name})")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
else:
    axes[0].text(0.5, 0.5, "predict_proba not available", ha="center", va="center")
    axes[0].set_axis_off()

# Right panel: Macro-average OvR ROC curve comparing all models with predict_proba
has_any_proba = False
for model_label, fitted_pipe in all_eval_models.items():
    if hasattr(fitted_pipe, "predict_proba"):
        y_p = fitted_pipe.predict_proba(X_test)
        all_fpr = np.unique(
            np.concatenate([
                roc_curve(y_test_bin[:, c], y_p[:, c])[0]
                for c in range(n_classes)
            ])
        )
        mean_tpr = np.zeros_like(all_fpr)
        for c in range(n_classes):
            fpr_c, tpr_c, _ = roc_curve(y_test_bin[:, c], y_p[:, c])
            mean_tpr += np.interp(all_fpr, fpr_c, tpr_c)
        mean_tpr /= n_classes
        macro_auc = auc(all_fpr, mean_tpr)
        axes[1].plot(
            all_fpr, mean_tpr, lw=2, label=f"{model_label} (Macro AUC = {macro_auc:.3f})"
        )
        has_any_proba = True

if has_any_proba:
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title("Macro-Average OvR ROC Curves Across Models")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8)
else:
    axes[1].text(0.5, 0.5, "predict_proba not available", ha="center", va="center")
    axes[1].set_axis_off()

plt.tight_layout()
roc_png_path = outputs_dir / "roc_curves_ovr.png"
plt.savefig(roc_png_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 7. Histogram Plot (Numeric Features by Risk Tier on Cleaned Dataset)
eda_df = df_clean.copy()
if "Systolic BP" in eda_df.columns and "Diastolic BP" in eda_df.columns:
    sbp_num = pd.to_numeric(eda_df["Systolic BP"], errors="coerce")
    dbp_num = pd.to_numeric(eda_df["Diastolic BP"], errors="coerce")
    eda_df["Pulse_Pressure"] = sbp_num - dbp_num
if "Age" in eda_df.columns and "BMI" in eda_df.columns:
    age_num = pd.to_numeric(eda_df["Age"], errors="coerce")
    bmi_num = pd.to_numeric(eda_df["BMI"], errors="coerce")
    eda_df["Age_x_BMI"] = (age_num * bmi_num) / 100.0

preferred_hist_cols = [
    "Age",
    "BMI",
    "Systolic BP",
    "Diastolic BP",
    "Fasting Blood Sugar (mg/dL)",
    "Estimated LDL (mg/dL)",
    "Total Cholesterol (mg/dL)",
    "HDL (mg/dL)",
    "Pulse_Pressure",
    "Age_x_BMI",
]
hist_cols = [c for c in preferred_hist_cols if c in eda_df.columns][:6]

if hist_cols and target_col in eda_df.columns:
    n_cols_grid = 3
    n_rows_grid = int(np.ceil(len(hist_cols) / n_cols_grid))
    fig, axes_h = plt.subplots(
        n_rows_grid, n_cols_grid, figsize=(15, 4.2 * n_rows_grid)
    )
    axes_h_flat = np.atleast_1d(axes_h).flatten()
    for idx_h, col_h in enumerate(hist_cols):
        vals = pd.to_numeric(eda_df[col_h], errors="coerce")
        plot_tmp = pd.DataFrame({"val": vals, "risk": eda_df[target_col]}).dropna()
        sns.histplot(
            data=plot_tmp,
            x="val",
            hue="risk",
            bins=25,
            kde=True,
            element="step",
            ax=axes_h_flat[idx_h],
        )
        axes_h_flat[idx_h].set_title(f"Distribution of {col_h}")
        axes_h_flat[idx_h].set_xlabel(col_h)
    for j_h in range(len(hist_cols), len(axes_h_flat)):
        axes_h_flat[j_h].axis("off")
    plt.suptitle(
        "Histograms of Key Clinical & Engineered Features by CVD Risk Level",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    hist_png_path = outputs_dir / "feature_histograms_by_risk.png"
    plt.savefig(hist_png_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

# 8. Correlation Heatmap (Numeric Features on Cleaned Dataset)
numeric_eda_df = eda_df.select_dtypes(include=[np.number])
if numeric_eda_df.shape[1] >= 2:
    corr_matrix = numeric_eda_df.corr()
    corr_matrix.round(4).to_csv(
        outputs_dir / "numeric_feature_correlation_matrix.csv"
    )
    plt.figure(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 8},
    )
    plt.title("Correlation Heatmap of Numeric Clinical & Engineered Features")
    plt.tight_layout()
    corr_png_path = outputs_dir / "correlation_heatmap.png"
    plt.savefig(corr_png_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

# Error analysis on held-out test set
cm_final = confusion_matrix(y_test, y_test_final_pred)
error_pairs = []
error_records = []
for i, true_lbl in enumerate(class_names):
    for j, pred_lbl in enumerate(class_names):
        if i != j and cm_final[i, j] > 0:
            error_pairs.append((int(cm_final[i, j]), true_lbl, pred_lbl))
            error_records.append({
                "True Label": true_lbl,
                "Predicted Label": pred_lbl,
                "Error Count": int(cm_final[i, j]),
            })

error_pairs.sort(reverse=True)
pd.DataFrame(error_records).to_csv(
    outputs_dir / "final_model_error_pairs.csv", index=False
)

_log("\n" + "=" * 60)
_log(f"TEST-SET ERROR ANALYSIS: {final_model_name}")
_log("=" * 60)
total_errors = int(cm_final.sum() - np.trace(cm_final))
total_correct = int(np.trace(cm_final))
_log(f"Total test errors : {total_errors} / {len(y_test)}")
_log(f"Total correct     : {total_correct} / {len(y_test)}")
for err_cnt, t_lbl, p_lbl in error_pairs:
    _log(f"  True '{t_lbl:<12}' predicted as '{p_lbl:<12}': {err_cnt} cases")

# Save full text summary and structured JSON artifact to outputs/
(outputs_dir / "section13_results_summary.txt").write_text(
    "\n".join(summary_lines), encoding="utf-8"
)
(outputs_dir / "section13_results_summary.json").write_text(
    json.dumps(
        {
            "final_selected_model": final_model_name,
            "binary_high_vs_rest_accuracy": binary_acc,
            "total_test_samples": int(len(y_test)),
            "total_correct": total_correct,
            "total_errors": total_errors,
            "error_pairs": error_records,
        },
        indent=2,
    ),
    encoding="utf-8",
)

print(f"\nSaved all Section 13 outputs to: {outputs_dir}")

