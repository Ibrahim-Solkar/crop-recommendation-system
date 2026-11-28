import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# 1. Load dataset
df = pd.read_csv("data/Crop_recommendation.csv")
X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y_raw = df["label"]

# Encode crop names (strings) into integers 0..21 for XGBoost compatibility
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)

# 2. Define the three models
# Note: SVM uses a Pipeline so StandardScaler is fitted ONLY on training folds (no data leakage)
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric="mlogloss",
    ),
    "SVM (RBF Kernel)": Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=10.0, probability=True, random_state=42)),
        ]
    ),
}

# 3. Configure Stratified 5-Fold Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
    "macro_precision": "precision_macro",
    "macro_recall": "recall_macro",
}

results_list = []
print("Running Stratified 5-Fold Cross-Validation...\n")

for name, model in models.items():
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    row = {
        "Model": name,
        "Accuracy": round(scores["test_accuracy"].mean(), 4),
        "Macro-F1": round(scores["test_macro_f1"].mean(), 4),
        "Macro-Precision": round(scores["test_macro_precision"].mean(), 4),
        "Macro-Recall": round(scores["test_macro_recall"].mean(), 4),
        "F1 Std Dev": round(scores["test_macro_f1"].std(), 4),
    }
    results_list.append(row)

results_df = pd.DataFrame(results_list).sort_values(by="Macro-F1", ascending=False)
print("--- Clean Baseline Comparison (5-Fold CV Mean) ---")
print(results_df.to_string(index=False))

# 4. Train the best model on the full dataset and save artifacts for the Web App
os.makedirs("models", exist_ok=True)
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
best_model.fit(X, y)

joblib.dump(best_model, "models/best_crop_model.joblib")
joblib.dump(label_encoder, "models/label_encoder.joblib")
results_df.to_csv("models/baseline_results.csv", index=False)

print(f"\nSaved best model ({best_model_name}) to 'models/best_crop_model.joblib'")
print("Saved label encoder and results table to 'models/'")