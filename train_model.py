"""Train, evaluate, and save three classifiers for the Pima dataset."""
import json, os, time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "pima-indians-diabetes.csv")
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
}

df = pd.read_csv(DATA)
X = df[FEATURES].copy()
X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, np.nan)
y = df["Outcome"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

candidates = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=350, max_depth=8,
            min_samples_split=8, min_samples_leaf=4, class_weight="balanced",
            random_state=42, n_jobs=-1))
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", GradientBoostingClassifier(n_estimators=120,
            learning_rate=0.05, max_depth=2, random_state=42))
    ])
}

results, importance_by_model, timings = {}, {}, {}
for name, pipeline in candidates.items():
    started = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - started
    pred = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    results[name] = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "training_seconds": round(train_seconds, 4)
    }
    timings[name] = round(train_seconds, 4)
    joblib.dump(pipeline, os.path.join(MODEL_DIR, MODEL_FILES[name]))
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        vals = classifier.feature_importances_
    else:
        vals = np.abs(classifier.coef_[0])
    importance_by_model[name] = sorted(
        [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(FEATURES, vals)],
        key=lambda x: x["importance"], reverse=True
    )

best_name = max(results, key=lambda n: results[n]["roc_auc"])
# Keep legacy artifact name for compatibility with earlier project versions.
joblib.dump(joblib.load(os.path.join(MODEL_DIR, MODEL_FILES[best_name])),
            os.path.join(MODEL_DIR, "diabetes_model.joblib"))
metadata = {
    "best_model": best_name, "features": FEATURES, "target": "Outcome",
    "zero_as_missing": ZERO_AS_MISSING, "test_size": 0.20, "random_state": 42,
    "dataset_rows": int(len(df)), "dataset_columns": int(df.shape[1]),
    "model_files": MODEL_FILES, "model_results": results
}
with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)
with open(os.path.join(MODEL_DIR, "feature_importance.json"), "w", encoding="utf-8") as f:
    json.dump(importance_by_model[best_name], f, indent=2)
with open(os.path.join(MODEL_DIR, "feature_importance_by_model.json"), "w", encoding="utf-8") as f:
    json.dump(importance_by_model, f, indent=2)

print("Training complete. Best ROC-AUC:", best_name)
for name, metrics in results.items():
    print(f"{name}: accuracy={metrics['accuracy']:.3f}, precision={metrics['precision']:.3f}, "
          f"recall={metrics['recall']:.3f}, F1={metrics['f1']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}")
