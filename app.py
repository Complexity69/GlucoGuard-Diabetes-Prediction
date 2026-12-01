from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import joblib, json, io, os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
MODEL_DIR = os.path.join(BASE_DIR, "models")
META_PATH = os.path.join(MODEL_DIR, "model_metadata.json")
with open(META_PATH, encoding="utf-8") as f:
    metadata = json.load(f)
FEATURES = metadata["features"]
MODEL_FILES = metadata.get("model_files", {})
MODEL_ALIASES = {
    "logistic": "Logistic Regression", "logistic regression": "Logistic Regression",
    "random": "Random Forest", "random forest": "Random Forest",
    "gradient": "Gradient Boosting", "gradient boosting": "Gradient Boosting",
}
models = {}
for name, filename in MODEL_FILES.items():
    path = os.path.join(MODEL_DIR, filename)
    if os.path.exists(path):
        models[name] = joblib.load(path)
# Backward-compatible fallback for an older single-model installation.
if not models:
    legacy = joblib.load(os.path.join(MODEL_DIR, "diabetes_model.joblib"))
    models[metadata.get("best_model", "Random Forest")] = legacy
feature_importance_by_model = {}
importance_path = os.path.join(MODEL_DIR, "feature_importance_by_model.json")
if os.path.exists(importance_path):
    with open(importance_path, encoding="utf-8") as f:
        feature_importance_by_model = json.load(f)
elif os.path.exists(os.path.join(MODEL_DIR, "feature_importance.json")):
    with open(os.path.join(MODEL_DIR, "feature_importance.json"), encoding="utf-8") as f:
        feature_importance_by_model[metadata.get("best_model", "Random Forest")] = json.load(f)

prediction_history = []

def resolve_model(value):
    key = str(value or metadata.get("best_model", "Random Forest")).strip().lower()
    name = MODEL_ALIASES.get(key, value if value in models else None)
    if name not in models:
        raise ValueError("Choose Logistic Regression, Random Forest, or Gradient Boosting.")
    return name, models[name]

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/metrics")
def metrics():
    return jsonify({
        "best_model": metadata["best_model"],
        "results": metadata["model_results"],
        "feature_importance": feature_importance_by_model,
        "dataset_rows": metadata["dataset_rows"],
        "models": list(models.keys())
    })

def validate_payload(payload):
    values, errors = {}, []
    ranges = {"Pregnancies": (0, 20), "Glucose": (0, 300), "BloodPressure": (0, 200),
              "SkinThickness": (0, 100), "Insulin": (0, 1000), "BMI": (0, 80),
              "DiabetesPedigreeFunction": (0, 3), "Age": (1, 120)}
    for feature in FEATURES:
        try:
            value = float(payload.get(feature))
            if not np.isfinite(value): raise ValueError()
            values[feature] = value
            low, high = ranges[feature]
            if not low <= value <= high:
                errors.append(f"{feature} must be between {low} and {high}.")
        except (TypeError, ValueError):
            errors.append(f"{feature} must be a valid number.")
    return values, errors

def run_prediction(values, model_name):
    selected_name, selected_model = resolve_model(model_name)
    frame = pd.DataFrame([values], columns=FEATURES)
    probability = float(selected_model.predict_proba(frame)[0, 1])
    prediction = int(probability >= 0.5)
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prediction": prediction,
        "label": "Positive class predicted" if prediction else "Negative class predicted",
        "probability": round(probability * 100, 1),
        "model": selected_name
    }
    prediction_history.insert(0, record)
    del prediction_history[50:]
    return record

@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    values, errors = validate_payload(payload)
    if errors:
        return jsonify({"error": "Please correct the highlighted inputs.", "details": errors}), 400
    try:
        record = run_prediction(values, payload.get("model"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({**record, "disclaimer": "Educational estimate only — not a medical diagnosis."})

@app.get("/api/history")
def history():
    return jsonify(prediction_history)

@app.delete("/api/history")
def clear_history():
    prediction_history.clear()
    return jsonify({"message": "Prediction history cleared."})

@app.post("/api/batch")
def batch_predict():
    if "file" not in request.files or not request.files["file"].filename:
        return jsonify({"error": "Choose a CSV file first."}), 400
    try:
        frame = pd.read_csv(request.files["file"])
    except Exception:
        return jsonify({"error": "Could not read the CSV file."}), 400
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        return jsonify({"error": "CSV is missing required columns: " + ", ".join(missing)}), 400
    if frame.empty: return jsonify({"error": "The CSV has no data rows."}), 400
    if len(frame) > 1000: return jsonify({"error": "Maximum batch size is 1,000 rows."}), 400
    try:
        inputs = frame[FEATURES].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(inputs.to_numpy(dtype=float)).all(): raise ValueError()
        selected_name, selected_model = resolve_model(request.form.get("model"))
        predictions = selected_model.predict(inputs)
        probabilities = selected_model.predict_proba(inputs)[:, 1]
    except ValueError as exc:
        return jsonify({"error": str(exc) or "All feature columns must contain valid numeric values."}), 400
    output = frame.copy()
    output["SelectedModel"] = selected_name
    output["PredictedOutcome"] = predictions.astype(int)
    output["PositiveProbabilityPercent"] = (probabilities * 100).round(1)
    stream = io.StringIO()
    output.to_csv(stream, index=False)
    mem = io.BytesIO(stream.getvalue().encode("utf-8-sig"))
    mem.seek(0)
    safe_name = selected_name.lower().replace(" ", "_")
    return send_file(mem, mimetype="text/csv", as_attachment=True,
                     download_name=f"diabetes_predictions_{safe_name}.csv")

@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File is too large. Maximum upload size is 5 MB."}), 413

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
