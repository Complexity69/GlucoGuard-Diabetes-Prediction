# GlucoGuard 2.0 — Diabetes Classification Explorer

A full-stack educational machine-learning project using the Pima Indians Diabetes dataset. It includes three selectable classifiers, a model comparison lab, single-record prediction, CSV batch prediction, feature-importance charts, and session-based prediction history.

> **Educational project only.** Predictions are dataset classifications, not a medical diagnosis or clinical decision tool.

## Features
- Select **Logistic Regression**, **Random Forest**, or **Gradient Boosting** for each prediction.
- The selected model is genuinely used by the Flask API; the chosen model is shown with each result and in history.
- Compare all models using accuracy, precision, recall, F1, ROC-AUC, training time, and confusion matrices.
- View per-model feature-importance charts (absolute coefficients for Logistic Regression; native feature importance for tree ensembles).
- Upload a CSV (up to 1,000 rows / 5 MB) and choose which classifier processes the batch.
- Download a results CSV containing `SelectedModel`, `PredictedOutcome`, and `PositiveProbabilityPercent`.
- Responsive glass-inspired UI with gradient background, translucent panels, and animated hover states.

## Stack
Python, Flask, pandas, NumPy, scikit-learn, joblib, HTML, CSS, JavaScript, Chart.js.

## Project layout
```text
glucoguard_diabetes_project/
├── app.py
├── train_model.py
├── requirements.txt
├── data/pima-indians-diabetes.csv
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   ├── diabetes_model.joblib          # compatibility copy of best ROC-AUC model
│   ├── model_metadata.json
│   ├── feature_importance.json
│   └── feature_importance_by_model.json
├── templates/index.html
├── static/css/style.css
├── static/js/app.js
├── static/sample_batch.csv
└── docs/
```

## Run on Windows (VS Code)
1. Extract the ZIP and open the `glucoguard_diabetes_project` folder in VS Code.
2. Open **Terminal → New Terminal**.
3. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
4. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
5. Start the app:
   ```powershell
   python app.py
   ```
6. Open **http://127.0.0.1:5000** in your browser. Keep the terminal open while using the app.
7. To stop the server, return to the terminal and press `Ctrl+C`.

## Retrain all models
Run `python train_model.py` from the project root. It uses the same stratified 80/20 split (`random_state=42`) for fair comparison and writes three model pipelines plus their evaluation metadata to `models/`. Then restart Flask.

## How to use
- In **Patient measurements**, choose an algorithm and enter all eight features.
- Click **Run prediction**. The result panel shows class, positive-class probability, and the model actually used.
- Use **Classifier comparison** and **Compare all algorithms** to inspect the metrics table and confusion matrix. Select a model in the matrix dropdown.
- Feature importance follows the selected model in the prediction selector.
- In **CSV batch analysis**, choose a model, upload a CSV with the eight required feature columns, and download the prediction file. A sample file is available in the interface.

Required CSV columns:
`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age`

## Model methodology
The dataset has 768 records and an `Outcome` target. The five physiological columns Glucose, BloodPressure, SkinThickness, Insulin, and BMI treat zero as missing; the pipelines impute with training-set medians. Logistic Regression additionally uses standard scaling. The other two classifiers are tree ensembles. Metrics are calculated on the same held-out stratified test split. The model with the highest ROC-AUC is labelled best by that metric only; this is not proof of clinical suitability.

## API overview
- `GET /api/metrics` — model evaluation, available model names, and feature importance.
- `POST /api/predict` — JSON containing the eight feature values and `model`.
- `GET /api/history` — recent predictions for this running server session.
- `DELETE /api/history` — clear session memory.
- `POST /api/batch` — multipart CSV file plus selected `model`.

## GitHub
Do not commit `.venv/` or cache files. Initialize and push:
```powershell
git init
git add .
git commit -m "GlucoGuard 2.0: selectable classifiers and comparison dashboard"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```
