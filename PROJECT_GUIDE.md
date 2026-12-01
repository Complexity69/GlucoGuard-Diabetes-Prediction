# GlucoGuard 2.0 — Build and viva guide

## 1. Project goal
Demonstrate how three supervised classification algorithms can learn patterns in the Pima Indians Diabetes dataset and how a user can compare them and select one for a prediction. The tool is for coursework and is not a diagnostic system.

## 2. Data and target
The dataset contains 768 rows, eight input features and `Outcome` (0/1). The features are Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction and Age. Zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing, then median-imputed inside each model pipeline to avoid learning imputation values from the test data.

## 3. Training workflow
`train_model.py`:
1. Reads the CSV and separates the eight features from Outcome.
2. Replaces known invalid zero measurements with missing values.
3. Makes a stratified 80:20 train/test split with random_state 42.
4. Trains Logistic Regression (median imputation + standard scaling), Random Forest (median imputation + ensemble of trees), and Gradient Boosting (sequentially fitted trees).
5. Calculates accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report and training time on the same test set.
6. Saves each fitted pipeline as a separate `.joblib` file and writes comparison metadata and per-model feature importance JSON.

## 4. How model selection works
The dropdown sends the selected model name in the prediction API request. Flask resolves that name to the corresponding independently saved pipeline and calls `predict_proba`. The positive-class probability is compared with a 0.50 threshold to produce class 0 or class 1. The response includes the selected model, prediction and probability. The selected model is also stored in recent history.

CSV batch requests send both the file and selected model name. The backend uses that model for every row and adds the selected model, predicted outcome and positive-class probability columns to the downloaded CSV.

## 5. Comparison dashboard
All algorithms are assessed using exactly the same held-out test records. Accuracy is the proportion correct; precision measures how many positive predictions are correct; recall measures how many actual positives are found; F1 is the harmonic mean of precision and recall; ROC-AUC measures ranking discrimination across thresholds. The confusion matrix cells are true negatives, false positives, false negatives and true positives. No single metric alone defines the best model. The dashboard labels the highest ROC-AUC model but also displays the other metrics so trade-offs are visible.

## 6. Frontend/backend architecture
The browser renders `templates/index.html`, styles it with `static/css/style.css`, and runs interactions from `static/js/app.js`. JavaScript uses `fetch()` to call Flask routes. Flask validates values, loads the selected in-memory model pipeline, runs inference, and returns JSON or a downloadable CSV. Chart.js renders metric and feature-importance visualizations.

## 7. Important files
- `train_model.py`: training and evaluation.
- `app.py`: routes, validation, model selection, inference, batch processing.
- `models/*.joblib`: fitted model pipelines.
- `models/model_metadata.json`: metrics and feature/model metadata.
- `templates/index.html`: page structure and controls.
- `static/js/app.js`: API calls, charts, result rendering, history.
- `static/css/style.css`: layout, responsive design, gradient and glass effects.

## 8. Limitations to explain honestly
The dataset is relatively small and historical. A random holdout split is not external validation. A predicted probability is a model score, not a calibrated personal medical risk. The 0.50 threshold is a coursework default. History is stored in memory and resets when Flask restarts. The Flask development server is for local coursework use, not production deployment. Performance can vary with split, preprocessing and hyperparameters.

## 9. Suggested viva questions
**Why use three algorithms?** To compare a linear baseline with two tree-ensemble approaches and examine different metric trade-offs.

**Why scale Logistic Regression?** Its optimization depends on feature magnitudes; scaling makes coefficients and optimization better behaved. Tree splits are generally not scale-sensitive.

**Why impute zero values?** In the specified columns, zero is used as a missing-value placeholder in this dataset, so median imputation is more appropriate than treating it as a real physiological measurement.

**What is ROC-AUC?** It summarizes how well the model ranks positive examples above negative examples over possible classification thresholds.

**Why can accuracy be misleading?** Class distribution and error costs matter. Precision and recall show different aspects of positive-class performance.

**Does the selected model change the backend prediction?** Yes. The selected model name is sent to Flask, which retrieves that model's separately saved pipeline.

**What is a confusion matrix?** A table of true negatives, false positives, false negatives and true positives.

**Is this a medical diagnosis?** No. It is an educational classifier trained on a limited dataset and must not be used for clinical decisions.
