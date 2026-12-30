# MAXD 5213 — Student Academic Performance Prediction and Explainability System

Streamlit demonstration based on *Predicting Student Academic Performance Using Explainable Machine Learning Models: A Comparative Study* (Master's dissertation). Reuses the original UCI student dataset, source script, fixed model configurations, train/test split, training-only five-fold selection and native XGBoost TreeSHAP explanation method.

## What it does

- **Student prediction:** choose an anonymous student from the original held-out test partition, inspect or change all 36 raw UCI fields, and predict `Dropout`, `Enrolled` or `Graduate`. Uncalibrated model class probabilities are displayed.
- **Individual explanation:** signed native TreeSHAP values for the selected class, expressed in *raw class-margin/logit units*, with additivity checked before display; not probability-point changes or causal effects.
- **Global explanation:** mean absolute TreeSHAP values from 180 reproducibly selected held-out rows; class-specific features and per-feature factor-group means.
- **Performance:** four-model cross-validation and held-out comparison, class recall and selected model's confusion matrix. Independent test scores are *not* used for model selection.

**Boundary:** Inputs include first- and second-semester performance. Predictions apply **at the end of the first academic year**, not during admission. Research demonstration only—not an externally validated UTeM model, an automatic student-risk flag, or a substitute for human advice. Category codes follow the historical dataset; they are not values from a current university information system. Predictions for edited records are hypothetical; historical actual labels are only shown for unedited examples.

## Quick start (Windows, macOS, Linux)

With Python 3.11 or 3.12, open a terminal in this folder:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The **`artifacts/` directory already contains the fitted model and evaluation files**, so running the app does not retrain models. Your browser will normally open at `http://localhost:8501`.

To re-create the artifacts from the original CSV and compare all four models:

```bash
python train_model.py
python -m pytest -q
```

Training runs five-fold CV for all four models and refits them on the original 80% training partition; it can take a few minutes. Tests require `pip install pytest` in addition to the runtime requirements. The training script refuses to export a non-XGBoost winner (instead of silently deploying a different model). The original Colab script is provided in `research/` for reference and is not run by the app.

## Repository map

```text
app.py                          # Streamlit interface (3 sections)
prediction.py                   # Validation, prediction and native TreeSHAP checks
train_model.py                  # Original 4-model experiment and artifact export
requirements.txt                # Community Cloud dependencies
.streamlit/config.toml          # App color theme
data/data UCI.csv               # UCI original file (semicolon separated)
artifacts/metadata.json         # Feature names/order, groups, ranges, versions, CV metadata
artifacts/xgboost_model.json    # Portable native XGBoost model
artifacts/*csv                  # Four-model scores, matrices, global TreeSHAP
research/original_colab.py      # Supplied original Google Colab script (unchanged)
tests/test_prediction.py        # Data, interface, and SHAP regression tests
```

## Deploy to Streamlit Community Cloud

1. Create a **public GitHub** repository, upload the content of this folder (include `data/` and `artifacts/`, but do not upload `.venv/` or secrets). No real student identifiers are included; the CSV is the supplied public UCI research data. Review redistribution requirements before sharing.
2. Open [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, choose **Create app**, select your repository and branch, and enter `app.py` as the main file path.
3. Deploy. Check the three sections and run a prediction using a held-out example. The Cloud server reads the pre-trained JSON; it will **not** retrain during page load.
4. Copy the working app and repository links to the MAXD 5213 presentation. Neither URL is created by this Stage 1 package.

A Python 3.12 runtime is compatible with the versions used here; use Python 3.12 in Cloud settings where offered. `xgboost_model.json` is portable across recent XGBoost 3.x releases, but version changes may still affect numeric scores; the version used to export the model is in `artifacts/metadata.json`.

## Research provenance, evaluation and limitations

- Source dataset: UCI Machine Learning Repository, **Predict Students' Dropout and Academic Success** (4,424 records; 36 predictor columns; three outcome classes).
- Method reused: `research/original_colab.py` and the final dissertation's Chapters 3–5. Seed 42; stratified 80/20 train/test; five stratified training CV folds; prespecified LR, DT, RF and XGBoost estimators; CV macro-F1 selection; XGBoost fitted without additional preprocessing or resampling.
- **Important:** Many nominal UCI categories are integer coded and treated numerically in this original experiment. This is a methodological limitation, not an endorsement of ordinal interpretations.
- **Reproduction caveat:** The included model was re-fitted using Python 3.12, scikit-learn 1.5.1 and XGBoost 3.1.2 (see `artifacts/metadata.json`). XGBoost scored **77.63% held-out accuracy / 71.59% macro-F1** on this runtime, versus the dissertation's **76.72% / 70.05%**. Its training CV macro-F1 was **70.78%** versus the dissertation's **70.19%**. The other three model metrics closely match. This is a newly exported equivalent-configuration model, not the original Colab's exact fitted estimator; version-dependent differences mean numbers cannot be presented as identical. The app displays the real scores of the supplied fitted JSON artifact.
- **Power BI, recording, presentation, GitHub publication and public Streamlit deployment** belong to later MAXD 5213 stages. This package only delivers Stage 1 source and locally testable application.
- **Do not interpret:** outputs as causal, externally generalizable, calibrated decision thresholds, or as an admission-time intervention.

For a concise model card see the **Model performance** section in the app. Original experimental results are re-computed by `train_model.py`; small version-dependent score changes should be reported rather than silently replaced by dissertation numbers.
