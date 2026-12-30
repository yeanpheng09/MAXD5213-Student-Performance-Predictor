"""Reproduce the dissertation's fixed four-model experiment and export Streamlit assets.

Run once locally: python train_model.py. Do not train inside the Streamlit UI.
The training-only CV selection determines which model may be deployed; testing never
changes the selected model. This app currently deploys the XGBoost winner only.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'data UCI.csv'
OUT = ROOT / 'artifacts'
SEED = 42
CLASSES = ['Dropout', 'Enrolled', 'Graduate']
FEATURE_GROUPS = {
    'Demographic': ['Marital status', 'Nacionality', 'Gender', 'Age at enrollment', 'International'],
    'Socioeconomic': ["Mother's qualification", "Father's qualification", "Mother's occupation",
                      "Father's occupation", 'Displaced', 'Educational special needs', 'Debtor',
                      'Tuition fees up to date', 'Scholarship holder'],
    'Academic': ['Application mode', 'Application order', 'Course', 'Daytime/evening attendance',
                 'Previous qualification', 'Previous qualification (grade)', 'Admission grade'] +
                [f'Curricular units {sem} sem ({measure})' for sem in ['1st', '2nd']
                 for measure in ['credited', 'enrolled', 'evaluations', 'approved', 'grade', 'without evaluations']],
    'Macroeconomic': ['Unemployment rate', 'Inflation rate', 'GDP'],
}
# Some integer-coded columns are nominal. The original dissertation uses numeric
# codes, without one-hot encoding; preserve this representation exactly.
CODED_CATEGORIES = {
    'Marital status', 'Application mode', 'Course', 'Daytime/evening attendance',
    'Previous qualification', 'Nacionality', "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation", 'Displaced', 'Educational special needs',
    'Debtor', 'Tuition fees up to date', 'Gender', 'Scholarship holder', 'International',
}


def read_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, sep=';', encoding='utf-8-sig')
    df.columns = df.columns.str.replace(r'\s+', ' ', regex=True).str.strip()
    if df.shape != (4424, 37) or df.columns.duplicated().any():
        raise ValueError('UCI CSV structure differs from the dissertation source')
    if df.isna().any().any() or set(df.Target.unique()) != set(CLASSES):
        raise ValueError('Unexpected nulls or target classes')
    if not all(pd.api.types.is_numeric_dtype(t) for t in df.drop(columns='Target').dtypes):
        raise ValueError('Predictor dtype mismatch')
    cols = df.drop(columns='Target').columns.tolist()
    groups = sum(FEATURE_GROUPS.values(), [])
    if len(groups) != 36 or set(cols) != set(groups):
        raise ValueError('Feature groups do not match the exact 36 input fields')
    return df


def split_data(df):
    x = df.drop(columns='Target')
    y = df.Target.map({c: i for i, c in enumerate(CLASSES)})
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)


def candidate_models():
    return {
        'Logistic Regression': Pipeline([
            ('scale', StandardScaler()),
            ('model', LogisticRegression(max_iter=2500, random_state=SEED))]),
        'Decision Tree': DecisionTreeClassifier(max_depth=9, min_samples_leaf=8, random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=220, min_samples_leaf=2,
                                                random_state=SEED, n_jobs=1),
        'XGBoost': XGBClassifier(n_estimators=220, max_depth=5, learning_rate=0.06,
                                 subsample=0.9, colsample_bytree=0.9,
                                 objective='multi:softprob', num_class=3,
                                 eval_metric='mlogloss', random_state=SEED,
                                 tree_method='hist', n_jobs=1),
    }


def field_schema(x):
    result = {}
    for f in x.columns:
        s = x[f]
        category = f in CODED_CATEGORIES
        result[f] = {
            'type': 'category' if category else ('integer' if pd.api.types.is_integer_dtype(s.dtype) else 'decimal'),
            'min': float(s.min()), 'max': float(s.max()),
            'codes': [int(v) for v in sorted(s.unique())] if category else None,
        }
    return result


def main():
    OUT.mkdir(exist_ok=True)
    df = read_data()
    xtrain, xtest, ytrain, ytest = split_data(df)
    candidates = candidate_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {'accuracy': 'accuracy', 'precision_macro': 'precision_macro',
               'recall_macro': 'recall_macro', 'f1_macro': 'f1_macro'}
    cv_rows = []
    for name, est in candidates.items():
        print(f'Cross-validating {name}', flush=True)
        scores = cross_validate(est, xtrain, ytrain, cv=cv, scoring=scoring,
                                n_jobs=1, error_score='raise', return_train_score=False)
        row = {'Model': name}
        for metric in scoring:
            row[f'CV {metric} mean'] = float(scores[f'test_{metric}'].mean())
            row[f'CV {metric} std'] = float(scores[f'test_{metric}'].std(ddof=1))
        cv_rows.append(row)
    cv_table = pd.DataFrame(cv_rows).sort_values('CV f1_macro mean', ascending=False, kind='stable')
    winner = cv_table.iloc[0]['Model']
    if winner != 'XGBoost':
        raise RuntimeError(f'CV winner is {winner}; this prototype is built for an XGBoost winner. '
                           'Investigate version/methodology changes before exporting.')
    cv_table.to_csv(OUT / 'cv_results.csv', index=False)
    print('CV-selected model:', winner, flush=True)

    holdout_rows, class_rows, confusions = [], [], {}
    selected_model = None
    for name, est in candidates.items():
        print(f'Fitting final {name}', flush=True)
        est.fit(xtrain, ytrain)
        if name == winner:
            selected_model = est
        pred = est.predict(xtest)
        holdout_rows.append({
            'Model': name, 'Accuracy': accuracy_score(ytest, pred),
            'Macro Precision': precision_score(ytest, pred, average='macro', zero_division=0),
            'Macro Recall': recall_score(ytest, pred, average='macro', zero_division=0),
            'Macro F1': f1_score(ytest, pred, average='macro', zero_division=0),
            'Weighted F1': f1_score(ytest, pred, average='weighted', zero_division=0),
        })
        report = classification_report(ytest, pred, labels=[0, 1, 2], target_names=CLASSES,
                                       output_dict=True, zero_division=0)
        for cls in CLASSES:
            class_rows.append({'Model': name, 'Class': cls, **report[cls]})
        matrix = confusion_matrix(ytest, pred, labels=[0, 1, 2])
        confusions[name] = matrix
        pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(
            OUT / f'confusion_{name.lower().replace(" ", "_")}.csv')
    pd.DataFrame(holdout_rows).to_csv(OUT / 'holdout_metrics.csv', index=False)
    pd.DataFrame(class_rows).to_csv(OUT / 'class_metrics.csv', index=False)

    # Native XGBoost model JSON (not a pickle); both metadata and column order are needed.
    selected_model.save_model(OUT / 'xgboost_model.json')
    sample = xtest.sample(n=min(180, len(xtest)), random_state=SEED)
    dm = xgb.DMatrix(sample, feature_names=sample.columns.tolist())
    contributions = selected_model.get_booster().predict(dm, pred_contribs=True, strict_shape=True)
    margins = selected_model.get_booster().predict(dm, output_margin=True)
    if contributions.shape != (len(sample), 3, 37):
        raise AssertionError(f'Unexpected native SHAP shape: {contributions.shape}')
    shap_error = float(np.max(np.abs(contributions.sum(axis=2) - margins)))
    if shap_error >= 1e-3:
        raise AssertionError(f'Native SHAP failed margin additivity ({shap_error})')
    imp = pd.DataFrame(np.mean(np.abs(contributions[:, :, :-1]), axis=0).T,
                       index=sample.columns, columns=CLASSES)
    imp.index.name = 'Feature'
    imp['Across-class average'] = imp[CLASSES].mean(axis=1)
    imp.sort_values('Across-class average', ascending=False).to_csv(OUT / 'global_shap.csv')

    metadata = {
        'title': 'Student Academic Performance Prediction and Explainability System',
        'selected_model': winner, 'classes': CLASSES,
        'features': xtrain.columns.tolist(), 'feature_groups': FEATURE_GROUPS,
        'fields': field_schema(df.drop(columns='Target')),
        'dataset_sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
        'split': 'Stratified 80/20', 'random_seed': SEED, 'train_count': len(xtrain),
        'test_count': len(xtest), 'model_selection': 'Highest mean five-fold training CV macro-F1',
        'shap_scale': 'Raw class margin / logit (NOT percentage-point contribution)',
        'shap_sample_count': len(sample), 'shap_additivity_max_error': shap_error,
        'versions': {'python': platform.python_version(), 'numpy': version('numpy'),
                     'pandas': version('pandas'), 'scikit-learn': version('scikit-learn'),
                     'xgboost': version('xgboost')},
        'class_counts': {c: int((df.Target == c).sum()) for c in CLASSES},
        'holdout_selected_macro_f1': float(next(r['Macro F1'] for r in holdout_rows if r['Model'] == winner)),
    }
    (OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('SHAP max additivity error:', shap_error)
    print(pd.DataFrame(holdout_rows).round(4).to_string(index=False))
    print('Assets created in:', OUT)


if __name__ == '__main__':
    main()
