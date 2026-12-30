"""Pure prediction/explanation helpers shared by the app and tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier

ARTIFACTS = Path(__file__).resolve().parent / 'artifacts'


def load_assets(folder: Path = ARTIFACTS):
    meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    model = XGBClassifier()
    model.load_model(folder / 'xgboost_model.json')
    if list(model.classes_) != [0, 1, 2]:
        raise ValueError('Model classes differ from required Dropout/Enrolled/Graduate labels')
    if model.get_booster().feature_names != meta['features']:
        raise ValueError('Model feature names or column order differ from metadata')
    return model, meta


def prepare_input(values: dict, meta: dict) -> pd.DataFrame:
    expected = meta['features']
    if set(values) != set(expected) or len(values) != len(expected):
        raise ValueError('Exactly the 36 trained features are required')
    row = {}
    for f in expected:
        v = values[f]
        schema = meta['fields'][f]
        if v is None or isinstance(v, (str, bool)) or not np.isfinite(float(v)):
            raise ValueError(f'{f}: provide a finite numeric value')
        if not schema['min'] <= float(v) <= schema['max']:
            raise ValueError(f'{f}: outside values observed in training CSV')
        if schema['type'] == 'category' and int(v) not in schema['codes']:
            raise ValueError(f'{f}: unrecognized UCI category code')
        if schema['type'] in ('category', 'integer') and float(v) != int(v):
            raise ValueError(f'{f}: expected an integer')
        row[f] = float(v)
    return pd.DataFrame([row], columns=expected)


def predict_and_explain(model, meta, row: pd.DataFrame):
    if list(row.columns) != meta['features'] or row.shape != (1, len(meta['features'])):
        raise ValueError('One record with all model features in exact order is required')
    probs = model.predict_proba(row)[0]
    if not np.isfinite(probs).all() or not np.isclose(probs.sum(), 1, atol=1e-6):
        raise ValueError('Invalid output probabilities')
    dm = xgb.DMatrix(row, feature_names=meta['features'])
    contribution = model.get_booster().predict(dm, pred_contribs=True, strict_shape=True)[0]
    margins = model.get_booster().predict(dm, output_margin=True)[0]
    # Each class's bias plus signed feature attributions must equal its raw margin.
    if contribution.shape != (3, len(meta['features']) + 1):
        raise ValueError('Unexpected multi-class SHAP shape')
    if np.max(np.abs(contribution.sum(axis=1) - margins)) > 1e-3:
        raise ValueError('SHAP attribution additivity failed')
    return {
        'predicted_class': meta['classes'][int(np.argmax(probs))],
        'probabilities': dict(zip(meta['classes'], map(float, probs))),
        'contributions': contribution[:, :-1],
        'bias': contribution[:, -1],
        'margins': margins,
    }
