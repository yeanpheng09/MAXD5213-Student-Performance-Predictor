"""Regression checks: source protocol, exact feature alignment, real predictions and SHAP."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prediction import load_assets, prepare_input, predict_and_explain
from train_model import CLASSES, candidate_models, read_data, split_data


def test_u_ci_shape_and_class_counts():
    df = read_data()
    assert df.shape == (4424, 37)
    assert df.Target.value_counts().reindex(CLASSES).tolist() == [1421, 794, 2209]
    train, test, _, _ = split_data(df)
    assert len(train) == 3539
    assert len(test) == 885
    assert not set(train.index).intersection(test.index)
    assert set(candidate_models()) == {'XGBoost', 'Logistic Regression', 'Decision Tree', 'Random Forest'}


def test_predict_explain_real_heldout_record():
    model, meta = load_assets()
    _, test, _, _ = split_data(read_data())
    row = prepare_input(test.iloc[0].to_dict(), meta)
    assert row.columns.tolist() == meta['features']
    result = predict_and_explain(model, meta, row)
    assert result['predicted_class'] in CLASSES
    assert np.isclose(sum(result['probabilities'].values()), 1.0)
    assert result['contributions'].shape == (3, 36)
    assert np.allclose(result['contributions'].sum(axis=1) + result['bias'], result['margins'], atol=1e-3)
    assert np.allclose(list(result['probabilities'].values()), model.predict_proba(row)[0])


def test_input_rejects_wrong_features_and_invalid_codes():
    _, meta = load_assets()
    _, test, _, _ = split_data(read_data())
    values = test.iloc[0].to_dict()
    missing = dict(values)
    missing.pop('Gender')
    with pytest.raises(ValueError, match='36'):
        prepare_input(missing, meta)
    bad_code = dict(values)
    bad_code['Course'] = 999999
    with pytest.raises(ValueError):
        prepare_input(bad_code, meta)
    bad_number = dict(values)
    bad_number['Age at enrollment'] = float('nan')
    with pytest.raises(ValueError):
        prepare_input(bad_number, meta)


def test_column_order_is_enforced():
    model, meta = load_assets()
    _, test, _, _ = split_data(read_data())
    row = prepare_input(test.iloc[0].to_dict(), meta)
    with pytest.raises(ValueError, match='exact order'):
        predict_and_explain(model, meta, row.iloc[:, ::-1])
