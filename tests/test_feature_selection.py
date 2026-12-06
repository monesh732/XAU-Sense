import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from models.feature_selection import (RANKERS, experiment_columns, rank_technical, schema_fingerprint,
                                      screen_technical, validate_selected_schema)
from preprocess import EXT_FEATURES, TECH_FEATURES
from scripts.feature_selection import Study, inner_partitions, inner_tournament
from scripts.feature_selection_diagnostics import block_permutation, feature_drift, tree_shap


def test_training_screen_flags_duplicates_constants_and_missing_columns():
    rng = np.random.default_rng(42)
    x = rng.normal(size=220)
    z = rng.normal(size=220)
    frame = pd.DataFrame({'original': x, 'duplicate': -x, 'constant': 1.,
                          'rare': np.r_[1., np.zeros(219)], 'mostly_missing': np.r_[np.arange(40), np.full(180, np.nan)],
                          'partial': np.r_[np.nan, z[1:]]})
    values, records = screen_technical(frame)
    reasons = records.set_index('feature')
    assert list(values.columns) == ['original', 'partial']
    assert reasons.reason.to_dict() == {'original': 'kept', 'duplicate': 'correlated', 'constant': 'constant',
                                        'rare': 'near_constant', 'mostly_missing': 'missing', 'partial': 'kept'}
    assert reasons.loc['duplicate', 'correlated_with'] == 'original'
    assert values.partial.iloc[0] == frame.partial.median()


def test_five_rankers_are_seeded_and_choose_only_training_columns():
    rng = np.random.default_rng(14)
    labels = pd.Series(np.arange(120) % 2)
    frame = pd.DataFrame({'signal': 2 * labels + rng.normal(scale=.1, size=len(labels)),
                          'noise': rng.normal(size=len(labels)), 'dow': np.arange(len(labels)) % 5})
    first, second = rank_technical(frame, labels), rank_technical(frame, labels)
    assert tuple(first) == RANKERS
    for method in RANKERS:
        pd.testing.assert_series_equal(first[method], second[method])
        assert first[method].index[0] == 'signal'
        assert set(first[method].index) == set(frame.columns)


def study_fixture(size=280):
    rng = np.random.default_rng(5)
    idx = pd.bdate_range('2020-01-01', periods=size, name='date')
    close = idx.tz_localize('UTC') + pd.Timedelta(hours=22)
    timing = pd.DataFrame({'close_utc': close}, index=idx)
    timing['label_end_utc'] = timing.close_utc.shift(-3)
    tech = pd.DataFrame(rng.normal(size=(size, len(TECH_FEATURES))), columns=TECH_FEATURES, index=idx)
    external = pd.DataFrame(rng.normal(size=(size, len(EXT_FEATURES))), columns=EXT_FEATURES, index=idx)
    y = pd.Series(np.arange(size) % 2, index=idx)
    return Study(tech, external, tech.join(external), y, timing)


def test_inner_partitions_purge_actual_label_endpoints():
    timing = study_fixture().timing.iloc[:240].copy()
    # Some source intervals are longer than the three eligible-row gap.
    timing['label_end_utc'] = timing.close_utc.shift(-6)
    for train, val in inner_partitions(timing):
        assert timing.label_end_utc.iloc[train[-1]] < timing.close_utc.iloc[val[0]]
        assert val[0] - train[-1] > 6


def test_inner_choices_ignore_future_values_and_validation_outcomes():
    study = study_fixture()
    train = np.arange(220)
    options, scores = inner_tournament(study, train, 'original')
    changed = study_fixture()
    changed.technical.iloc[220:] *= 100
    changed.external.iloc[220:] *= -17
    changed.y.iloc[220:] = 1 - changed.y.iloc[220:]
    choices, altered = inner_tournament(changed, train, 'original')
    assert options == choices
    pd.testing.assert_frame_equal(pd.DataFrame(scores), pd.DataFrame(altered))


def test_experiment_b_cannot_lose_its_mandatory_external_schema():
    chosen = ['ret_log_1', 'vol_20', 'fe_roc_2']
    assert experiment_columns(chosen, 'A', chosen) == chosen
    assert experiment_columns(chosen, 'B', chosen) == chosen + EXT_FEATURES
    with pytest.raises(ValueError, match='Unsupported'):
        experiment_columns(['fe_unknown'], 'B')
    with pytest.raises(ValueError, match='cannot be technical'):
        experiment_columns(['label_end_utc'], 'B', ['label_end_utc'])


def test_schema_fingerprints_cover_feature_order_and_pairing():
    schema = {'selection': 'retain_srs', 'mandatory_external_columns': EXT_FEATURES,
              'separate_risk_input': 'vol_20', 'evaluated_technical_pool': TECH_FEATURES, 'experiments': {}}
    for ex in ('A', 'B'):
        cols = experiment_columns(list(TECH_FEATURES), ex)
        schema['experiments'][ex] = dict(features=cols, original_feature_count=len(cols), feature_count=len(cols),
                                         removed_srs=[], added=[], sha256=schema_fingerprint(cols))
    assert validate_selected_schema(schema) is schema
    tampered = copy.deepcopy(schema)
    tampered['experiments']['B']['features'].pop()
    with pytest.raises(ValueError, match='mandatory external'):
        validate_selected_schema(tampered)
    tampered = copy.deepcopy(schema)
    tampered['experiments']['A']['sha256'] = schema_fingerprint(list(reversed(TECH_FEATURES)))
    with pytest.raises(ValueError, match='fingerprint'):
        validate_selected_schema(tampered)
    declared = Path(__file__).resolve().parents[1] / 'models' / 'selected_features.schema.json'
    assert json.loads(declared.read_text(encoding='utf-8'))['properties']['mandatory_external_columns']['const'] == EXT_FEATURES


def test_drift_uses_fixed_training_distribution():
    training = pd.DataFrame({'continuous': np.arange(100.), 'constant': np.ones(100)})
    stable = feature_drift(training, training.copy())
    shifted = feature_drift(training, training + 200)
    assert all(x['value'] == 0 for x in stable)
    assert all(x['value'] > 1 for x in shifted)


def test_block_permutation_identifies_only_the_predictive_dummy_feature():
    class FixedPredictor:
        def predict_proba(self, X):
            prob = X.signal.to_numpy()
            return np.column_stack([1 - prob, prob])

    rng = np.random.default_rng(71)
    y = pd.Series(rng.integers(0, 2, size=75))
    x = pd.DataFrame(dict(signal=y, noise=rng.normal(size=len(y))))
    records = pd.DataFrame(block_permutation(FixedPredictor(), x, y)).set_index('feature')
    assert records.loc['signal', 'value'] > .2
    assert records.loc['noise', 'value'] == pytest.approx(0, abs=1e-12)


def test_xgboost_native_shap_retains_predictor_schema():
    study = study_fixture(90)
    X = study.technical[['ret_log_1', 'dow']]
    model = make_pipeline(XGBClassifier(n_estimators=5, max_depth=2, n_jobs=1)).fit(X.iloc[:60], study.y.iloc[:60])
    check = tree_shap(model, X.iloc[60:])
    assert check.index.equals(X.index[60:]) and check.columns.equals(X.columns)
    assert np.isfinite(check).all().all()
