import numpy as np
import pandas as pd
import pytest

from models.train_experiments import mature_splits
from preprocess import EXT_FEATURES, TECH_FEATURES, add_external, build_experiments, build_labels
from preprocess.feature_engineering import build_candidate_features, srs_feature_specs
from preprocess.point_in_time import DEVELOPMENT_CUTOFF, EXTERNAL_SERIES
from scripts.feature_ablation import BASE, bootstrap_deltas, matched_partitions
from tests.test_point_in_time import daily


def sources_for(d1):
    steps = np.arange(len(d1))
    return {name: pd.DataFrame({
        'obs_date': d1.index - pd.Timedelta(days=1),
        name: (5 if name == 'us10y' else 100 + i) + .25 * np.sin(steps / (i + 2)) + .005 * steps,
        'available_at': d1.close_utc.to_numpy(),
    }) for i, name in enumerate(EXTERNAL_SERIES)}


@pytest.mark.parametrize('position', [40, 62, 94, 121])
def test_all_features_match_truncated_market_and_gold_history(position):
    d1 = daily(150)
    sources = sources_for(d1)
    full = build_candidate_features(d1, add_external(d1, sources))
    short = d1.iloc[:position + 1]
    last_close = short.close_utc.iloc[-1]
    seen = {name: source.loc[source.available_at.le(last_close)] for name, source in sources.items()}
    prefix = build_candidate_features(short, add_external(short, seen))
    pd.testing.assert_frame_equal(full.values.loc[short.index], prefix.values, check_exact=False,
                                  rtol=1e-10, atol=1e-12)


def test_mutated_future_prices_and_delayed_revisions_cannot_change_past_features():
    d1 = daily(150)
    sources = sources_for(d1)
    past = d1.index[86]
    cutoff = d1.close_utc.loc[past]
    original = build_candidate_features(d1, add_external(d1, sources)).values

    changed = d1.copy()
    changed.loc[changed.index > past, ['open', 'high', 'low', 'close']] *= 2.3
    for name, source in sources.items():
        source.loc[source.available_at.gt(cutoff), name] *= 1.8
    revision = pd.DataFrame({'obs_date': [past - pd.Timedelta(days=1)], 'us10y': [6.2],
                             'available_at': [d1.close_utc.iloc[87] - pd.Timedelta(hours=1)]})
    sources['us10y'] = pd.concat([sources['us10y'], revision], ignore_index=True)
    mutated = build_candidate_features(changed, add_external(changed, sources)).values
    pd.testing.assert_frame_equal(original.loc[:past], mutated.loc[:past])
    assert not original.loc[changed.index > past].equals(mutated.loc[changed.index > past])


def test_external_features_reject_an_unavailable_observation():
    d1 = daily()
    aligned = add_external(d1, sources_for(d1))
    aligned.loc[d1.index[68], 'us10y_available_at'] = d1.close_utc.iloc[69]
    with pytest.raises(ValueError, match='us10y.*unavailable'):
        build_candidate_features(d1, aligned)


def test_technical_features_use_identical_definitions_and_exclude_future_columns():
    d1 = daily(150)
    a, b, aligned = build_experiments(d1, sources_for(d1))
    b_candidates = build_candidate_features(d1, aligned)
    a_candidates = build_candidate_features(d1)
    pd.testing.assert_frame_equal(a_candidates.values, b_candidates.values[a_candidates.values.columns])
    pd.testing.assert_frame_equal(a[TECH_FEATURES], b[TECH_FEATURES], check_freq=False)
    pd.testing.assert_series_equal(a.y, b.y, check_freq=False)
    assert list(b_candidates.values) == [item.feature for item in b_candidates.specs]
    assert list(b_candidates.groups) == [*a_candidates.groups, 'external']
    assert all(name.startswith('fe_') for name in b_candidates.values)
    assert not set(b_candidates.values).intersection(TECH_FEATURES + EXT_FEATURES + ['y', 'label_end_utc'])
    assert [item.feature for item in srs_feature_specs()] == TECH_FEATURES + EXT_FEATURES
    assert a.y.tail(3).isna().all() and a.label_end_utc.tail(3).isna().all()


def test_normalized_technical_features_are_invariant_to_gold_price_units():
    d1 = daily(150)
    scaled = d1.assign(**{name: d1[name] * 7 for name in ('open', 'high', 'low', 'close')})
    pd.testing.assert_frame_equal(build_candidate_features(d1).values, build_candidate_features(scaled).values,
                                  check_exact=False, rtol=1e-9, atol=1e-10)


def test_range_estimators_and_trailing_resistance_use_expected_windows():
    d1 = daily(120)
    f = build_candidate_features(d1).values
    t = d1.index[-1]
    p = d1.tail(20)
    highlow = np.log(p.high / p.low) ** 2
    closeopen = np.log(p.close / p.open) ** 2
    np.testing.assert_allclose(f.loc[t, 'fe_parkinson_20'], np.sqrt(highlow.mean() / (4 * np.log(2))))
    np.testing.assert_allclose(f.loc[t, 'fe_garman_klass_20'],
                               np.sqrt((.5 * highlow - (2 * np.log(2) - 1) * closeopen).mean()))
    np.testing.assert_allclose(f.loc[t, 'fe_distance_to_resistance_20'],
                               d1.close.loc[t] / d1.high.iloc[-21:-1].max() - 1)
    p = d1.tail(14)
    williams = -100 * (p.high.max() - p.close.iloc[-1]) / (p.high.max() - p.low.min())
    np.testing.assert_allclose(williams, 100 * (f.loc[t, 'fe_stochastic_k_14'] - 1))


def test_shared_warmup_masks_rows_without_rescheduling_part2_boundaries():
    d1 = daily(200)
    labels = build_labels(d1)
    timing = d1.assign(label_end_utc=labels.label_end_utc).dropna(subset=['label_end_utc'])
    candidate = pd.DataFrame({'warmup': 1.0}, index=timing.index)
    candidate.iloc[:8] = np.nan
    finite, matched = matched_partitions(timing, candidate)
    assert finite.sum() == len(timing) - 8
    for (tr, va, te), (a, b, c) in zip(mature_splits(timing, DEVELOPMENT_CUTOFF), matched):
        np.testing.assert_array_equal(a, tr[8:])
        np.testing.assert_array_equal(b, va)
        np.testing.assert_array_equal(c, te)
        assert timing.label_end_utc.iloc[a[-1]] < timing.close_utc.iloc[b[0]]


def test_paired_bootstrap_returns_no_gain_for_identical_predictions():
    y = pd.Series(np.tile([0, 1], 30))
    indices = np.arange(len(y))
    partitions = [(indices[:20], indices[20:40], indices[40:])]
    predictions = {('A', BASE, 'logreg'): [y.iloc[20:40].to_numpy()],
                   ('A', 'trend', 'logreg'): [y.iloc[20:40].to_numpy()]}
    compared, draws = bootstrap_deltas(y, partitions, predictions)
    assert compared == [('A', 'trend', 'logreg')]
    assert len(draws) and np.all(draws == 0)
