import numpy as np
import pandas as pd
import pytest

from models.train_experiments import (calibration_splits, fit_model, mature_splits,
                                      prepare_features, require_matched_dates)
from preprocess import (EXT_FEATURES, TECH_FEATURES, add_external, build_experiments,
                        build_features, build_labels, h1_to_d1, load_h1)
from preprocess.point_in_time import csv_prefix, external_events, mature_before, validate_timing
from scripts.fresh_holdout import evaluation_dates


def daily(n=100):
    dates = pd.bdate_range('2021-01-04', periods=n, name='date')
    prices = 1500 + np.arange(n) + 10 * np.sin(np.arange(n) * 1.5)
    return pd.DataFrame({'open': prices - 1, 'high': prices + 2, 'low': prices - 2, 'close': prices,
                         'tick_volume': 100 + np.arange(n) % 7,
                         'close_utc': dates.tz_localize('UTC') + pd.Timedelta(hours=22)}, index=dates)


def events(name, dates, values, timestamps=None):
    frame = pd.DataFrame({'obs_date': pd.to_datetime(dates), name: values})
    if timestamps is not None:
        frame['available_at'] = timestamps
    return frame


def source_set(d1):
    obs = d1.index - pd.Timedelta(days=1)
    values = np.arange(len(obs)) + 20
    names = ['dxy', 'vix', 'us10y', 'spx', 'silver']
    sources = {name: events(name, obs, values) for name in names}
    sources['us10y']['realtime_start'] = obs.strftime('%Y-%m-%d')
    return sources


def test_csv_prefix_stops_before_first_excluded_payload(tmp_path):
    src = tmp_path / 'ordered.csv'
    src.write_bytes(b'date,value\n2025-12-31,1\n2026-01-01,\xffinvalid\n')
    assert csv_prefix(src, '2026-01-01').read() == b'date,value\n2025-12-31,1\n'


def test_h1_quality_checks_keep_real_extremes_and_reject_bad_records(tmp_path):
    path = tmp_path / 'bars.csv'
    rows = [
        'time,open,high,low,close,tick_volume,spread',
        '2021-03-12 22:00,100,200,90,195,2,1',
        '2021-03-12 22:00,100,200,90,195,2,1',
        '2021-03-12 23:00,100,80,50,95,2,1',
        '2021-03-15 22:00,100,inf,90,195,2,1',
        '2021-03-15 23:00,100,115,90,110,2,1',
    ]
    path.write_text('\n'.join(rows) + '\n')
    bars = load_h1(path)
    assert bars.close.tolist() == [195, 110]
    d1 = h1_to_d1(bars)
    assert d1.close_utc.dt.hour.tolist() == [22, 21]
    assert d1.last_h1_close_utc.dt.hour.tolist() == [21, 21]
    assert d1.short_session.tolist() == [1, 1]
    assert h1_to_d1(bars, as_of='2021-03-15T20:59:00Z').index.tolist() == [pd.Timestamp('2021-03-12')]
    path.write_text('\n'.join(rows + ['2021-03-12 22:00,100,200,90,190,2,1']) + '\n')
    with pytest.raises(ValueError, match='Conflicting valid H1'):
        load_h1(path)


def test_exact_availability_uses_previous_observation_when_after_close():
    d1 = daily(3)
    src = events('dxy', ['2020-12-31', '2021-01-04', '2021-01-06'], [10, 20, 30],
                 ['2020-12-31T20:00:00Z', '2021-01-04T17:30:00-05:00', '2021-01-06T22:00:00Z'])
    frame = add_external(d1, {'dxy': src})
    assert frame.dxy.tolist() == [10, 20, 30]
    assert frame.dxy_available_at.le(frame.close_utc).all()
    src.loc[2, 'available_at'] = '2021-01-06 21:00:00'
    with pytest.raises(ValueError, match='explicit UTC offset'):
        add_external(d1, {'dxy': src})


def test_date_only_market_observation_waits_until_following_new_york_day():
    d1 = daily(3)
    frame = add_external(d1, {'silver': events('silver', ['2021-01-04', '2021-01-05'], [11, 12])})
    assert np.isnan(frame.silver.iloc[0])
    assert frame.silver.iloc[1:].tolist() == [11, 12]
    assert frame.silver_available_at.iloc[1] == pd.Timestamp('2021-01-05T05:00:00Z')


def test_us10y_needs_point_in_time_release_metadata():
    src = events('us10y', ['2021-01-04'], [1.0])
    with pytest.raises(ValueError, match='US10Y requires'):
        external_events(src, 'us10y')
    src['realtime_start'] = '2021-01-05'
    assert external_events(src, 'us10y').available_at.iloc[0] == pd.Timestamp('2021-01-06T05:00Z')


def test_old_revision_does_not_displace_a_newer_observation():
    d1 = daily(4)
    src = events('us10y', ['2021-01-04', '2021-01-04', '2021-01-05', '2021-01-04'], [1., 2., 3., 4.],
                 ['2021-01-04T20:00Z', '2021-01-05T20:00Z', '2021-01-06T20:00Z', '2021-01-07T20:00Z'])
    assert add_external(d1, {'us10y': src}).us10y.tolist() == [1, 2, 3, 3]


def test_future_gold_closes_and_external_revisions_do_not_change_earlier_features():
    d1 = daily()
    source = source_set(d1)
    _, original, _ = build_experiments(d1, source)
    stop = d1.index[76]
    changed = d1.copy()
    changed.loc[changed.index > stop, ['open', 'high', 'low', 'close']] *= 5
    revised = events('us10y', [d1.index[75]], [99.], [d1.close_utc.iloc[77].isoformat()])
    source['us10y'] = pd.concat([source['us10y'], revised], ignore_index=True)
    _, rebuilt, _ = build_experiments(changed, source)
    pd.testing.assert_frame_equal(original.loc[:stop, TECH_FEATURES + EXT_FEATURES],
                                  rebuilt.loc[:stop, TECH_FEATURES + EXT_FEATURES])
    assert original.loc[stop, 'y'] != rebuilt.loc[stop, 'y']


def test_labels_survive_external_filtering_and_unknown_tail():
    d1 = daily()
    labels = build_labels(d1)
    removed = d1.index[61]
    trimmed = d1.drop(index=removed)
    frame = build_features(trimmed, labels=labels)
    signal = d1.index[59]
    assert frame.loc[signal, 'label_end_utc'] == d1.close_utc.iloc[62]
    assert frame.loc[signal, 'y'] == int(d1.close.iloc[62] > d1.close.iloc[59])
    a, b, _ = build_experiments(d1, source_set(d1))
    assert a.index.equals(b.index)
    assert a.y.equals(b.y)
    for f in [a, b]:
        assert f.y.tail(3).isna().all()
        assert f.label_end_utc.tail(3).isna().all()
    d1.loc[d1.index[62], 'close'] = d1.close.iloc[59]
    assert build_labels(d1).loc[signal, 'y'] == 0


def test_boundary_checks_use_actual_timestamps_and_reject_same_close():
    d1 = daily()
    # Simulate an upstream timing violation wider than the nominal three-row gap.
    timing = validate_timing(d1.assign(label_end_utc=d1.close_utc.shift(-6)).iloc[:-6])
    cutoff = timing.label_end_utc.iloc[-5]
    assert not mature_before(timing, cutoff).iloc[-5]
    for tr, va, te in mature_splits(timing, cutoff):
        assert timing.label_end_utc.iloc[tr[-1]] < timing.close_utc.iloc[va[0]]
        assert timing.label_end_utc.iloc[va[-1]] < timing.close_utc.iloc[te[0]]
        assert timing.label_end_utc.iloc[te[-1]] < cutoff
    eligible = timing.loc[mature_before(timing, cutoff)]
    for tr, cal in calibration_splits(eligible, 3):
        assert eligible.label_end_utc.iloc[tr[-1]] < eligible.close_utc.iloc[cal[0]]


def test_allowlist_and_fold_local_scaling():
    d1 = daily(130)
    a, b, _ = build_experiments(d1, source_set(d1))
    utc_cutoff = d1.close_utc.iloc[-2]
    a['unexpected_future_return'] = 1e12
    da = prepare_features(a, 'A', cutoff=utc_cutoff)
    db = prepare_features(b, 'B', cutoff=utc_cutoff)
    require_matched_dates(da, db)
    with pytest.raises(ValueError, match='share dates'):
        require_matched_dates(da, prepare_features(b.iloc[1:], 'B', cutoff=utc_cutoff))
    X, y, timing = da
    assert list(X.columns) == TECH_FEATURES
    cutoff = timing.close_utc.iloc[-5]
    eligible = timing.loc[mature_before(timing, cutoff)]
    X = X.astype(float)
    X.loc[~X.index.isin(eligible.index)] = 1e12
    model = fit_model('logreg', X, y, timing, cutoff=cutoff)
    for (inner_train, _), calibrated in zip(calibration_splits(eligible, 3), model.calibrated_classifiers_):
        scaler = calibrated.estimator.named_steps['standardscaler']
        np.testing.assert_allclose(scaler.mean_, X.loc[eligible.index].iloc[inner_train].mean())


def test_evaluation_checks_frozen_training_cutoff():
    artifact = {'experiment': 'A', 'cutoff': '2021-03-11', 'last_label_end_utc': '2021-03-10T22:00Z'}
    evaluation_dates(artifact, 'A', '2021-03-11', '2021-03-22')
    with pytest.raises(ValueError, match='fit before evaluation'):
        evaluation_dates(artifact, 'A', '2021-03-10', '2021-03-22')
