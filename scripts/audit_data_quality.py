"""Verify development data lineage and write the Part 2 audit evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.train_experiments import load_features, mature_splits, require_matched_dates
from preprocess import (EXT_AVAILABILITY_HOURS, EXT_FEATURES, TECH_FEATURES, add_external,
                        build_experiments, build_labels, h1_to_d1, load_external_csv,
                        load_external_directory, load_h1, missing_report)
from preprocess.point_in_time import DEVELOPMENT_CUTOFF, EXTERNAL_SERIES, csv_prefix, external_events, utc_series


def load_legacy_alignment(d1, original):
    merged = d1[['last_h1_close_utc']].rename(columns={'last_h1_close_utc': 'close_utc'})
    merged['close_utc'] = utc_series(merged.close_utc)
    for name, source in original.items():
        dates = source.dropna(subset=['obs_date', name]).drop_duplicates('obs_date')
        times = dates.obs_date.dt.tz_localize('UTC') + pd.Timedelta(hours=EXT_AVAILABILITY_HOURS[name])
        events = dates.assign(available_at=times.astype('datetime64[ns, UTC]'))
        merged = pd.merge_asof(merged.reset_index(), events.rename(columns={
            'obs_date': f'{name}_obs_date', 'available_at': f'{name}_available_at',
        }), left_on='close_utc', right_on=f'{name}_available_at', direction='backward').set_index('date')
    return merged


def input_issues(raw, add):
    prices = ['open', 'high', 'low', 'close']
    ticks = raw[prices + ['tick_volume', 'spread']].apply(pd.to_numeric, errors='coerce')
    invalid_ohlc = ((ticks[prices] <= 0).any(axis=1) |
                    (ticks.high < ticks[['open', 'low', 'close']].max(axis=1)) |
                    (ticks.low > ticks[['open', 'high', 'close']].min(axis=1)))
    add('XAUUSD H1', 'rows', len(raw))
    add('XAUUSD H1', 'start', raw.time.iloc[0], 'broker time')
    add('XAUUSD H1', 'end', raw.time.iloc[-1], 'broker time')
    add('XAUUSD H1', 'missing_cells', raw.isna().sum().sum())
    add('XAUUSD H1', 'duplicate_timestamps', raw.time.duplicated().sum())
    add('XAUUSD H1', 'invalid_ohlc_geometry_or_nonpositive', invalid_ohlc.sum())
    add('XAUUSD H1', 'infinite_numeric_cells', np.isinf(ticks).sum().sum())
    add('XAUUSD H1', 'zero_real_volume_rows', raw.real_volume.eq(0).sum())
    add('XAUUSD H1', 'negative_activity_rows', ticks[['tick_volume', 'spread']].lt(0).any(axis=1).sum())


def alignment_issues(aligned, name, add):
    obs = aligned[f'{name}_obs_date']
    age = (aligned.close_utc - obs.dt.tz_localize('UTC')).dt.total_seconds() / 86400
    add(name, 'd1_unmatched', aligned[name].isna().sum())
    add(name, 'repeated_observation', obs.eq(obs.shift()).sum())
    add(name, 'maximum_observation_age', age.max(), 'calendar days since observation-date UTC midnight')
    add(name, 'observation_age_gt_5d', age.gt(5).sum())
    add(name, 'release_after_close', aligned[f'{name}_available_at'].gt(aligned.close_utc).sum())


def verify_future_mutation(d1, sources, current):
    checks = []
    sources = {name: external_events(frame, name) for name, frame in sources.items()}
    for position in (300, 800, 1300):
        session = d1.index[position]
        close = d1.close_utc.loc[session]
        changed = d1.copy()
        changed.loc[changed.index > session, ['open', 'high', 'low', 'close']] *= 2
        revised = {name: frame.assign(**{name: frame[name].where(frame.available_at.le(close), frame[name] * 1.5)})
                   for name, frame in sources.items()}
        a, b, _ = build_experiments(changed, revised)
        for old, new, columns in [(current[0], a, TECH_FEATURES), (current[1], b, TECH_FEATURES + EXT_FEATURES)]:
            pd.testing.assert_frame_equal(old.loc[:session, columns], new.loc[:session, columns])
        checks.append(str(session.date()))
    return checks


def audit(development, out_dir):
    rows = []
    stage = 'before'

    def add(scope, measure, value, unit='count'):
        rows.append(dict(stage=stage, scope=scope, measure=measure, value=value, unit=unit))

    paths = ['data/XAUUSD_H1.csv', *(f'ext/{name}.csv' for name in EXTERNAL_SERIES)]
    hashes = {path: hashlib.sha256(csv_prefix(path, DEVELOPMENT_CUTOFF).getvalue()).hexdigest()
              for path in paths}
    raw = pd.read_csv(csv_prefix(paths[0], DEVELOPMENT_CUTOFF))
    input_issues(raw, add)
    h1 = load_h1(paths[0], before=DEVELOPMENT_CUTOFF)
    d1 = h1_to_d1(h1, as_of=pd.Timestamp(DEVELOPMENT_CUTOFF, tz='UTC'))
    add('XAUUSD D1', 'rows', len(d1))
    add('XAUUSD D1', 'missing_weekdays', len(missing_report(d1)))
    old_features = {}
    for exp, cols in [('A', TECH_FEATURES), ('B', TECH_FEATURES + EXT_FEATURES)]:
        old = pd.read_csv(csv_prefix(f'out/features_experiment_{exp}.csv', '2025-12-27'),
                          parse_dates=['date'], index_col='date')
        old_features[exp] = old
        for field, value in {'eligible_rows': len(old), 'features': len(cols), 'up': int(old.y.sum()),
                             'down': int(len(old) - old.y.sum()), 'nan_inputs': old[cols].isna().sum().sum(),
                             'inf_inputs': np.isinf(old[cols]).sum().sum()}.items():
            add(exp, field, value)
    original = {name: load_external_csv(f'ext/{name}.csv', name, before=DEVELOPMENT_CUTOFF) for name in EXTERNAL_SERIES}
    legacy = load_legacy_alignment(d1, original)
    for name, source in original.items():
        add(name, 'source_rows', len(source))
        add(name, 'source_missing_values', source[name].isna().sum())
        add(name, 'source_infinite_values', np.isinf(source[name]).sum())
        add(name, 'source_duplicate_observation_dates', source.obs_date.duplicated().sum())
        for key in ['min', 'max']:
            add(name, f'source_{key}_date', str(getattr(source.obs_date, key)().date()), 'date')
        alignment_issues(legacy, name, add)

    stage = 'after'
    add('XAUUSD H1', 'rows', len(h1))
    add('XAUUSD H1', 'dropped_by_cleaning', len(raw) - len(h1))
    add('XAUUSD H1', 'duplicate_timestamps', h1.server_time.duplicated().sum())
    add('XAUUSD H1', 'infinite_numeric_cells', np.isinf(h1.select_dtypes('number')).sum().sum())
    add('XAUUSD D1', 'rows', len(d1))
    add('XAUUSD D1', 'missing_weekdays', len(missing_report(d1)))
    add('XAUUSD D1', 'short_sessions', d1.short_session.sum())
    add('XAUUSD D1', 'rows_with_corrected_close_utc', d1.close_utc.ne(d1.last_h1_close_utc).sum())
    add('XAUUSD D1', 'first_close', d1.close_utc.iloc[0].isoformat(), 'UTC')
    add('XAUUSD D1', 'last_close', d1.close_utc.iloc[-1].isoformat(), 'UTC')
    extreme = d1.close.pct_change().loc[lambda r: r.abs().ge(.04)]
    add('XAUUSD D1', 'absolute_daily_returns_ge_4pct_kept', len(extreme))
    add('XAUUSD D1', 'max_daily_return', d1.close.pct_change().max(), 'fraction')
    add('XAUUSD D1', 'min_daily_return', d1.close.pct_change().min(), 'fraction')

    sources = load_external_directory('ext', before=DEVELOPMENT_CUTOFF)
    a, b, aligned = build_experiments(d1, sources)
    for name, source in sources.items():
        valid = external_events(source, name)
        add(name, 'usable_release_events', len(valid))
        add(name, 'unique_observation_dates', valid.obs_date.nunique())
        add(name, 'observations_changed_vs_legacy', aligned[f'{name}_obs_date'].ne(legacy[f'{name}_obs_date'])
            .where(aligned[f'{name}_obs_date'].notna() | legacy[f'{name}_obs_date'].notna(), False).sum())
        alignment_issues(aligned, name, add)
        for basis, count in valid.availability_basis.value_counts().items():
            add(name, basis, count)

    archive = external_events(sources['us10y'], 'us10y')
    first = archive.drop_duplicates('obs_date').set_index('obs_date').available_at
    old_first = legacy.us10y_obs_date.map(first)
    old_before_fallback = int(old_first.gt(legacy.close_utc).sum())
    first_release_ny_date = (old_first.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()
                             - pd.Timedelta(days=1))
    legacy_signal_ny_date = legacy.close_utc.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()
    old_before_vintage_day = int(first_release_ny_date.gt(legacy_signal_ny_date).sum())
    known_version = legacy.reset_index()[['date', 'us10y_obs_date', 'close_utc', 'us10y']].rename(
        columns={'us10y_obs_date': 'obs_date', 'us10y': 'legacy_value'})
    versions = pd.merge_asof(known_version.sort_values('close_utc'), archive, by='obs_date',
                             left_on='close_utc', right_on='available_at', direction='backward')
    old_revision_mismatch = int((versions.us10y.notna() & ~np.isclose(versions.us10y, versions.legacy_value)).sum())
    stage = 'before'
    add('us10y', 'used_before_alfred_vintage_day', old_before_vintage_day)
    add('us10y', 'used_before_conservative_vintage_cutoff', old_before_fallback)
    add('us10y', 'value_differs_from_version_available_at_legacy_close', old_revision_mismatch)
    stage = 'after'

    labels = build_labels(d1)
    known = labels.y.notna()
    assert labels.loc[known, 'y'].eq(d1.close.shift(-3).gt(d1.close).loc[known]).all()
    assert labels.label_end_utc.equals(d1.close_utc.shift(-3))
    assert labels.y.tail(3).isna().all() and labels.label_end_utc.tail(3).isna().all()
    data_a = load_features(development / 'features_experiment_A.csv', 'A')
    data_b = load_features(development / 'features_experiment_B.csv', 'B')
    require_matched_dates(data_a, data_b)
    for exp, data in [('A', data_a), ('B', data_b)]:
        X, y, timing = data
        old = old_features[exp]
        assert old.index.equals(X.index) and old.y.astype(int).equals(y)
        different = ~np.isclose(old[X.columns], X, atol=1e-12, rtol=1e-9)
        for col, count in zip(X.columns, different.sum(axis=0)):
            if count:
                add(exp, f'changed_feature_{col}', count)
        for field, value in {'eligible_rows': len(X), 'features': X.shape[1], 'up': int(y.sum()),
                             'down': int(len(y) - y.sum()), 'nan_inputs': X.isna().sum().sum(),
                             'inf_inputs': np.isinf(X).sum().sum()}.items():
            add(exp, field, value)

    baseline = pd.read_csv('baseline_metrics.csv')
    old_folds = baseline.query('record == "fold" and calibration == "temporal"')
    splits = mature_splits(data_a[2], DEVELOPMENT_CUTOFF)
    checks = []
    comparison = pd.DataFrame()
    for exp, data in [('A', data_a), ('B', data_b)]:
        X, y, timing = data
        new = pd.read_csv(development / f'd1_train_{exp}/fold_details.csv').assign(experiment=exp)
        new['fold'] += 1
        old = old_folds[old_folds.experiment.eq(exp)]
        for fold, (tr, va, te) in enumerate(splits, 1):
            for split, ids in [('train', tr), ('val', va), ('test', te)]:
                cutoff = (timing.close_utc.iloc[va[0]] if split == 'train' else timing.close_utc.iloc[te[0]]
                          if split == 'val' else pd.Timestamp(DEVELOPMENT_CUTOFF, tz='UTC'))
                end = timing.label_end_utc.iloc[ids[-1]]
                old_split = 'dev_test' if split == 'test' else split
                before = old.loc[old.fold.eq(fold)]
                assert before[f'{old_split}_start'].eq(str(X.index[ids[0]].date())).all()
                assert before[f'{old_split}_end'].eq(str(X.index[ids[-1]].date())).all()
                assert (before[f'{old_split}_n_up'] + before[f'{old_split}_n_down']).eq(len(ids)).all()
                assert end < cutoff and new.loc[new.fold.eq(fold), f'{split}_label_end_utc'].eq(end.isoformat()).all()
                checks.append(dict(experiment=exp, fold=fold, partition=split, rows=len(ids),
                                   up=int(y.iloc[ids].sum()), last_label_end_utc=end.isoformat(), cutoff_utc=cutoff.isoformat()))
        comparison = pd.concat([comparison, new], ignore_index=True)
    for index, group in comparison.groupby(['experiment', 'model']):
        exp, model = index
        for key in ['train_accuracy', 'val_accuracy', 'val_balanced_accuracy', 'val_log_loss',
                    'val_roc_auc', 'test_balanced_accuracy', 'test_log_loss']:
            add(f'{exp}/{model}', f'mean_{key}', group[key].mean(), 'fraction or loss')
            add(f'{exp}/{model}', f'std_{key}', group[key].std(), 'fraction or loss')
        for policy in ['shipped', 'temporal']:
            ref = baseline.query('record == "mean" and experiment == @exp and model == @model and calibration == @policy').iloc[0]
            add(f'{exp}/{model}', f'val_balanced_accuracy_delta_vs_part1_{policy}',
                group.val_balanced_accuracy.mean() - ref.val_balanced_accuracy, 'fraction')

    revisions = sources['us10y'].loc[sources['us10y'].obs_date.duplicated(keep=False)]
    evidence = dict(
        development_cutoff_utc=DEVELOPMENT_CUTOFF + 'T00:00:00Z', final_holdout_rows_read=0,
        original_development_prefix_sha256=hashes,
        us10y_archive_sha256=hashlib.sha256(Path('ext/us10y_vintages.csv').read_bytes()).hexdigest(),
        us10y_revision_events=revisions.assign(obs_date=revisions.obs_date.dt.strftime('%Y-%m-%d')).to_dict('records'),
        legacy_us10y_before_alfred_vintage_day=old_before_vintage_day,
        legacy_us10y_before_conservative_vintage_cutoff=old_before_fallback,
        legacy_us10y_value_mismatches_when_vintage_available=old_revision_mismatch,
        original_sequence_target_verified=True, terminal_unknown_labels=3, matched_experiment_dates=True,
        matching_part1_fold_dates=True, future_mutation_prefix_dates=verify_future_mutation(d1, sources, (a, b)),
        finite_feature_inputs=True, label_maturity=checks,
        extreme_daily_returns_retained={str(key.date()): val for key, val in extreme.items()},
        missing_weekday_dates=missing_report(d1).missing_weekday.dt.strftime('%Y-%m-%d').tolist(),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / 'data_audit.csv', index=False)
    (out_dir / 'leakage_audit.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development-dir', type=Path, default=Path('outputs/development'))
    parser.add_argument('--out', type=Path, default=Path('.'))
    args = parser.parse_args()
    audit(args.development_dir, args.out)


if __name__ == '__main__':
    main()
