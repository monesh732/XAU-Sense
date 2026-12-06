"""Generate opt-in XAUUSD features and run a matched development ablation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models import train_experiments as trainer
from preprocess import build_experiments, h1_to_d1, load_external_directory, load_h1
from preprocess.feature_engineering import FeatureSpec, build_candidate_features, srs_feature_specs
from preprocess.point_in_time import DEVELOPMENT_CUTOFF, mature_before

LATE_START = '2025-05-01'
BLOCK_SESSIONS = 10
BOOTSTRAP_DRAWS = 5000
SEED = 42
BASE = 'srs_baseline'


def prepare_research(h1_path, ext_dir, work_dir):
    h1 = load_h1(h1_path, before=DEVELOPMENT_CUTOFF)
    daily = h1_to_d1(h1, as_of=pd.Timestamp(DEVELOPMENT_CUTOFF, tz='UTC'))
    sources = load_external_directory(ext_dir, before=DEVELOPMENT_CUTOFF)
    a, b, aligned = build_experiments(daily, sources)
    data = {ex: trainer.prepare_features(f, ex, cutoff=DEVELOPMENT_CUTOFF)
            for ex, f in [('A', a), ('B', b)]}
    trainer.require_matched_dates(data['A'], data['B'])
    candidate = build_candidate_features(daily, aligned)
    groups = candidate.groups
    technical = [name for group, cols in groups.items() if group != 'external' for name in cols]
    work_dir.mkdir(parents=True, exist_ok=True)
    a.join(candidate.values[technical]).to_csv(work_dir / 'candidate_features_A.csv')
    b.join(candidate.values).to_csv(work_dir / 'candidate_features_B.csv')
    return data, candidate


def matched_partitions(timing, candidate):
    """Apply one feature-completeness mask after fixing the Part 2 fold schedule."""
    finite = pd.Series(np.isfinite(candidate.reindex(timing.index)).all(axis=1), index=timing.index)
    partitions = []
    for tr, va, te in trainer.mature_splits(timing, DEVELOPMENT_CUTOFF):
        ids = [p[finite.iloc[p].to_numpy()] for p in (tr, va, te)]
        if not all(len(p) for p in ids):
            raise ValueError('A matched fold has an empty partition after feature warm-up')
        partitions.append(ids)
    return finite, partitions


def metric_fields(y, prob):
    return trainer._binary_clf_metrics(y.to_numpy(), (prob > .5).astype(int), prob)


def evaluate_configuration(ex, group, X, y, timing, partitions, records, validation_predictions):
    print(f'{ex} {group}: {X.shape[1]} predictors', flush=True)
    for model in trainer.MODEL_NAMES:
        validation_predictions[ex, group, model] = []
        for fold, (tr, va, te) in enumerate(partitions, 1):
            start = perf_counter()
            fitted = trainer.fit_model(model, X.iloc[tr], y.iloc[tr], timing.iloc[tr],
                                       cutoff=timing.close_utc.iloc[va[0]])
            runtime = perf_counter() - start
            row = dict(record='fold', experiment=ex, group=group, model=model, fold=fold,
                       features=X.shape[1], fit_seconds=runtime)
            for split, ids in [('train', tr), ('val', va), ('dev_test', te)]:
                truth = y.iloc[ids]
                probability = fitted.predict_proba(X.iloc[ids])[:, 1]
                if split == 'val':
                    validation_predictions[ex, group, model].append(probability > .5)
                row.update({f'{split}_{metric}': value for metric, value in metric_fields(truth, probability).items()})
                row.update({f'{split}_n': len(ids), f'{split}_up': truth.sum(),
                            f'{split}_start': str(truth.index[0].date()), f'{split}_end': str(truth.index[-1].date()),
                            f'{split}_last_label_utc': timing.label_end_utc.iloc[ids[-1]].isoformat()})
            records.append(row)


def bootstrap_deltas(y, partitions, predictions):
    """Paired moving-block validation bootstrap with a familywise lower bound."""
    keys = list(predictions)
    key_index = {key: i for i, key in enumerate(keys)}
    tests = [key for key in keys if key[1] != BASE]
    variants = [key_index[key] for key in tests]
    controls = [key_index[ex, BASE, model] for ex, _, model in tests]
    rng = np.random.default_rng(SEED)
    bootstrap, valid = [], np.ones(BOOTSTRAP_DRAWS, dtype=bool)
    for fold, (_, va, _) in enumerate(partitions):
        truth = y.iloc[va].to_numpy()
        n = len(truth)
        block = min(BLOCK_SESSIONS, n)
        starts = rng.integers(0, n - block + 1, size=(BOOTSTRAP_DRAWS, int(np.ceil(n / block))))
        sampled = (starts[:, :, None] + np.arange(block)).reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
        count = np.zeros((BOOTSTRAP_DRAWS, n))
        np.add.at(count, (np.arange(BOOTSTRAP_DRAWS)[:, None], sampled), 1)
        positives = count @ truth
        negatives = n - positives
        valid &= (positives > 0) & (negatives > 0)
        weights = .5 * count / np.maximum(np.where(truth == 1, positives[:, None], negatives[:, None]), 1)
        correct = np.column_stack([predictions[k][fold] == truth for k in keys])
        scores = weights @ correct
        bootstrap.append(scores[:, variants] - scores[:, controls])
    if not valid.any():
        raise ValueError('Block bootstrap produced no draws with both classes in every fold')
    return tests, np.mean(bootstrap, axis=0)[valid]


def summarize(records, y, partitions, predictions):
    fold_rows = pd.DataFrame(records)
    keys = ['experiment', 'group', 'model']
    means = fold_rows.groupby(keys, sort=False).mean(numeric_only=True).drop(columns='fold')
    spread = fold_rows.groupby(keys).val_balanced_accuracy.std()
    means['val_balanced_accuracy_sd'] = spread
    means['record'] = 'summary'
    means['val_balanced_accuracy_delta'] = [
        row.val_balanced_accuracy - means.loc[(ex, BASE, model), 'val_balanced_accuracy']
        for (ex, _, model), row in means.iterrows()
    ]
    means['dev_test_balanced_accuracy_delta'] = [
        row.dev_test_balanced_accuracy - means.loc[(ex, BASE, model), 'dev_test_balanced_accuracy']
        for (ex, _, model), row in means.iterrows()
    ]
    means['val_log_loss_delta'] = [row.val_log_loss - means.loc[(ex, BASE, model), 'val_log_loss']
                                   for (ex, _, model), row in means.iterrows()]
    tests, boot = bootstrap_deltas(y, partitions, predictions)
    margin = np.quantile((boot - boot.mean(axis=0)).max(axis=1), .95)
    bands = np.quantile(boot, [.025, .975], axis=0)
    for i, key in enumerate(tests):
        means.loc[key, 'val_delta_ci_low'] = bands[0, i]
        means.loc[key, 'val_delta_ci_high'] = bands[1, i]
        means.loc[key, 'val_delta_familywise_lower_95'] = means.loc[key, 'val_balanced_accuracy_delta'] - margin
        ex, group, model = key
        variants = fold_rows.loc[(fold_rows.experiment == ex) & (fold_rows.group == group) & (fold_rows.model == model)]
        baseline = fold_rows.loc[(fold_rows.experiment == ex) & (fold_rows.group == BASE) & (fold_rows.model == model)]
        means.loc[key, 'validation_folds_improved'] = (variants.set_index('fold').val_balanced_accuracy >
                                                       baseline.set_index('fold').val_balanced_accuracy).sum()
    part2 = pd.read_csv('data_audit.csv')
    reference = part2.loc[part2.measure.eq('mean_val_balanced_accuracy')].set_index('scope').value.astype(float)
    means['part2_full_training_val_balanced_accuracy'] = [reference[f'{ex}/{model}'] for ex, _, model in means.index]
    return means


def choose_for_late_check(means):
    chosen = set()
    rows = means.reset_index()
    rows['simplicity'] = rows.model.map(dict(zip(trainer.MODEL_NAMES, range(len(trainer.MODEL_NAMES)))))
    ascending = [False, True, True, True]
    order = ['val_balanced_accuracy', 'val_log_loss', 'simplicity', 'features']
    for exp, group in [('A', None), ('B', None), ('B', 'external')]:
        pool = rows.loc[rows.experiment.eq(exp) & rows.group.ne(BASE)]
        if group is not None:
            pool = pool.loc[pool.group.eq(group)]
        best = pool.sort_values(order, ascending=ascending).iloc[0]
        chosen.add((best.experiment, best.group, best.model))
    # Lock identical technical enhancements for A and B before scoring the forward block.
    chosen.update((other, group, model) for ex, group, model in list(chosen)
                  if group != 'external' for other in ('A', 'B') if other != ex)
    return sorted(chosen)


def late_check(means, matrices, y, timing, finite):
    chosen = choose_for_late_check(means)
    boundary = pd.Timestamp(LATE_START, tz='UTC')
    train = mature_before(timing, boundary) & finite
    test = timing.close_utc.ge(boundary) & finite
    if not train.any() or not test.any():
        raise ValueError('No matched development data for the forward check')
    controls = {(ex, BASE, model) for ex, _, model in chosen}
    rows = {}
    for ex, group, model in sorted(set(chosen) | controls):
        X = matrices[ex, group]
        fitted = trainer.fit_model(model, X.loc[train], y.loc[train], timing.loc[train], cutoff=boundary)
        prob = fitted.predict_proba(X.loc[test])[:, 1]
        rows[ex, group, model] = dict(
            record='late_development', experiment=ex, group=group, model=model, features=X.shape[1],
            train_n=int(train.sum()), train_start=str(X.loc[train].index[0].date()),
            train_end=str(X.loc[train].index[-1].date()), train_last_label_utc=timing.loc[train].label_end_utc.iloc[-1].isoformat(),
            dev_test_n=int(test.sum()), dev_test_up=int(y.loc[test].sum()),
            dev_test_start=str(X.loc[test].index[0].date()), dev_test_end=str(X.loc[test].index[-1].date()),
            dev_test_last_label_utc=timing.loc[test].label_end_utc.iloc[-1].isoformat(),
            **{f'dev_test_{k}': v for k, v in metric_fields(y.loc[test], prob).items()},
        )
    for ex, group, model in chosen:
        score = rows[ex, group, model]['dev_test_balanced_accuracy']
        baseline_score = rows[ex, BASE, model]['dev_test_balanced_accuracy']
        means.loc[(ex, group, model), 'late_dev_balanced_accuracy_delta'] = score - baseline_score
        rows[ex, group, model]['dev_test_balanced_accuracy_delta'] = score - baseline_score
    return list(rows.values())


def evidence_status(means):
    statuses = {}
    for (ex, group, model), row in means.iterrows():
        if group == BASE:
            statuses[ex, group, model] = 'mandatory_srs'
            continue
        supported = row.val_delta_familywise_lower_95 > 0 and row.late_dev_balanced_accuracy_delta > 0
        if group != 'external':
            other = means.loc[('B' if ex == 'A' else 'A', group, model)]
            supported = supported and other.val_delta_familywise_lower_95 > 0 and other.late_dev_balanced_accuracy_delta > 0
        statuses[ex, group, model] = 'supported_for_followup' if supported else 'research_only'
    means['status'] = pd.Series(statuses)
    return {group for (_, group, _), status in statuses.items() if status == 'supported_for_followup'}


def save_dictionary(path, specs, supported):
    alias = FeatureSpec('williams_r_14_alias', 'oscillators', 'A,B', '14',
                        'Williams %R = 100 * (fractional stochastic %K14 - 1)', 'index points', 'equivalent_alias')
    rows = []
    for spec in [*srs_feature_specs(), *specs, alias]:
        status = spec.role
        if spec.role == 'candidate':
            status = 'supported_for_followup' if spec.group in supported else 'research_only'
        rows.append({**asdict(spec), 'status': status})
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h1', type=Path, default=Path('data/XAUUSD_H1.csv'))
    parser.add_argument('--ext-dir', type=Path, default=Path('ext'))
    parser.add_argument('--work-dir', type=Path, default=Path('outputs/feature_engineering'))
    parser.add_argument('--out', type=Path, default=Path('.'))
    parser.add_argument('--features-only', action='store_true')
    args = parser.parse_args()
    data, candidate = prepare_research(args.h1, args.ext_dir, args.work_dir)
    if args.features_only:
        print(f'Candidate feature sets written under {args.work_dir}')
        return

    _, y, timing = data['A']
    finite, partitions = matched_partitions(timing, candidate.values)
    print(f'Common finite development dates: {int(finite.sum())}/{len(finite)}', flush=True)
    records, predictions, matrices = [], {}, {}
    with threadpool_limits(limits=4):
        for ex, (base, _, _) in data.items():
            matrices[ex, BASE] = base
            for group, names in candidate.groups.items():
                if group != 'external' or ex == 'B':
                    matrices[ex, group] = base.join(candidate.values[names])
            for (experiment, group), X in matrices.items():
                if experiment == ex:
                    evaluate_configuration(ex, group, X, y, timing, partitions, records, predictions)
        means = summarize(records, y, partitions, predictions)
        late = late_check(means, matrices, y, timing, finite)
    supported = evidence_status(means)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat([pd.DataFrame(records), means.reset_index(), pd.DataFrame(late)], ignore_index=True).to_csv(
        args.out / 'feature_ablation_results.csv', index=False, float_format='%.10g')
    save_dictionary(args.out / 'feature_dictionary.csv', candidate.specs, supported)
    print('Groups supported for follow-up:', sorted(supported), flush=True)


if __name__ == '__main__':
    main()
