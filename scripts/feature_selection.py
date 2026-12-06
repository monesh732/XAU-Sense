"""Run nested chronological feature selection and diagnose fitted SRS controls."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits

from models import train_experiments as trainer
from models.feature_selection import (COUNTS, NESTED, RANKERS, RAW, SCREENED, SRS,
                                      experiment_columns, rank_technical, schema_fingerprint,
                                      screen_technical, validate_selected_schema)
from preprocess import EXT_FEATURES, HORIZON, TECH_FEATURES
from preprocess.point_in_time import DEVELOPMENT_CUTOFF, mature_before
from scripts.feature_ablation import (BASE as BOOTSTRAP_CONTROL, LATE_START, bootstrap_deltas,
                                      matched_partitions, metric_fields, prepare_research)
from scripts.feature_selection_diagnostics import (attribution_figure, block_permutation, feature_drift,
                                                   stability_rows, tree_shap)

KEYS = ['experiment', 'policy', 'model']
EXPERIMENTS = ('A', 'B')
MODEL_ORDER = {name: i for i, name in enumerate(trainer.MODEL_NAMES)}


@dataclass(frozen=True)
class Recipe:
    method: str
    count: int | None = None

    @property
    def family(self):
        return self.method if self.count is None else f'top_{self.count}'


@dataclass(frozen=True)
class Study:
    technical: pd.DataFrame
    external: pd.DataFrame
    audit_features: pd.DataFrame
    y: pd.Series
    timing: pd.DataFrame

    def matrix(self, ex, features):
        ordered = experiment_columns(features, ex, self.technical.columns)
        return self.technical[ordered] if ex == 'A' else self.technical[features].join(self.external[EXT_FEATURES])


def candidate_recipes():
    return [Recipe(SRS), Recipe(RAW), Recipe(SCREENED),
            *(Recipe(method, count) for count in COUNTS for method in RANKERS)]


def feature_list(recipe, technical, screened, ranks):
    if recipe.method == SRS:
        return list(TECH_FEATURES)
    if recipe.method == RAW:
        return list(technical)
    if recipe.method == SCREENED:
        return list(screened)
    selected = set(ranks[recipe.method].index[:recipe.count])
    return [name for name in technical if name in selected]


def inner_partitions(training_timing):
    cv = TimeSeriesSplit(n_splits=2, test_size=max(1, int(.18 * len(training_timing))), gap=HORIZON)
    for left, right in cv.split(training_timing):
        cutoff = training_timing.close_utc.iloc[right[0]]
        eligible = mature_before(training_timing.iloc[left], cutoff).to_numpy()
        yield left[eligible], right


def inner_tournament(study, outer_train, label):
    recipes = candidate_recipes()
    results = []
    for fold, (left, right) in enumerate(inner_partitions(study.timing.iloc[outer_train]), 1):
        tr, va = outer_train[left], outer_train[right]
        screened, _ = screen_technical(study.technical.iloc[tr])
        ranks = rank_technical(screened, study.y.iloc[tr])
        cutoff = study.timing.close_utc.iloc[va[0]]
        metrics_cache = {}
        for recipe in recipes:
            features = feature_list(recipe, study.technical.columns, screened.columns, ranks)
            for ex in EXPERIMENTS:
                key = ex, tuple(features)
                if key not in metrics_cache:
                    X = study.matrix(ex, features)
                    fit = trainer.fit_model('logreg', X.iloc[tr], study.y.iloc[tr], study.timing.iloc[tr], cutoff=cutoff)
                    probability = fit.predict_proba(X.iloc[va])[:, 1]
                    metrics_cache[key] = metric_fields(study.y.iloc[va], probability)
                scores = metrics_cache[key]
                results.append(dict(record='inner_validation', context=str(label), experiment=ex, policy=recipe.family,
                                    model='logreg', method=recipe.method, requested_count=recipe.count,
                                    technical_count=len(features), features=len(features) + (len(EXT_FEATURES) if ex == 'B' else 0),
                                    inner_fold=fold, train_n=len(tr), val_n=len(va),
                                    train_last_label_utc=study.timing.label_end_utc.iloc[tr[-1]].isoformat(),
                                    val_start=str(study.y.index[va[0]].date()), val_end=str(study.y.index[va[-1]].date()),
                                    val_balanced_accuracy=scores['balanced_accuracy'], val_log_loss=scores['log_loss']))

    table = pd.DataFrame(results)
    means = table.groupby(['policy', 'method'], sort=False)[['val_balanced_accuracy', 'val_log_loss', 'technical_count']].mean()

    def rank(recipe):
        score = means.loc[(recipe.family, recipe.method)]
        return -score.val_balanced_accuracy, score.val_log_loss, score.technical_count, recipes.index(recipe)

    chosen = {f'top_{n}': min((r for r in recipes if r.count == n), key=rank) for n in COUNTS}
    chosen.update({name: Recipe(name) for name in (SRS, RAW, SCREENED)})
    chosen[NESTED] = min(recipes, key=rank)
    return chosen, results


def score(fit, X, y, train, val):
    fields = {}
    for partition, ids in [('train', train), ('val', val)]:
        probabilities = fit.predict_proba(X.iloc[ids])[:, 1]
        truth = y.iloc[ids]
        fields.update({f'{partition}_{k}': v for k, v in metric_fields(truth, probabilities).items()})
        fields.update({f'{partition}_n': len(ids), f'{partition}_up': int(truth.sum()),
                       f'{partition}_start': str(truth.index[0].date()), f'{partition}_end': str(truth.index[-1].date())})
    fields['train_val_accuracy_gap'] = fields['train_accuracy'] - fields['val_accuracy']
    fields['train_val_balanced_accuracy_gap'] = fields['train_balanced_accuracy'] - fields['val_balanced_accuracy']
    return fields, probabilities


def annotate_srs_importance(fit, model, ex, fold, X_val, y_val, importance, plot_data):
    common = dict(experiment=ex, model=model, fold=fold)
    importance.extend(dict(row, record='permutation', method='blocked_accuracy_drop', **common)
                      for row in block_permutation(fit, X_val, y_val, seed=42 + fold))
    if model == 'xgb':
        estimator = fit.steps[-1][1]
        series = pd.Series(estimator.feature_importances_, index=X_val.columns)
        native = tree_shap(fit, X_val)
        plot_data[ex].append((native, X_val))
        for name, value in native.abs().mean().items():
            importance.append(dict(record='shap', method='tree_shap_abs_log_odds', feature=name, value=value, **common))
        method = 'gain'
    else:
        estimators = [piece.estimator.steps[-1][1] for piece in fit.calibrated_classifiers_]
        if model == 'rf':
            vector = np.mean([m.feature_importances_ for m in estimators], axis=0)
            method = 'impurity'
        else:
            vector = np.mean([np.abs(m.coef_[0]) for m in estimators], axis=0)
            method = 'absolute_standardized_coefficient'
        series = pd.Series(vector, index=X_val.columns)
    importance.extend(dict(record='fitted_importance', method=method, feature=name, value=value, **common)
                      for name, value in series.items())


def compare_outer(study, partitions, parent_partitions, out):
    rows, importance, memberships, predictions = [], [], {}, {}
    plot_data = {ex: [] for ex in EXPERIMENTS}
    for fold, ((tr, va, _), (parent_tr, parent_va, _)) in enumerate(zip(partitions, parent_partitions), 1):
        print(f'Outer fold {fold}: selecting within {len(tr)} training rows', flush=True)
        chosen, inner_rows = inner_tournament(study, tr, fold)
        rows.extend(inner_rows)
        screened, screen = screen_technical(study.technical.iloc[tr])
        ranks = rank_technical(screened, study.y.iloc[tr])
        for row in screen.to_dict('records'):
            importance.append(dict(row, record='screen', fold=fold, experiment='A,B', method='training_filter'))
        for method, ranked in ranks.items():
            for rank, (name, value) in enumerate(ranked.items(), 1):
                importance.append(dict(record='rank', fold=fold, method=method, experiment='A,B', model='ranking_proxy',
                                       feature=name, rank=rank, value=value, nonzero=int(value != 0)))
        for row in feature_drift(study.audit_features.iloc[parent_tr], study.audit_features.iloc[parent_va]):
            importance.append(dict(row, record='drift', fold=fold, experiment='audit_pool', method='train_bin_psi'))
        cache = {}
        for policy, recipe in chosen.items():
            features = feature_list(recipe, study.technical.columns, screened.columns, ranks)
            memberships[fold, policy] = features
            for ex in EXPERIMENTS:
                X = study.matrix(ex, features)
                for name in trainer.MODEL_NAMES:
                    key = ex, name, tuple(features)
                    if key not in cache:
                        start = perf_counter()
                        fit = trainer.fit_model(name, X.iloc[tr], study.y.iloc[tr], study.timing.iloc[tr],
                                                cutoff=study.timing.close_utc.iloc[va[0]])
                        seconds = perf_counter() - start
                        metrics, probability = score(fit, X, study.y, tr, va)
                        cache[key] = (seconds, metrics, probability)
                        if policy == SRS:
                            annotate_srs_importance(fit, name, ex, fold, X.iloc[va], study.y.iloc[va], importance, plot_data)
                    seconds, metrics, probability = cache[key]
                    predictions.setdefault((ex, BOOTSTRAP_CONTROL if policy == SRS else policy, name), []).append(probability > .5)
                    rows.append(dict(record='outer_fold', fold=fold, experiment=ex, policy=policy,
                                     chosen_policy=recipe.family, method=recipe.method, model=name,
                                     requested_count=recipe.count, features=X.shape[1], technical_count=len(features),
                                     fit_seconds=seconds, selected_technical=json.dumps(features),
                                     train_last_label_utc=study.timing.label_end_utc.iloc[tr[-1]].isoformat(),
                                     val_first_close_utc=study.timing.close_utc.iloc[va[0]].isoformat(), **metrics))
        print(f'Outer fold {fold}: completed {len(chosen)} policies', flush=True)
    for ex, folds in plot_data.items():
        contribution = pd.concat([f[0] for f in folds])
        values = pd.concat([f[1] for f in folds])
        attribution_figure(contribution, values, ex, out / f'shap_summary_{ex}.png')
    return rows, importance, memberships, predictions


def summarize_outer(rows, memberships, predictions, y, partitions):
    fold = rows[rows.record.eq('outer_fold')]
    summary = fold.groupby(KEYS, sort=False).mean(numeric_only=True).drop(columns='fold')
    for metric in ['balanced_accuracy', 'accuracy', 'f1', 'roc_auc', 'log_loss']:
        summary[f'val_{metric}_std'] = fold.groupby(KEYS)[f'val_{metric}'].std()
    summary['record'] = 'outer_summary'
    summary['val_balanced_accuracy_delta'] = [row.val_balanced_accuracy - summary.loc[(ex, SRS, model), 'val_balanced_accuracy']
                                                for (ex, _, model), row in summary.iterrows()]
    tests, sampled = bootstrap_deltas(y, partitions, predictions)
    center = sampled - sampled.mean(axis=0)
    margin = np.quantile(center.max(axis=1), .95)
    ci = np.quantile(sampled, [.025, .975], axis=0)
    for i, key in enumerate(tests):
        summary.loc[key, 'paired_ci_low'] = ci[0, i]
        summary.loc[key, 'paired_ci_high'] = ci[1, i]
        summary.loc[key, 'familywise_lower_95'] = summary.loc[key, 'val_balanced_accuracy_delta'] - margin
    for (_, policy, _), _ in summary.iterrows():
        sets = [set(features) for (_, variant), features in memberships.items() if policy == variant]
        overlaps = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
        summary.loc[(slice(None), policy, slice(None)), 'technical_jaccard'] = np.mean(overlaps)
    return summary


def late_check(study, summary, finite):
    joint = summary.reset_index().query('policy != @SRS').groupby(['policy', 'model'], as_index=False).agg(
        balanced=('val_balanced_accuracy', 'mean'), loss=('val_log_loss', 'mean'), count=('technical_count', 'mean'))
    joint['simplicity'] = joint.model.map(MODEL_ORDER)
    best = joint.sort_values(['balanced', 'loss', 'simplicity', 'count'], ascending=[False, True, True, True]).iloc[0]
    policy, model = best.policy, best.model
    boundary = pd.Timestamp(LATE_START, tz='UTC')
    tr = np.flatnonzero((mature_before(study.timing, boundary) & finite).to_numpy())
    va = np.flatnonzero((study.timing.close_utc.ge(boundary) & finite).to_numpy())
    chosen, inner_rows = inner_tournament(study, tr, 'late_development')
    screened, _ = screen_technical(study.technical.iloc[tr])
    ranks = rank_technical(screened, study.y.iloc[tr])
    features = feature_list(chosen[policy], study.technical.columns, screened.columns, ranks)
    rows = []
    for ex in EXPERIMENTS:
        for variant, columns in [(SRS, list(TECH_FEATURES)), (policy, features)]:
            X = study.matrix(ex, columns)
            fit = trainer.fit_model(model, X.iloc[tr], study.y.iloc[tr], study.timing.iloc[tr], cutoff=boundary)
            result, _ = score(fit, X, study.y, tr, va)
            rows.append(dict(record='late_development', experiment=ex, policy=variant, model=model,
                             technical_count=len(columns), features=X.shape[1], selected_technical=json.dumps(columns),
                             train_last_label_utc=study.timing.label_end_utc.iloc[tr[-1]].isoformat(),
                             val_first_close_utc=study.timing.close_utc.iloc[va[0]].isoformat(), **result))
        control, candidate = rows[-2:]
        candidate['val_balanced_accuracy_delta'] = candidate['val_balanced_accuracy'] - control['val_balanced_accuracy']
    return policy, model, rows, inner_rows


def design_schema(study, summary, contender, model, late, finite, memberships):
    baseline_models = {ex: summary.loc[(ex, SRS)].reset_index().assign(
        simplicity=lambda f: f.model.map(MODEL_ORDER)).sort_values(
            ['val_balanced_accuracy', 'val_log_loss', 'simplicity'], ascending=[False, True, True]).iloc[0].model
                       for ex in EXPERIMENTS}
    validation_checks = []
    for ex in EXPERIMENTS:
        record = summary.loc[(ex, contender, model)]
        best_srs = summary.loc[(ex, SRS, baseline_models[ex])].val_balanced_accuracy
        late_delta = next(r['val_balanced_accuracy_delta'] for r in late if r['experiment'] == ex and r['policy'] == contender)
        validation_checks.append(dict(experiment=ex, familywise_lower_95=float(record.familywise_lower_95),
                                      late_delta=float(late_delta), nested_val=float(record.val_balanced_accuracy),
                                      strongest_srs_val=float(best_srs)))
    support = all(r['familywise_lower_95'] > 0 and r['late_delta'] > 0 and r['nested_val'] >= r['strongest_srs_val']
                  for r in validation_checks)
    technical = list(TECH_FEATURES)
    if support:
        tr = np.flatnonzero(finite.to_numpy())
        chosen, _ = inner_tournament(study, tr, 'final_schema')
        screened, _ = screen_technical(study.technical.iloc[tr])
        ranks = rank_technical(screened, study.y.iloc[tr])
        technical = feature_list(chosen[contender], study.technical.columns, screened.columns, ranks)
    schemas = {}
    for ex in EXPERIMENTS:
        original = experiment_columns(list(TECH_FEATURES), ex)
        current = experiment_columns(technical, ex, study.technical.columns)
        schemas[ex] = dict(model=model if support else baseline_models[ex], feature_count=len(current),
                           original_feature_count=len(original), features=current, removed_srs=[c for c in original if c not in current],
                           added=[c for c in current if c not in original],
                           sha256=schema_fingerprint(current))
    schema = dict(schema_version=1, instrument='XAUUSD', timeframe='D1', horizon_sessions=HORIZON,
                  target='1 if Close(t+3) > Close(t), else 0', cutoff_utc=DEVELOPMENT_CUTOFF + 'T00:00:00Z',
                  selection='validated_subset' if support else 'retain_srs', experiments=schemas,
                  mandatory_external_columns=EXT_FEATURES, separate_risk_input='vol_20',
                  evaluated_technical_pool=list(study.technical.columns),
                  exploratory_contender=dict(policy=contender, model=model, evidence=validation_checks,
                                             outer_technical_features={str(fold): cols for (fold, policy), cols in memberships.items()
                                                                       if policy == contender}))
    return validate_selected_schema(schema)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('.'))
    parser.add_argument('--work-dir', type=Path, default=Path('outputs/feature_selection'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, candidates = prepare_research(Path('data/XAUUSD_H1.csv'), Path('ext'), args.work_dir)
    a, y, timing = data['A']
    b = data['B'][0]
    technical_names = [s.feature for s in candidates.specs if s.experiments == 'A,B']
    study = Study(a.join(candidates.values[technical_names]), b[EXT_FEATURES], b.join(candidates.values), y, timing)
    finite, partitions = matched_partitions(timing, candidates.values)
    parent = trainer.mature_splits(timing, DEVELOPMENT_CUTOFF)
    print(f'Matched dates: {int(finite.sum())}/{len(y)}; screened technical pool: {study.technical.shape[1]}', flush=True)
    with threadpool_limits(limits=4):
        rows, importance, memberships, predictions = compare_outer(study, partitions, parent, args.out)
        results = pd.DataFrame(rows)
        summary = summarize_outer(results, memberships, predictions, y, partitions)
        print('Outer validation complete; scoring one locked policy on later development dates', flush=True)
        policy, model, late, inner = late_check(study, summary, finite)
        schema = design_schema(study, summary, policy, model, late, finite, memberships)
    table = pd.DataFrame(importance)
    pd.concat([table, pd.DataFrame(stability_rows(table))], ignore_index=True).to_csv(
        args.out / 'feature_importance.csv', index=False, float_format='%.10g')
    pd.concat([results, summary.reset_index(), pd.DataFrame(inner), pd.DataFrame(late)], ignore_index=True).to_csv(
        args.out / 'feature_selection_results.csv', index=False, float_format='%.10g')
    (args.out / 'selected_features.json').write_text(json.dumps(schema, indent=2) + '\n', encoding='utf-8')
    print('Schema decision:', schema['selection'], '| Locked contender:', policy, model, flush=True)


if __name__ == '__main__':
    main()
