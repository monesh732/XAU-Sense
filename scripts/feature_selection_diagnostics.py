"""Descriptive diagnostics for fitted development-fold models and feature distributions."""
from __future__ import annotations

from itertools import combinations

import matplotlib
import numpy as np
import pandas as pd
from xgboost import DMatrix

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize


def feature_drift(training, evaluation):
    """Fit bins and scale on training values, then measure the next window."""
    rows = []
    for name, reference in training.items():
        current = evaluation[name]
        tr = reference[np.isfinite(reference)]
        va = current[np.isfinite(current)]
        psi, mean_shift = np.nan, np.nan
        if len(tr) and len(va):
            # Quantile edges for ordinary variables. A constant training value
            # uses a separate bin for exact equality and either side.
            if tr.nunique() == 1:
                point = float(tr.iloc[0])
                a = np.array([0, len(tr), 0])
                b = np.array([va.lt(point).sum(), va.eq(point).sum(), va.gt(point).sum()])
            else:
                edges = np.r_[-np.inf, np.unique(tr.quantile([.2, .4, .6, .8])), np.inf]
                a, b = np.histogram(tr, bins=edges)[0], np.histogram(va, bins=edges)[0]
            p, q = (a + .5) / (a + .5).sum(), (b + .5) / (b + .5).sum()
            psi = float(np.sum((q - p) * np.log(q / p)))
            sd = tr.std(ddof=0)
            mean_shift = float((va.mean() - tr.mean()) / sd) if sd > 0 else np.nan
        rows.append(dict(feature=name, value=psi, standardized_mean_shift=mean_shift,
                         train_missing_rate=1 - len(tr) / len(reference),
                         val_missing_rate=1 - len(va) / len(current)))
    return rows


def block_permutation(fitted, X, y, *, repeats=4, block_size=5, seed=42):
    """Measure held-out balanced-accuracy drops after permuting contiguous blocks."""
    truth = y.to_numpy()
    weights = np.where(truth == 1, .5 / (truth == 1).sum(), .5 / (truth == 0).sum())
    original = (fitted.predict_proba(X)[:, 1] > .5) == truth
    reference = weights @ original
    n = len(X)
    blocks = [np.arange(i, min(n, i + block_size)) for i in range(0, n, block_size)]
    rng = np.random.default_rng(seed)
    indices = [np.concatenate([blocks[i] for i in rng.permutation(len(blocks))]) for _ in range(repeats)]
    values = X.to_numpy()
    scores = []
    # Batch the calls so each forest predicts a few large tables instead of
    # invoking predict_proba separately for each permutation and column.
    names = list(X.columns)
    for start in range(0, len(names), 8):
        cols = range(start, min(start + 8, len(names)))
        altered = []
        for j in cols:
            batch = np.tile(values, (repeats, 1))
            batch[:, j] = np.concatenate([values[i, j] for i in indices])
            altered.append(batch)
        probabilities = fitted.predict_proba(pd.DataFrame(np.vstack(altered), columns=X.columns))[:, 1]
        accuracy = (((probabilities > .5).reshape(len(altered), repeats, n) == truth) @ weights)
        scores.extend(reference - accuracy)
    return [dict(feature=name, value=float(drop.mean()), permutation_sd=float(drop.std(ddof=1)))
            for name, drop in zip(names, scores)]


def tree_shap(fitted, X):
    """Use XGBoost's exact native TreeSHAP implementation on the raw margin."""
    booster = fitted.steps[-1][1].get_booster()
    matrix = DMatrix(X, feature_names=list(X.columns))
    contribution = booster.predict(matrix, pred_contribs=True)
    np.testing.assert_allclose(contribution.sum(axis=1), booster.predict(matrix, output_margin=True),
                               atol=2e-5, rtol=2e-5)
    return pd.DataFrame(contribution[:, :-1], index=X.index, columns=X.columns)


def attribution_figure(contributions, covariates, experiment, out):
    """Show the top mean absolute contributions and signed out-of-fold attributions."""
    figure, (bars, bees) = plt.subplots(1, 2, figsize=(12, 6.7), width_ratios=[1, 1.75], layout='constrained')
    figure.suptitle(f'Experiment {experiment} | XGBoost SRS TreeSHAP', fontsize=15, fontweight='bold')
    order = contributions.abs().mean().nlargest(12).sort_values()
    positions = np.arange(len(order))
    bars.barh(positions, order.values, color='#136c76')
    bars.set_yticks(positions, order.index)
    bars.set_xlabel('Mean absolute contribution (log odds)')
    rng = np.random.default_rng(42)
    scale = Normalize(0, 1)
    cmap = plt.colormaps['coolwarm']
    for i, name in enumerate(order.index):
        vals = contributions[name].to_numpy()
        bees.scatter(vals, i + rng.uniform(-.26, .26, len(vals)), s=9,
                     c=covariates[name].rank(pct=True).to_numpy(), cmap=cmap, norm=scale,
                     alpha=.68, linewidths=0, rasterized=True)
    bees.axvline(0, color='#747d83', linewidth=1)
    bees.set_yticks(positions, [''] * len(positions))
    bees.set_xlabel('Signed contribution to UP log odds')
    color = figure.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=cmap), ax=bees, pad=.02)
    color.set_label('Feature value percentile')
    color.set_ticks([0, 1], labels=['Low', 'High'])
    bars.set_title('Mean magnitude', loc='left', fontsize=11)
    bees.set_title(f'Held-out validation predictions, n={len(contributions)}', loc='left', fontsize=11)
    for axis in (bars, bees):
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.grid(axis='x', alpha=.17)
        axis.set_ylim(-.6, len(positions) - .4)
    figure.savefig(out, dpi=160, facecolor='white')
    plt.close(figure)


def stability_rows(importance):
    """Summarize feature order stability for scores recorded across outer folds."""
    rows = []
    scored = importance.loc[importance.record.isin(['rank', 'permutation', 'shap', 'fitted_importance'])].copy()
    keys = ['record', 'experiment', 'model', 'method']
    for scope, group in scored.groupby(keys, dropna=False, sort=False):
        group = group.assign(rank=group.groupby('fold').value.rank(method='first', ascending=False)) if scope[0] != 'rank' else group
        stable = group.groupby('feature').agg(folds_seen=('fold', 'nunique'), mean_rank=('rank', 'mean'),
                                              rank_sd=('rank', 'std'), mean_value=('value', 'mean'),
                                              value_sd=('value', 'std'), top10_folds=('rank', lambda x: x.le(10).sum()))
        lists = [set(f.loc[f['rank'].le(10), 'feature']) for _, f in group.groupby('fold')]
        jaccard = [len(a & b) / len(a | b) for a, b in combinations(lists, 2)]
        meta = dict(zip(keys, scope))
        row_type = meta.pop('record')
        rows.extend(dict(record='stability', source_record=row_type, feature=feature, **meta, **stats)
                    for feature, stats in stable.to_dict('index').items())
        rows.append(dict(record='pairwise_stability', source_record=row_type, **meta,
                         value=float(np.mean(jaccard)) if jaccard else np.nan))
    return rows
