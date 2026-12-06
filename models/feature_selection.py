"""Training-only screening, rankings and schema validation for XAU Sense."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from preprocess import BACKTEST_COLS, EXT_FEATURES, TECH_FEATURES

COUNTS = (10, 15, 20, 30, 50)
RANKERS = ('mi', 'rfe', 'l1', 'rf', 'xgb')
SRS = 'srs'
RAW = 'all_raw'
SCREENED = 'all_screened'
NESTED = 'nested_auto'
SEED = 42
MAX_MISSING = .25
DOMINANT_SHARE = .99
MAX_ABS_CORRELATION = .98


def screen_technical(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit missingness, constant and collinearity rules on a training window."""
    clean = X.replace([np.inf, -np.inf], np.nan)
    rows = {}
    eligible = []
    for name, values in clean.items():
        present = values.dropna()
        share = present.value_counts(normalize=True).max() if len(present) else np.nan
        missing = float(values.isna().mean())
        reason = 'kept'
        if missing > MAX_MISSING:
            reason = 'missing'
        elif present.nunique() <= 1:
            reason = 'constant'
        elif share >= DOMINANT_SHARE:
            reason = 'near_constant'
        else:
            eligible.append(name)
        rows[name] = dict(feature=name, reason=reason, train_missing_rate=missing,
                          train_dominant_share=share, correlated_with=None, abs_pearson=np.nan)

    numeric = clean[eligible].fillna(clean[eligible].median())
    correlation = numeric.corr().abs()
    kept = []
    # Schema order gives SRS features priority over redundant candidate features.
    for name in eligible:
        redundant = next((other for other in kept if correlation.loc[name, other] >= MAX_ABS_CORRELATION), None)
        if redundant is None:
            kept.append(name)
        else:
            rows[name].update(reason='correlated', correlated_with=redundant,
                              abs_pearson=correlation.loc[name, redundant])
    if not kept:
        raise ValueError('No technical predictors survived the training screen')
    return numeric[kept], pd.DataFrame(rows.values())


def rank_technical(X: pd.DataFrame, y: pd.Series) -> dict[str, pd.Series]:
    """Fit five fixed rankers on screened training predictors and labels."""
    if not X.index.equals(y.index) or not np.isfinite(X).all().all() or y.nunique() != 2:
        raise ValueError('Ranking requires finite, aligned training predictors and both classes')
    scaled = StandardScaler().fit_transform(X)
    discrete = X.columns.isin(['dow', 'fe_signed_streak', 'fe_sma5_sma20_cross',
                               'fe_trend_direction_regime', 'fe_trend_range_regime', 'fe_volatility_regime'])
    mi_input = scaled.copy()
    for position in np.flatnonzero(discrete):
        mi_input[:, position] = pd.factorize(X.iloc[:, position], sort=True)[0]
    mi = mutual_info_classif(mi_input, y, discrete_features=discrete, n_neighbors=3, random_state=SEED)
    l2 = LogisticRegression(C=.1, max_iter=1000, class_weight='balanced', random_state=SEED)
    rfe = RFE(l2, n_features_to_select=1, step=4).fit(scaled, y)
    full_strength = np.abs(l2.fit(scaled, y).coef_[0])
    rfe_order = np.lexsort((-full_strength, rfe.ranking_))
    l1 = LogisticRegression(C=.25, solver='liblinear', l1_ratio=1, class_weight='balanced',
                            max_iter=1000, random_state=SEED).fit(scaled, y)
    rf = RandomForestClassifier(n_estimators=120, max_depth=6, min_samples_leaf=12, max_features='sqrt',
                                class_weight='balanced', n_jobs=1, random_state=SEED).fit(X, y)
    xgb = XGBClassifier(n_estimators=140, max_depth=3, learning_rate=.05, min_child_weight=5,
                        subsample=.8, colsample_bytree=.8, n_jobs=1, tree_method='hist',
                        importance_type='gain', random_state=SEED).fit(X, y)

    def ordered(values):
        return pd.Series(values, index=X.columns).sort_values(ascending=False, kind='stable')

    return {'mi': ordered(mi), 'rfe': pd.Series(-rfe.ranking_[rfe_order], index=X.columns[rfe_order]),
            'l1': ordered(np.abs(l1.coef_[0])), 'rf': ordered(rf.feature_importances_),
            'xgb': ordered(xgb.feature_importances_)}


def experiment_columns(technical: list[str], experiment: str, allowed=TECH_FEATURES) -> list[str]:
    if experiment not in {'A', 'B'}:
        raise ValueError('Expected Experiment A or B')
    if len(set(technical)) != len(technical) or not technical:
        raise ValueError('Technical features must be nonempty and unique')
    if set(technical).intersection([*BACKTEST_COLS, *EXT_FEATURES, 'y', 'close', 'close_utc', 'label_end_utc']):
        raise ValueError('External and outcome fields cannot be technical inputs')
    if not set(technical).issubset(allowed):
        raise ValueError('Unsupported technical feature name')
    return technical + (list(EXT_FEATURES) if experiment == 'B' else [])


def schema_fingerprint(columns):
    return hashlib.sha256(json.dumps(columns, separators=(',', ':')).encode()).hexdigest()


def validate_selected_schema(schema):
    """Validate paired column order, mandatory market inputs and schema fingerprints."""
    all_technical = schema['evaluated_technical_pool']
    a, b = (schema['experiments'][ex] for ex in ('A', 'B'))
    if schema['mandatory_external_columns'] != EXT_FEATURES or schema['separate_risk_input'] != 'vol_20':
        raise ValueError('The SRS external block and separate volatility input are mandatory')
    if b['features'] != experiment_columns(a['features'], 'B', all_technical):
        raise ValueError('B must use the identical A technical schema plus all mandatory external columns')
    for ex, spec in [('A', a), ('B', b)]:
        original = experiment_columns(TECH_FEATURES, ex)
        cols = spec['features']
        if (spec['feature_count'] != len(cols) or spec['original_feature_count'] != len(original)
                or spec['sha256'] != schema_fingerprint(cols)):
            raise ValueError('Feature count or ordered schema fingerprint does not match')
        if spec['removed_srs'] != [c for c in original if c not in cols] or spec['added'] != [c for c in cols if c not in original]:
            raise ValueError('Schema differences do not match reported additions and removals')
        if schema['selection'] == 'retain_srs' and cols != original:
            raise ValueError('A retained SRS schema must preserve its original columns and order')
    return schema
