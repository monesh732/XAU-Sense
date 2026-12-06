"""Causal, opt-in feature groups for the corrected XAUUSD development pipeline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .point_in_time import EXTERNAL_SERIES, utc_series
from .preprocess import EXT_FEATURES, TECH_FEATURES, _wilder, atr


@dataclass(frozen=True)
class FeatureSpec:
    feature: str
    group: str
    experiments: str
    windows_sessions: str
    formula: str
    units: str
    role: str


@dataclass(frozen=True)
class CandidateFeatures:
    values: pd.DataFrame
    specs: tuple[FeatureSpec, ...]

    @property
    def groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for spec in self.specs:
            groups.setdefault(spec.group, []).append(spec.feature)
        return groups


def _ratio(numerator, denominator):
    return numerator / denominator.where(denominator.ne(0))


def _ema(values, window):
    return values.ewm(span=window, adjust=False, min_periods=window).mean()


def _dmi(high, low, close, window=14):
    up, down = high.diff(), -low.diff()
    plus_dm = up.where(up.gt(down) & up.gt(0), 0).where(up.notna())
    minus_dm = down.where(down.gt(up) & down.gt(0), 0).where(down.notna())
    true_range = atr(high, low, close, window)
    plus_di = 100 * _ratio(_wilder(plus_dm, window), true_range)
    minus_di = 100 * _ratio(_wilder(minus_dm, window), true_range)
    total = plus_di + minus_di
    dx = (100 * _ratio((plus_di - minus_di).abs(), total)).mask(total.eq(0), 0)
    return _wilder(dx, window), plus_di, minus_di


def _rsi_centered(close, window):
    d = close.diff()
    up, down = _wilder(d.clip(lower=0), window), _wilder((-d).clip(lower=0), window)
    total = up + down
    return _ratio(up - down, total).mask(total.eq(0), 0)


def build_candidate_features(d1: pd.DataFrame, aligned: pd.DataFrame | None = None) -> CandidateFeatures:
    """Compute groups on intact D1 sessions. The returned frame never contains labels."""
    if not d1.index.is_unique or not d1.index.is_monotonic_increasing:
        raise ValueError('Candidate features require intact, sorted, unique XAUUSD sessions')
    o, h, low, c = d1.open, d1.high, d1.low, d1.close
    lr = np.log(c / c.shift())
    values = {}
    specs = []

    def add(name, value, window, formula, units='ratio'):
        values[name] = value
        specs.append(FeatureSpec(name, group, 'B' if group == 'external' else 'A,B', str(window),
                                 formula, units, 'candidate'))

    group = 'returns_momentum'
    add('fe_roc_2', c.pct_change(2, fill_method=None), 2, 'C / C[t-2] - 1')
    for n in (14, 30, 60):
        add(f'fe_cumlog_{n}', lr.rolling(n).sum(), n, f'Sum of {n} trailing daily gold log returns', 'log return')
    add('fe_lagged_roc_2', c.pct_change(2, fill_method=None).shift(1), '2+1', 'C[t-1] / C[t-3] - 1')
    move3 = lr.rolling(3).sum()
    add('fe_momentum_acceleration_3', move3 - move3.shift(3), 6,
        'Trailing 3-session log return minus the preceding nonoverlapping 3-session return', 'log return')
    direction = np.sign(lr)
    runs = direction.ne(direction.shift()).cumsum()
    add('fe_signed_streak', (direction.groupby(runs).cumcount() + 1) * direction, 'since change',
        'Positive up-streak length, negative down-streak length, flat session resets to zero', 'sessions')
    comparable = direction.notna() & direction.shift().notna()
    repeated = (direction.eq(direction.shift()) & direction.ne(0)).where(comparable)
    add('fe_direction_persistence_10', repeated.rolling(10).mean(), '10 transitions',
        'Fraction of last 10 transitions with unchanged nonzero return sign')
    add('fe_direction_balance_10', direction.rolling(10).mean(), 10, 'Mean of daily return signs')

    group = 'trend'
    sma = {n: c.rolling(n).mean() for n in (5, 20, 50)}
    ema = {n: _ema(c, n) for n in (10, 20, 30)}
    for n in (10, 30):
        add(f'fe_close_ema{n}_distance', c / ema[n] - 1, n, f'C / EMA{n}(C) - 1')
    for name, series in (('sma', sma[20]), ('ema', ema[20])):
        add(f'fe_{name}20_slope_5', np.log(series / series.shift(5)) / 5, '20+5',
            f'5-session log change of {name.upper()}20, divided by 5', 'log return per session')
    above = sma[5].gt(sma[20]).astype(float).where(sma[20].notna())
    add('fe_sma5_sma20_cross', above.diff(), '5,20+1',
        'Change in indicator SMA5 > SMA20, +1 upward cross, -1 downward cross', 'state')
    adx, plus_di, minus_di = _dmi(h, low, c)
    for name, series, formula in (
        ('adx', adx, 'Wilder14 of 100 * abs(DI+ - DI-) / (DI+ + DI-)'),
        ('di_plus', plus_di, '100 * Wilder14(positive directional movement) / ATR14'),
        ('di_minus', minus_di, '100 * Wilder14(negative directional movement) / ATR14'),
    ):
        add(f'fe_{name}_14', series, 14, formula, 'index points')

    group = 'volatility'
    vol5, vol10, vol20 = (lr.rolling(n).std() for n in (5, 10, 20))
    range_log, candle_log = np.log(h / low), np.log(c / o)
    add('fe_atr_5_normalized', atr(h, low, c, 5) / c, 5, 'Wilder ATR5 / C')
    add('fe_realized_rms_10', np.sqrt(lr.pow(2).rolling(10).mean()), 10, 'Square root of mean squared daily log returns')
    add('fe_parkinson_20', np.sqrt(range_log.pow(2).rolling(20).mean() / (4 * np.log(2))), 20,
        'sqrt(mean(log(H/L)^2) / (4 * log(2)))')
    gk = 0.5 * range_log.pow(2) - (2 * np.log(2) - 1) * candle_log.pow(2)
    add('fe_garman_klass_20', np.sqrt(gk.rolling(20).mean().clip(lower=0)), 20,
        'sqrt(mean(0.5 * log(H/L)^2 - (2*log(2)-1) * log(C/O)^2))')
    close_sd = c.rolling(20).std(ddof=0)
    add('fe_bollinger_width_20', 4 * close_sd / sma[20], 20, 'Width of SMA20 ± 2 population SD bands / SMA20')
    vol_ratio = _ratio(vol5, vol20)
    add('fe_volatility_ratio_5_20', vol_ratio, '5,20', 'Sample SD of last 5 log returns / last 20 log returns')
    add('fe_volatility_acceleration_5', vol_ratio.diff(5), '5,20+5', '5-session change of the short-to-long volatility ratio')
    add('fe_volatility_percentile_50', vol10.rolling(50).rank(pct=True), '10+50',
        'Percentile rank of latest 10-session log-return SD among trailing 50 such values')

    group = 'candlesticks'
    bar_range = h - low
    resistance = h.shift().rolling(20).max()
    support = low.shift().rolling(20).min()
    add('fe_close_in_range', _ratio(c - low, bar_range).mask(bar_range.eq(0), .5), 1, '(C - L) / (H - L), midpoint for a flat bar')
    add('fe_opening_gap', np.log(o / c.shift()), 1, 'log(O / preceding D1 close)', 'log return')
    add('fe_body_to_range', _ratio((c - o).abs(), bar_range).mask(bar_range.eq(0), 0), 1, 'abs(C - O) / (H - L), zero for a flat bar')
    add('fe_distance_to_support_20', c / support - 1, '20 prior', 'C / lowest low of preceding 20 sessions - 1')
    add('fe_distance_to_resistance_20', c / resistance - 1, '20 prior', 'C / highest high of preceding 20 sessions - 1')
    breakout = (c - resistance).clip(lower=0) + (c - support).clip(upper=0)
    add('fe_breakout_atr_20', _ratio(breakout, atr(h, low, c, 14)), '20 prior,14',
        'Signed close beyond prior 20-session range divided by ATR14, zero inside range', 'ATR multiples')

    group = 'oscillators'
    hi14, lo14 = h.rolling(14).max(), low.rolling(14).min()
    span14 = hi14 - lo14
    k = _ratio(c - lo14, span14).mask(span14.eq(0), .5)
    tp = (h + low + c) / 3
    tp_mean = tp.rolling(20).mean()
    tp_mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    add('fe_rsi_5_centered', _rsi_centered(c, 5), 5, '2 * Wilder RSI5 / 100 - 1, zero on fully flat history')
    add('fe_stochastic_k_14', k, 14, '(C - trailing low14) / (trailing high14 - trailing low14)')
    add('fe_stochastic_d_3', k.rolling(3).mean(), '14+3', '3-session mean of fractional stochastic %K14')
    add('fe_cci_20_scaled', _ratio(tp - tp_mean, 1.5 * tp_mad).mask(tp_mad.eq(0), 0), 20,
        'CCI / 100 using typical price (H+L+C)/3 and trailing mean absolute deviation')
    add('fe_bollinger_position_20', _ratio(c - sma[20], 2 * close_sd).mask(close_sd.eq(0), 0), 20,
        '(C - SMA20) / (2 * population SD20(C)), zero on a flat window', 'band half-widths')

    group = 'regimes'
    trend = np.where(c.gt(sma[20]) & sma[20].gt(sma[50]), 1,
                     np.where(c.lt(sma[20]) & sma[20].lt(sma[50]), -1, 0))
    add('fe_trend_direction_regime', pd.Series(trend, index=d1.index).where(sma[50].notna()), '20,50',
        '+1 if C > SMA20 > SMA50, -1 for reverse ordering, zero otherwise', 'state')
    strength = pd.Series(np.select([adx.ge(25), adx.le(20)], [1, -1], default=0), index=d1.index)
    add('fe_trend_range_regime', strength.where(adx.notna()), 14,
        '+1 if ADX14 >= 25, -1 if ADX14 <= 20, zero otherwise; fixed cutoffs', 'state')
    vol_past = vol20.shift().rolling(30)
    vol_low, vol_high = vol_past.quantile(.2), vol_past.quantile(.8)
    vol_state = pd.Series(np.select([vol20.gt(vol_high), vol20.lt(vol_low)], [1, -1], default=0), index=d1.index)
    add('fe_volatility_regime', vol_state.where(vol_high.notna()), '20+30 prior',
        '+1 above prior 30-session 80th percentile of vol20, -1 below 20th, zero otherwise', 'state')
    path = lr.abs().rolling(14).sum()
    add('fe_momentum_strength_14', _ratio(lr.rolling(14).sum().abs(), path).mask(path.eq(0), 0), 14,
        'Absolute net log return divided by cumulative absolute daily log returns')

    if aligned is not None:
        if not aligned.index.equals(d1.index) or not utc_series(aligned.close_utc).equals(utc_series(d1.close_utc)):
            raise ValueError('Macro candidates require the same gold session index and prediction clocks')
        group = 'external'
        prediction_time = utc_series(d1.close_utc)
        for name in EXTERNAL_SERIES:
            series = aligned[name]
            available = utc_series(aligned[f'{name}_available_at'])
            if (series.notna() & (available.isna() | available.gt(prediction_time))).any():
                raise ValueError(f'{name} includes observations unavailable at their gold close')
            if name == 'us10y':
                move, move_units = 100 * series.diff(), 'basis points'
                momentum = 100 * series.diff(10)
                momentum_formula = 'US10Y 10-session yield difference * 100'
            elif name == 'vix':
                move, move_units = series.diff(), 'VIX points'
                momentum = series.pct_change(10, fill_method=None)
                momentum_formula = 'VIX / VIX[t-10] - 1'
            else:
                move, move_units = np.log(series / series.shift()), 'log return'
                momentum = c.pct_change(10, fill_method=None) - series.pct_change(10, fill_method=None)
                momentum_formula = f'10-session gold percentage return minus {name} percentage return'
            add(f'fe_{name}_move_lag1', move.shift(), '1+1', f'Preceding aligned {name} daily move', move_units)
            add(f'fe_{name}_volatility_20', move.rolling(20).std(), 20, f'Sample SD of trailing daily {name} moves', move_units)
            add(f'fe_{name}_momentum_10', momentum, 10, momentum_formula, 'basis points' if name == 'us10y' else 'ratio')
            add(f'fe_gold_{name}_corr_20', lr.rolling(20).corr(move).clip(-1, 1), 20,
                f'Pearson correlation of gold log returns and aligned {name} daily moves', 'correlation')
            obs = pd.to_datetime(aligned[f'{name}_obs_date'], utc=True)
            if (series.notna() & (obs.isna() | obs.gt(prediction_time))).any():
                raise ValueError(f'{name} observation date is missing or later than the gold close')
            add(f'fe_{name}_observation_age', (prediction_time - obs).dt.total_seconds() / 3600,
                1, 'Gold UTC close minus selected observation-date midnight UTC', 'hours')
            if name in {'dxy', 'us10y'}:
                change = lr.rolling(10).corr(move).clip(-1, 1) - lr.rolling(30).corr(move).clip(-1, 1)
                add(f'fe_gold_{name}_corr_spread_10_30', change, '10,30',
                    f'Gold/{name} trailing correlation over 10 sessions minus 30 sessions', 'correlation difference')
        gsr_log = np.log(c / aligned.silver)
        add('fe_gold_silver_ratio_distance_20', gsr_log - gsr_log.rolling(20).mean(), 20,
            'Log gold-to-silver ratio minus its 20-session moving mean', 'log ratio')

    result = pd.DataFrame(values, index=d1.index).replace([np.inf, -np.inf], np.nan)
    return CandidateFeatures(result, tuple(specs))


def srs_feature_specs() -> list[FeatureSpec]:
    """Describe the production-compatible SRS feature allowlists in schema order."""
    specs = {}

    def add(name, group, window, formula, units='ratio'):
        specs[name] = FeatureSpec(name, group, 'A,B' if name in TECH_FEATURES else 'B',
                                  str(window), formula, units, 'mandatory_srs')

    add('ret_log_1', 'returns_momentum', 1, 'log(C / C[t-1])', 'log return')
    add('ret_pct_1', 'returns_momentum', 1, 'C / C[t-1] - 1')
    for lag in range(1, 6):
        add(f'ret_log_lag{lag}', 'returns_momentum', f'1+{lag}', f'Daily log return lagged by {lag} sessions', 'log return')
    for n in (3, 5, 10, 20):
        add(f'mom_{n}', 'returns_momentum', n, f'C / C[t-{n}] - 1')
    for n in (5, 10, 20, 50):
        add(f'close_sma{n}_ratio', 'trend', n, f'C / SMA{n}(C) - 1')
    for fast, slow in ((5, 20), (20, 50)):
        add(f'sma{fast}_sma{slow}_ratio', 'trend', f'{fast},{slow}', f'SMA{fast} / SMA{slow} - 1')
    add('rsi_14', 'oscillators', 14, 'Wilder RSI14 of close changes', 'index points')
    for name, formula in [('macd', 'MACD / C'), ('macd_signal', 'EMA9(MACD) / C'),
                          ('macd_hist', '(MACD - EMA9(MACD)) / C')]:
        add(name, 'trend', '12,26,9', formula + '; MACD = EMA12(C) - EMA26(C)')
    add('atr_14_pct', 'volatility', 14, 'Wilder ATR14 / C')
    for n in (5, 10, 20):
        add(f'vol_{n}', 'volatility', n, f'Trailing sample SD of {n} daily log returns')
    for name, formula in [('range_pct', '(H - L) / C'), ('body_pct', '(C - O) / C'),
                          ('upper_wick_pct', '(H - max(O,C)) / C'), ('lower_wick_pct', '(min(O,C) - L) / C')]:
        add(name, 'candlesticks', 1, formula)
    add('tickvol_z20', 'activity', 20, 'Tick volume z-score using trailing 20 sessions', 'standard deviations')
    add('dow', 'calendar', 1, 'Monday=0 through Friday=4', 'weekday index')
    for name in ('dxy', 'spx', 'silver'):
        for n in (1, 5):
            add(f'{name}_ret{n}', 'external', n, f'log(aligned {name} / aligned {name}[t-{n}])', 'log return')
    for name, units, scale in [('vix', 'index points', 1), ('us10y', 'basis points', 100)]:
        add(f'{name}_level', 'external', 1, f'Latest as-of {name} observation', 'percent yield' if name == 'us10y' else units)
        for n in (1, 5):
            add(f'{name}_chg{n}', 'external', n, f'{scale} * (aligned {name} - aligned {name}[t-{n}])', units)
    add('gold_silver_ratio', 'external', 1, 'C / aligned silver close')
    add('gold_silver_ratio_chg5', 'external', 5, 'Gold/silver ratio / ratio five sessions ago - 1')
    return [specs[col] for col in TECH_FEATURES + EXT_FEATURES]
