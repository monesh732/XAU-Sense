"""Input boundaries and point-in-time external observations for XAU Sense."""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

DEVELOPMENT_CUTOFF = '2026-01-01'
MARKET_TIMEZONE = 'America/New_York'
EXTERNAL_SERIES = ('dxy', 'vix', 'us10y', 'spx', 'silver')
_ISO_DATE = re.compile(rb'\d{4}-\d{2}-\d{2}')
_TZ_SUFFIX = r'(?:Z|[+-]\d{2}:?\d{2})$'


def csv_prefix(path, before: str | None = None) -> io.BytesIO:
    """Read dates in ascending order and stop before the first excluded row's payload.

    Bounded snapshots must have an unquoted ISO observation date in column one.
    A date can repeat for intraday bars or vintage events for the same observation.
    """
    if before is None:
        return io.BytesIO(Path(path).read_bytes())
    boundary = pd.Timestamp(before).strftime('%Y-%m-%d').encode('ascii')
    result = io.BytesIO()
    with Path(path).open('rb', buffering=0) as source:
        result.write(source.readline())
        previous = b''
        while date := source.read(10):
            if not _ISO_DATE.fullmatch(date) or date < previous:
                raise ValueError(f'{path}: bounded CSV requires ISO dates in ascending order in column one')
            if date >= boundary:
                break
            result.write(date + source.readline())
            previous = date
    result.seek(0)
    return result


def utc_series(values: pd.Series) -> pd.Series:
    """Parse only explicit UTC/offset timestamps and normalize to nanosecond UTC."""
    text = values.astype('string').str.strip()
    populated = text.notna() & text.ne('')
    if (populated & ~text.str.contains(_TZ_SUFFIX, na=False)).any():
        raise ValueError('Timestamps require an explicit UTC offset')
    return pd.to_datetime(text.where(populated), utc=True, format='mixed').astype('datetime64[ns, UTC]')


def next_ny_day(date: pd.Series) -> pd.Series:
    return ((date + pd.Timedelta(days=1)).dt.tz_localize(MARKET_TIMEZONE)
            .dt.tz_convert('UTC').astype('datetime64[ns, UTC]'))


def external_events(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Normalize known release events, including revisions, and conservative market fallbacks.

    A date-only economic value has no usable vintage. An ALFRED realtime start
    supplies a release date, so allow the value from midnight NY the following day.
    """
    out = pd.DataFrame({'obs_date': pd.to_datetime(frame['obs_date']).dt.normalize(),
                        name: pd.to_numeric(frame[name], errors='coerce').astype(float)})
    missing_times = pd.Series(pd.NaT, index=frame.index, dtype='datetime64[ns, UTC]')
    known = utc_series(frame['available_at']) if 'available_at' in frame else missing_times
    out['available_at'] = known
    out['availability_basis'] = np.where(known.notna(), 'timestamp', '')
    if 'realtime_start' in frame:
        vintage = pd.to_datetime(frame['realtime_start'], format='%Y-%m-%d')
        if (vintage.notna() & vintage.lt(out.obs_date)).any():
            raise ValueError(f'{name}: vintage date precedes observation date')
        fallback = next_ny_day(vintage)
        use_vintage = known.isna() & fallback.notna()
        out.loc[use_vintage, 'available_at'] = fallback[use_vintage]
        out.loc[use_vintage, 'availability_basis'] = 'vintage_date_next_ny_day'
    if name != 'us10y':
        use_prior = out.available_at.isna()
        out.loc[use_prior, 'available_at'] = next_ny_day(out.obs_date)[use_prior]
        out.loc[use_prior, 'availability_basis'] = 'observation_date_next_ny_day'

    valid = np.isfinite(out[name])
    if name in {'dxy', 'spx', 'silver'}:
        valid &= out[name].gt(0)
    elif name == 'vix':
        valid &= out[name].ge(0)
    out = out.loc[valid].dropna(subset=['obs_date', 'available_at'])
    if out.empty and name == 'us10y':
        raise ValueError('US10Y requires timestamped release events or ALFRED real-time vintages')
    if (out.available_at.dt.tz_convert(None).dt.normalize() < out.obs_date).any():
        raise ValueError(f'{name}: availability precedes observation date')
    keys = ['obs_date', 'available_at']
    if out.groupby(keys)[name].nunique().gt(1).any():
        raise ValueError(f'{name}: conflicting values at the same observation and release time')
    return out.drop_duplicates(keys).sort_values(['available_at', 'obs_date'])


def align_external(daily: pd.DataFrame, sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    result = daily.reset_index().sort_values('close_utc')
    result['close_utc'] = utc_series(result['close_utc'])
    for name, source in sources.items():
        events = external_events(source, name)
        if 'availability_basis' in source:
            basis = source.drop_duplicates(['obs_date', 'available_at']).set_index(['obs_date', 'available_at'])
            keys = pd.MultiIndex.from_frame(events[['obs_date', 'available_at']])
            events['availability_basis'] = basis['availability_basis'].reindex(keys).to_numpy()
        # An old-date revision never replaces a newer observation already known.
        events = events[events.obs_date.eq(events.obs_date.cummax())]
        tagged = events.rename(columns={c: f'{name}_{c}' for c in ('obs_date', 'available_at', 'availability_basis')})
        result = pd.merge_asof(result, tagged, left_on='close_utc', right_on=f'{name}_available_at',
                               direction='backward')
    return result.set_index(daily.index.name or 'index').sort_index().rename_axis(daily.index.name)


def mature_before(timing: pd.DataFrame, cutoff) -> pd.Series:
    """Require both signal and realized outcome to precede an exclusive UTC boundary."""
    boundary = pd.Timestamp(cutoff)
    boundary = boundary.tz_localize('UTC') if boundary.tzinfo is None else boundary.tz_convert('UTC')
    return timing.close_utc.lt(boundary) & timing.label_end_utc.lt(boundary)


def validate_timing(timing: pd.DataFrame) -> pd.DataFrame:
    if not timing.index.is_unique or not timing.index.is_monotonic_increasing:
        raise ValueError('Signal session dates must be unique and increasing')
    timing = timing.assign(close_utc=utc_series(timing.close_utc), label_end_utc=utc_series(timing.label_end_utc))
    closes, ends = timing.close_utc, timing.label_end_utc
    if closes.isna().any() or not closes.is_unique or not closes.is_monotonic_increasing:
        raise ValueError('Signal UTC closes must be present, unique and increasing')
    known = ends.dropna()
    if known.le(closes.loc[ends.notna()]).any() or not known.is_unique or not known.is_monotonic_increasing:
        raise ValueError('Label outcomes must occur in sequence after their signal close')
    return timing
