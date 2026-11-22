"""
External Market Data — Retrieval, Documentation & Availability Handling
=======================================================================
Provides functions to fetch/load external indicators for Experiment B:
1. DXY — US Dollar Index (Yahoo Finance: DX-Y.NYB or ICE)
2. VIX — CBOE Volatility Index (Yahoo Finance: ^VIX or CBOE)
3. US 10-Year Treasury Yield — FRED DGS10
4. S&P 500 — Yahoo Finance: ^GSPC
5. Silver — Yahoo Finance: SI=F

All data is aligned to XAUUSD D1 bars using availability-aware merging:
- Observations are only used when genuinely available at prediction time
- No backfilling; forward-fill only across holidays/weekends
- Publication lags respected (see EXT_AVAILABILITY_HOURS)

Data Sources & Licensing
------------------------
| Indicator | Source | Ticker/Series | Frequency | License / Terms |
|-----------|--------|---------------|-----------|-----------------|
| DXY | Yahoo Finance / ICE | DX-Y.NYB | Daily | Yahoo: personal/non-commercial; ICE: proprietary |
| VIX | Yahoo Finance / CBOE | ^VIX | Daily | CBOE: free for personal/academic |
| US10Y | FRED (St. Louis Fed) | DGS10 | Business Daily | Public domain (US Gov) |
| SPX | Yahoo Finance | ^GSPC | Daily | Yahoo: personal/non-commercial |
| Silver | Yahoo Finance | SI=F | Daily | Yahoo: personal/non-commercial |

For academic/FYP use: All sources permit non-commercial research use.
For production: Licensed feeds required (Refinitiv, Bloomberg, ICE, CBOE).

Availability Lag (Hours after observation date 00:00 UTC)
----------------------------------------------------------
| Indicator | Lag | Reason |
|-----------|-----|--------|
| DXY | 24h | ICE publishes end-of-day ~17:00 ET; available next day |
| VIX | 24h | CBOE publishes end-of-day; available next day |
| US10Y | 48h | FRED publishes next business day (DGS10) |
| SPX | 24h | Yahoo Finance end-of-day; available next day |
| Silver | 24h | COMEX close ~13:30 ET; Yahoo next day |

These lags are encoded in EXT_AVAILABILITY_HOURS in preprocess.py.

Usage
-----
    from preprocess.external_data import download_all_external, load_external_data

    # 1. Download fresh data (requires internet)
    download_all_external("ext/", start="2019-01-01", end="2026-09-30")

    # 2. Load into DataFrames ready for add_external()
    ext_data = load_external_data("ext/")

    # 3. Merge with D1 data (in preprocess.py)
    d1_with_ext = add_external(d1, ext_data)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

# Try to import yfinance; optional for environments without internet
try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False
    yf = None

# Try to import fredapi; optional
try:
    from fredapi import Fred
    HAS_FRED = True
except ImportError:
    HAS_FRED = False
    Fred = None


# --------------------------------------------------------------------------- Constants
# Data source metadata for documentation
EXTERNAL_SOURCES = {
    "dxy": {
        "name": "US Dollar Index",
        "source": "Yahoo Finance / ICE",
        "ticker": "DX-Y.NYB",
        "fred_series": None,
        "frequency": "Daily (trading days)",
        "timezone": "America/New_York",
        "license": "Yahoo Finance: personal/non-commercial only; ICE: proprietary",
        "availability_lag_hours": 24,
        "notes": "ICE US Dollar Index. Yahoo may have adjusted close. Use ICE official for production.",
    },
    "vix": {
        "name": "CBOE Volatility Index",
        "source": "Yahoo Finance / CBOE",
        "ticker": "^VIX",
        "fred_series": None,
        "frequency": "Daily (trading days)",
        "timezone": "America/New_York",
        "license": "CBOE: free for personal/academic use",
        "availability_lag_hours": 24,
        "notes": "CBOE VIX close. Yahoo Finance provides reliable daily data.",
    },
    "us10y": {
        "name": "US 10-Year Treasury Yield",
        "source": "FRED (Federal Reserve Bank of St. Louis)",
        "ticker": None,
        "fred_series": "DGS10",
        "frequency": "Business daily (Mon-Fri, excludes US holidays)",
        "timezone": "America/New_York",
        "license": "Public domain (US Government work)",
        "availability_lag_hours": 48,
        "notes": "FRED publishes DGS10 next business day. Weekend/holiday gaps are real.",
    },
    "spx": {
        "name": "S&P 500 Index",
        "source": "Yahoo Finance",
        "ticker": "^GSPC",
        "fred_series": None,
        "frequency": "Daily (trading days)",
        "timezone": "America/New_York",
        "license": "Yahoo Finance: personal/non-commercial only",
        "availability_lag_hours": 24,
        "notes": "S&P 500 close. Use ^GSPC for price index; SPY ETF for total return.",
    },
    "silver": {
        "name": "Silver Futures (COMEX)",
        "source": "Yahoo Finance",
        "ticker": "SI=F",
        "fred_series": None,
        "frequency": "Daily (trading days)",
        "timezone": "America/New_York",
        "license": "Yahoo Finance: personal/non-commercial only",
        "availability_lag_hours": 24,
        "notes": "COMEX silver front-month futures. Rolls automatically on Yahoo.",
    },
}

# Availability lag in hours after observation date 00:00 UTC
# Matches preprocess.EXT_AVAILABILITY_HOURS
EXT_AVAILABILITY_HOURS = {
    "dxy": 24,
    "vix": 24,
    "us10y": 48,
    "spx": 24,
    "silver": 24,
}

# Required columns for each external dataset after loading
REQUIRED_COLS = ["obs_date", "value"]  # value will be renamed to indicator name


# --------------------------------------------------------------------------- Data Classes
@dataclass
class ExternalDataInfo:
    """Metadata about an external dataset."""
    indicator: str
    source: str
    ticker: str | None
    fred_series: str | None
    start_date: str
    end_date: str
    n_observations: int
    retrieval_date: str
    retrieval_method: str
    license_notes: str
    known_gaps: list[str] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- Download Functions
def _download_yahoo(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download from Yahoo Finance."""
    if not HAS_YFINANCE:
        raise RuntimeError("yfinance not installed. Run: pip install yfinance")
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    # Yahoo returns MultiIndex columns sometimes; flatten
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    # Use Adj Close if available, else Close
    close_col = "Adj Close" if "Adj Close" in df.columns else "Close"
    out = pd.DataFrame({
        "obs_date": df.index.tz_localize(None).normalize(),
        "value": pd.to_numeric(df[close_col], errors="coerce"),
    })
    return out.dropna().drop_duplicates("obs_date").sort_values("obs_date")


def _download_fred(series_id: str, start: str, end: str, api_key: str | None = None) -> pd.DataFrame:
    """Download from FRED."""
    if not HAS_FRED:
        raise RuntimeError("fredapi not installed. Run: pip install fredapi")
    if api_key is None:
        raise ValueError("FRED API key required. Get one at https://fred.stlouisfed.org/docs/api/api_key.html")
    fred = Fred(api_key=api_key)
    series = fred.get_series(series_id, observation_start=start, observation_end=end)
    if series.empty:
        raise ValueError(f"No data returned for FRED series {series_id}")
    out = pd.DataFrame({
        "obs_date": series.index.tz_localize(None).normalize(),
        "value": pd.to_numeric(series.values, errors="coerce"),
    })
    return out.dropna().drop_duplicates("obs_date").sort_values("obs_date")


def download_dxy(ext_dir: Path, start: str, end: str) -> ExternalDataInfo:
    """Download DXY from Yahoo Finance."""
    df = _download_yahoo("DX-Y.NYB", start, end)
    path = ext_dir / "dxy.csv"
    df.to_csv(path, index=False)
    return ExternalDataInfo(
        indicator="dxy",
        source="Yahoo Finance",
        ticker="DX-Y.NYB",
        fred_series=None,
        start_date=str(df["obs_date"].min().date()),
        end_date=str(df["obs_date"].max().date()),
        n_observations=len(df),
        retrieval_date=str(datetime.utcnow().date()),
        retrieval_method="yfinance DX-Y.NYB",
        license_notes="Yahoo Finance: personal/non-commercial only",
    )


def download_vix(ext_dir: Path, start: str, end: str) -> ExternalDataInfo:
    """Download VIX from Yahoo Finance."""
    df = _download_yahoo("^VIX", start, end)
    path = ext_dir / "vix.csv"
    df.to_csv(path, index=False)
    return ExternalDataInfo(
        indicator="vix",
        source="Yahoo Finance / CBOE",
        ticker="^VIX",
        fred_series=None,
        start_date=str(df["obs_date"].min().date()),
        end_date=str(df["obs_date"].max().date()),
        n_observations=len(df),
        retrieval_date=str(datetime.utcnow().date()),
        retrieval_method="yfinance ^VIX",
        license_notes="CBOE: free for personal/academic",
    )


def download_us10y(ext_dir: Path, start: str, end: str, api_key: str | None = None) -> ExternalDataInfo:
    """Download US 10Y yield from FRED."""
    df = _download_fred("DGS10", start, end, api_key)
    path = ext_dir / "us10y.csv"
    df.to_csv(path, index=False)
    return ExternalDataInfo(
        indicator="us10y",
        source="FRED (St. Louis Fed)",
        ticker=None,
        fred_series="DGS10",
        start_date=str(df["obs_date"].min().date()),
        end_date=str(df["obs_date"].max().date()),
        n_observations=len(df),
        retrieval_date=str(datetime.utcnow().date()),
        retrieval_method=f"fredapi DGS10 (API key: {'provided' if api_key else 'missing'})",
        license_notes="Public domain (US Government)",
    )


def download_spx(ext_dir: Path, start: str, end: str) -> ExternalDataInfo:
    """Download S&P 500 from Yahoo Finance."""
    df = _download_yahoo("^GSPC", start, end)
    path = ext_dir / "spx.csv"
    df.to_csv(path, index=False)
    return ExternalDataInfo(
        indicator="spx",
        source="Yahoo Finance",
        ticker="^GSPC",
        fred_series=None,
        start_date=str(df["obs_date"].min().date()),
        end_date=str(df["obs_date"].max().date()),
        n_observations=len(df),
        retrieval_date=str(datetime.utcnow().date()),
        retrieval_method="yfinance ^GSPC",
        license_notes="Yahoo Finance: personal/non-commercial only",
    )


def download_silver(ext_dir: Path, start: str, end: str) -> ExternalDataInfo:
    """Download Silver futures from Yahoo Finance."""
    df = _download_yahoo("SI=F", start, end)
    path = ext_dir / "silver.csv"
    df.to_csv(path, index=False)
    return ExternalDataInfo(
        indicator="silver",
        source="Yahoo Finance (COMEX)",
        ticker="SI=F",
        fred_series=None,
        start_date=str(df["obs_date"].min().date()),
        end_date=str(df["obs_date"].max().date()),
        n_observations=len(df),
        retrieval_date=str(datetime.utcnow().date()),
        retrieval_method="yfinance SI=F",
        license_notes="Yahoo Finance: personal/non-commercial only",
    )


def download_all_external(
    ext_dir: str | Path,
    start: str = "2019-01-01",
    end: str | None = None,
    fred_api_key: str | None = None,
) -> dict[str, ExternalDataInfo]:
    """
    Download all 5 external indicators.
    Requires: yfinance (pip install yfinance), fredapi + API key for US10Y.
    """
    ext_dir = Path(ext_dir)
    ext_dir.mkdir(parents=True, exist_ok=True)

    if end is None:
        end = str(datetime.utcnow().date())

    print(f"[external] Downloading to {ext_dir} for {start} to {end}")

    results = {}

    # Yahoo-based indicators (no API key needed)
    for name, func in [
        ("dxy", download_dxy),
        ("vix", download_vix),
        ("spx", download_spx),
        ("silver", download_silver),
    ]:
        try:
            print(f"  Downloading {name}...")
            results[name] = func(ext_dir, start, end)
            print(f"    OK: {results[name].n_observations} observations")
        except Exception as e:
            print(f"    FAILED: {e}")
            results[name] = None

    # FRED-based (requires API key)
    try:
        print(f"  Downloading us10y...")
        results["us10y"] = download_us10y(ext_dir, start, end, fred_api_key)
        print(f"    OK: {results['us10y'].n_observations} observations")
    except Exception as e:
        print(f"    FAILED: {e}")
        results["us10y"] = None

    # Save metadata
    meta = {k: v.to_dict() if v else None for k, v in results.items()}
    with open(ext_dir / "external_data_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[external] Metadata saved to {ext_dir}/external_data_metadata.json")

    return results


# --------------------------------------------------------------------------- Loading Functions
def load_external_csv(path: str | Path, name: str) -> pd.DataFrame:
    """
    Load external CSV with date and value columns.
    Expected format: obs_date, value (or date, close/adj close)
    """
    x = pd.read_csv(path)
    # Auto-detect date column (first column)
    date_col = x.columns[0]
    # Auto-detect value column
    val_col = next(
        (c for c in x.columns if c.lower() in ("close", "adj close", "value", name)),
        x.columns[-1]
    )
    out = pd.DataFrame({
        "obs_date": pd.to_datetime(x[date_col]).dt.normalize(),
        name: pd.to_numeric(x[val_col], errors="coerce"),
    })
    return out.dropna().drop_duplicates("obs_date").sort_values("obs_date")


def load_external_data(ext_dir: str | Path) -> dict[str, pd.DataFrame]:
    """
    Load all available external datasets from CSV files.
    Returns dict ready for preprocess.add_external().
    Missing files are logged as warnings but don't fail the pipeline.
    """
    ext_dir = Path(ext_dir)
    all_indicators = ["dxy", "vix", "us10y", "spx", "silver"]
    ext = {}

    for name in all_indicators:
        path = ext_dir / f"{name}.csv"
        if not path.exists():
            print(f"[load] WARNING: Missing external data: {path} — indicator '{name}' will be excluded")
            continue
        try:
            ext[name] = load_external_csv(path, name)
            print(f"[load] {name}: {len(ext[name])} observations, "
                  f"{ext[name]['obs_date'].min().date()} -> {ext[name]['obs_date'].max().date()}")
        except Exception as e:
            print(f"[load] ERROR loading {name}: {e}")

    if not ext:
        raise ValueError("No external data loaded. At least one indicator required.")

    return ext


def check_external_coverage(ext: dict[str, pd.DataFrame], d1_start: str, d1_end: str) -> dict[str, Any]:
    """
    Check if external data covers the D1 date range.
    Returns coverage report.
    """
    d1_start = pd.Timestamp(d1_start)
    d1_end = pd.Timestamp(d1_end)

    report = {}
    for name, df in ext.items():
        obs_start = df["obs_date"].min()
        obs_end = df["obs_date"].max()
        coverage_start = obs_start <= d1_start
        coverage_end = obs_end >= d1_end
        n_obs = len(df)
        # Check for large gaps (> 5 business days)
        df_sorted = df.sort_values("obs_date")
        gaps = df_sorted["obs_date"].diff().dt.days
        large_gaps = (gaps > 5).sum()

        report[name] = {
            "obs_start": str(obs_start.date()),
            "obs_end": str(obs_end.date()),
            "covers_d1_start": bool(coverage_start),
            "covers_d1_end": bool(coverage_end),
            "n_observations": n_obs,
            "large_gaps_5d": int(large_gaps),
        }
        if not coverage_start:
            report[name]["warning"] = f"Data starts {obs_start.date()}, D1 starts {d1_start.date()}"
        if not coverage_end:
            report[name]["warning"] = f"Data ends {obs_end.date()}, D1 ends {d1_end.date()}"

    return report


# --------------------------------------------------------------------------- Feature Engineering for External Data
def build_external_features(d1_ext: pd.DataFrame) -> pd.DataFrame:
    """
    Build Experiment B external features from merged D1+external data.
    Matches preprocess.EXT_FEATURES specification.

    Features:
    - dxy_ret1, dxy_ret5: 1-day and 5-day log returns
    - vix_level, vix_chg1, vix_chg5: VIX level and changes
    - us10y_level, us10y_chg1, us10y_chg5: US10Y level and changes
    - spx_ret1, spx_ret5: S&P 500 returns
    - silver_ret1, silver_ret5: Silver returns
    - gold_silver_ratio: Gold/Silver price ratio
    - gold_silver_ratio_chg5: 5-day change in ratio
    """
    df = d1_ext.copy()
    gold = df["close"]  # XAUUSD D1 close

    # DXY features
    for col in ["dxy"]:
        if col in df.columns:
            df[f"{col}_ret1"] = np.log(df[col] / df[col].shift(1))
            df[f"{col}_ret5"] = np.log(df[col] / df[col].shift(5))

    # VIX features (level + changes)
    if "vix" in df.columns:
        df["vix_level"] = df["vix"]
        df["vix_chg1"] = df["vix"].diff(1)
        df["vix_chg5"] = df["vix"].diff(5)

    # US10Y features (level + changes in basis points)
    if "us10y" in df.columns:
        df["us10y_level"] = df["us10y"]
        df["us10y_chg1"] = df["us10y"].diff(1) * 100  # convert to bps
        df["us10y_chg5"] = df["us10y"].diff(5) * 100

    # SPX features
    if "spx" in df.columns:
        df["spx_ret1"] = np.log(df["spx"] / df["spx"].shift(1))
        df["spx_ret5"] = np.log(df["spx"] / df["spx"].shift(5))

    # Silver features
    if "silver" in df.columns:
        df["silver_ret1"] = np.log(df["silver"] / df["silver"].shift(1))
        df["silver_ret5"] = np.log(df["silver"] / df["silver"].shift(5))
        # Gold/Silver ratio
        df["gold_silver_ratio"] = gold / df["silver"]
        df["gold_silver_ratio_chg5"] = df["gold_silver_ratio"] / df["gold_silver_ratio"].shift(5) - 1

    return df


# Need numpy for log
import numpy as np


# --------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Download external market data for Experiment B")
    ap.add_argument("--ext-dir", default="ext", help="Output directory for CSV files")
    ap.add_argument("--start", default="2019-01-01", help="Start date (YYYY-MM-DD)")
    ap.add_argument("--end", default=None, help="End date (YYYY-MM-DD), default today")
    ap.add_argument("--fred-key", default=None, help="FRED API key for US10Y")
    args = ap.parse_args()

    download_all_external(args.ext_dir, args.start, args.end, args.fred_key)