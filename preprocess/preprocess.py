"""
Gold FYP - preprocessing + feature engineering (proposal sections 4.2, 4.3, 4.5, 4.7)

Pipeline
  1. load_h1()          clean MT5 H1 export, normalise timestamps to UTC
  2. h1_to_d1()         build MT5-style D1 candles (broker/NY-close day), drop partial last day
  3. add_external()     (Experiment B) availability-aware merge of DXY/VIX/US10Y/SPX/Silver
  4. build_features()   leakage-safe technical (+ external) features, label y = 1[C(t+3) > C(t)]
  5. leakage_checks()   truncation test + label/column/availability assertions
  6. walk_forward_splits(), fit_risk_thresholds(), make_model()  - fold-only fitting helpers

Run:  python preprocess.py --xau XAUUSD_H1.csv --out out/
      python preprocess.py --xau XAUUSD_H1.csv --ext-dir ext/ --out out/   (adds Experiment B)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 3  # prediction horizon in trading days
SERVER_UTC_OFFSET_FROM_NY = 7  # MT5 "NY-close" server time = New York + 7h (week opens Mon 01:00)

# Conservative availability delay (hours after 00:00 UTC of the observation date).
# 24h => an observation dated d is only usable from d+1 00:00 UTC, i.e. AFTER the XAUUSD D1 bar of day d
# has closed (~21-22 UTC), so the "prior observation" rule of Section 4.2 is applied automatically.
# FRED DGS10 is published the next business day, hence 48h.
EXT_AVAILABILITY_HOURS = {"dxy": 24, "vix": 24, "us10y": 48, "spx": 24, "silver": 24}


# --------------------------------------------------------------------------- 1. load + clean H1
def load_h1(path: str | Path) -> pd.DataFrame:
    """Load and validate MetaTrader 5 H1 candlestick export CSV.

    Performs deduplication, removes non-positive or corrupted prices (high < low),
    and converts broker server timestamp to America/New_York and UTC.

    Args:
        path: Path to raw XAUUSD_H1.csv.

    Returns:
        pd.DataFrame: Cleaned hourly bars with normalized time_utc column.
    """
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.rename(columns={"time": "server_time"})
    n0 = len(df)
    df = df.drop_duplicates("server_time", keep="last").sort_values("server_time").reset_index(drop=True)
    price = ["open", "high", "low", "close"]
    df = df.dropna(subset=price)
    df = df[(df[price] > 0).all(axis=1)]
    bad = (df.high < df[["open", "close", "low"]].max(axis=1)) | (df.low > df[["open", "close", "high"]].min(axis=1))
    df = df[~bad]
    print(f"[load_h1] rows {n0} -> {len(df)} (duplicates / invalid OHLC removed)")

    # server time -> New York wall clock -> UTC  (handles US DST automatically)
    ny = (df["server_time"] - pd.Timedelta(hours=SERVER_UTC_OFFSET_FROM_NY)).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="shift_forward"
    )
    df["time_utc"] = ny.dt.tz_convert("UTC")
    df = df.dropna(subset=["time_utc"])
    return df


# --------------------------------------------------------------------------- 2. H1 -> D1
def h1_to_d1(h1: pd.DataFrame, min_bars: int = 12) -> pd.DataFrame:
    """MT5-style D1 candles: one candle per broker calendar day (= 17:00 NY rollover)."""
    g = h1.groupby(h1["server_time"].dt.normalize())
    d1 = g.agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        tick_volume=("tick_volume", "sum"), spread=("spread", "mean"), n_bars=("close", "size"),
        last_bar_utc=("time_utc", "last"),
    )
    d1["close_utc"] = d1["last_bar_utc"] + pd.Timedelta(hours=1)  # moment the candle is complete
    d1 = d1.drop(columns="last_bar_utc")
    d1.index.name = "date"

    # the final day of an export is usually still forming -> never use a partial candle
    last = h1["server_time"].iloc[-1]
    if last.hour < 22:
        print(f"[h1_to_d1] dropping partial last day {d1.index[-1].date()} ({d1['n_bars'].iloc[-1]} bars)")
        d1 = d1.iloc[:-1]
    short = d1[d1["n_bars"] < min_bars]
    print(f"[h1_to_d1] {len(d1)} D1 bars, {len(short)} short sessions (<{min_bars} H1 bars) kept but flagged")
    d1["short_session"] = (d1["n_bars"] < min_bars).astype(int)
    return d1


def missing_report(d1: pd.DataFrame) -> pd.DataFrame:
    """Gate-1 documentation: weekdays with no candle (holidays / closures). NOT filled - no synthetic bars."""
    full = pd.bdate_range(d1.index.min(), d1.index.max())
    missing = full.difference(d1.index)
    rep = pd.DataFrame({"missing_weekday": missing, "dow": missing.day_name()})
    print(f"[missing_report] {len(missing)} missing weekdays out of {len(full)} (left as gaps, not filled)")
    return rep


# --------------------------------------------------------------------------- 3. external data
def load_external_csv(path: str | Path, name: str) -> pd.DataFrame:
    """CSV with a date column and a close column (Yahoo 'Date,Close' or FRED 'observation_date,DGS10')."""
    x = pd.read_csv(path)
    date_col = x.columns[0]
    val_col = next((c for c in x.columns if c.lower() in ("close", "adj close")), x.columns[-1])
    out = pd.DataFrame({"obs_date": pd.to_datetime(x[date_col]).dt.normalize(),
                        name: pd.to_numeric(x[val_col], errors="coerce")})
    return out.dropna().drop_duplicates("obs_date").sort_values("obs_date")


def add_external(d1: pd.DataFrame, ext: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Availability-aware merge: for each XAUUSD D1 bar use the latest observation whose
    available_at <= the bar's close_utc. Holidays => carries the last known value forward only;
    nothing is ever back-filled."""
    out = d1.reset_index().sort_values("close_utc")
    for name, e in ext.items():
        hrs = EXT_AVAILABILITY_HOURS[name]
        e = e.copy()
        e["available_at"] = e["obs_date"].dt.tz_localize("UTC") + pd.Timedelta(hours=hrs)
        e = e.sort_values("available_at").rename(columns={"obs_date": f"{name}_obs_date"})
        out = pd.merge_asof(out, e, left_on="close_utc", right_on="available_at", direction="backward")
        out = out.rename(columns={"available_at": f"{name}_available_at"})
    return out.set_index("date").sort_index()


# --------------------------------------------------------------------------- 4. features
def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up, dn = _wilder(d.clip(lower=0), n), _wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(h, l, c, n: int = 14) -> pd.Series:
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return _wilder(tr, n)


TECH_FEATURES = (
    ["ret_log_1", "ret_pct_1"]
    + [f"ret_log_lag{k}" for k in range(1, 6)]
    + [f"mom_{n}" for n in (3, 5, 10, 20)]
    + [f"close_sma{n}_ratio" for n in (5, 10, 20, 50)] + ["sma5_sma20_ratio", "sma20_sma50_ratio"]
    + ["rsi_14", "macd", "macd_signal", "macd_hist", "atr_14_pct"]
    + [f"vol_{n}" for n in (5, 10, 20)]
    + ["range_pct", "body_pct", "upper_wick_pct", "lower_wick_pct", "tickvol_z20", "dow"]
)
EXT_FEATURES = (
    ["dxy_ret1", "dxy_ret5", "vix_level", "vix_chg1", "vix_chg5", "us10y_level", "us10y_chg1", "us10y_chg5",
     "spx_ret1", "spx_ret5", "silver_ret1", "silver_ret5", "gold_silver_ratio", "gold_silver_ratio_chg5"]
)
BACKTEST_COLS = ["bt_entry_open_t1", "bt_exit_close_t3", "bt_fwd_ret_t1_t3"]  # NEVER model inputs


def build_features(d1: pd.DataFrame, with_external: bool = False) -> pd.DataFrame:
    """Compute leakage-safe technical features (and external macroeconomic features).

    Computes stationary features (returns, momentum, price/SMA ratios, oscillators,
    volatility measures) strictly from historical data up to day t. Calculates target
    label y = 1 if Close(t+3) > Close(t) else 0.

    Args:
        d1: Cleaned daily candles DataFrame.
        with_external: Boolean flag to merge external indicators (Experiment B).

    Returns:
        pd.DataFrame: Feature matrix aligned to trading days with target y.
    """
    df = d1.copy()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    f = pd.DataFrame(index=df.index)

    # returns (log + pct) and lags
    lr = np.log(c / c.shift(1))
    f["ret_log_1"], f["ret_pct_1"] = lr, c.pct_change()
    for k in range(1, 6):
        f[f"ret_log_lag{k}"] = lr.shift(k)
    # momentum = n-day return
    for n in (3, 5, 10, 20):
        f[f"mom_{n}"] = c / c.shift(n) - 1
    # moving averages as scale-free ratios (raw price levels are non-stationary: 1,280 -> 4,100)
    sma = {n: c.rolling(n).mean() for n in (5, 10, 20, 50)}
    for n in (5, 10, 20, 50):
        f[f"close_sma{n}_ratio"] = c / sma[n] - 1
    f["sma5_sma20_ratio"], f["sma20_sma50_ratio"] = sma[5] / sma[20] - 1, sma[20] / sma[50] - 1
    # RSI / MACD / ATR
    f["rsi_14"] = rsi(c, 14)
    ema12, ema26 = c.ewm(span=12, adjust=False, min_periods=12).mean(), c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd"], f["macd_signal"], f["macd_hist"] = macd / c, sig / c, (macd - sig) / c
    f["atr_14_pct"] = atr(h, l, c, 14) / c
    # rolling realised volatility of log returns (vol_20 doubles as the Section 4.4 risk estimator)
    for n in (5, 10, 20):
        f[f"vol_{n}"] = lr.rolling(n).std()
    # candle shape + activity
    f["range_pct"] = (h - l) / c
    f["body_pct"] = (c - o) / c
    f["upper_wick_pct"] = (h - np.maximum(o, c)) / c
    f["lower_wick_pct"] = (np.minimum(o, c) - l) / c
    tv = df["tick_volume"]
    f["tickvol_z20"] = (tv - tv.rolling(20).mean()) / tv.rolling(20).std()
    f["dow"] = df.index.dayofweek

    if with_external:
        # DXY, SPX, Silver returns (only if columns exist)
        for k in ("dxy", "spx", "silver"):
            if k in df.columns:
                f[f"{k}_ret1"], f[f"{k}_ret5"] = np.log(df[k] / df[k].shift(1)), np.log(df[k] / df[k].shift(5))
        # VIX level and changes
        if "vix" in df.columns:
            f["vix_level"], f["vix_chg1"], f["vix_chg5"] = df["vix"], df["vix"].diff(1), df["vix"].diff(5)
        # US10Y level and changes (in bps)
        if "us10y" in df.columns:
            f["us10y_level"], f["us10y_chg1"], f["us10y_chg5"] = df["us10y"], df["us10y"].diff(1) * 100, df["us10y"].diff(5) * 100
        # Gold/Silver ratio (requires silver)
        if "silver" in df.columns:
            gsr = c / df["silver"]
            f["gold_silver_ratio"], f["gold_silver_ratio_chg5"] = gsr, gsr / gsr.shift(5) - 1

    # ---- label: uses the FUTURE close, exists only here ----
    f["y"] = np.where(c.shift(-HORIZON).notna(), (c.shift(-HORIZON) > c).astype(float), np.nan)
    # ---- backtest helpers (entry next open, exit t+3 close). Not features. ----
    f["bt_entry_open_t1"] = o.shift(-1)
    f["bt_exit_close_t3"] = c.shift(-HORIZON)
    f["bt_fwd_ret_t1_t3"] = np.log(f["bt_exit_close_t3"] / f["bt_entry_open_t1"])
    f["close"] = c
    f["close_utc"] = df["close_utc"]

    cols = TECH_FEATURES + (EXT_FEATURES if with_external else [])
    # Filter to only columns that actually exist (handles missing external indicators)
    if with_external:
        cols = [c for c in cols if c in f.columns]
    warm = f[cols].dropna().index[0]  # drop indicator warm-up rows (no back-filling)
    f = f.loc[warm:]
    return f


def model_ready(f: pd.DataFrame, with_external: bool) -> tuple[pd.DataFrame, pd.Series]:
    cols = TECH_FEATURES + (EXT_FEATURES if with_external else [])
    # Filter to only columns that actually exist (handles missing external indicators)
    if with_external:
        cols = [c for c in cols if c in f.columns]
    labelled = f.dropna(subset=["y"] + cols)  # last 3 rows have no label
    return labelled[cols], labelled["y"].astype(int)


# --------------------------------------------------------------------------- 5. leakage checks
def leakage_checks(d1: pd.DataFrame, with_external: bool = False, n_trials: int = 15, seed: int = 0) -> None:
    """(a) truncation test: features computed on data cut at t must equal features at t on the full data.
       (b) no label/backtest column among model inputs.  (c) external availability <= bar close."""
    full = build_features(d1, with_external)
    cols = TECH_FEATURES + (EXT_FEATURES if with_external else [])
    # Filter to only columns that actually exist (handles missing external indicators)
    if with_external:
        cols = [c for c in cols if c in full.columns]
    assert not set(cols) & ({"y"} | set(BACKTEST_COLS)), "label/backtest column leaked into feature list"

    rng = np.random.default_rng(seed)
    cut_points = rng.choice(np.arange(120, len(d1) - 5), n_trials, replace=False)
    for i in cut_points:
        part = build_features(d1.iloc[: i + 1], with_external)
        t = part.index[-1]
        # Filter cols for part as well (in case some features missing in truncated data)
        part_cols = [c for c in cols if c in part.columns]
        a, b = part.loc[t, part_cols].astype(float), full.loc[t, part_cols].astype(float)
        if not np.allclose(a.values, b.values, equal_nan=True, rtol=1e-9, atol=1e-12):
            bad = a.index[~np.isclose(a.values, b.values, equal_nan=True)]
            raise AssertionError(f"LOOK-AHEAD at {t.date()}: {list(bad)}")
    print(f"[leakage] truncation test passed ({n_trials} random cut points x {len(cols)} features)")

    # label sanity: y at t must equal direction of close(t+3) vs close(t)
    chk = full.dropna(subset=["y"])
    exp = (d1["close"].shift(-HORIZON) > d1["close"]).loc[chk.index].astype(int)
    assert (chk["y"].astype(int) == exp).all(), "label mismatch"
    print("[leakage] label definition verified")

    if with_external:
        for k in EXT_AVAILABILITY_HOURS:
            if f"{k}_available_at" in d1:
                v = d1[f"{k}_available_at"].dropna()
                assert (v <= d1.loc[v.index, "close_utc"]).all(), f"{k}: observation used before it was available"
        print("[leakage] external availability <= prediction timestamp for all series")


# --------------------------------------------------------------------------- 6. walk-forward helpers
def walk_forward_splits(n: int, init_train: int, val: int, test: int, gap: int = HORIZON):
    """Expanding-window splits on row positions. `gap` rows are purged between train->val and val->test
    because the label at row i uses the close of row i+3 (label overlap would otherwise leak)."""
    k = 0
    while True:
        tr_end = init_train + k * test
        va_start, va_end = tr_end + gap, tr_end + gap + val
        te_start, te_end = va_end + gap, va_end + gap + test
        if te_end > n:
            return
        yield np.arange(0, tr_end), np.arange(va_start, va_end), np.arange(te_start, te_end)
        k += 1


def fit_risk_thresholds(vol20_train_val: pd.Series) -> tuple[float, float]:
    """33rd/67th percentile of 20-day realised vol, from the fold's training(+validation) data ONLY."""
    q = vol20_train_val.dropna().quantile([0.33, 0.67])
    return float(q.iloc[0]), float(q.iloc[1])


def assign_risk_state(vol20: pd.Series, lo: float, hi: float) -> pd.Series:
    return pd.cut(vol20, [-np.inf, lo, hi, np.inf], labels=["LOW", "MEDIUM", "HIGH"])


def make_model(kind: str = "logreg"):
    """Scalers live INSIDE the pipeline so they are fitted on the training fold only."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42)
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=42)
    raise ValueError(kind)


# --------------------------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Gold FYP D1 preprocessing + feature engineering")
    parser.add_argument("--xau", required=True, help="Path to XAUUSD_H1.csv")
    parser.add_argument("--ext-dir", default=None, help="Directory with external CSVs (dxy.csv, vix.csv, us10y.csv, spx.csv, silver.csv)")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()

    XAU_PATH = Path(args.xau)
    EXT_DIR = Path(args.ext_dir) if args.ext_dir else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d1 = h1_to_d1(load_h1(XAU_PATH))
    missing_report(d1).to_csv(out / "gate1_missing_weekdays.csv", index=False)
    d1.to_csv(out / "xauusd_d1_clean.csv")

    leakage_checks(d1, with_external=False)
    fa = build_features(d1, with_external=False)
    fa.to_csv(out / "features_experiment_A.csv")
    X, y = model_ready(fa, False)
    print(f"[Experiment A] X={X.shape}  {X.index.min().date()} -> {X.index.max().date()}  up-rate={y.mean():.3f}")

    if EXT_DIR:
        ext = {k: load_external_csv(EXT_DIR / f"{k}.csv", k) for k in EXT_AVAILABILITY_HOURS}
        d1x = add_external(d1, ext)
        leakage_checks(d1x, with_external=True)
        fb = build_features(d1x, with_external=True)
        fb.to_csv(out / "features_experiment_B.csv")
        Xb, yb = model_ready(fb, True)
        print(f"[Experiment B] X={Xb.shape}  {Xb.index.min().date()} -> {Xb.index.max().date()}")


if __name__ == "__main__":
    main()
