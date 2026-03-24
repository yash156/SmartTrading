"""
Multi-timeframe OHLCV data feed for NIFTY 50 and India VIX via yfinance.

Uses ThreadPoolExecutor for concurrent downloads with retries and exponential backoff.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: F401 (kept for potential future use)
from typing import Any

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Direct yfinance cache to a writable temp location to silence permission warnings
try:
    import tempfile, os as _os
    _yf_cache = _os.path.join(tempfile.gettempdir(), "yfinance_cache")
    _os.makedirs(_yf_cache, exist_ok=True)
    yf.set_tz_cache_location(_yf_cache)
except Exception:
    pass

NIFTY_TICKER = "^NSEI"
VIX_TICKER = "^INDIAVIX"


def _flatten_columns(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Flatten MultiIndex columns from yfinance and ensure single OHLCV columns."""
    if df is None or df.empty:
        return df
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # Prefer the price-type level (Open, High, Low, Close, Volume)
        lev0 = df.columns.get_level_values(0)
        lev1 = df.columns.get_level_values(1) if df.columns.nlevels > 1 else None
        if lev1 is not None and set(lev0).issubset({"Open", "High", "Low", "Close", "Volume"}):
            df.columns = lev0
        elif lev1 is not None and set(lev1).issubset({"Open", "High", "Low", "Close", "Volume"}):
            df.columns = lev1
        else:
            df.columns = lev0
    # Drop duplicate column names (can cause 2D Series and ta errors)
    df = df.loc[:, ~df.columns.duplicated()]
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in df.columns:
            s = df[col]
            if isinstance(s, pd.DataFrame):
                df[col] = s.iloc[:, 0]
    return df


def fetch_single(
    ticker: str,
    interval: str,
    lookback_days: int,
    max_retries: int = 3,
) -> pd.DataFrame | None:
    """
    Download OHLCV for a single ticker/interval with retries.

    Args:
        ticker: Yahoo Finance symbol (e.g. ``^NSEI``).
        interval: yfinance interval (``1m``, ``5m``, ``15m``, ``1h``, ``1d``, ...).
        lookback_days: Approximate calendar days of history to request.
        max_retries: Maximum download attempts with exponential backoff.

    Returns:
        DataFrame with OHLCV columns, or ``None`` if all attempts fail.
    """
    if not ticker or lookback_days <= 0:
        logger.warning("fetch_single: invalid ticker or lookback_days")
        return None

    period = f"{lookback_days}d"
    for attempt in range(1, max_retries + 1):
        try:
            logger.debug(
                "fetch_single attempt %s/%s: ticker=%s interval=%s period=%s",
                attempt,
                max_retries,
                ticker,
                interval,
                period,
            )
            df = yf.download(
                ticker,
                period=period,
                interval=interval,
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                raise ValueError("Empty dataframe returned")
            df = _flatten_columns(df)
            required = {"Open", "High", "Low", "Close", "Volume"}
            if not required.issubset(set(df.columns)):
                logger.error("fetch_single: missing columns: %s", df.columns.tolist())
                return None
            return df
        except Exception as e:
            ts = pd.Timestamp.utcnow().isoformat()
            logger.error("[%s] fetch_single error (attempt %s): %s", ts, attempt, e)
            if attempt < max_retries:
                sleep_s = 2 ** (attempt - 1)
                logger.debug("Backing off %s seconds before retry", sleep_s)
                time.sleep(sleep_s)

    logger.error("fetch_single: failed after %s retries for %s", max_retries, ticker)
    return None


def _fetch_nifty_5m() -> pd.DataFrame | None:
    return fetch_single(NIFTY_TICKER, "5m", 5)


def _fetch_nifty_15m() -> pd.DataFrame | None:
    return fetch_single(NIFTY_TICKER, "15m", 10)


def _fetch_nifty_1h() -> pd.DataFrame | None:
    return fetch_single(NIFTY_TICKER, "1h", 60)


def _fetch_vix_1d() -> pd.DataFrame | None:
    return fetch_single(VIX_TICKER, "1d", 365)


def validate_freshness(
    df: pd.DataFrame,
    interval_minutes: int,
    max_lag_bars: int = 5,
) -> bool:
    """
    Return True if the latest bar in ``df`` is recent enough to be usable.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        interval_minutes: Bar size in minutes (5, 15, 60, etc.).
        max_lag_bars: How many bars of lag we tolerate before rejecting.

    Returns:
        True if data is fresh, False if stale.
    """
    if df is None or df.empty:
        return False
    latest = pd.Timestamp(df.index[-1])
    if latest.tzinfo is None:
        latest = latest.tz_localize("UTC")
    now_utc = pd.Timestamp.utcnow().tz_localize(None).tz_localize("UTC")
    lag_minutes = (now_utc - latest).total_seconds() / 60.0
    max_allowed = interval_minutes * max_lag_bars
    if lag_minutes > max_allowed:
        logger.warning(
            "Stale data: latest bar is %.0f min old (threshold %d min, interval %dm×%d bars)",
            lag_minutes, max_allowed, interval_minutes, max_lag_bars,
        )
        return False
    return True


def fetch_all_timeframes() -> dict[str, pd.DataFrame | None]:
    """
    Fetch NIFTY 5m, 15m, 1h and India VIX daily sequentially with small delays.

    Sequential downloads prevent yfinance rate-limiting that causes it to fall
    back to stale cached daily data when too many concurrent requests are made.

    Returns:
        Dict with keys ``5m``, ``15m``, ``1h``, ``vix``.
    """
    out: dict[str, pd.DataFrame | None] = {}
    tasks = [
        ("5m",  _fetch_nifty_5m),
        ("15m", _fetch_nifty_15m),
        ("1h",  _fetch_nifty_1h),
        ("vix", _fetch_vix_1d),
    ]
    for key, fn in tasks:
        try:
            out[key] = fn()
        except Exception as e:
            logger.error("fetch_all_timeframes %s: %s", key, e)
            out[key] = None
        time.sleep(0.5)  # small delay between yfinance requests to avoid rate-limiting

    _interval_minutes = {"5m": 5, "15m": 15, "1h": 60, "vix": 1440}
    result: dict[str, pd.DataFrame | None] = {}
    for k, v in out.items():
        if v is None or v.empty:
            logger.warning("fetch_all_timeframes: missing or empty series for %s", k)
            result[k] = None
        elif not validate_freshness(v, _interval_minutes.get(k, 5), max_lag_bars=10):
            logger.warning(
                "fetch_all_timeframes: STALE data for %s — latest bar: %s",
                k, v.index[-1],
            )
            result[k] = v  # keep it but caller sees the warning
        else:
            result[k] = v
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    d = fetch_all_timeframes()
    for name, df in d.items():
        print(name, df.shape if df is not None else None)
        if df is not None:
            print(df.tail(2))
