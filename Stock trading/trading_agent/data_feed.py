"""
Multi-timeframe OHLCV data feed for NIFTY 50 and India VIX via yfinance.

Uses ThreadPoolExecutor for concurrent downloads with retries and exponential backoff.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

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


def fetch_all_timeframes() -> dict[str, pd.DataFrame | None]:
    """
    Fetch NIFTY 5m, 15m, 1h and India VIX daily in parallel.

    Returns:
        Dict with keys ``5m``, ``15m``, ``1h``, ``vix``. Missing series are omitted
        or may be empty; callers should check for ``None`` values per key.
    """
    out: dict[str, pd.DataFrame | None] = {
        "5m": None,
        "15m": None,
        "1h": None,
        "vix": None,
    }
    tasks = {
        "5m": _fetch_nifty_5m,
        "15m": _fetch_nifty_15m,
        "1h": _fetch_nifty_1h,
        "vix": _fetch_vix_1d,
    }
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(fn): key for key, fn in tasks.items()}
        for fut in as_completed(futures):
            key = futures[fut]
            try:
                out[key] = fut.result()
            except Exception as e:
                logger.error("fetch_all_timeframes worker %s: %s", key, e)
                out[key] = None

    result: dict[str, pd.DataFrame | None] = {}
    for k, v in out.items():
        if v is not None and not v.empty:
            result[k] = v
        else:
            logger.warning("fetch_all_timeframes: missing or empty series for %s", k)
            result[k] = None
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    d = fetch_all_timeframes()
    for name, df in d.items():
        print(name, df.shape if df is not None else None)
        if df is not None:
            print(df.tail(2))
