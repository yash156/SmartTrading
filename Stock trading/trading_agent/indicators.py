"""
Technical indicators for OHLCV DataFrames: RSI, VWAP, EMA ribbon, Supertrend, ATR, volume.
"""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd
import ta
from ta.volatility import AverageTrueRange

logger = logging.getLogger(__name__)


def _ensure_ohlcv(df: pd.DataFrame) -> None:
    """Validate required columns exist."""
    if df is None or df.empty:
        raise ValueError("DataFrame is None or empty")
    req = {"Open", "High", "Low", "Close", "Volume"}
    if not req.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns {req}, got {df.columns.tolist()}")


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Add RSI column.

    Args:
        df: OHLCV DataFrame.
        period: RSI lookback.

    Returns:
        Copy of ``df`` with column ``rsi``.
    """
    _ensure_ohlcv(df)
    out = df.copy()
    rsi = ta.momentum.RSIIndicator(close=out["Close"], window=period).rsi()
    out["rsi"] = rsi
    return out


def add_rsi_divergence(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """
    Detect simple RSI bullish/bearish divergence over ``lookback`` bars.

    Args:
        df: DataFrame with ``Close`` and ``rsi``.
        lookback: Bars to compare swing lows/highs.

    Returns:
        Copy with ``rsi_bull_div`` and ``rsi_bear_div`` (bool).
    """
    _ensure_ohlcv(df)
    if "rsi" not in df.columns:
        raise ValueError("add_rsi_divergence requires 'rsi' column; call add_rsi first")
    out = df.copy()
    n = len(out)
    bull = np.zeros(n, dtype=bool)
    bear = np.zeros(n, dtype=bool)
    close = out["Close"].values
    rsi = out["rsi"].values
    lb = max(2, lookback)
    for i in range(lb, n):
        w = slice(i - lb, i + 1)
        cwin = close[w]
        rsiwin = rsi[w]
        min_c_idx = np.argmin(cwin) + (i - lb)
        max_c_idx = np.argmax(cwin) + (i - lb)
        # Bullish: price at/near window low but RSI higher than at price low bar
        if close[i] <= cwin.min() + 1e-9 and rsi[i] > rsi[min_c_idx]:
            bull[i] = True
        # Bearish: price at/near window high but RSI lower than at price high bar
        if close[i] >= cwin.max() - 1e-9 and rsi[i] < rsi[max_c_idx]:
            bear[i] = True
    out["rsi_bull_div"] = bull
    out["rsi_bear_div"] = bear
    return out


def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add session VWAP (resets each trading day in the index timezone or naive local).

    Args:
        df: OHLCV with DatetimeIndex.

    Returns:
        Copy with column ``vwap``.
    """
    _ensure_ohlcv(df)
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("add_vwap requires DatetimeIndex")
    typical = (out["High"] + out["Low"] + out["Close"]) / 3.0
    vol = out["Volume"].replace(0, np.nan)
    day = out.index.normalize()
    tpv = typical * vol
    cum_tpv = tpv.groupby(day).cumsum()
    cum_vol = vol.groupby(day).cumsum()
    out["vwap"] = cum_tpv / cum_vol.replace(0, np.nan)
    return out


def add_ema_ribbon(
    df: pd.DataFrame,
    periods: Iterable[int] | None = None,
) -> pd.DataFrame:
    """
    Add EMAs and ``ema_ribbon_score`` (-2..+2).

    Args:
        df: OHLCV DataFrame.
        periods: EMA periods (default 8, 21, 50, 200).

    Returns:
        Copy with ``ema_8``, ``ema_21``, ``ema_50``, ``ema_200``, ``ema_ribbon_score``.
    """
    _ensure_ohlcv(df)
    periods = list(periods) if periods is not None else [8, 21, 50, 200]
    if len(periods) != 4:
        raise ValueError("periods must have length 4")
    out = df.copy()
    names = ["ema_8", "ema_21", "ema_50", "ema_200"]
    for p, name in zip(periods, names):
        out[name] = ta.trend.EMAIndicator(close=out["Close"], window=p).ema_indicator()

    e8, e21, e50, e200 = (out[n] for n in names)
    score = np.zeros(len(out), dtype=np.int8)
    for i in range(len(out)):
        a8, a21, a50, a200 = e8.iloc[i], e21.iloc[i], e50.iloc[i], e200.iloc[i]
        if np.any(np.isnan([a8, a21, a50, a200])):
            score[i] = 0
            continue
        if a8 > a21 > a50 > a200:
            score[i] = 2
        elif a8 < a21 < a50 < a200:
            score[i] = -2
        elif a8 > a21 > a50:
            score[i] = 1
        elif a8 < a21 < a50:
            score[i] = -1
        else:
            score[i] = 0
    out["ema_ribbon_score"] = score
    return out


def _compute_supertrend_series(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int,
    multiplier: float,
) -> tuple[pd.Series, pd.Series]:
    """
    Classic Supertrend (ATR bands) returning line and direction (+1 / -1).

    Args:
        high: High prices.
        low: Low prices.
        close: Close prices.
        period: ATR lookback.
        multiplier: Band distance in ATR units.

    Returns:
        Tuple ``(supertrend_line, direction)``.
    """
    atr = AverageTrueRange(
        high=high,
        low=low,
        close=close,
        window=period,
    ).average_true_range()
    hl2 = (high + low) / 2.0
    upper = hl2 + multiplier * atr
    lower = hl2 - multiplier * atr
    n = len(close)
    fin_upper = upper.copy().values.astype(float)
    fin_lower = lower.copy().values.astype(float)
    st_vals = np.zeros(n, dtype=float)
    direction = np.ones(n, dtype=np.int8)

    for i in range(n):
        if i == 0:
            st_vals[i] = fin_lower[i]
            direction[i] = 1
            continue
        if close.iloc[i] > fin_upper[i - 1]:
            direction[i] = 1
        elif close.iloc[i] < fin_lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
        if direction[i] == 1 and fin_lower[i] < fin_lower[i - 1]:
            fin_lower[i] = fin_lower[i - 1]
        if direction[i] == -1 and fin_upper[i] > fin_upper[i - 1]:
            fin_upper[i] = fin_upper[i - 1]
        st_vals[i] = fin_lower[i] if direction[i] == 1 else fin_upper[i]

    idx = close.index
    return pd.Series(st_vals, index=idx), pd.Series(direction, index=idx)


def add_supertrend(
    df: pd.DataFrame,
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """
    Add Supertrend line and direction (+1 bullish, -1 bearish).

    Args:
        df: OHLCV DataFrame.
        period: ATR period for Supertrend.
        multiplier: ATR multiplier.

    Returns:
        Copy with ``supertrend`` and ``supertrend_direction``.
    """
    _ensure_ohlcv(df)
    out = df.copy()
    line, direction = _compute_supertrend_series(
        out["High"],
        out["Low"],
        out["Close"],
        period=period,
        multiplier=multiplier,
    )
    out["supertrend"] = line
    out["supertrend_direction"] = direction
    return out


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Add Average True Range.

    Args:
        df: OHLCV DataFrame.
        period: ATR window.

    Returns:
        Copy with ``atr``.
    """
    _ensure_ohlcv(df)
    out = df.copy()
    atr = AverageTrueRange(
        high=out["High"],
        low=out["Low"],
        close=out["Close"],
        window=period,
    ).average_true_range()
    out["atr"] = atr
    return out


def add_volume_ma(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Add volume moving average and volume ratio.

    Args:
        df: OHLCV DataFrame.
        period: Volume MA window.

    Returns:
        Copy with ``volume_ma`` and ``volume_ratio``.
    """
    _ensure_ohlcv(df)
    out = df.copy()
    out["volume_ma"] = out["Volume"].rolling(window=period, min_periods=1).mean()
    out["volume_ratio"] = out["Volume"] / out["volume_ma"].replace(0, np.nan)
    return out


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all indicators in sequence.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.

    Returns:
        DataFrame with all indicator columns appended.
    """
    _ensure_ohlcv(df)
    x = add_rsi(df)
    x = add_rsi_divergence(x)
    x = add_vwap(x)
    x = add_ema_ribbon(x)
    x = add_supertrend(x)
    x = add_atr(x)
    x = add_volume_ma(x)
    return x


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    idx = pd.date_range("2024-01-01", periods=300, freq="5min")
    rng = np.random.default_rng(0)
    price = 21000 + np.cumsum(rng.normal(0, 5, size=300))
    df = pd.DataFrame(
        {
            "Open": price,
            "High": price + 10,
            "Low": price - 10,
            "Close": price,
            "Volume": rng.integers(1000, 10000, size=300),
        },
        index=idx,
    )
    df2 = add_all_indicators(df)
    print(df2.tail())
    print(df2.columns.tolist())
