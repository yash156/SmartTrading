"""
Four-state market regime classifier using 1h bars, ADX, EMA ribbon, and VIX.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from ta.trend import ADXIndicator

logger = logging.getLogger(__name__)


def classify_regime(df_1h: pd.DataFrame, vix: float) -> str:
    """
    Classify regime from the latest 1h bar and VIX level.

    Args:
        df_1h: DataFrame with OHLCV and indicators (``ema_ribbon_score``, ``atr``,
            ``Close``, ``ema_50``).
        vix: Latest India VIX reading.

    Returns:
        One of ``TRENDING_UP``, ``TRENDING_DOWN``, ``SIDEWAYS``, ``HIGH_VOLATILITY``.
    """
    if df_1h is None or df_1h.empty:
        raise ValueError("df_1h must be non-empty")
    req = {"High", "Low", "Close", "atr", "ema_50", "ema_ribbon_score"}
    if not req.issubset(df_1h.columns):
        raise ValueError(f"classify_regime requires columns {req}")

    adx_ind = ADXIndicator(
        high=df_1h["High"],
        low=df_1h["Low"],
        close=df_1h["Close"],
        window=14,
    )
    adx_series = adx_ind.adx()
    adx = float(adx_series.iloc[-1])
    atr = float(df_1h["atr"].iloc[-1])
    atr_ma = float(df_1h["atr"].rolling(20, min_periods=5).mean().iloc[-1])
    close = float(df_1h["Close"].iloc[-1])
    ema50 = float(df_1h["ema_50"].iloc[-1])
    ribbon = int(df_1h["ema_ribbon_score"].iloc[-1])

    if vix > 20 or (atr_ma > 0 and atr > 2 * atr_ma):
        return "HIGH_VOLATILITY"
    if adx > 25 and ribbon >= 1 and close > ema50:
        return "TRENDING_UP"
    if adx > 25 and ribbon <= -1 and close < ema50:
        return "TRENDING_DOWN"
    return "SIDEWAYS"


def get_regime_config(regime: str) -> dict[str, Any]:
    """
    Trading parameters for a regime label.

    Args:
        regime: Regime string from ``classify_regime``.

    Returns:
        Dict with ``allowed_signals``, ``risk_multiplier``, ``min_score``, ``sl_buffer``.
    """
    configs = {
        "TRENDING_UP": {
            "allowed_signals": ["CALL"],
            "risk_multiplier": 1.0,
            "min_score": 8,
            "sl_buffer": 1.0,
        },
        "TRENDING_DOWN": {
            "allowed_signals": ["PUT"],
            "risk_multiplier": 1.0,
            "min_score": 8,
            "sl_buffer": 1.0,
        },
        "SIDEWAYS": {
            "allowed_signals": [],
            "risk_multiplier": 0.0,
            "min_score": 999,
            "sl_buffer": 1.0,
        },
        "HIGH_VOLATILITY": {
            "allowed_signals": ["CALL", "PUT"],
            "risk_multiplier": 0.5,
            "min_score": 10,
            "sl_buffer": 1.5,
        },
    }
    if regime not in configs:
        logger.warning("Unknown regime %s, defaulting to SIDEWAYS", regime)
        return configs["SIDEWAYS"]
    return configs[regime]


if __name__ == "__main__":
    import numpy as np

    logging.basicConfig(level=logging.INFO)
    idx = pd.date_range("2024-01-01", periods=100, freq="1h")
    rng = np.random.default_rng(1)
    p = 21000 + rng.normal(0, 50, size=100).cumsum()
    df = pd.DataFrame(
        {
            "Open": p,
            "High": p + 20,
            "Low": p - 20,
            "Close": p,
            "Volume": rng.integers(1000, 5000, size=100),
            "atr": pd.Series(rng.uniform(20, 80, size=100), index=idx),
            "ema_50": pd.Series(p, index=idx) * 0.99,
            "ema_ribbon_score": 2,
        },
        index=idx,
    )
    print(classify_regime(df, vix=18.0))
    print(get_regime_config("TRENDING_UP"))
