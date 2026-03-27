"""
Real-time NSE market data via nsetools (no bot-block, no authentication).

Provides:
  - Live NIFTY spot price, intraday range, P/E, percent change
  - Advances / declines breadth for NIFTY 50
  - Derived intraday volatility proxy (high-low range as % of spot)
  - Derived OI buildup signal from breadth ratio
  - Derived PCR proxy from breadth (advances-heavy → calls dominate → bearish PCR proxy)

All functions return safe defaults on failure so callers never crash.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

_CACHE: dict[str, Any] = {"ts": 0.0, "quote": None, "ad": None}
_CACHE_TTL_SEC = 60  # refresh at most once per minute


def _get_nse():
    """Lazy-import Nse to avoid import-time network calls."""
    from nsetools import Nse
    return Nse()


def _refresh_cache() -> None:
    now = time.time()
    if now - float(_CACHE["ts"]) < _CACHE_TTL_SEC:
        return
    try:
        nse = _get_nse()
        _CACHE["quote"] = nse.get_index_quote("NIFTY 50")
        _CACHE["ad"]    = nse.get_advances_declines("nifty 50")
        _CACHE["ts"]    = now
        logger.debug("nsetools_feed: cache refreshed")
    except Exception as e:
        logger.warning("nsetools_feed: refresh failed: %s", e)


def get_live_index_quote() -> dict[str, Any]:
    """
    Return live NIFTY 50 index quote from NSE.

    Keys returned (all floats/ints, never None):
        last, open, high, low, previousClose,
        percentChange, pe, pb, dy,
        advances, declines, unchanged,
        perChange30d, perChange365d
    """
    _refresh_cache()
    raw = _CACHE.get("quote") or {}
    return {
        "last":           float(raw.get("last", 0.0)),
        "open":           float(raw.get("open", 0.0)),
        "high":           float(raw.get("high", 0.0)),
        "low":            float(raw.get("low", 0.0)),
        "previousClose":  float(raw.get("previousClose", 0.0)),
        "percentChange":  float(raw.get("percentChange", 0.0)),
        "pe":             float(raw.get("pe", 0.0)),
        "pb":             float(raw.get("pb", 0.0)),
        "dy":             float(raw.get("dy", 0.0)),
        "advances":       int(raw.get("advances", 0)),
        "declines":       int(raw.get("declines", 0)),
        "unchanged":      int(raw.get("unchanged", 0)),
        "perChange30d":   float(raw.get("perChange30d", 0.0)),
        "perChange365d":  float(raw.get("perChange365d", 0.0)),
    }


def get_advances_declines() -> dict[str, int]:
    """
    Return advances and declines for NIFTY 50.

    Returns:
        Dict with ``advances`` and ``declines`` integer counts.
    """
    _refresh_cache()
    raw = _CACHE.get("ad") or {}
    return {
        "advances": int(raw.get("advances", 0)),
        "declines": int(raw.get("declines", 0)),
    }


def derive_market_metrics() -> dict[str, Any]:
    """
    Derive trading-relevant metrics from live NSE data.

    Returns a dict that can be merged into or used as a fallback for
    the options_chain metrics dict:

        pcr_proxy       : float  — breadth-based PCR proxy (>1 = bearish tilt)
        iv_proxy_pct    : float  — intraday range as % of spot (volatility proxy)
        oi_buildup_signal: str   — "bullish" | "bearish" | "neutral"
        breadth_ratio   : float  — advances / (advances + declines), 0..1
        spot_price      : float  — live NIFTY spot
        pct_change_day  : float  — intraday % change
        pe_ratio        : float  — NIFTY P/E (valuation context)
    """
    quote = get_live_index_quote()
    spot  = quote["last"]

    advances = quote["advances"]
    declines = quote["declines"]
    total    = advances + declines or 1

    breadth_ratio = advances / total

    # PCR proxy: many declines → market fearful → puts dominate → high PCR
    # breadth_ratio=1 (all up) → pcr_proxy~0.5 (bullish, low put demand)
    # breadth_ratio=0 (all down) → pcr_proxy~1.5 (bearish, high put demand)
    pcr_proxy = round(1.0 + (0.5 - breadth_ratio), 3)

    # Intraday volatility proxy: (high - low) / spot * 100
    if spot > 0 and quote["high"] > 0 and quote["low"] > 0:
        iv_proxy = (quote["high"] - quote["low"]) / spot * 100.0
    else:
        iv_proxy = 0.5  # safe default ~0.5% intraday range

    # OI buildup signal from breadth
    if advances > declines * 2.5:
        oi_signal = "bullish"
    elif declines > advances * 2.5:
        oi_signal = "bearish"
    else:
        oi_signal = "neutral"

    return {
        "pcr_proxy":          pcr_proxy,
        "iv_proxy_pct":       round(iv_proxy, 4),
        "oi_buildup_signal":  oi_signal,
        "breadth_ratio":      round(breadth_ratio, 4),
        "spot_price":         spot,
        "pct_change_day":     quote["percentChange"],
        "pe_ratio":           quote["pe"],
    }


if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO)
    print("=== Live Index Quote ===")
    print(json.dumps(get_live_index_quote(), indent=2))
    print("\n=== Derived Market Metrics ===")
    print(json.dumps(derive_market_metrics(), indent=2))
