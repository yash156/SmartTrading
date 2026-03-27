"""
NSE NIFTY market metrics via nsetools — PCR proxy, IV proxy, OI buildup signal.

Direct NSE options chain API is permanently skipped: Akamai Bot Manager blocks
every non-browser HTTP client (requests, axios, curl) and returns {}.
nsetools fetches live index data from a separate NSE endpoint with no bot wall.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_IV_HISTORY_PATH  = Path(__file__).resolve().parent / ".atm_iv_history.json"
_PCR_HISTORY_PATH = Path(__file__).resolve().parent / ".pcr_history.json"
_IV_HISTORY_MAX   = 30
_PCR_HISTORY_MAX  = 10   # last 10 readings (~10 min at 60s poll) for trend detection


# ── Strike helpers ────────────────────────────────────────────────────────────

def _round_strike(x: float) -> float:
    return round(x / 50.0) * 50.0


def get_target_strike(spot: float, signal: str, iv_pct: float) -> float:
    """
    Choose a NIFTY option strike (multiples of 50) based on spot and IV regime.

    Args:
        spot:    Underlying spot price.
        signal:  ``CALL`` or ``PUT``.
        iv_pct:  IV percentile (0–100).

    Returns:
        Strike price rounded to nearest 50.
    """
    if signal not in ("CALL", "PUT"):
        raise ValueError("signal must be CALL or PUT")
    atm  = _round_strike(spot)
    step = 50.0
    if iv_pct < 30:
        return atm + step if signal == "CALL" else atm - step
    return atm


# ── IV history (rolling percentile for nsetools proxy) ───────────────────────

def _load_iv_history() -> list[float]:
    if not _IV_HISTORY_PATH.exists():
        return []
    try:
        raw = json.loads(_IV_HISTORY_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [float(x) for x in raw[-_IV_HISTORY_MAX:]]
    except Exception as e:
        logger.warning("Could not load IV history: %s", e)
    return []


def _save_iv_history(vals: list[float]) -> None:
    try:
        _IV_HISTORY_PATH.write_text(
            json.dumps(vals[-_IV_HISTORY_MAX:]),
            encoding="utf-8",
        )
    except Exception as e:
        logger.warning("Could not save IV history: %s", e)


def _iv_percentile(current_iv: float) -> float:
    hist = _load_iv_history()
    hist.append(current_iv)
    hist = hist[-_IV_HISTORY_MAX:]
    _save_iv_history(hist)
    if len(hist) < 2:
        return 50.0
    lo, hi = min(hist), max(hist)
    if hi <= lo:
        return 50.0
    return float(max(0.0, min(100.0, (current_iv - lo) / (hi - lo) * 100.0)))


# ── PCR history for OI pattern detection ─────────────────────────────────────

def _load_pcr_history() -> list[dict]:
    if not _PCR_HISTORY_PATH.exists():
        return []
    try:
        raw = json.loads(_PCR_HISTORY_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return raw[-_PCR_HISTORY_MAX:]
    except Exception:
        pass
    return []


def _save_pcr_history(hist: list[dict]) -> None:
    try:
        _PCR_HISTORY_PATH.write_text(
            json.dumps(hist[-_PCR_HISTORY_MAX:]),
            encoding="utf-8",
        )
    except Exception as e:
        logger.warning("Could not save PCR history: %s", e)


def _classify_oi_pattern(
    pcr: float,
    pct_change_day: float,
    breadth_ratio: float,
) -> str:
    """
    Infer OI buildup pattern from price action + PCR direction vs previous readings.

    Pattern definitions (using breadth/PCR proxy since per-strike OI unavailable):

      long_buildup   : price rising  + strong breadth (> 0.65) → longs accumulating
      short_covering : price rising  + weak breadth  (< 0.50) → shorts being squeezed
      short_buildup  : price falling + weak breadth  (< 0.40) → shorts accumulating
      long_unwinding : price falling + decent breadth (> 0.50) → longs exiting
      neutral        : everything else

    Args:
        pcr:            Current PCR proxy (advances/declines derived).
        pct_change_day: Day's price % change from nsetools.
        breadth_ratio:  advances / (advances + declines).

    Returns:
        One of: long_buildup, short_covering, short_buildup, long_unwinding, neutral.
    """
    hist = _load_pcr_history()
    hist.append({"pcr": pcr, "pct": pct_change_day, "breadth": breadth_ratio})
    _save_pcr_history(hist)

    price_up   = pct_change_day > 0.25
    price_down = pct_change_day < -0.25

    if price_up and breadth_ratio > 0.65:
        return "long_buildup"
    if price_up and breadth_ratio < 0.50:
        return "short_covering"
    if price_down and breadth_ratio < 0.40:
        return "short_buildup"
    if price_down and breadth_ratio > 0.50:
        return "long_unwinding"
    return "neutral"


# ── Primary data source: nsetools ────────────────────────────────────────────

def get_market_metrics() -> dict[str, Any]:
    """
    Fetch live NIFTY market metrics from NSE via nsetools.

    nsetools uses a lightweight NSE index endpoint that has no Akamai protection,
    so it always returns real live data during market hours.

    Returns:
        Dict with pcr, iv_percentile, oi_buildup_signal, spot_price, atm_strike,
        breadth_ratio, pct_change_day, pe_ratio, source.

    Raises:
        RuntimeError: if nsetools itself fails (caller must handle → NO TRADE).
    """
    from nsetools_feed import derive_market_metrics, get_live_index_quote

    mkt   = derive_market_metrics()
    quote = get_live_index_quote()
    spot  = mkt["spot_price"] or quote["last"]
    atm   = _round_strike(spot) if spot > 0 else 0.0

    pcr          = round(mkt["pcr_proxy"], 4)
    pct_change   = mkt["pct_change_day"]
    breadth      = mkt["breadth_ratio"]
    oi_pattern   = _classify_oi_pattern(pcr, pct_change, breadth)

    logger.info(
        "nsetools: spot=%.1f pcr=%.3f iv=%.2f%% oi_signal=%s oi_pattern=%s breadth=%.2f pct=%.2f%%",
        spot,
        pcr,
        mkt["iv_proxy_pct"],
        mkt["oi_buildup_signal"],
        oi_pattern,
        breadth,
        pct_change,
    )

    return {
        "pcr":               pcr,
        "max_pain":          atm,
        "atm_strike":        atm,
        "atm_call_oi":       0,
        "atm_put_oi":        0,
        "iv_percentile":     min(100.0, mkt["iv_proxy_pct"] * 20),
        "oi_buildup_signal": mkt["oi_buildup_signal"],
        "oi_pattern":        oi_pattern,        # long_buildup / short_covering / short_buildup / long_unwinding / neutral
        "spot_price":        spot,
        "breadth_ratio":     breadth,
        "pct_change_day":    pct_change,
        "pe_ratio":          mkt["pe_ratio"],
        "source":            "nsetools",
    }


def get_best_available_metrics() -> dict[str, Any] | None:
    """
    Return live NIFTY market metrics. Returns ``None`` only if nsetools itself
    fails — caller must treat that as NO TRADE.
    """
    try:
        return get_market_metrics()
    except Exception as e:
        logger.error(
            "nsetools market data failed: %s — returning None (NO TRADE this cycle)", e
        )
        return None


if __name__ == "__main__":
    import json as _json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    print(_json.dumps(get_best_available_metrics(), indent=2))
