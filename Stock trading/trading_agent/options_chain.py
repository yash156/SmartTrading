"""
NSE NIFTY options chain: OI, PCR, IV, max pain, ATM metrics with short TTL cache.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

NSE_HOME = "https://www.nseindia.com"
OPTION_CHAIN_URL = "https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY"

_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_CACHE_TTL_SEC = 180
_IV_HISTORY_PATH = Path(__file__).resolve().parent / ".atm_iv_history.json"
_IV_HISTORY_MAX = 30


def _session_headers() -> dict[str, str]:
    return {
        "User-Agent": "Mozilla/5.0",
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    }


def fetch_options_chain() -> dict | None:
    """
    Fetch raw NIFTY index option chain JSON from NSE (session + cookies).

    Returns:
        Parsed JSON dict or ``None`` on failure.
    """
    now = time.time()
    if (
        _CACHE["data"] is not None
        and now - float(_CACHE["ts"]) < _CACHE_TTL_SEC
    ):
        logger.debug("fetch_options_chain: returning cached chain")
        return _CACHE["data"]

    try:
        sess = requests.Session()
        sess.headers.update(_session_headers())
        r0 = sess.get(NSE_HOME, timeout=15)
        r0.raise_for_status()
        r = sess.get(OPTION_CHAIN_URL, timeout=15)
        r.raise_for_status()
        data = r.json()
        _CACHE["ts"] = now
        _CACHE["data"] = data
        return data
    except Exception as e:
        logger.error("fetch_options_chain failed: %s", e)
        return None


def _strike_step() -> float:
    return 50.0


def _round_strike(x: float) -> float:
    step = _strike_step()
    return round(x / step) * step


def _total_pain_at_strike(
    spot: float,
    strikes: list[float],
    ce_oi: dict[float, float],
    pe_oi: dict[float, float],
) -> float:
    """Total intrinsic settlement value (writer pain proxy) at expiry spot."""
    pain = 0.0
    for k in strikes:
        oi_c = ce_oi.get(k, 0.0)
        oi_p = pe_oi.get(k, 0.0)
        pain += oi_c * max(0.0, spot - k)
        pain += oi_p * max(0.0, k - spot)
    return pain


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
    lo = min(hist)
    hi = max(hist)
    if hi <= lo:
        return 50.0
    pct = (current_iv - lo) / (hi - lo) * 100.0
    return float(max(0.0, min(100.0, pct)))


def parse_options_metrics(chain_data: dict) -> dict:
    """
    Derive PCR, max pain, ATM strike, IV percentile, OI buildup label.

    Args:
        chain_data: Raw JSON from ``fetch_options_chain``.

    Returns:
        Dict with ``pcr``, ``max_pain``, ``atm_strike``, ``iv_percentile``,
        ``atm_call_oi``, ``atm_put_oi``, ``oi_buildup_signal``, ``spot_price``.
    """
    if not chain_data or "records" not in chain_data:
        raise ValueError("Invalid chain_data")

    records = chain_data.get("records", {})
    data = records.get("data", [])
    underlying = records.get("underlyingValue") or records.get("underlying")
    spot = float(underlying) if underlying is not None else float("nan")

    ce_oi: dict[float, float] = {}
    pe_oi: dict[float, float] = {}
    strikes_set: set[float] = set()

    for row in data:
        st = float(row.get("strikePrice", 0))
        if st <= 0:
            continue
        strikes_set.add(st)
        ce = row.get("CE", {}) or {}
        pe = row.get("PE", {}) or {}
        ce_oi[st] = float(ce.get("openInterest", 0) or 0)
        pe_oi[st] = float(pe.get("openInterest", 0) or 0)

    strikes = sorted(strikes_set)
    if not strikes or not (spot == spot):
        raise ValueError("Could not parse strikes or spot")

    atm = min(strikes, key=lambda s: abs(s - spot))

    total_ce = sum(ce_oi.values())
    total_pe = sum(pe_oi.values())
    pcr = (total_pe / total_ce) if total_ce > 0 else 1.0

    best_strike = strikes[0]
    best_pain = float("inf")
    for s in strikes:
        pain = _total_pain_at_strike(float(s), strikes, ce_oi, pe_oi)
        if pain < best_pain:
            best_pain = pain
            best_strike = s
    max_pain = float(best_strike)

    atm_row = next((r for r in data if float(r.get("strikePrice", 0)) == atm), None)
    atm_ce = (atm_row or {}).get("CE", {}) or {}
    atm_pe = (atm_row or {}).get("PE", {}) or {}
    atm_call_oi = int(atm_ce.get("openInterest", 0) or 0)
    atm_put_oi = int(atm_pe.get("openInterest", 0) or 0)

    iv_c = float(atm_ce.get("impliedVolatility", 0) or 0)
    iv_p = float(atm_pe.get("impliedVolatility", 0) or 0)
    atm_iv = (iv_c + iv_p) / 2.0 if (iv_c or iv_p) else max(iv_c, iv_p)
    iv_pct = _iv_percentile(atm_iv)

    if atm_call_oi > atm_put_oi * 1.2:
        oi_sig = "bullish"
    elif atm_put_oi > atm_call_oi * 1.2:
        oi_sig = "bearish"
    else:
        oi_sig = "neutral"

    return {
        "pcr": float(pcr),
        "max_pain": max_pain,
        "atm_strike": float(atm),
        "iv_percentile": iv_pct,
        "atm_call_oi": atm_call_oi,
        "atm_put_oi": atm_put_oi,
        "oi_buildup_signal": oi_sig,
        "spot_price": float(spot),
    }


def get_target_strike(spot: float, signal: str, iv_pct: float) -> float:
    """
    Choose a NIFTY option strike (multiples of 50) from spot and IV regime.

    Args:
        spot: Underlying spot.
        signal: ``CALL`` or ``PUT``.
        iv_pct: IV percentile (0–100).

    Returns:
        Strike price rounded to nearest 50.
    """
    if signal not in ("CALL", "PUT"):
        raise ValueError("signal must be CALL or PUT")
    atm = _round_strike(spot)
    step = _strike_step()
    if iv_pct < 30:
        if signal == "CALL":
            return atm + step
        return atm - step
    return atm


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    c = fetch_options_chain()
    if c:
        m = parse_options_metrics(c)
        print(m)
        print("target CALL", get_target_strike(m["spot_price"], "CALL", m["iv_percentile"]))
