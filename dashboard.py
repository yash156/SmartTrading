"""
TradingX Dashboard API server.

Run  : python dashboard.py
Opens: http://localhost:5050

Endpoints
---------
GET /              → serves index.html
GET /api/snapshot  → JSON with full live snapshot
"""

from __future__ import annotations

import json
import logging
import math
import traceback
from datetime import datetime
from pathlib import Path

import pytz
from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS

import data_feed
import indicators
import options_chain
import strategy as strategy_mod
from strategy import classify_regime

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)


def _safe(v, default=None):
    """Return v if JSON-serialisable, else default."""
    try:
        if v is None:
            return default
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return default
        json.dumps(v)
        return v
    except Exception:
        return default


def _gather_snapshot() -> dict:
    now_ist = datetime.now(IST)
    snap: dict = {
        "timestamp": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
        "error": None,
    }

    # ── 1. Data feed ──────────────────────────────────────────────────────────
    try:
        frames = data_feed.fetch_all_timeframes()
        df5    = frames.get("5m")
        df15   = frames.get("15m")
        df1h   = frames.get("1h")
        vix_df = frames.get("vix")

        vix_val = None
        if vix_df is not None and not vix_df.empty and "Close" in vix_df.columns:
            vix_val = round(float(vix_df["Close"].dropna().iloc[-1]), 2)

        spot = None
        if df5 is not None and not df5.empty and "Close" in df5.columns:
            spot = round(float(df5["Close"].dropna().iloc[-1]), 2)

        snap["market"] = {
            "spot":     _safe(spot),
            "vix":      _safe(vix_val),
            "bars_5m":  int(len(df5))  if df5  is not None else 0,
            "bars_15m": int(len(df15)) if df15 is not None else 0,
            "bars_1h":  int(len(df1h)) if df1h is not None else 0,
        }
    except Exception as e:
        snap["market"] = {"error": str(e)}
        frames = {}
        df5 = df15 = df1h = vix_df = None
        vix_val = None
        logger.exception("data_feed failed")

    # ── 2. Indicators (all frames) ────────────────────────────────────────────
    try:
        if df5  is not None and not df5.empty:
            df5  = indicators.add_all_indicators(df5)
        if df15 is not None and not df15.empty:
            df15 = indicators.add_all_indicators(df15)
        if df1h is not None and not df1h.empty:
            df1h = indicators.add_all_indicators(df1h)

        if df5 is not None and not df5.empty:
            def g(col, decimals=2):
                v = (df5[col].dropna().iloc[-1]
                     if col in df5.columns and not df5[col].dropna().empty
                     else None)
                return round(float(v), decimals) if v is not None else None

            snap["indicators_5m"] = {
                "rsi":              g("rsi"),
                "vwap":             g("vwap"),
                "close":            g("Close"),
                "above_vwap":       bool(
                    g("Close", 6) is not None
                    and g("vwap", 6) is not None
                    and g("Close", 6) > g("vwap", 6)
                ),
                "ema_20":           g("ema_20"),
                "ema_50":           g("ema_50"),
                "ema_8":            g("ema_8"),
                "ema_ribbon_score": (
                    int(df5["ema_ribbon_score"].dropna().iloc[-1])
                    if "ema_ribbon_score" in df5.columns
                    and not df5["ema_ribbon_score"].dropna().empty
                    else None
                ),
                "supertrend_dir": (
                    int(df5["supertrend_direction"].dropna().iloc[-1])
                    if "supertrend_direction" in df5.columns
                    and not df5["supertrend_direction"].dropna().empty
                    else None
                ),
                "atr":            g("atr"),
                "volume_ratio":   g("volume_ratio"),
                "prev_high":      g("prev_high", 0),
                "prev_low":       g("prev_low",  0),
                "rolling_high":   g("rolling_high", 0),
                "rolling_low":    g("rolling_low",  0),
                "candle_body_pct":g("candle_body_pct"),
                "range_expansion":g("range_expansion"),
            }
        else:
            snap["indicators_5m"] = {"error": "no 5m data"}
    except Exception as e:
        snap["indicators_5m"] = {"error": str(e)}
        logger.exception("indicators failed")

    # ── 3. Market regime (from strategy module — 1h EMA + daily derived) ──────
    try:
        if df1h is not None and not df1h.empty:
            regime_label = classify_regime(df1h)
            snap["regime"] = {"label": regime_label}
        else:
            snap["regime"] = {"error": "insufficient 1h data for regime"}
    except Exception as e:
        snap["regime"] = {"error": str(e)}
        logger.exception("regime failed")

    # ── 4. Options / market metrics ───────────────────────────────────────────
    try:
        metrics = options_chain.get_best_available_metrics()
        if metrics:
            snap["options"] = {
                "pcr":            _safe(metrics.get("pcr")),
                "atm_strike":     _safe(metrics.get("atm_strike") or metrics.get("max_pain")),
                "iv_percentile":  _safe(metrics.get("iv_percentile")),
                "oi_buildup":     _safe(metrics.get("oi_buildup_signal")),
                "oi_pattern":     _safe(metrics.get("oi_pattern")),
                "breadth":        _safe(metrics.get("breadth_ratio")),
                "pct_change_day": _safe(metrics.get("pct_change_day")),
                "pe_ratio":       _safe(metrics.get("pe_ratio")),
                "source":         metrics.get("source", "unknown"),
            }
        else:
            snap["options"] = {"error": "metrics unavailable"}
    except Exception as e:
        snap["options"] = {"error": str(e)}
        logger.exception("options_chain failed")

    # ── 5. Rule-based strategy signal ─────────────────────────────────────────
    try:
        if (df5 is not None and df15 is not None
                and df1h is not None and vix_val is not None):
            opts_arg = snap.get("options")
            if opts_arg and "error" in opts_arg:
                opts_arg = None

            es     = strategy_mod.RuleBasedStrategy()
            result = es.evaluate(
                df_5m           = df5,
                df_15m          = df15,
                df_1h           = df1h,
                options_metrics = opts_arg,
                vix             = vix_val,
            )
            snap["strategy"] = {
                "signal":          result.get("signal"),
                "entry":           _safe(result.get("entry")),
                "sl":              _safe(result.get("sl")),
                "target":          _safe(result.get("target")),
                "confidence":      _safe(result.get("confidence")),
                "regime":          result.get("regime", "UNKNOWN"),
                "momentum_score":  result.get("momentum_score", 0),
                "early_exit_bars": result.get("early_exit_bars", 0),
                "reason":          result.get("reason", ""),
            }
        else:
            snap["strategy"] = {"error": "insufficient data"}
    except Exception as e:
        snap["strategy"] = {"error": str(e)}
        logger.exception("strategy failed")

    return snap


@app.route("/api/snapshot")
def snapshot():
    try:
        data = _gather_snapshot()
        return jsonify(data)
    except Exception as e:
        logger.exception("snapshot endpoint crashed")
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


if __name__ == "__main__":
    print("\n  TradingX Dashboard  →  http://localhost:5050\n")
    app.run(host="0.0.0.0", port=5050, debug=False)
