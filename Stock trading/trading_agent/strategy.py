"""
Ensemble strategy: rules + ML + options flow with consensus and regime gating.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import pytz

import regime

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")


def _last_float(s: pd.Series, default: float = 0.0) -> float:
    if s is None or len(s) == 0:
        return default
    v = s.iloc[-1]
    if pd.isna(v):
        return default
    return float(v)


def _last_int(s: pd.Series, default: int = 0) -> int:
    if s is None or len(s) == 0:
        return default
    v = s.iloc[-1]
    if pd.isna(v):
        return default
    return int(v)


def _last_bool(s: pd.Series) -> bool:
    if s is None or len(s) == 0:
        return False
    v = s.iloc[-1]
    if pd.isna(v):
        return False
    return bool(v)


class EnsembleStrategy:
    """Combine rule-based, ML, and options-flow votes with scoring and regime gate."""

    def evaluate(
        self,
        df_5m: pd.DataFrame,
        df_15m: pd.DataFrame,
        df_1h: pd.DataFrame,
        options_metrics: dict[str, Any] | None,
        ml_prediction: dict[str, Any],
        regime_name: str,
        vix: float,
        news_sentiment: float,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Produce ensemble signal with votes, score, and regime filtering.

        Args:
            df_5m: Latest indicators on 5m bars.
            df_15m: Latest indicators on 15m bars.
            df_1h: Latest indicators on 1h bars.
            options_metrics: Options chain metrics or neutral defaults.
            ml_prediction: Output of ``ml_engine.predict_signal``.
            regime_name: Current regime label.
            vix: India VIX level.
            news_sentiment: VADER compound average for headlines.
            context: Optional flags ``is_near_event``, ``is_expiry_day`` (Thursday PM).

        Returns:
            Dict with ``signal``, ``score``, ``votes``, ``reason``, ``regime``.
        """
        if df_5m is None or df_5m.empty:
            raise ValueError("df_5m required")
        if df_15m is None or df_15m.empty or df_1h is None or df_1h.empty:
            raise ValueError("df_15m and df_1h required")

        om = options_metrics or {
            "pcr": 1.0,
            "iv_percentile": 50.0,
            "oi_buildup_signal": "neutral",
        }
        ctx = context or {}

        close_5 = _last_float(df_5m["Close"])
        vwap = _last_float(df_5m["vwap"])
        rsi_5 = _last_float(df_5m["rsi"])
        vol_r = _last_float(df_5m["volume_ratio"])
        rib_5 = _last_int(df_5m["ema_ribbon_score"])
        st_5 = _last_int(df_5m["supertrend_direction"])
        rsi_15 = _last_float(df_15m["rsi"])
        rib_15 = _last_int(df_15m["ema_ribbon_score"])
        rib_1h = _last_int(df_1h["ema_ribbon_score"])

        rule_sig = "NO TRADE"
        if (
            close_5 > vwap
            and rsi_5 > 58
            and vol_r > 1.2
            and rib_5 >= 1
            and st_5 == 1
            and rsi_15 > 55
            and rib_15 >= 0
            and rib_1h >= 1
        ):
            rule_sig = "CALL"
        elif (
            close_5 < vwap
            and rsi_5 < 42
            and rib_5 <= -1
            and st_5 == -1
            and rsi_15 < 45
            and rib_15 <= 0
            and rib_1h <= -1
        ):
            rule_sig = "PUT"

        ml_sig = str(ml_prediction.get("signal", "NO TRADE"))

        pcr = float(om.get("pcr", 1.0))
        oi_sig = str(om.get("oi_buildup_signal", "neutral"))
        opt_sig = "NO TRADE"
        if pcr > 1.2 and oi_sig == "bullish":
            opt_sig = "CALL"
        elif pcr < 0.8 and oi_sig == "bearish":
            opt_sig = "PUT"

        votes = {"rules": rule_sig, "ml": ml_sig, "options": opt_sig}

        def _majority() -> str:
            sigs = [rule_sig, ml_sig, opt_sig]
            valid = [s for s in sigs if s in ("CALL", "PUT")]
            if not valid:
                return "NO TRADE"
            call_v = sum(1 for s in valid if s == "CALL")
            put_v = sum(1 for s in valid if s == "PUT")
            if call_v >= 2:
                return "CALL"
            if put_v >= 2:
                return "PUT"
            return "NO TRADE"

        final_sig = _majority()

        ml_conf = float(ml_prediction.get("confidence", 0.0))
        ivp = float(om.get("iv_percentile", 50.0))

        score = 0
        reasons: list[str] = []

        if ml_conf > 0.65:
            score += 4
            reasons.append("ML confidence high")
        if final_sig == "CALL" and rib_5 >= 1 and rib_15 >= 0 and rib_1h >= 1:
            score += 3
            reasons.append("TFs aligned up")
        elif final_sig == "PUT" and rib_5 <= -1 and rib_15 <= 0 and rib_1h <= -1:
            score += 3
            reasons.append("TFs aligned down")
        if final_sig == "CALL" and opt_sig == "CALL":
            score += 3
            reasons.append("Options confirm CALL")
        elif final_sig == "PUT" and opt_sig == "PUT":
            score += 3
            reasons.append("Options confirm PUT")
        if (close_5 > vwap and vol_r > 1.2) or (close_5 < vwap and vol_r > 1.2):
            score += 2
            reasons.append("VWAP + volume")
        if rib_15 * rib_5 > 0 and rib_1h * rib_5 > 0 and rib_5 != 0:
            score += 2
            reasons.append("EMA ribbon aligned")
        if final_sig == "CALL" and st_5 == 1:
            score += 2
            reasons.append("Supertrend match")
        elif final_sig == "PUT" and st_5 == -1:
            score += 2
            reasons.append("Supertrend match")
        if _last_bool(df_5m["rsi_bull_div"]) or _last_bool(df_5m["rsi_bear_div"]):
            score += 2
            reasons.append("RSI divergence")
        if news_sentiment > 0.2:
            score += 1
            reasons.append("Positive news")
        if news_sentiment < -0.2:
            score -= 2
            reasons.append("Negative news")
        if ivp > 70:
            score -= 3
            reasons.append("High IV percentile")
        if vix > 20:
            score -= 2
            reasons.append("VIX elevated")
        if ctx.get("is_near_event"):
            score -= 4
            reasons.append("Near event")
        idx = df_5m.index[-1]
        ts = pd.Timestamp(idx)
        if ts.tzinfo is None:
            ts = ts.tz_localize(IST)
        else:
            ts = ts.tz_convert(IST)
        if ctx.get("is_expiry_day") and ts.weekday() == 3 and (
            ts.hour > 13 or (ts.hour == 13 and ts.minute >= 0)
        ):
            score -= 2
            reasons.append("Expiry day Thursday PM")

        regime_cfg = regime.get_regime_config(regime_name)
        gated = final_sig
        if gated not in ("NO TRADE",) and gated not in regime_cfg["allowed_signals"]:
            gated = "NO TRADE"
            reasons.append("Regime blocked direction")
        if gated != "NO TRADE" and score < regime_cfg["min_score"]:
            gated = "NO TRADE"
            reasons.append("Score below regime min")

        reason_str = "; ".join(reasons) if reasons else "No extra factors"
        return {
            "signal": gated,
            "score": int(score),
            "votes": votes,
            "reason": reason_str,
            "regime": regime_name,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    es = EnsembleStrategy()
    # minimal smoke
    idx = pd.date_range("2024-01-01", periods=50, freq="5min", tz=IST)
    df5 = pd.DataFrame(
        {
            "Close": range(21000, 21050),
            "vwap": 20990,
            "rsi": 60,
            "volume_ratio": 1.5,
            "ema_ribbon_score": 1,
            "supertrend_direction": 1,
            "rsi_bull_div": False,
            "rsi_bear_div": False,
        },
        index=idx,
    )
    df15 = df5.copy()
    df1h = df5.copy()
    r = es.evaluate(
        df5,
        df15,
        df1h,
        {"pcr": 1.3, "iv_percentile": 40, "oi_buildup_signal": "bullish"},
        {"signal": "CALL", "confidence": 0.7},
        "TRENDING_UP",
        16.0,
        0.1,
    )
    print(r)
