"""
NIFTY intraday options buying agent — rule-based, no ML, no LLM in live loop.

Polls every 60 seconds (configurable, minimum enforced).
Trades only during 09:20–12:30 IST (12:30–14:30 is a hard no-trade midday zone).
Outputs: BUY CALL / BUY PUT / NO TRADE with entry, SL, target, confidence.
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytz
from dotenv import load_dotenv

import data_feed
import indicators
import options_chain
from notifier import TelegramNotifier, log_signal_to_csv
from performance_tracker import PerformanceTracker
from risk import RiskEngine
from strategy import RuleBasedStrategy

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")

# Minimum safe poll interval — below 60s is high-frequency for free data sources
_MIN_POLL_SEC = 60


def _in_session_window(now: datetime) -> bool:
    """Return True if ``now`` (IST) is between 09:20 and 15:20 inclusive."""
    ts = now.astimezone(IST) if now.tzinfo else IST.localize(now)
    hm = ts.hour * 60 + ts.minute
    return 9 * 60 + 20 <= hm <= 15 * 60 + 20


def run_cycle(
    risk_engine: RiskEngine,
    tracker: PerformanceTracker,
    notifier: TelegramNotifier | None,
    strategy: RuleBasedStrategy,
    *,
    skip_time_check: bool = False,
) -> None:
    """
    One decision cycle: fetch → indicators → market metrics → strategy → risk → alert.

    No ML inference. No LLM. Pure rule-based signal with hard data quality gates.
    """
    now = datetime.now(IST)

    if not skip_time_check and not _in_session_window(now):
        logger.info("Outside session window (09:20–15:20 IST) — skipping")
        return

    # ── STEP 1: Download price data (sequential, rate-limit safe) ────────────
    data = data_feed.fetch_all_timeframes()

    missing = [k for k in ("5m", "15m", "1h", "vix") if data.get(k) is None]
    if missing:
        logger.error("DATA GATE — missing series %s — NO TRADE", missing)
        return

    df5  = indicators.add_all_indicators(data["5m"])
    df15 = indicators.add_all_indicators(data["15m"])
    df1h = indicators.add_all_indicators(data["1h"])

    # ── STEP 2: Freshness gate (>30 min stale = data feed broken) ────────────
    latest_5m = pd.Timestamp(df5.index[-1])
    if latest_5m.tzinfo is None:
        latest_5m = latest_5m.tz_localize("UTC")
    lag_min = (
        pd.Timestamp.utcnow().tz_localize(None).tz_localize("UTC") - latest_5m
    ).total_seconds() / 60
    if lag_min > 30:
        logger.error("DATA GATE — 5m bars %.0f min stale (>30) — NO TRADE", lag_min)
        return

    # ── STEP 3: Live market metrics from nsetools ─────────────────────────────
    metrics = options_chain.get_best_available_metrics()
    if metrics is None:
        logger.error("DATA GATE — market metrics unavailable — NO TRADE")
        return

    last_close = df5["Close"].dropna()
    if last_close.empty:
        logger.error("DATA GATE — 5m Close all NaN — NO TRADE")
        return
    metrics["spot_price"] = float(last_close.iloc[-1])

    vix = float(data["vix"]["Close"].dropna().iloc[-1])

    logger.info(
        "DATA OK | spot=%.0f pcr=%.3f oi=%s pattern=%s breadth=%.2f "
        "pct_day=%.2f%% vix=%.1f lag=%.1fmin",
        metrics["spot_price"],
        metrics.get("pcr", float("nan")),
        metrics.get("oi_buildup_signal", "?"),
        metrics.get("oi_pattern", "?"),
        metrics.get("breadth_ratio", float("nan")),
        metrics.get("pct_change_day", float("nan")),
        vix,
        lag_min,
    )

    # ── STEP 4: Rule-based strategy ───────────────────────────────────────────
    result = strategy.evaluate(df5, df15, df1h, metrics, vix=vix, now=now)

    logger.info(
        "STRATEGY | signal=%s conf=%.2f | %s",
        result["signal"],
        result["confidence"],
        result["reason"],
    )

    # ── STEP 5: Risk sizing (only for actual trade signals) ───────────────────
    trade = None
    if result["signal"] != "NO TRADE":
        daily_pnl = risk_engine.get_daily_stats()["pnl"]
        trade = risk_engine.calculate_trade(
            signal=result["signal"].replace("BUY ", ""),
            entry_price=result["entry"],
            supertrend_sl=result["sl"],
            regime_config={"lot_size": 1, "max_lots": 2},
            ml_confidence=result["confidence"],
            vix=vix,
            daily_pnl=daily_pnl,
        )

    # ── STEP 6: Alert and log ─────────────────────────────────────────────────
    sig_row = {
        "date":           now.strftime("%Y-%m-%d"),
        "time":           now.strftime("%H:%M:%S"),
        "signal":         result["signal"],
        "entry":          result["entry"],
        "sl":             result["sl"],
        "target":         result["target"],
        "confidence":     result["confidence"],
        "regime":         result.get("regime", "UNKNOWN"),
        "momentum_score": result.get("momentum_score", 0),
        "early_exit_bars":result.get("early_exit_bars", 0),
        "pcr":            metrics.get("pcr"),
        "oi_signal":      metrics.get("oi_buildup_signal"),
        "oi_pattern":     metrics.get("oi_pattern"),
        "breadth":        metrics.get("breadth_ratio"),
        "pct_day":        metrics.get("pct_change_day"),
        "vix":            vix,
        "lag_min":        round(lag_min, 1),
        "reason":         result["reason"],
    }

    if trade is not None and notifier is not None:
        notifier.send_signal_alert(sig_row, trade, {}, "RULE_BASED")
        log_signal_to_csv(
            sig_row, trade,
            Path(os.environ.get("SIGNAL_LOG", "signals_log.csv")),
        )
        risk_engine.record_trade_open({**trade, "signal": result["signal"]})
        tracker.log_trade({
            "timestamp":   now.isoformat(),
            "signal":      result["signal"],
            "regime":      result.get("regime", "UNKNOWN"),
            "entry":       trade["entry"],
            "sl":          trade["stop_loss"],
            "target":      trade["target"],
            "exit_price":  trade["entry"],
            "pnl_pct":     0.0,
            "win":         0,
            "score":       result["confidence"],
            "ml_confidence": result["confidence"],
            "vix":         vix,
            "hour":        now.hour,
            "day_of_week": now.weekday(),
            "rsi_5m":      float(df5["rsi"].dropna().iloc[-1]) if "rsi" in df5 else 0.0,
            "ema_ribbon_5m": float(df5["ema_ribbon_score"].dropna().iloc[-1]),
            "pcr":         metrics.get("pcr"),
            "iv_percentile": metrics.get("iv_percentile"),
            "volume_ratio": float(df5["volume_ratio"].dropna().iloc[-1]),
            "rules_vote":  result["signal"],
            "ml_vote":     "N/A",
            "options_vote": metrics.get("oi_buildup_signal"),
        })
    elif trade is None and result["confidence"] >= 0.5 and notifier is not None:
        notifier.send_no_trade_alert(result["reason"], int(result["confidence"] * 10))


# ── error-isolated cycle wrapper ──────────────────────────────────────────────

class _BackoffState:
    consecutive_errors: int = 0


def _safe_run_cycle(
    risk_engine: RiskEngine,
    tracker: PerformanceTracker,
    notifier: TelegramNotifier | None,
    strategy: RuleBasedStrategy,
    *,
    skip_time_check: bool = False,
) -> None:
    try:
        run_cycle(
            risk_engine, tracker, notifier, strategy,
            skip_time_check=skip_time_check,
        )
        _BackoffState.consecutive_errors = 0
    except Exception as e:
        _BackoffState.consecutive_errors += 1
        logger.error("run_cycle error: %s\n%s", e, traceback.format_exc())
        if _BackoffState.consecutive_errors >= 3:
            sleep_s = min(300, 2 ** _BackoffState.consecutive_errors)
            logger.warning("Backing off %ds after repeated errors", sleep_s)
            time.sleep(sleep_s)


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    load_dotenv()
    log_level = os.environ.get("LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    capital    = float(os.environ.get("CAPITAL",               "100000"))
    max_risk   = float(os.environ.get("MAX_RISK_PCT",          "0.02"))
    daily_loss = float(os.environ.get("DAILY_LOSS_LIMIT_PCT",  "0.03"))
    max_trades = int(os.environ.get("MAX_TRADES_PER_DAY",      "3"))
    db_path    = Path(os.environ.get("DB_PATH",                "trades.db"))
    poll_sec   = max(_MIN_POLL_SEC, float(os.environ.get("POLL_INTERVAL_SEC", "60")))
    skip_sess  = os.environ.get("SKIP_SESSION_WINDOW", "false").lower() in ("1", "true", "yes")

    token   = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID",   "")
    notifier = TelegramNotifier(token, chat_id) if token and chat_id else None

    risk_engine = RiskEngine(
        capital,
        max_risk_pct=max_risk,
        max_trades_per_day=max_trades,
        daily_loss_limit_pct=daily_loss,
    )
    tracker  = PerformanceTracker(db_path)
    strategy = RuleBasedStrategy()

    logger.info(
        "TradingX started | poll=%ds | session=09:20–15:20 IST | "
        "midday no-trade=12:30–14:30 | capital=₹%.0f",
        poll_sec, capital,
    )
    if notifier:
        notifier.send_message(
            f"TradingX started — rule-based NIFTY options agent\n"
            f"Poll: {poll_sec:.0f}s | Capital: ₹{capital:,.0f}"
        )

    try:
        while True:
            _safe_run_cycle(
                risk_engine, tracker, notifier, strategy,
                skip_time_check=skip_sess,
            )
            time.sleep(poll_sec)
    except KeyboardInterrupt:
        logger.info("Agent stopped by user (KeyboardInterrupt)")
        if notifier:
            notifier.send_message("TradingX stopped.")


if __name__ == "__main__":
    main()
