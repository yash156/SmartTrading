"""
NIFTY options intelligent trading agent — orchestrator with a continuous live polling loop.

Data is read on every iteration (yfinance + NSE + RSS), not on a cron/scheduler timer.
Sleep between iterations is configurable via ``POLL_INTERVAL_SEC`` (default 15 seconds).
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import feedparser
import pandas as pd
import pytz
from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import data_feed
import indicators
import ml_engine
import options_chain
import regime
from agentic_architect import run_agentic_decision
from notifier import TelegramNotifier, log_signal_to_csv
from performance_tracker import PerformanceTracker
from risk import RiskEngine
from strategy import EnsembleStrategy

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")

RSS_URLS = [
    "https://feeds.reuters.com/reuters/businessNews",
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
]


def fetch_rss_headlines(max_items: int = 25) -> list[str]:
    """
    Pull recent headlines from Reuters and ET Markets RSS feeds.

    Args:
        max_items: Cap per feed to bound latency.

    Returns:
        List of headline strings (may be empty on failure).
    """
    out: list[str] = []
    for url in RSS_URLS:
        try:
            r = feedparser.parse(url)
            for e in r.entries[:max_items]:
                t = e.get("title", "")
                if t:
                    out.append(t)
        except Exception as e:
            logger.warning("RSS fetch failed for %s: %s", url, e)
    return out


def compute_sentiment(headlines: list[str]) -> float:
    """
    Average VADER compound score across headlines.

    Args:
        headlines: Text lines.

    Returns:
        Mean compound score in [-1, 1].
    """
    if not headlines:
        return 0.0
    sia = SentimentIntensityAnalyzer()
    scores = [sia.polarity_scores(h)["compound"] for h in headlines]
    return float(sum(scores) / len(scores))


def _in_session_window(now: datetime) -> bool:
    """Return True if ``now`` (IST) is between 09:20 and 14:30 inclusive span."""
    if now.tzinfo is None:
        now = IST.localize(now)
    else:
        now = now.astimezone(IST)
    hm = now.hour * 60 + now.minute
    start = 9 * 60 + 20
    end = 14 * 60 + 30
    return start <= hm <= end


def run_cycle(
    risk_engine: RiskEngine,
    tracker: PerformanceTracker,
    notifier: TelegramNotifier | None,
    ensemble: EnsembleStrategy,
    model_path: Path,
    *,
    skip_time_check: bool = False,
) -> None:
    """
    Single decision cycle: fetch latest data, signals, risk, notifications.

    Args:
        risk_engine: Risk engine instance.
        tracker: SQLite tracker.
        notifier: Telegram notifier or ``None`` if disabled.
        ensemble: Strategy ensemble.
        model_path: Path to XGBoost model bundle.
        skip_time_check: If True, run even outside 09:20–14:30 IST (tests / manual checks).
    """
    now = datetime.now(IST)
    if not skip_time_check and not _in_session_window(now):
        logger.info("Outside trading window (09:20–14:30 IST); skipping cycle")
        return

    data = data_feed.fetch_all_timeframes()
    for key in ("5m", "15m", "1h", "vix"):
        if key not in data or data[key] is None:
            logger.warning("Missing series %s; skipping cycle", key)
            return

    df5 = indicators.add_all_indicators(data["5m"])
    df15 = indicators.add_all_indicators(data["15m"])
    df1h = indicators.add_all_indicators(data["1h"])

    chain = options_chain.fetch_options_chain()
    if chain:
        try:
            metrics = options_chain.parse_options_metrics(chain)
        except Exception as e:
            logger.warning("Options parse failed: %s; using neutral defaults", e)
            metrics = {
                "pcr": 1.0,
                "iv_percentile": 50.0,
                "oi_buildup_signal": "neutral",
                "spot_price": float(df5["Close"].iloc[-1]),
            }
    else:
        logger.warning("Options chain unavailable; using neutral defaults")
        metrics = {
            "pcr": 1.0,
            "iv_percentile": 50.0,
            "oi_buildup_signal": "neutral",
            "spot_price": float(df5["Close"].iloc[-1]),
        }

    vix = float(data["vix"]["Close"].iloc[-1])
    reg_name = regime.classify_regime(df1h, vix)
    reg_cfg = regime.get_regime_config(reg_name)

    headlines = fetch_rss_headlines()
    sentiment = compute_sentiment(headlines)

    try:
        feats = ml_engine.build_features(df5, df15, df1h, metrics)
        ml_pred = ml_engine.predict_signal(feats.iloc[-1], model_path=model_path)
    except Exception as e:
        logger.warning("ML inference fallback: %s", e)
        ml_pred = {"signal": "NO TRADE", "confidence": 0.0, "probabilities": {}}

    ctx = {
        "is_near_event": False,
        "is_expiry_day": now.weekday() == 3,
    }
    result = ensemble.evaluate(
        df5,
        df15,
        df1h,
        metrics,
        ml_pred,
        regime_name=reg_name,
        vix=vix,
        news_sentiment=sentiment,
        context=ctx,
    )

    agentic_on = os.environ.get("AGENTIC_MODE", "true").lower() in ("1", "true", "yes")
    arch_meta: dict | None = None
    if agentic_on:
        arch_meta = run_agentic_decision(
            result,
            ml_pred,
            metrics,
            reg_name,
            vix,
            sentiment,
            float(df5["Close"].iloc[-1]),
            now=now,
        )
        if not arch_meta["gate_passed"]:
            result = {
                **result,
                "signal": "NO TRADE",
                "reason": f"{result.get('reason', '')} | Architect: {arch_meta['architect_reason']}",
            }
        else:
            result = {**result, "signal": arch_meta["signal"]}

    daily = risk_engine.get_daily_stats()["pnl"]
    trade = None
    if result["signal"] != "NO TRADE":
        trade = risk_engine.calculate_trade(
            signal=result["signal"],
            entry_price=float(df5["Close"].iloc[-1]),
            supertrend_sl=float(df5["supertrend"].iloc[-1]),
            regime_config=reg_cfg,
            ml_confidence=float(ml_pred.get("confidence", 0.0)),
            vix=vix,
            daily_pnl=daily,
        )

    sig_row = {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "signal": result["signal"],
        "regime": result["regime"],
        "score": result["score"],
        "ml_confidence": ml_pred.get("confidence", 0.0),
        "pcr": metrics.get("pcr"),
        "iv_pctile": metrics.get("iv_percentile"),
        "rules_vote": result["votes"]["rules"],
        "ml_vote": result["votes"]["ml"],
        "options_vote": result["votes"]["options"],
        "reason": result["reason"],
        "architect_composite": (arch_meta or {}).get("composite_confidence"),
        "architect_gate": (arch_meta or {}).get("gate_passed"),
        "architect_thesis": ((arch_meta or {}).get("llm") or {}).get("thesis", ""),
    }

    if trade is not None and notifier is not None:
        notifier.send_signal_alert(
            {**sig_row, "ml_confidence": ml_pred.get("confidence", 0.0)},
            trade,
            result["votes"],
            result["regime"],
        )
        log_signal_to_csv(sig_row, trade, Path(os.environ.get("SIGNAL_LOG", "signals_log.csv")))
        risk_engine.record_trade_open({**trade, "signal": result["signal"]})
        tracker.log_trade(
            {
                "timestamp": now.isoformat(),
                "signal": result["signal"],
                "regime": result["regime"],
                "entry": trade["entry"],
                "sl": trade["stop_loss"],
                "target": trade["target"],
                "exit_price": trade["entry"],
                "pnl_pct": 0.0,
                "win": 0,
                "score": result["score"],
                "ml_confidence": ml_pred.get("confidence", 0.0),
                "vix": vix,
                "hour": now.hour,
                "day_of_week": now.weekday(),
                "rsi_5m": float(df5["rsi"].iloc[-1]),
                "ema_ribbon_5m": float(df5["ema_ribbon_score"].iloc[-1]),
                "pcr": metrics.get("pcr"),
                "iv_percentile": metrics.get("iv_percentile"),
                "volume_ratio": float(df5["volume_ratio"].iloc[-1]),
                "rules_vote": result["votes"]["rules"],
                "ml_vote": result["votes"]["ml"],
                "options_vote": result["votes"]["options"],
            }
        )
    elif result["score"] >= 5 and notifier is not None:
        notifier.send_no_trade_alert(result["reason"], result["score"])


class _BackoffState:
    """Tracks consecutive failures for exponential backoff."""

    consecutive_errors: int = 0


def _safe_run_cycle(
    risk_engine: RiskEngine,
    tracker: PerformanceTracker,
    notifier: TelegramNotifier | None,
    ensemble: EnsembleStrategy,
    model_path: Path,
    *,
    skip_time_check: bool = False,
) -> None:
    """Run one cycle with logging; backoff after repeated failures."""
    try:
        run_cycle(
            risk_engine,
            tracker,
            notifier,
            ensemble,
            model_path,
            skip_time_check=skip_time_check,
        )
        _BackoffState.consecutive_errors = 0
    except Exception as e:
        _BackoffState.consecutive_errors += 1
        logger.error("run_cycle error: %s\n%s", e, traceback.format_exc())
        if _BackoffState.consecutive_errors >= 3:
            sleep_s = min(300, 2 ** _BackoffState.consecutive_errors)
            logger.warning("Backing off %s seconds after repeated errors", sleep_s)
            time.sleep(sleep_s)


def main() -> None:
    """Load configuration and run a continuous live polling loop (no APScheduler)."""
    load_dotenv()
    log_level = os.environ.get("LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    capital = float(os.environ.get("CAPITAL", "100000"))
    max_risk = float(os.environ.get("MAX_RISK_PCT", "0.02"))
    daily_loss = float(os.environ.get("DAILY_LOSS_LIMIT_PCT", "0.03"))
    max_trades = int(os.environ.get("MAX_TRADES_PER_DAY", "3"))
    model_path = Path(os.environ.get("MODEL_PATH", "model.joblib"))
    db_path = Path(os.environ.get("DB_PATH", "trades.db"))
    poll_sec = float(os.environ.get("POLL_INTERVAL_SEC", "15"))
    if poll_sec < 1:
        poll_sec = 1.0
    skip_session = os.environ.get("SKIP_SESSION_WINDOW", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    notifier = TelegramNotifier(token, chat_id) if token and chat_id else None

    risk_engine = RiskEngine(
        capital,
        max_risk_pct=max_risk,
        max_trades_per_day=max_trades,
        daily_loss_limit_pct=daily_loss,
    )
    tracker = PerformanceTracker(db_path)
    ensemble = EnsembleStrategy()

    if os.environ.get("ENABLE_WEEKLY_RETRAIN", "false").lower() in ("1", "true", "yes"):
        from performance_tracker import schedule_weekly_retrain

        schedule_weekly_retrain(tracker)
        logger.info("Weekly retrain job enabled (uses APScheduler inside performance_tracker).")

    if notifier:
        notifier.send_message(
            f"Agent started (live poll every {poll_sec:.0f}s). Capital: ₹{capital:,.2f}"
        )
    logger.info(
        "Live loop: polling every %.1f s, session window %s",
        poll_sec,
        "skipped" if skip_session else "09:20–14:30 IST",
    )

    try:
        while True:
            _safe_run_cycle(
                risk_engine,
                tracker,
                notifier,
                ensemble,
                model_path,
                skip_time_check=skip_session,
            )
            time.sleep(poll_sec)
    except KeyboardInterrupt:
        logger.info("Agent stopped by user")
        if notifier:
            notifier.send_message("Agent stopped (KeyboardInterrupt)")


if __name__ == "__main__":
    main()
