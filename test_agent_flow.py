"""
Exercise the trading pipeline without the 5-minute scheduler.

Modes
-----

1. **Synthetic (default)** — No network; builds fake OHLCV, runs indicators → regime →
   ensemble → agentic gate. Uses mock ML predictions (no ``model.joblib`` required).

2. **Live** — Same code path as ``main.run_cycle``: yfinance + NSE + optional LLM.
   Uses ``skip_time_check=True`` so you can run outside market hours.

Examples::

    cd trading_agent
    python test_agent_flow.py                 # synthetic, no API keys
    python test_agent_flow.py --live        # real data + .env (optional LLM)
    python test_agent_flow.py --live --no-notify

Environment (live / LLM): copy ``.env.example`` to ``.env`` and set keys as needed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytz

IST = pytz.timezone("Asia/Kolkata")


def _synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build enough bars for EMA-200 and indicators (synthetic uptrend)."""
    import indicators as ind

    rng = np.random.default_rng(42)
    n5 = 400
    idx5 = pd.date_range("2024-06-01", periods=n5, freq="5min", tz=IST)
    base = 24000 + np.cumsum(rng.normal(2, 8, size=n5))
    df5 = pd.DataFrame(
        {
            "Open": base,
            "High": base + rng.uniform(5, 25, n5),
            "Low": base - rng.uniform(5, 25, n5),
            "Close": base,
            "Volume": rng.integers(5000, 20000, size=n5),
        },
        index=idx5,
    )
    df15 = df5.resample("15min").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    df1h = df5.resample("1h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    df5 = ind.add_all_indicators(df5)
    df15 = ind.add_all_indicators(df15)
    df1h = ind.add_all_indicators(df1h)
    return df5, df15, df1h


def run_synthetic_flow() -> dict:
    """Deterministic pipeline test (no network)."""
    import regime as reg_mod
    from agentic_architect import run_agentic_decision
    from strategy import EnsembleStrategy

    df5, df15, df1h = _synthetic_frames()
    metrics = {
        "pcr": 1.25,
        "iv_percentile": 35.0,
        "oi_buildup_signal": "bullish",
        "spot_price": float(df5["Close"].iloc[-1]),
    }
    vix = 16.0
    reg_name = reg_mod.classify_regime(df1h, vix)
    ml_pred = {
        "signal": "CALL",
        "confidence": 0.88,
        "probabilities": {"CALL": 0.88, "PUT": 0.06, "NEUTRAL": 0.06},
    }
    sentiment = 0.15
    ctx = {"is_near_event": False, "is_expiry_day": False}
    ens = EnsembleStrategy()
    result = ens.evaluate(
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
    now = datetime.now(IST)
    arch = run_agentic_decision(
        result,
        ml_pred,
        metrics,
        reg_name,
        vix,
        sentiment,
        float(df5["Close"].iloc[-1]),
        now=now,
        min_confidence=float(os.environ.get("ARCHITECT_MIN_CONFIDENCE", "0.90")),
    )
    out = {
        "mode": "synthetic",
        "regime": reg_name,
        "ensemble": result,
        "architect": arch,
    }
    print(json.dumps(out, indent=2, default=str))
    return out


def run_live_flow(no_notify: bool) -> None:
    """Full ``main.run_cycle`` with real feeds."""
    from dotenv import load_dotenv

    load_dotenv()
    if no_notify:
        os.environ["TELEGRAM_BOT_TOKEN"] = ""
        os.environ["TELEGRAM_CHAT_ID"] = ""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # Import after env may be stripped
    import main as main_mod
    from performance_tracker import PerformanceTracker
    from risk import RiskEngine
    from strategy import EnsembleStrategy

    model_path = Path(os.environ.get("MODEL_PATH", "model.joblib"))
    db_path = Path(os.environ.get("DB_PATH", "trades_test.db"))
    capital = float(os.environ.get("CAPITAL", "100000"))

    risk_engine = RiskEngine(
        capital,
        max_risk_pct=float(os.environ.get("MAX_RISK_PCT", "0.02")),
        max_trades_per_day=int(os.environ.get("MAX_TRADES_PER_DAY", "3")),
        daily_loss_limit_pct=float(os.environ.get("DAILY_LOSS_LIMIT_PCT", "0.03")),
    )
    tracker = PerformanceTracker(db_path)
    ensemble = EnsembleStrategy()
    notifier = main_mod.TelegramNotifier(
        os.environ.get("TELEGRAM_BOT_TOKEN", ""),
        os.environ.get("TELEGRAM_CHAT_ID", ""),
    )
    if not os.environ.get("TELEGRAM_BOT_TOKEN"):
        notifier = None

    main_mod.run_cycle(
        risk_engine,
        tracker,
        notifier,
        ensemble,
        model_path,
        skip_time_check=True,
    )
    print("Live cycle finished (see logs above).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test trading agent pipeline")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run real yfinance + NSE path (needs network; uses .env)",
    )
    parser.add_argument(
        "--no-notify",
        action="store_true",
        help="Do not send Telegram (clears token env for this process)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    if args.live:
        run_live_flow(no_notify=args.no_notify)
    else:
        logging.basicConfig(level=logging.WARNING)
        run_synthetic_flow()


if __name__ == "__main__":
    main()
