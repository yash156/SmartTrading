"""
SQLite trade logging and weekly retrain orchestration.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytz
from apscheduler.schedulers.background import BackgroundScheduler

import backtest
import data_feed
import indicators
import ml_engine
from notifier import TelegramNotifier

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")

_SHARPE_STATE = Path(__file__).resolve().parent / ".model_sharpe.json"


def _connect(db_path: str | Path) -> sqlite3.Connection:
    return sqlite3.connect(str(db_path), check_same_thread=False)


class PerformanceTracker:
    """Persist trades and simple analytics for ML retraining."""

    def __init__(self, db_path: str | Path = "trades.db") -> None:
        """
        Args:
            db_path: SQLite file path.
        """
        self.db_path = Path(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        with _connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    signal TEXT,
                    regime TEXT,
                    entry REAL,
                    sl REAL,
                    target REAL,
                    exit_price REAL,
                    pnl_pct REAL,
                    win INTEGER,
                    score REAL,
                    ml_confidence REAL,
                    vix REAL,
                    hour INTEGER,
                    day_of_week INTEGER,
                    rsi_5m REAL,
                    ema_ribbon_5m REAL,
                    pcr REAL,
                    iv_percentile REAL,
                    volume_ratio REAL,
                    rules_vote TEXT,
                    ml_vote TEXT,
                    options_vote TEXT
                )
                """
            )
            conn.commit()

    def log_trade(self, trade_data: dict[str, Any]) -> None:
        """
        Insert a completed or simulated trade row.

        Args:
            trade_data: Column names matching table schema.
        """
        cols = [
            "timestamp",
            "signal",
            "regime",
            "entry",
            "sl",
            "target",
            "exit_price",
            "pnl_pct",
            "win",
            "score",
            "ml_confidence",
            "vix",
            "hour",
            "day_of_week",
            "rsi_5m",
            "ema_ribbon_5m",
            "pcr",
            "iv_percentile",
            "volume_ratio",
            "rules_vote",
            "ml_vote",
            "options_vote",
        ]
        row = [trade_data.get(c) for c in cols]
        with _connect(self.db_path) as conn:
            conn.execute(
                f"INSERT INTO trades ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
                row,
            )
            conn.commit()

    def get_recent_trades(self, days: int = 30) -> pd.DataFrame:
        """
        Args:
            days: Lookback window.

        Returns:
            Trades as DataFrame.
        """
        since = (datetime.now(IST) - timedelta(days=days)).isoformat()
        with _connect(self.db_path) as conn:
            return pd.read_sql(
                "SELECT * FROM trades WHERE timestamp >= ? ORDER BY id",
                conn,
                params=(since,),
            )

    def get_win_rate_by_regime(self) -> dict[str, float]:
        """
        Returns:
            Win rate per regime label.
        """
        df = self.get_recent_trades(days=3650)
        if df.empty:
            return {}
        out: dict[str, float] = {}
        for reg, g in df.groupby("regime"):
            if len(g) == 0:
                continue
            out[str(reg)] = float(g["win"].mean())
        return out

    def get_best_hours(self) -> dict[int, float]:
        """
        Returns:
            Hour-of-day to win rate mapping.
        """
        df = self.get_recent_trades(days=3650)
        if df.empty:
            return {}
        out: dict[int, float] = {}
        for h, g in df.groupby("hour"):
            out[int(h)] = float(g["win"].mean())
        return out

    def get_feature_importance_df(self, model_path: str | Path = "model.joblib") -> pd.DataFrame:
        """
        Args:
            model_path: Trained joblib bundle path.

        Returns:
            Feature importance DataFrame.
        """
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        bundle = joblib.load(path)
        model = bundle["model"]
        cols = bundle.get("feature_columns", [])
        imp = getattr(model, "feature_importances_", None)
        if imp is None:
            return pd.DataFrame()
        return pd.DataFrame({"feature": cols, "importance": imp}).sort_values(
            "importance", ascending=False
        )


def _read_sharpe() -> float | None:
    if not _SHARPE_STATE.exists():
        return None
    try:
        data = json.loads(_SHARPE_STATE.read_text(encoding="utf-8"))
        return float(data.get("sharpe"))
    except Exception:
        return None


def _write_sharpe(sharpe: float) -> None:
    _SHARPE_STATE.write_text(json.dumps({"sharpe": sharpe}), encoding="utf-8")


def schedule_weekly_retrain(tracker: PerformanceTracker) -> None:
    """
    Schedule APScheduler job: Sunday 23:00 IST retrain pipeline.

    Args:
        tracker: Shared ``PerformanceTracker`` instance.
    """

    def job() -> None:
        logger.info("Weekly retrain job started")
        df_hist = tracker.get_recent_trades(days=60)
        if len(df_hist) < 30:
            logger.info("Skipping retrain: insufficient trades (%s)", len(df_hist))
            return
        base = Path(__file__).resolve().parent
        candidate = base / "model_candidate.joblib"
        production = base / "model.joblib"
        try:
            ml_engine.run_training_pipeline(lookback_days=365, model_path=candidate)
        except Exception as e:
            logger.error("Training pipeline failed: %s", e)
            return
        data = data_feed.fetch_all_timeframes()
        if not all(k in data and data[k] is not None for k in ("5m", "15m", "1h")):
            logger.error("Backtest after retrain skipped: missing data")
            return
        df5 = indicators.add_all_indicators(data["5m"])
        df15 = indicators.add_all_indicators(data["15m"])
        df1h = indicators.add_all_indicators(data["1h"])
        end = df5.index[-1]
        start = end - pd.Timedelta(days=30)
        df5 = df5.loc[start:]
        df15 = df15.loc[start:]
        df1h = df1h.loc[start:]
        metrics = backtest.run_backtest(
            df5,
            df15,
            df1h,
            model_path=candidate,
        )
        new_sharpe = float(metrics.get("sharpe_ratio", 0.0))
        old_sharpe = _read_sharpe()
        if old_sharpe is None or new_sharpe > old_sharpe:
            try:
                candidate.replace(production)
            except Exception as e:
                logger.error("Could not promote candidate model: %s", e)
            _write_sharpe(new_sharpe)
            logger.info("Deployed new model. Sharpe=%.4f (prev=%s)", new_sharpe, old_sharpe)
        else:
            logger.info(
                "New model Sharpe %.4f not better than %.4f; skipping deploy",
                new_sharpe,
                old_sharpe,
            )
        token = __import__("os").environ.get("TELEGRAM_BOT_TOKEN", "")
        chat = __import__("os").environ.get("TELEGRAM_CHAT_ID", "")
        if token and chat:
            TelegramNotifier(token, chat).send_retrain_summary(
                {
                    "new_sharpe": new_sharpe,
                    "old_sharpe": old_sharpe,
                    "total_trades": metrics.get("total_trades"),
                }
            )

    sched = BackgroundScheduler(timezone=IST)
    sched.add_job(job, "cron", day_of_week="sun", hour=23, minute=0)
    sched.start()
    logger.info("Weekly retrain scheduled: Sunday 23:00 IST")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pt = PerformanceTracker(Path("trades.db"))
    pt.log_trade(
        {
            "timestamp": datetime.now(IST).isoformat(),
            "signal": "CALL",
            "regime": "TRENDING_UP",
            "entry": 21000,
            "sl": 20800,
            "target": 21400,
            "exit_price": 21300,
            "pnl_pct": 1.4,
            "win": 1,
            "score": 10,
            "ml_confidence": 0.7,
            "vix": 16,
            "hour": 10,
            "day_of_week": 0,
            "rsi_5m": 60,
            "ema_ribbon_5m": 1,
            "pcr": 1.1,
            "iv_percentile": 40,
            "volume_ratio": 1.2,
            "rules_vote": "CALL",
            "ml_vote": "CALL",
            "options_vote": "NO TRADE",
        }
    )
    print(pt.get_recent_trades())
