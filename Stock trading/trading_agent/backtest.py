"""
Walk-forward backtesting with ensemble strategy and performance metrics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytz

import indicators
import ml_engine
import regime
from strategy import EnsembleStrategy

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")


def _mock_options() -> dict[str, Any]:
    return {
        "pcr": 1.0,
        "iv_percentile": 45.0,
        "oi_buildup_signal": "neutral",
    }


def _slice_up_to(df: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    sub = df[df.index <= t]
    if sub.empty:
        return df.iloc[:0]
    return sub


def run_backtest(
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    capital: float = 100000,
    start_date: str | None = None,
    end_date: str | None = None,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Walk-forward backtest on the last 30% of samples (after 70% train window).

    Args:
        df_5m: Raw 5m OHLCV.
        df_15m: Raw 15m OHLCV.
        df_1h: Raw 1h OHLCV.
        capital: Starting capital for equity curve.
        start_date: Optional ISO date filter (inclusive).
        end_date: Optional ISO date filter (inclusive).
        model_path: Optional XGB model for ML vote; if missing, ML defaults to low confidence.

    Returns:
        Metrics dict including equity curve and trade statistics.
    """
    if df_5m is None or df_5m.empty:
        raise ValueError("df_5m empty")
    df5 = indicators.add_all_indicators(df_5m.sort_index())
    df15 = indicators.add_all_indicators(df_15m.sort_index())
    df1h = indicators.add_all_indicators(df_1h.sort_index())

    if start_date:
        df5 = df5.loc[start_date:]
        df15 = df15.loc[start_date:]
        df1h = df1h.loc[start_date:]
    if end_date:
        df5 = df5.loc[:end_date]
        df15 = df15.loc[:end_date]
        df1h = df1h.loc[:end_date]

    n = len(df5)
    train_end = int(n * 0.7)
    i0 = max(250, train_end)
    es = EnsembleStrategy()
    equity = [capital]
    trades: list[dict[str, Any]] = []
    position: dict[str, Any] | None = None

    for i in range(i0, n - 1):
        t = df5.index[i]
        s5 = _slice_up_to(df5, t)
        s15 = _slice_up_to(df15, t)
        s1h = _slice_up_to(df1h, t)
        if len(s5) < 50 or len(s15) < 20 or len(s1h) < 20:
            continue

        vix = 18.0
        try:
            reg = regime.classify_regime(s1h, vix)
        except Exception as e:
            logger.debug("Regime fallback: %s", e)
            reg = "SIDEWAYS"
        om = _mock_options()
        ml_pred = {"signal": "NO TRADE", "confidence": 0.4, "probabilities": {}}
        if model_path and Path(model_path).is_file():
            try:
                feats = ml_engine.build_features(s5, s15, s1h, om)
                ml_pred = ml_engine.predict_signal(feats.iloc[-1], model_path=model_path)
            except Exception as e:
                logger.debug("ML inference skipped bar %s: %s", i, e)

        res = es.evaluate(
            s5,
            s15,
            s1h,
            om,
            ml_pred,
            reg,
            vix,
            0.0,
            context={},
        )
        price = float(s5["Close"].iloc[-1])
        high = float(df5["High"].iloc[i + 1])
        low = float(df5["Low"].iloc[i + 1])

        if position is None and res["signal"] in ("CALL", "PUT"):
            sl_dist = abs(price - float(s5["supertrend"].iloc[-1])) / price * 1.0
            if sl_dist <= 0:
                continue
            if res["signal"] == "CALL":
                sl = price * (1 - sl_dist)
                tgt = price * (1 + 2 * sl_dist)
            else:
                sl = price * (1 + sl_dist)
                tgt = price * (1 - 2 * sl_dist)
            position = {
                "side": res["signal"],
                "entry": price,
                "sl": sl,
                "tgt": tgt,
                "entry_i": i,
                "regime": reg,
                "hour": pd.Timestamp(t).hour,
            }
            continue

        if position is not None:
            side = position["side"]
            exit_px = None
            if side == "CALL":
                if low <= position["sl"]:
                    exit_px = position["sl"]
                elif high >= position["tgt"]:
                    exit_px = position["tgt"]
            else:
                if high >= position["sl"]:
                    exit_px = position["sl"]
                elif low <= position["tgt"]:
                    exit_px = position["tgt"]
            if exit_px is not None:
                ret = (exit_px - position["entry"]) / position["entry"]
                if side == "PUT":
                    ret = -ret
                pnl = ret * capital * 0.01
                capital += pnl
                equity.append(capital)
                trades.append(
                    {
                        "ret": float(ret),
                        "win": ret > 0,
                        "regime": position["regime"],
                        "hour": position["hour"],
                    }
                )
                position = None

    wins = [t for t in trades if t["win"]]
    losses = [t for t in trades if not t["win"]]
    total_trades = len(trades)
    win_rate = len(wins) / total_trades if total_trades else 0.0
    avg_win = float(np.mean([t["ret"] for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t["ret"] for t in losses])) if losses else 0.0
    gross_win = sum(t["ret"] for t in wins) if wins else 0.0
    gross_loss = abs(sum(t["ret"] for t in losses)) if losses else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    rets = pd.Series([t["ret"] for t in trades]) if trades else pd.Series(dtype=float)
    sharpe = 0.0
    if len(rets) > 2 and rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(252 * 75))

    eq = pd.Series(equity)
    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max
    max_dd = float(dd.min() * 100) if len(eq) else 0.0

    by_reg: dict[str, list[bool]] = {}
    for t in trades:
        by_reg.setdefault(t["regime"], []).append(t["win"])
    trades_by_regime = {k: float(np.mean(v)) for k, v in by_reg.items()}

    by_h: dict[int, list[bool]] = {}
    for t in trades:
        by_h.setdefault(int(t["hour"]), []).append(t["win"])
    trades_by_hour = {k: float(np.mean(v)) for k, v in by_h.items()}

    return {
        "total_trades": total_trades,
        "win_rate": win_rate,
        "avg_win_pct": avg_win * 100,
        "avg_loss_pct": avg_loss * 100,
        "profit_factor": profit_factor,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_dd,
        "trades_by_regime": trades_by_regime,
        "trades_by_hour": trades_by_hour,
        "equity_curve": eq,
    }


def print_backtest_report(metrics: dict[str, Any]) -> None:
    """
    Pretty-print backtest metrics.

    Args:
        metrics: Output of ``run_backtest``.
    """
    print("========== BACKTEST REPORT ==========")
    print(f"Total trades     : {metrics['total_trades']}")
    print(f"Win rate         : {metrics['win_rate']:.2%}")
    print(f"Avg win %        : {metrics['avg_win_pct']:.3f}")
    print(f"Avg loss %       : {metrics['avg_loss_pct']:.3f}")
    print(f"Profit factor    : {metrics['profit_factor']:.2f}")
    print(f"Sharpe (approx)  : {metrics['sharpe_ratio']:.2f}")
    print(f"Max drawdown %   : {metrics['max_drawdown_pct']:.2f}")
    print("Trades by regime :", metrics["trades_by_regime"])
    print("Trades by hour   :", metrics["trades_by_hour"])
    print("=====================================")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    idx = pd.date_range("2023-01-01", periods=500, freq="5min", tz=IST)
    rng = np.random.default_rng(2)
    p = 21000 + rng.normal(0, 10, size=500).cumsum()
    df = pd.DataFrame(
        {
            "Open": p,
            "High": p + 15,
            "Low": p - 15,
            "Close": p,
            "Volume": rng.integers(1000, 10000, size=500),
        },
        index=idx,
    )
    df15 = df.resample("15min").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    df1h = df.resample("1h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    m = run_backtest(df, df15, df1h)
    print_backtest_report(m)
