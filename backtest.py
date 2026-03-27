"""
Walk-forward backtesting for the rule-based intraday option buying strategy.

Simulates live conditions bar-by-bar:
  - Calls strategy.evaluate() on every 5m bar with a lag-safe historical slice.
  - Mocks options metrics (PCR/OI) with realistic bullish/bearish variants since
    historical tick-level options data is not available via free APIs.
  - Measures outcome within a look-ahead window (default 24 bars = 2 hours).
  - Enforces a cooldown period to prevent signal stacking.
  - Reports win rate, expectancy, trade direction breakdown, and confidence stats.

No lookahead bias: each bar only sees data up to and including itself.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytz

import indicators
from strategy import RuleBasedStrategy, classify_regime

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")

# ── mock options helpers ────────────────────────────────────────────────────────

def _bull_options() -> dict[str, Any]:
    """Bullish options mock: high PCR, long buildup — used in BULL regime."""
    return {
        "pcr":               1.28,
        "iv_percentile":     40.0,
        "oi_buildup_signal": "bullish",
        "oi_pattern":        "long_buildup",
        "breadth_ratio":     0.72,
        "pct_change_day":    0.8,
        "source":            "mock",
    }


def _bear_options() -> dict[str, Any]:
    """Bearish options mock: low PCR, short buildup — used in BEAR regime."""
    return {
        "pcr":               0.74,
        "iv_percentile":     55.0,
        "oi_buildup_signal": "bearish",
        "oi_pattern":        "short_buildup",
        "breadth_ratio":     0.28,
        "pct_change_day":    -0.9,
        "source":            "mock",
    }


def _slice_up_to(df: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Return all rows with index ≤ t (lag-safe historical slice)."""
    sub = df[df.index <= t]
    return sub if not sub.empty else df.iloc[:0]


# ── main backtest engine ────────────────────────────────────────────────────────

def run_backtest(
    df_5m:       pd.DataFrame,
    df_15m:      pd.DataFrame,
    df_1h:       pd.DataFrame,
    capital:     float      = 100_000,
    start_date:  str | None = None,
    end_date:    str | None = None,
    cooldown:    int        = 12,    # bars to skip after any signal (12 × 5m = 1h)
    sl_r:        float      = 1.0,   # risk units for stop-loss
    target_r:    float      = 1.5,   # risk units for target
) -> dict[str, Any]:
    """
    Walk-forward backtest the rule-based strategy on historical 5m data.

    Args:
        df_5m:      Raw 5m OHLCV DataFrame.
        df_15m:     Raw 15m OHLCV DataFrame.
        df_1h:      Raw 1h OHLCV DataFrame.
        capital:    Notional starting capital for equity curve.
        start_date: Optional ISO date string to start backtest (e.g. "2025-01-01").
        end_date:   Optional ISO date string to end backtest.
        cooldown:   Bars to skip after a signal to prevent stacking.
        sl_r:       Stop-loss in risk units (default 1R).
        target_r:   Target in risk units (default 1.5R).

    Note:
        max_hold_bars and early_exit_trigger are taken from each signal's output,
        so the backtest faithfully mirrors the live strategy's holding rules.

    Returns:
        Dict with trade log, metrics, equity curve.
    """
    if df_5m is None or df_5m.empty:
        raise ValueError("df_5m is empty — cannot run backtest")

    # Apply all indicators
    df5  = indicators.add_all_indicators(df_5m.sort_index())
    df15 = indicators.add_all_indicators(df_15m.sort_index())
    df1h = indicators.add_all_indicators(df_1h.sort_index())

    if start_date:
        df5  = df5.loc[start_date:]
        df15 = df15.loc[start_date:]
        df1h = df1h.loc[start_date:]
    if end_date:
        df5  = df5.loc[:end_date]
        df15 = df15.loc[:end_date]
        df1h = df1h.loc[:end_date]

    n   = len(df5)
    strat = RuleBasedStrategy()

    trades:   list[dict[str, Any]] = []
    equity    = [capital]
    skip_until = 0     # bar index: skip signal until cooldown expires

    # Minimum warm-up bars (need EMA50 + rolling window + open bars skip)
    WARMUP = max(60, strat.open_bars_skip + 60)

    MAX_LOOKAHEAD = 25   # worst-case hold buffer so we never run off end of data
    for i in range(WARMUP, n - MAX_LOOKAHEAD):
        if i < skip_until:
            continue

        t    = df5.index[i]
        s5   = _slice_up_to(df5,  t)
        s15  = _slice_up_to(df15, t)
        s1h  = _slice_up_to(df1h, t)

        if len(s5) < WARMUP or len(s15) < 10 or len(s1h) < 5:
            continue

        # Determine regime to pick matching mock options
        regime = classify_regime(s1h)
        om     = _bull_options() if regime == "BULL" else _bear_options()

        now_dt = t.to_pydatetime()
        if not now_dt.tzinfo:
            now_dt = IST.localize(now_dt)

        vix = 16.0  # neutral VIX for backtest

        result = strat.evaluate(s5, s15, s1h, om, vix, now=now_dt)

        if result["signal"] == "NO TRADE":
            continue

        skip_until = i + cooldown  # enforce cooldown regardless of outcome

        direction  = "CALL" if "CALL" in result["signal"] else "PUT"
        entry      = result["entry"]
        sl         = result["sl"]
        target     = result["target"]
        confidence = result["confidence"]
        mom_score  = result.get("momentum_score", 0)
        entry_type = result.get("entry_type", "unknown")
        pos_mult   = result.get("position_size_multiplier", 1.0)
        # max holding time and early exit come directly from the signal
        max_hold   = result.get("max_hold_bars", 15)
        early_trig = result.get("early_exit_trigger", {})
        early_bars = early_trig.get("after_bars",   6)
        early_r    = early_trig.get("min_profit_r", 0.5)

        sl_dist = abs(entry - sl)
        if sl_dist == 0:
            continue

        # ── evaluate outcome in look-ahead window ─────────────────────────────
        # Rules (in priority order, checked bar-by-bar):
        #   1. SL hit           → LOSS
        #   2. Target hit       → WIN
        #   3. Early exit check → at bar ``early_bars``, if profit < early_r → EARLY_EXIT
        #   4. max_hold_bars    → TIMEOUT

        outcome   = "TIMEOUT"
        exit_bar  = min(i + max_hold, n - 1)
        exit_price = float(df5["Close"].iloc[exit_bar])

        for j in range(i + 1, min(i + max_hold + 1, n)):
            bar_high = float(df5["High"].iloc[j])
            bar_low  = float(df5["Low"].iloc[j])
            bars_in  = j - i

            if direction == "CALL":
                if bar_low  <= sl:     outcome = "LOSS";       exit_bar = j; exit_price = sl;     break
                if bar_high >= target: outcome = "WIN";        exit_bar = j; exit_price = target;  break
            else:
                if bar_high >= sl:     outcome = "LOSS";       exit_bar = j; exit_price = sl;     break
                if bar_low  <= target: outcome = "WIN";        exit_bar = j; exit_price = target;  break

            # Early exit check: at exactly early_bars mark
            if bars_in == early_bars:
                cur_close = float(df5["Close"].iloc[j])
                if direction == "CALL":
                    cur_r = (cur_close - entry) / sl_dist
                else:
                    cur_r = (entry - cur_close) / sl_dist
                if cur_r < early_r:
                    outcome    = "EARLY_EXIT"
                    exit_bar   = j
                    exit_price = cur_close
                    break

        # ── pnl in R units ────────────────────────────────────────────────────
        if outcome == "WIN":
            pnl_r = +target_r
        elif outcome == "LOSS":
            pnl_r = -sl_r
        else:
            # EARLY_EXIT or TIMEOUT: mark-to-market at exit close
            if direction == "CALL":
                pnl_r = (exit_price - entry) / sl_dist
            else:
                pnl_r = (entry - exit_price) / sl_dist
            pnl_r = float(np.clip(pnl_r, -sl_r, target_r))

        # position sizing: reduced_size trades risk only pos_mult × normal
        trade_pnl = pnl_r * (capital * 0.01) * pos_mult
        capital  += trade_pnl
        equity.append(capital)

        trades.append({
            "bar_i":      i,
            "timestamp":  str(t),
            "dir":        direction,
            "regime":     regime,
            "entry":      entry,
            "sl":         sl,
            "target":     target,
            "outcome":    outcome,
            "pnl_r":      round(pnl_r, 3),
            "adj_pnl_r":  round(pnl_r * pos_mult, 3),   # position-size adjusted
            "confidence": confidence,
            "mom_score":  mom_score,
            "entry_type": entry_type,
            "pos_mult":   pos_mult,
            "bucket":     "≥0.8" if confidence >= 0.8 else "0.6-0.8" if confidence >= 0.6 else "<0.6",
        })

    return _compute_metrics(trades, equity, cooldown)


def _compute_metrics(
    trades:   list[dict[str, Any]],
    equity:   list[float],
    cooldown: int,
) -> dict[str, Any]:
    if not trades:
        return {"total": 0, "note": "No signals generated"}

    df = pd.DataFrame(trades)
    total       = len(df)
    wins        = (df["outcome"] == "WIN").sum()
    losses      = (df["outcome"] == "LOSS").sum()
    early_exits = (df["outcome"] == "EARLY_EXIT").sum()
    timeouts    = (df["outcome"] == "TIMEOUT").sum()
    win_rate    = wins / total

    avg_r    = df["pnl_r"].mean()
    avg_adj  = df["adj_pnl_r"].mean()   # position-size adjusted expectancy
    win_r    = df.loc[df["outcome"] == "WIN",  "pnl_r"].mean() if wins   else 0.0
    loss_r   = df.loc[df["outcome"] == "LOSS", "pnl_r"].mean() if losses else 0.0
    early_r  = df.loc[df["outcome"] == "EARLY_EXIT", "pnl_r"].mean() if early_exits else 0.0

    eq_s   = pd.Series(equity)
    roll   = eq_s.cummax()
    max_dd = float(((eq_s - roll) / roll).min() * 100)

    by_dir    = df.groupby("dir")["outcome"].value_counts().unstack(fill_value=0)
    by_conf   = df.groupby("bucket")["outcome"].value_counts().unstack(fill_value=0)
    by_conf["win_rate%"] = (by_conf.get("WIN", 0) /
                            by_conf.sum(axis=1) * 100).round(1)
    by_regime = df.groupby("regime")["outcome"].value_counts().unstack(fill_value=0)
    by_mom    = df.groupby("mom_score")["outcome"].value_counts().unstack(fill_value=0)
    by_type   = df.groupby("entry_type")["outcome"].value_counts().unstack(fill_value=0)

    return {
        "total":           total,
        "wins":            int(wins),
        "losses":          int(losses),
        "early_exits":     int(early_exits),
        "timeouts":        int(timeouts),
        "win_rate":        round(win_rate, 4),
        "avg_r":           round(float(avg_r),   3),
        "avg_adj_r":       round(float(avg_adj),  3),
        "avg_win_r":       round(float(win_r),    3),
        "avg_loss_r":      round(float(loss_r),   3),
        "avg_early_r":     round(float(early_r),  3),
        "expectancy_r":    round(float(avg_r),    3),
        "max_drawdown_pct":round(max_dd, 2),
        "by_direction":    by_dir,
        "by_confidence":   by_conf,
        "by_regime":       by_regime,
        "by_momentum":     by_mom,
        "by_entry_type":   by_type,
        "cooldown_bars":   cooldown,
        "equity_curve":    eq_s,
        "trade_log":       df,
    }


def print_backtest_report(m: dict[str, Any]) -> None:
    """Pretty-print backtest metrics to stdout."""
    cd  = m.get("cooldown_bars", "?")
    sep = "-" * 60
    print(f"\n{sep}")
    print(f"  BACKTEST  {m['total']} signals | adaptive hold | cooldown {cd} bars")
    print(sep)
    print(f"  Total signals  : {m['total']}")
    print(f"    WIN  (target): {m['wins']}  ({m['win_rate']:.1%})")
    print(f"    LOSS (SL hit): {m['losses']}")
    print(f"    EARLY EXIT   : {m['early_exits']}  (avg {m['avg_early_r']:+.2f}R)")
    print(f"    TIMEOUT      : {m['timeouts']}")
    print(f"  Win rate        : {m['win_rate']:.1%}")
    print(f"  Avg R/trade     : {m['avg_r']:+.3f}R  (pos-adj: {m['avg_adj_r']:+.3f}R)")
    print(f"  Avg win  R      : {m['avg_win_r']:+.3f}R")
    print(f"  Avg loss R      : {m['avg_loss_r']:+.3f}R")
    print(f"  Max drawdown    : {m['max_drawdown_pct']:.2f}%")
    print()
    print("  By direction:")
    print(m["by_direction"].to_string(index=True))
    print()
    print("  By regime:")
    print(m["by_regime"].to_string(index=True))
    print()
    print("  By entry type:")
    print(m["by_entry_type"].to_string(index=True))
    print()
    print("  By confidence bucket:")
    print(m["by_confidence"].to_string(index=True))
    print()
    print("  By momentum score:")
    print(m["by_momentum"].to_string(index=True))
    print(sep)


# ── standalone runner ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import data_feed

    logging.basicConfig(
        level=logging.WARNING,   # suppress per-bar INFO spam during backtest
        format="%(levelname)s %(name)s: %(message)s",
    )

    print("Fetching historical data for backtest …")
    data = data_feed.fetch_all()
    df5  = data.get("5m")
    df15 = data.get("15m")
    df1h = data.get("1h")

    if df5 is None or df5.empty:
        print("ERROR: Could not fetch 5m data. Check data_feed.py.")
        raise SystemExit(1)

    print(f"  5m  bars : {len(df5)}")
    print(f"  15m bars : {len(df15)}")
    print(f"  1h  bars : {len(df1h)}")

    metrics = run_backtest(df5, df15, df1h)
    print_backtest_report(metrics)
