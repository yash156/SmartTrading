"""
High-probability intraday option buying strategy — pure rule-based, no ML, no LLM.

Gate order:
  0. Data validity
  1. Session gates      — time window (no trades before 09:30), open-bar skip, VIX cap
  2. Market regime      — 1h EMA20/50 + daily trend → BULL / BEAR / SIDEWAYS
                          BULL  → only BUY CALL
                          BEAR  → only BUY PUT
                          SIDEWAYS → NO TRADE
  3. Volatility gates   — ATR sideways filter + VWAP proximity
  4. 5m trend           — EMA20/50 + Supertrend must match regime direction
  5. Breakout           — Close breaks BOTH prev_high AND rolling_high (CALL)
                          or BOTH prev_low  AND rolling_low  (PUT)
  6. Momentum scoring   — 4 factors, threshold depends on score:
                          score ≥ 3 → full position (1.0×)
                          score == 4 → must also be a FRESH breakout (not already extended)
                          score == 2 → allowed only with 0.5× position in BULL/BEAR regime
  7. Extended-entry guard — candle must not have moved > extended_entry_mult × ATR from open
  8. Options sentiment  — PCR + OI pattern must align with direction
  9. MTF alignment      — 15m and 1h EMA ribbons must agree

Output keys:
  signal, entry, sl, target, confidence,
  regime, momentum_score, entry_type, position_size_multiplier,
  max_hold_bars, early_exit_trigger, reason

early_exit_trigger: {"after_bars": N, "min_profit_r": R}
  → if time_in_trade > N bars AND unrealised profit < R × risk → exit early.
  → prevents capital being stuck in stagnant trades.

max_hold_bars: absolute maximum bars to hold (live loop and backtest both enforce this).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import pytz

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")


# ── helpers ────────────────────────────────────────────────────────────────────

def _f(s: pd.Series | None, default: float = float("nan")) -> float:
    if s is None or (isinstance(s, pd.Series) and s.empty):
        return default
    v = s.dropna() if isinstance(s, pd.Series) else s
    try:
        return float(v.iloc[-1]) if len(v) > 0 else default
    except Exception:
        return default


def _i(s: pd.Series | None, default: int = 0) -> int:
    v = _f(s, float(default))
    return int(v) if v == v else default


def _no_trade(reason: str, entry: float = 0.0, regime: str = "UNKNOWN") -> dict[str, Any]:
    return {
        "signal":                  "NO TRADE",
        "entry":                   round(entry, 2),
        "sl":                      0.0,
        "target":                  0.0,
        "confidence":              0.0,
        "regime":                  regime,
        "momentum_score":          0,
        "entry_type":              "none",
        "position_size_multiplier": 0.0,
        "max_hold_bars":           0,
        "early_exit_trigger":      {"after_bars": 0, "min_profit_r": 0.0},
        "reason":                  reason,
    }


def _is_midday(now: datetime) -> bool:
    ts = now if now.tzinfo else IST.localize(now)
    ts = ts.astimezone(IST)
    hm = ts.hour * 60 + ts.minute
    return 12 * 60 + 30 <= hm <= 14 * 60 + 30


def _is_extended_entry(close: float, open_: float, atr: float, mult: float) -> bool:
    """
    True if the current candle has already moved more than ``mult × ATR`` from
    its open — signalling a late, over-extended entry where risk/reward is poor.
    """
    if atr <= 0:
        return False
    return abs(close - open_) > atr * mult


def _is_fresh_breakout(
    close: float,
    breakout_level: float,
    atr: float,
    direction: str,
    freshness_mult: float = 0.5,
) -> bool:
    """
    True if price has NOT run too far past the breakout level yet.

    A fresh breakout means close is within ``freshness_mult × ATR`` of the
    level — the move is just starting.  An extended score-4 signal where price
    is already well past the level is more likely to be a late entry.

    Args:
        close:           Current bar close.
        breakout_level:  The rolling_high (CALL) or rolling_low (PUT) that was broken.
        atr:             Current ATR for normalisation.
        direction:       "CALL" or "PUT".
        freshness_mult:  Distance allowed above/below breakout level (default 0.5×ATR).
    """
    if atr <= 0 or np.isnan(breakout_level):
        return True  # cannot determine → allow
    if direction == "CALL":
        return (close - breakout_level) <= atr * freshness_mult
    else:
        return (breakout_level - close) <= atr * freshness_mult


# ── market regime (module-level — usable by backtest scripts too) ──────────────

def classify_regime(df_1h: pd.DataFrame) -> str:
    """
    Classify market regime as BULL / BEAR / SIDEWAYS / UNKNOWN.

    Primary  : 1h EMA20 vs EMA50 with ≥0.1% separation buffer.
    Secondary: Daily EMA20/50 derived by resampling the same 1h series.
    Both must agree → BULL or BEAR; any conflict → SIDEWAYS.
    """
    if df_1h is None or df_1h.empty:
        return "UNKNOWN"

    ema20_1h = _f(df_1h.get("ema_20", pd.Series(dtype=float)))
    ema50_1h = _f(df_1h.get("ema_50", pd.Series(dtype=float)))

    if np.isnan(ema20_1h) or np.isnan(ema50_1h) or ema50_1h == 0:
        return "UNKNOWN"

    separation_pct = abs(ema20_1h - ema50_1h) / ema50_1h * 100.0
    if separation_pct < 0.1:
        return "SIDEWAYS"

    regime_1h = "BULL" if ema20_1h > ema50_1h else "BEAR"

    try:
        close_series = df_1h["Close"]
        if close_series.index.tzinfo is None:
            close_series = close_series.copy()
            close_series.index = close_series.index.tz_localize("UTC")
        df_daily = close_series.resample("D").last().dropna()
        if len(df_daily) < 5:
            regime_daily = regime_1h
        else:
            daily_ema20  = float(df_daily.ewm(span=20, adjust=False).mean().iloc[-1])
            daily_ema50  = float(df_daily.ewm(span=50, adjust=False).mean().iloc[-1])
            regime_daily = "BULL" if daily_ema20 > daily_ema50 else "BEAR"
    except Exception:
        regime_daily = regime_1h

    if regime_1h == regime_daily:
        return regime_1h
    return "SIDEWAYS"


# ── momentum scoring (module-level — usable by backtest scripts too) ───────────

def score_momentum(
    direction:       str,
    close:           float,
    prev_high:       float,
    prev_low:        float,
    rolling_high:    float,
    rolling_low:     float,
    candle_body_pct: float,
    range_exp:       float,
    vol_ratio:       float,
    pcr:             float,
    pcr_available:   bool,
    regime:          str,
) -> tuple[int, list[str]]:
    """
    Score trade momentum quality 0–4.  Strategy gate needs ≥ ``momentum_score_min``.

    Factor 1 — Dual breakout   : both prev and rolling level cleared
    Factor 2 — Strong body     : |Close−Open| / (High−Low) > 60%
    Factor 3 — Volume/range    : vol_ratio ≥ 1.5× OR range_exp ≥ 1.5×
    Factor 4 — PCR extreme     : PCR > 1.2 (CALL) or < 0.8 (PUT);
                                  fallback = regime + range proxy when unavailable
    """
    score   = 0
    factors: list[str] = []

    ph_ok = not np.isnan(prev_high)    and close > prev_high
    rh_ok = not np.isnan(rolling_high) and close > rolling_high
    pl_ok = not np.isnan(prev_low)     and close < prev_low
    rl_ok = not np.isnan(rolling_low)  and close < rolling_low

    if direction == "CALL" and ph_ok and rh_ok:
        score += 1; factors.append(f"dual_breakout_rH={rolling_high:.0f}")
    elif direction == "PUT" and pl_ok and rl_ok:
        score += 1; factors.append(f"dual_breakdown_rL={rolling_low:.0f}")

    if not np.isnan(candle_body_pct) and candle_body_pct > 0.60:
        score += 1; factors.append(f"strong_body_{candle_body_pct:.0%}")

    if vol_ratio >= 1.5:
        score += 1; factors.append(f"vol_spike_{vol_ratio:.1f}x")
    elif range_exp >= 1.5:
        score += 1; factors.append(f"range_exp_{range_exp:.1f}x")

    if pcr_available:
        if direction == "CALL" and pcr > 1.2:
            score += 1; factors.append(f"pcr_bull={pcr:.2f}")
        elif direction == "PUT" and pcr < 0.8:
            score += 1; factors.append(f"pcr_bear={pcr:.2f}")
    else:
        regime_ok = (direction == "CALL" and regime == "BULL") or \
                    (direction == "PUT"  and regime == "BEAR")
        if regime_ok and range_exp >= 1.3:
            score += 1; factors.append("pcr_fallback:regime+range")

    return score, factors


# ── main strategy class ────────────────────────────────────────────────────────

class RuleBasedStrategy:
    """
    Intraday NIFTY options buyer — BUY CALL / BUY PUT / NO TRADE.

    Score-based entry tiering:
      score == 4, fresh breakout → full position (1.0×), 75-min max hold
      score == 3                 → full position (1.0×), 75-min max hold
      score == 2, strong regime  → half position  (0.5×), 60-min max hold
      score < 2 or score == 4 extended → NO TRADE
    """

    def __init__(
        self,
        # volatility / filter params
        atr_sideways_ratio:   float = 0.75,
        vwap_band_pct:        float = 0.15,
        pcr_neutral_lo:       float = 0.9,
        pcr_neutral_hi:       float = 1.1,
        range_expansion_min:  float = 1.3,
        volume_spike_min:     float = 1.5,
        # risk params
        rr_ratio:             float = 1.5,
        sl_atr_multiplier:    float = 1.5,
        # session params
        open_bars_skip:       int   = 6,      # skip first 30 min (09:15–09:45)
        # momentum scoring
        momentum_score_min:   int   = 3,      # minimum for full-size trade
        allow_score2_reduced: bool  = True,   # allow score==2 at 0.5× position
        extended_entry_mult:  float = 1.5,    # skip if candle > this × ATR from open
        freshness_mult:       float = 0.5,    # score==4 must be within this × ATR of breakout
        # holding time
        max_hold_bars:        int   = 15,     # 75 min (15 × 5m bars)
        max_hold_bars_half:   int   = 12,     # 60 min for reduced-size trades
        # early exit
        early_exit_after_bars:  int   = 6,   # check profit after 30 min (6 bars)
        early_exit_min_profit_r: float = 0.2, # if profit < this R at check → exit
    ) -> None:
        self.atr_sideways_ratio      = atr_sideways_ratio
        self.vwap_band_pct           = vwap_band_pct
        self.pcr_neutral_lo          = pcr_neutral_lo
        self.pcr_neutral_hi          = pcr_neutral_hi
        self.range_expansion_min     = range_expansion_min
        self.volume_spike_min        = volume_spike_min
        self.rr_ratio                = rr_ratio
        self.sl_atr_multiplier       = sl_atr_multiplier
        self.open_bars_skip          = open_bars_skip
        self.momentum_score_min      = momentum_score_min
        self.allow_score2_reduced    = allow_score2_reduced
        self.extended_entry_mult     = extended_entry_mult
        self.freshness_mult          = freshness_mult
        self.max_hold_bars           = max_hold_bars
        self.max_hold_bars_half      = max_hold_bars_half
        self.early_exit_after_bars   = early_exit_after_bars
        self.early_exit_min_profit_r = early_exit_min_profit_r

    # ── public entry point ─────────────────────────────────────────────────────

    def evaluate(
        self,
        df_5m:           pd.DataFrame,
        df_15m:          pd.DataFrame,
        df_1h:           pd.DataFrame,
        options_metrics: dict[str, Any],
        vix:             float,
        now:             datetime | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate current bar and return a structured trade signal.

        Returns:
            Dict with keys:
              signal, entry, sl, target, confidence, regime, momentum_score,
              entry_type, position_size_multiplier, max_hold_bars,
              early_exit_trigger, reason.
        """
        if df_5m is None or df_5m.empty:
            return _no_trade("No 5m data")

        now = now or datetime.now(IST)
        om  = options_metrics or {}

        def _col(name: str) -> pd.Series:
            return df_5m.get(name, pd.Series(dtype=float))

        close    = _f(df_5m["Close"])
        open_    = _f(df_5m["Open"])
        ema_20   = _f(_col("ema_20"))
        ema_50   = _f(_col("ema_50"))
        st_dir   = _i(df_5m.get("supertrend_direction"))
        st_line  = _f(_col("supertrend"))
        prev_h   = _f(_col("prev_high"))
        prev_l   = _f(_col("prev_low"))
        roll_h   = _f(_col("rolling_high"))
        roll_l   = _f(_col("rolling_low"))
        body_pct = _f(_col("candle_body_pct"))
        atr      = _f(_col("atr"))
        range_exp= _f(_col("range_expansion"), default=1.0)
        vol_ratio= _f(_col("volume_ratio"),    default=1.0)
        vwap     = _f(_col("vwap"))

        rib_15   = _i(df_15m.get("ema_ribbon_score") if df_15m is not None else None)
        rib_1h   = _i(df_1h.get("ema_ribbon_score")  if df_1h  is not None else None)

        pcr           = float(om.get("pcr", 1.0))
        oi_signal     = str(om.get("oi_buildup_signal", "neutral"))
        oi_pattern    = str(om.get("oi_pattern", "unknown"))
        pcr_available = bool(om)

        atr_series  = df_5m["atr"].rolling(20, min_periods=5).mean().dropna()
        avg_atr_val = float(atr_series.iloc[-1]) if len(atr_series) > 0 else atr

        # ── GATE 1: Session validity ───────────────────────────────────────────

        if _is_midday(now):
            return _no_trade("Midday zone 12:30–14:30 IST", close)

        ts = now.astimezone(IST) if now.tzinfo else IST.localize(now)
        mins_since_open = ts.hour * 60 + ts.minute - (9 * 60 + 15)
        if 0 <= mins_since_open < self.open_bars_skip * 5:
            return _no_trade(
                f"First {self.open_bars_skip} bars ({self.open_bars_skip*5} min) — "
                "gap noise, skip", close
            )

        if vix > 25:
            return _no_trade(f"VIX {vix:.1f} > 25 — premiums distorted", close)

        # ── GATE 2: Market regime ──────────────────────────────────────────────

        regime = classify_regime(df_1h) if df_1h is not None and not df_1h.empty else "UNKNOWN"

        if regime == "SIDEWAYS":
            return _no_trade("1h/daily EMAs conflicting — no regime bias", close, regime)
        if regime == "UNKNOWN":
            return _no_trade("Insufficient 1h data for regime", close, regime)

        # ── GATE 3: Volatility gates ───────────────────────────────────────────

        if atr < avg_atr_val * self.atr_sideways_ratio:
            return _no_trade(
                f"Low ATR ({atr:.1f} < {avg_atr_val * self.atr_sideways_ratio:.1f}) — sideways",
                close, regime
            )

        if vwap > 0:
            vwap_dist = abs(close - vwap) / vwap * 100.0
            if vwap_dist < self.vwap_band_pct:
                return _no_trade(
                    f"Price {vwap_dist:.2f}% from VWAP — chop zone", close, regime
                )

        # ── GATE 4: 5m trend (must match regime) ──────────────────────────────

        bullish_trend = (
            not np.isnan(ema_20) and not np.isnan(ema_50)
            and close > ema_20 > ema_50 and st_dir == 1
        )
        bearish_trend = (
            not np.isnan(ema_20) and not np.isnan(ema_50)
            and close < ema_20 < ema_50 and st_dir == -1
        )

        call_allowed = regime == "BULL" and bullish_trend
        put_allowed  = regime == "BEAR" and bearish_trend

        if not call_allowed and not put_allowed:
            tag = f"EMA20={ema_20:.0f} EMA50={ema_50:.0f} ST={'↑' if st_dir==1 else '↓'}"
            return _no_trade(f"Regime {regime} — 5m trend not aligned ({tag})", close, regime)

        direction = "CALL" if call_allowed else "PUT"

        # ── GATE 5: Breakout confirmation ──────────────────────────────────────

        if direction == "CALL":
            ph_break = not np.isnan(prev_h)  and close > prev_h
            rh_break = np.isnan(roll_h) or close > roll_h
            if not (ph_break and rh_break):
                return _no_trade(
                    f"No CALL breakout: close={close:.0f} prev_h={prev_h:.0f} roll_h={roll_h:.0f}",
                    close, regime
                )
        else:
            pl_break = not np.isnan(prev_l)  and close < prev_l
            rl_break = np.isnan(roll_l) or close < roll_l
            if not (pl_break and rl_break):
                return _no_trade(
                    f"No PUT breakdown: close={close:.0f} prev_l={prev_l:.0f} roll_l={roll_l:.0f}",
                    close, regime
                )

        # ── GATE 6: Momentum scoring with tiered entry ─────────────────────────

        m_score, m_factors = score_momentum(
            direction        = direction,
            close            = close,
            prev_high        = prev_h,
            prev_low         = prev_l,
            rolling_high     = roll_h,
            rolling_low      = roll_l,
            candle_body_pct  = body_pct,
            range_exp        = range_exp,
            vol_ratio        = vol_ratio,
            pcr              = pcr,
            pcr_available    = pcr_available,
            regime           = regime,
        )

        entry_type   = "none"
        pos_mult     = 0.0
        hold_bars    = self.max_hold_bars

        if m_score >= self.momentum_score_min:
            # Score ≥ 3 — full position
            pos_mult = 1.0

            if m_score == 4:
                # High score but must be a FRESH breakout — not an over-extended chase
                level = roll_h if direction == "CALL" else roll_l
                if not _is_fresh_breakout(close, level, atr, direction, self.freshness_mult):
                    return _no_trade(
                        f"Score=4 but entry extended > {self.freshness_mult}×ATR past breakout "
                        f"(close={close:.0f}, level={level:.0f}, atr={atr:.1f})",
                        close, regime
                    )
                entry_type = "fresh_breakout"
            else:
                entry_type = "confirmed_breakout"

        elif m_score == 2 and self.allow_score2_reduced and regime in ("BULL", "BEAR"):
            # Score == 2 with strong regime — reduced position, shorter hold
            pos_mult   = 0.5
            hold_bars  = self.max_hold_bars_half
            entry_type = "reduced_size"
            logger.info(
                "Score=2 reduced-size trade | regime=%s dir=%s factors=%s",
                regime, direction, m_factors
            )

        else:
            return _no_trade(
                f"Momentum score {m_score}/{self.momentum_score_min} — "
                f"factors: {', '.join(m_factors) or 'none'}",
                close, regime
            )

        # ── GATE 7: Extended-entry guard ───────────────────────────────────────
        # Block entries where the candle body has already moved too far from its
        # open — these are late entries with poor risk/reward.

        if not np.isnan(open_) and _is_extended_entry(close, open_, atr, self.extended_entry_mult):
            candle_move = abs(close - open_)
            return _no_trade(
                f"Extended entry — candle moved {candle_move:.0f} pts "
                f"({candle_move/atr:.1f}×ATR > {self.extended_entry_mult}×)",
                close, regime
            )

        # ── GATE 8: Options sentiment ──────────────────────────────────────────

        if pcr_available:
            if self.pcr_neutral_lo <= pcr <= self.pcr_neutral_hi:
                return _no_trade(
                    f"PCR neutral ({pcr:.2f}) — options undecided", close, regime
                )
            bullish_options = (
                pcr > self.pcr_neutral_hi
                or oi_signal  == "bullish"
                or oi_pattern in ("short_covering", "long_buildup")
            )
            bearish_options = (
                pcr < self.pcr_neutral_lo
                or oi_signal  == "bearish"
                or oi_pattern in ("long_unwinding", "short_buildup")
            )
            if direction == "CALL" and not bullish_options:
                return _no_trade(
                    f"CALL not confirmed by options (PCR={pcr:.2f} OI={oi_signal})",
                    close, regime
                )
            if direction == "PUT" and not bearish_options:
                return _no_trade(
                    f"PUT not confirmed by options (PCR={pcr:.2f} OI={oi_signal})",
                    close, regime
                )

        # ── GATE 9: MTF alignment ──────────────────────────────────────────────

        if direction == "CALL" and not (rib_15 >= 0 and rib_1h >= 0):
            return _no_trade(
                f"CALL — 15m/1h ribbon not aligned (rib_15={rib_15}, rib_1h={rib_1h})",
                close, regime
            )
        if direction == "PUT" and not (rib_15 <= 0 and rib_1h <= 0):
            return _no_trade(
                f"PUT — 15m/1h ribbon not aligned (rib_15={rib_15}, rib_1h={rib_1h})",
                close, regime
            )

        # ── PASSED all gates — compute trade levels ────────────────────────────

        sl_from_st = abs(close - st_line)
        sl_dist    = max(sl_from_st, atr * self.sl_atr_multiplier)

        if direction == "CALL":
            entry  = close
            sl     = entry - sl_dist
            target = entry + sl_dist * self.rr_ratio
        else:
            entry  = close
            sl     = entry + sl_dist
            target = entry - sl_dist * self.rr_ratio

        confidence = self._score_confidence(
            direction, pcr, oi_signal, oi_pattern,
            rib_15, rib_1h, range_exp, vix,
            m_score, body_pct, regime, entry_type,
        )

        lvl_label = "prev_h" if direction == "CALL" else "prev_l"
        lvl_val   = prev_h   if direction == "CALL" else prev_l
        reason = (
            f"{'↑' if direction=='CALL' else '↓'} {direction} | "
            f"Regime={regime} | "
            f"EMA20={ema_20:.0f} EMA50={ema_50:.0f} ST={'↑' if st_dir==1 else '↓'} | "
            f"Break {lvl_label}={lvl_val:.0f} roll={'%.0f'%(roll_h if direction=='CALL' else roll_l)} | "
            f"MomScore={m_score}/4 [{', '.join(m_factors)}] | "
            f"Type={entry_type} Pos={pos_mult:.1f}× | "
            f"PCR={pcr:.2f} OI={oi_signal} ({oi_pattern})"
        )

        logger.info(
            "SIGNAL %s | regime=%s | entry=%.0f sl=%.0f target=%.0f "
            "conf=%.2f mom=%d/4 type=%s pos=%.1fx | %s",
            direction, regime, entry, sl, target,
            confidence, m_score, entry_type, pos_mult, reason,
        )

        return {
            "signal":                  f"BUY {direction}",
            "entry":                   round(entry,      2),
            "sl":                      round(sl,         2),
            "target":                  round(target,     2),
            "confidence":              round(confidence, 3),
            "regime":                  regime,
            "momentum_score":          m_score,
            "entry_type":              entry_type,
            "position_size_multiplier": pos_mult,
            "max_hold_bars":           hold_bars,
            "early_exit_trigger": {
                "after_bars":    self.early_exit_after_bars,
                "min_profit_r":  self.early_exit_min_profit_r,
            },
            "reason": reason,
        }

    # ── confidence scoring ─────────────────────────────────────────────────────

    def _score_confidence(
        self,
        direction:  str,
        pcr:        float,
        oi_signal:  str,
        oi_pattern: str,
        rib_15:     int,
        rib_1h:     int,
        range_exp:  float,
        vix:        float,
        m_score:    int,
        body_pct:   float,
        regime:     str,
        entry_type: str,
    ) -> float:
        """
        Build a 0–1 confidence score from all confirmations.

        Weight summary (at maximum all gates pass):
          Momentum score  0.30
          PCR             0.20
          OI signal+pat   0.15
          MTF ribbon      0.20
          Regime          0.10
          Range           0.10
          Entry type       +0.05 bonus for fresh, −0.05 penalty for reduced
          VIX             up to −0.20
        """
        score = 0.0

        score += 0.075 * m_score  # 2→0.15, 3→0.225, 4→0.30

        if direction == "CALL":
            score += min(0.20, max(0.0, (pcr - 1.1) / 0.5))
        else:
            score += min(0.20, max(0.0, (1.1 - pcr) / 0.5))

        match_sig = (direction == "CALL" and oi_signal == "bullish") or \
                    (direction == "PUT"  and oi_signal == "bearish")
        if match_sig:
            score += 0.08
        strong_patterns = {
            "CALL": {"short_covering", "long_buildup"},
            "PUT":  {"long_unwinding", "short_buildup"},
        }
        if oi_pattern in strong_patterns.get(direction, set()):
            score += 0.07

        if direction == "CALL":
            score += 0.10 if rib_15 >= 1 else 0.05 if rib_15 == 0 else 0.0
            score += 0.10 if rib_1h  >= 1 else 0.05 if rib_1h  == 0 else 0.0
        else:
            score += 0.10 if rib_15 <= -1 else 0.05 if rib_15 == 0 else 0.0
            score += 0.10 if rib_1h  <= -1 else 0.05 if rib_1h  == 0 else 0.0

        if (direction == "CALL" and regime == "BULL") or \
           (direction == "PUT"  and regime == "BEAR"):
            score += 0.10

        score += min(0.10, max(0.0, (range_exp - 1.3) / 1.5))

        # Entry-type bonus / penalty
        if entry_type == "fresh_breakout":
            score += 0.05
        elif entry_type == "reduced_size":
            score -= 0.05

        if vix > 20:
            score -= 0.10
        if vix > 22:
            score -= 0.10

        return round(float(np.clip(score, 0.0, 1.0)), 3)


# backward-compat alias
EnsembleStrategy = RuleBasedStrategy


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    idx    = pd.date_range("2025-01-01 09:45", periods=60, freq="5min", tz=IST)
    prices = 23000 + np.arange(60) * 2
    df5 = pd.DataFrame({
        "Open":                 prices - 5,
        "High":                 prices + 15,
        "Low":                  prices - 10,
        "Close":                prices,
        "Volume":               np.zeros(60),
        "ema_20":               prices - 50,
        "ema_50":               prices - 120,
        "supertrend":           prices - 80,
        "supertrend_direction": np.ones(60, dtype=int),
        "prev_high":            prices - 3,
        "prev_low":             prices - 20,
        "rolling_high":         prices - 5,
        "rolling_low":          prices - 25,
        "candle_body_pct":      np.full(60, 0.65),
        "atr":                  np.full(60, 30.0),
        "avg_range":            np.full(60, 15.0),
        "range_expansion":      np.full(60, 1.6),
        "vwap":                 prices - 200,
        "volume_ratio":         np.ones(60),
        "ema_ribbon_score":     np.ones(60, dtype=int),
    }, index=idx)
    df1h = df5.copy()
    df1h["ema_20"] = prices[-1] + 50
    df1h["ema_50"] = prices[-1] - 50

    s      = RuleBasedStrategy()
    result = s.evaluate(df5, df5, df1h, {
        "pcr": 1.3, "oi_buildup_signal": "bullish", "oi_pattern": "long_buildup",
    }, vix=16.0, now=idx[20].to_pydatetime())
    import json
    print(json.dumps(result, indent=2))
