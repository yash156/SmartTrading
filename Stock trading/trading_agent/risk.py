"""
Risk engine: position sizing, stops, targets, and daily circuit breakers.
"""

from __future__ import annotations

import logging
import math
from datetime import date
from typing import Any

logger = logging.getLogger(__name__)


class RiskEngine:
    """Kelly-style sizing with regime buffers and daily limits."""

    def __init__(
        self,
        capital: float,
        max_risk_pct: float = 0.02,
        max_trades_per_day: int = 3,
        daily_loss_limit_pct: float = 0.03,
    ) -> None:
        """
        Args:
            capital: Account capital in base currency.
            max_risk_pct: Base fraction of capital risked per trade before multipliers.
            max_trades_per_day: Max round-turns per session.
            daily_loss_limit_pct: Fractional loss that blocks new trades for the day.
        """
        self.capital = float(capital)
        self.max_risk_pct = float(max_risk_pct)
        self.max_trades_per_day = int(max_trades_per_day)
        self.daily_loss_limit_pct = float(daily_loss_limit_pct)
        self._trades_today = 0
        self._day: date | None = None
        self._daily_pnl = 0.0
        self._open_trade: dict[str, Any] | None = None

    def _rollover(self, today: date) -> None:
        if self._day != today:
            self._day = today
            self._trades_today = 0
            self._daily_pnl = 0.0

    def calculate_trade(
        self,
        signal: str,
        entry_price: float,
        supertrend_sl: float,
        regime_config: dict[str, Any],
        ml_confidence: float,
        vix: float,
        daily_pnl: float,
    ) -> dict[str, Any] | None:
        """
        Size a trade from signal and risk parameters.

        Args:
            signal: ``CALL`` or ``PUT``.
            entry_price: Planned entry (underlying or premium proxy).
            supertrend_sl: Supertrend line as stop reference.
            regime_config: From ``regime.get_regime_config``.
            ml_confidence: Model confidence 0–1.
            vix: India VIX.
            daily_pnl: Realized PnL for the current session.

        Returns:
            Trade dict or ``None`` if blocked.
        """
        if signal not in ("CALL", "PUT"):
            return None
        if entry_price <= 0 or math.isnan(entry_price):
            return None

        from datetime import datetime
        import pytz

        today = datetime.now(pytz.timezone("Asia/Kolkata")).date()
        self._rollover(today)
        self._daily_pnl = daily_pnl

        loss_limit = -self.capital * self.daily_loss_limit_pct
        if daily_pnl <= loss_limit:
            logger.warning("Blocked: daily loss limit hit")
            return None
        if self._trades_today >= self.max_trades_per_day:
            logger.warning("Blocked: max trades per day")
            return None
        if self._open_trade is not None:
            logger.warning("Blocked: open trade exists")
            return None

        buf = float(regime_config.get("sl_buffer", 1.0))
        sl_dist = abs(entry_price - float(supertrend_sl)) / entry_price
        sl_dist *= buf
        if sl_dist <= 0 or math.isnan(sl_dist):
            logger.warning("Invalid SL distance")
            return None

        if signal == "CALL":
            stop_loss = entry_price * (1.0 - sl_dist)
            target = entry_price * (1.0 + 2.0 * sl_dist)
        else:
            stop_loss = entry_price * (1.0 + sl_dist)
            target = entry_price * (1.0 - 2.0 * sl_dist)

        risk_pct = self.max_risk_pct * float(regime_config.get("risk_multiplier", 1.0))
        if ml_confidence > 0.80:
            risk_pct *= 1.5
        risk_pct = min(risk_pct, 0.03)
        if vix > 18:
            risk_pct *= 0.5

        risk_amount = self.capital * risk_pct
        denom = entry_price * sl_dist
        quantity = int(math.floor(risk_amount / denom)) if denom > 0 else 1
        quantity = max(1, quantity)

        rr = 2.0
        return {
            "entry": float(entry_price),
            "stop_loss": float(stop_loss),
            "target": float(target),
            "quantity": quantity,
            "risk_amount": float(risk_amount),
            "risk_pct": float(risk_pct),
            "sl_distance_pct": float(sl_dist),
            "rr_ratio": float(rr),
        }

    def record_trade_open(self, trade: dict[str, Any]) -> None:
        """
        Register an open position.

        Args:
            trade: Minimal dict with entry metadata.
        """
        self._open_trade = dict(trade)
        self._trades_today += 1

    def record_trade_close(self, exit_price: float) -> dict[str, Any]:
        """
        Close the tracked trade and update daily PnL.

        Args:
            exit_price: Exit price of the position.

        Returns:
            Dict with ``pnl`` and ``pnl_pct`` estimates.
        """
        if self._open_trade is None:
            return {"pnl": 0.0, "pnl_pct": 0.0}
        entry = float(self._open_trade.get("entry", 0))
        side = self._open_trade.get("signal", "CALL")
        qty = float(self._open_trade.get("quantity", 1))
        if side == "CALL":
            pnl_pct = (exit_price - entry) / entry * 100.0
        else:
            pnl_pct = (entry - exit_price) / entry * 100.0
        pnl = pnl_pct / 100.0 * entry * qty
        self._daily_pnl += pnl
        self._open_trade = None
        return {"pnl": float(pnl), "pnl_pct": float(pnl_pct)}

    def get_daily_stats(self) -> dict[str, Any]:
        """
        Returns:
            Session stats including ``pnl``, ``trades_today``, ``open_trade``.
        """
        return {
            "pnl": float(self._daily_pnl),
            "trades_today": int(self._trades_today),
            "open_trade": self._open_trade,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    re = RiskEngine(100000)
    cfg = {"risk_multiplier": 1.0, "sl_buffer": 1.0}
    t = re.calculate_trade("CALL", 21000.0, 20800.0, cfg, 0.85, 17.0, 0.0)
    print(t)
