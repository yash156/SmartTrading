"""
Telegram notifications and CSV signal logging.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Send formatted trading alerts via Telegram Bot API."""

    def __init__(self, bot_token: str, chat_id: str) -> None:
        """
        Args:
            bot_token: Bot token from BotFather.
            chat_id: Destination chat id.
        """
        self.bot_token = bot_token
        self.chat_id = chat_id
        self._base = f"https://api.telegram.org/bot{bot_token}"

    def _send(self, text: str) -> None:
        try:
            r = requests.post(
                f"{self._base}/sendMessage",
                json={"chat_id": self.chat_id, "text": text},
                timeout=15,
            )
            r.raise_for_status()
        except Exception as e:
            logger.error("Telegram send failed: %s", e)

    def send_message(self, text: str) -> None:
        """
        Send arbitrary plain text (startup/shutdown messages).

        Args:
            text: Message body.
        """
        self._send(text)

    def send_signal_alert(
        self,
        signal_data: dict[str, Any],
        trade_data: dict[str, Any],
        votes: dict[str, str],
        regime: str,
    ) -> None:
        """
        Send a full signal + trade alert.

        Args:
            signal_data: Strategy result dict.
            trade_data: ``RiskEngine.calculate_trade`` output.
            votes: Vote breakdown.
            regime: Regime label.
        """
        sig = signal_data.get("signal", "NO TRADE")
        score = signal_data.get("score", 0)
        reason = signal_data.get("reason", "")
        entry = trade_data.get("entry", 0)
        sl = trade_data.get("stop_loss", 0)
        tgt = trade_data.get("target", 0)
        qty = trade_data.get("quantity", 0)
        risk_amt = trade_data.get("risk_amount", 0)
        sl_pct = abs(entry - sl) / entry * 100 if entry else 0
        tgt_pct = abs(tgt - entry) / entry * 100 if entry else 0
        ml_conf = signal_data.get("ml_confidence", 0) * 100
        pcr = signal_data.get("pcr", 0)
        ivp = signal_data.get("iv_pctile", 0)
        ac = signal_data.get("architect_composite")
        ag = signal_data.get("architect_gate")
        ath = signal_data.get("architect_thesis") or ""

        arch_lines = ""
        if ac is not None or ag is not None:
            comp = float(ac) if ac is not None else 0.0
            arch_lines = (
                "───────────────────────────\n"
                f"Architect: gate={'OK' if ag else 'BLOCK'}  "
                f"composite={comp:.1%}\n"
            )
            if ath:
                arch_lines += f"Thesis    : {ath[:400]}\n"

        text = (
            "═══════════════════════════\n"
            "🔔 NIFTY OPTIONS SIGNAL\n"
            "═══════════════════════════\n"
            f"Signal   : {sig}\n"
            f"Regime   : {regime}\n"
            f"Score    : {score}/20\n"
            + arch_lines
            + "───────────────────────────\n"
            f"Entry    : ₹ {entry:.2f}\n"
            f"Stop Loss: ₹ {sl:.2f} ({sl_pct:.2f}%)\n"
            f"Target   : ₹ {tgt:.2f} ({tgt_pct:.2f}%)\n"
            f"Quantity : {qty} lots\n"
            f"Risk     : ₹ {risk_amt:.2f}\n"
            "───────────────────────────\n"
            f"Votes    : Rules={votes.get('rules')} ML={votes.get('ml')} "
            f"Options={votes.get('options')}\n"
            f"ML Conf  : {ml_conf:.0f}%\n"
            f"PCR      : {pcr:.2f}  IV%ile : {ivp:.0f}\n"
            "───────────────────────────\n"
            f"Reason   : {reason}\n"
            "═══════════════════════════"
        )
        self._send(text)

    def send_no_trade_alert(self, reason: str, score: int) -> None:
        """
        Optional heads-up when no trade but score is notable.

        Args:
            reason: Human explanation.
            score: Confidence score.
        """
        if score < 5:
            return
        text = (
            "═══════════════════════════\n"
            "ℹ️ NO TRADE (near miss)\n"
            "═══════════════════════════\n"
            f"Score  : {score}\n"
            f"Reason : {reason}\n"
            "═══════════════════════════"
        )
        self._send(text)

    def send_retrain_summary(self, metrics: dict[str, Any]) -> None:
        """
        Summarize weekly retrain / backtest outcome.

        Args:
            metrics: Arbitrary metric dict.
        """
        lines = [f"{k}: {v}" for k, v in metrics.items()]
        text = "Weekly retrain summary\n" + "\n".join(lines)
        self._send(text)


def log_signal_to_csv(
    signal_data: dict[str, Any],
    trade_data: dict[str, Any] | None,
    filepath: str | Path = "signals_log.csv",
) -> None:
    """
    Append a signal row to CSV.

    Args:
        signal_data: Strategy output plus optional telemetry keys.
        trade_data: Trade dict or ``None``.
        filepath: Output CSV path.
    """
    path = Path(filepath)
    row = {
        "Date": signal_data.get("date", ""),
        "Time": signal_data.get("time", ""),
        "Signal": signal_data.get("signal", ""),
        "Regime": signal_data.get("regime", ""),
        "Score": signal_data.get("score", ""),
        "Entry": trade_data.get("entry", "") if trade_data else "",
        "SL": trade_data.get("stop_loss", "") if trade_data else "",
        "Target": trade_data.get("target", "") if trade_data else "",
        "Quantity": trade_data.get("quantity", "") if trade_data else "",
        "RiskPct": trade_data.get("risk_pct", "") if trade_data else "",
        "MLConf": signal_data.get("ml_confidence", ""),
        "PCR": signal_data.get("pcr", ""),
        "IVPct": signal_data.get("iv_pctile", ""),
        "RulesVote": signal_data.get("rules_vote", ""),
        "MLVote": signal_data.get("ml_vote", ""),
        "OptionsVote": signal_data.get("options_vote", ""),
        "Reason": signal_data.get("reason", ""),
    }
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    log_signal_to_csv(
        {
            "date": "2024-01-01",
            "time": "10:00",
            "signal": "CALL",
            "regime": "TRENDING_UP",
            "score": 12,
            "ml_confidence": 0.7,
            "pcr": 1.2,
            "iv_pctile": 30,
            "rules_vote": "CALL",
            "ml_vote": "CALL",
            "options_vote": "NO TRADE",
            "reason": "test",
        },
        {"entry": 21000, "stop_loss": 20800, "target": 21400, "quantity": 1, "risk_pct": 0.02},
        Path("signals_log.csv"),
    )
