"""
performance_monitor.py — Sliding-window accuracy tracker + Telegram alerting.

Records every resolved trade outcome, maintains a rolling accuracy window,
and sends a Telegram alert when accuracy falls below the configured threshold.
"""

from __future__ import annotations

import csv
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import requests

log = logging.getLogger("bot.performance_monitor")

TRADES_CSV = Path("trades.csv")
DRY_RUN_TRADES_CSV = Path("dry_run_trades.csv")
CSV_COLS = [
    "market_slug", "signal_time", "signal_price",
    "prediction", "probability",
    "outcome_price", "correct", "rolling_accuracy",
]


class PerformanceMonitor:
    """
    Thread-safe performance tracker for live or dry-run Polymarket trades.
    """

    def __init__(
        self,
        accuracy_window: int,
        accuracy_threshold: float,
        alert_cooldown_minutes: int,
        telegram_bot_token: str,
        telegram_chat_id: str,
        dry_run: bool = False,
    ) -> None:
        self._window = deque(maxlen=accuracy_window)
        self._threshold = accuracy_threshold
        self._cooldown = alert_cooldown_minutes * 60
        self._tg_token = telegram_bot_token
        self._tg_chat = telegram_chat_id
        self._dry_run = dry_run
        self._csv_path = DRY_RUN_TRADES_CSV if dry_run else TRADES_CSV
        self._lock = threading.Lock()

        self._last_alert_ts: float = 0.0
        self._in_alert_state: bool = False
        self._total = 0
        self._correct_total = 0

        self._init_csv()
        log.info(
            "PerformanceMonitor ready: mode=%s  window=%d  threshold=%.2f  "
            "cooldown=%dm  csv=%s",
            "DRY RUN" if dry_run else "LIVE",
            accuracy_window, accuracy_threshold, alert_cooldown_minutes,
            self._csv_path,
        )

    def record_outcome(
        self,
        market_slug: str,
        signal_time: str,
        signal_price: float,
        prediction: int,
        probability: float,
        outcome_price: float,
        correct: bool,
    ) -> None:
        """Record a resolved trade and check accuracy thresholds."""
        with self._lock:
            self._window.append(int(correct))
            self._total += 1
            self._correct_total += int(correct)

            rolling_acc = (
                sum(self._window) / len(self._window)
                if self._window else 0.0
            )

            direction = "UP" if prediction == 1 else "DOWN"
            outcome = "CORRECT" if correct else "WRONG"
            prefix = "[DRY RUN] " if self._dry_run else ""
            log.info(
                "%sOUTCOME  %s  pred=%s  %s  price %.2f -> %.2f  "
                "rolling_acc=%.3f (%d/%d all-time)",
                prefix, market_slug, direction, outcome,
                signal_price, outcome_price,
                rolling_acc, self._correct_total, self._total,
            )

            self._append_csv(
                market_slug, signal_time, signal_price,
                prediction, probability,
                outcome_price, int(correct), rolling_acc,
            )

            self._check_alert(market_slug, rolling_acc)

    @property
    def rolling_accuracy(self) -> Optional[float]:
        with self._lock:
            if len(self._window) < self._window.maxlen:
                return None
            return sum(self._window) / len(self._window)

    @property
    def total_trades(self) -> int:
        with self._lock:
            return self._total

    def _check_alert(self, market_slug: str, rolling_acc: float) -> None:
        """Must be called with self._lock held."""
        window_full = len(self._window) >= self._window.maxlen

        if not window_full:
            return

        now = time.time()
        cooldown_elapsed = (now - self._last_alert_ts) >= self._cooldown

        if rolling_acc < self._threshold:
            if not self._in_alert_state or cooldown_elapsed:
                self._in_alert_state = True
                self._last_alert_ts = now
                self._send_telegram_alert(rolling_acc, market_slug)
        else:
            if self._in_alert_state:
                self._in_alert_state = False
                self._send_telegram_recovery(rolling_acc, market_slug)

    def _send_telegram_alert(self, accuracy: float, market_slug: str) -> None:
        recent = list(self._window)
        wins = sum(recent)
        losses = len(recent) - wins
        text = (
            f"LOW ACCURACY ALERT - Polymarket BTC Bot\n\n"
            f"Rolling accuracy dropped below threshold.\n\n"
            f"Window: {len(recent)} trades\n"
            f"Correct: {wins}  Wrong: {losses}\n"
            f"Accuracy: {accuracy:.1%}  (threshold: {self._threshold:.1%})\n"
            f"Last market: {market_slug}\n\n"
            f"Consider pausing trading or reviewing the model."
        )
        self._post_telegram(text)

    def _send_telegram_recovery(self, accuracy: float, market_slug: str) -> None:
        text = (
            f"ACCURACY RECOVERED - Polymarket BTC Bot\n\n"
            f"Rolling accuracy is back above threshold.\n\n"
            f"Accuracy: {accuracy:.1%}  (threshold: {self._threshold:.1%})\n"
            f"Market: {market_slug}"
        )
        self._post_telegram(text)

    def _post_telegram(self, text: str) -> None:
        url = f"https://api.telegram.org/bot{self._tg_token}/sendMessage"
        payload = {
            "chat_id": self._tg_chat,
            "text": text,
        }
        try:
            resp = requests.post(url, json=payload, timeout=10)
            resp.raise_for_status()
            log.info("Telegram alert sent successfully.")
        except requests.RequestException as exc:
            log.error("Failed to send Telegram alert: %s", exc)

    def _init_csv(self) -> None:
        if not self._csv_path.exists():
            with open(self._csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_COLS).writeheader()
            log.info("Created %s", self._csv_path)

    def _append_csv(
        self,
        market_slug: str,
        signal_time: str,
        signal_price: float,
        prediction: int,
        probability: float,
        outcome_price: float,
        correct: int,
        rolling_accuracy: float,
    ) -> None:
        row = {
            "market_slug": market_slug,
            "signal_time": signal_time,
            "signal_price": round(signal_price, 4),
            "prediction": prediction,
            "probability": round(probability, 4),
            "outcome_price": round(outcome_price, 4),
            "correct": correct,
            "rolling_accuracy": round(rolling_accuracy, 4),
        }
        try:
            with open(self._csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_COLS).writerow(row)
        except OSError as exc:
            log.error("Failed to write to %s: %s", self._csv_path, exc)
