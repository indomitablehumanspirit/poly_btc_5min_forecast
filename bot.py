"""
bot.py — Polymarket BTC 5-minute up/down trading bot.

Orchestration flow
------------------
1. Load config from .env (or CLI flags)
2. Load ML model from model.joblib (or train new if unavailable)
3. Fetch 2000 historical 1m BTCUSDT candles as buffer
4. Subscribe to Binance 1m WebSocket for live candles
5. Start monthly retraining scheduler (1st of each month)
6. On every closed Binance candle:
     a. FIFO append to buffer, remove oldest
     b. If candle closes 1 minute before a 5-min Polymarket market start:
        - Fetch next market via Gamma API
        - Compute features using model.build_features()
        - Predict with model.predict()
        - Place order on Polymarket (or dry-run)
     c. Resolve pending trades when their market window ends

Run
---
  python bot.py              # live trading
  python bot.py --dry-run    # predictions only, no orders
"""

from __future__ import annotations

import argparse
import csv
import logging
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Dict

import pandas as pd

from binance_feed import BinanceFeed
from config import Config, load_config
from model_manager import ModelManager, MonthlyRetrainScheduler
from performance_monitor import PerformanceMonitor
from polymarket_client import (
    PolymarketClient,
    market_slug,
    next_market_start_ts,
    MARKET_INTERVAL,
)

PREDICT_HORIZON_SECONDS = MARKET_INTERVAL  # 300s = 5 minutes


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def _setup_logging(level: int) -> None:
    fmt = "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("bot.log", encoding="utf-8"),
        ],
    )
    logging.getLogger("websocket").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


log = logging.getLogger("bot.main")


# ─────────────────────────────────────────────────────────────────────────────
# Pending trade tracker
# ─────────────────────────────────────────────────────────────────────────────

class _PendingTrade:
    __slots__ = (
        "market_slug", "start_ts", "end_ts",
        "prediction", "probability", "signal_price", "signal_time",
    )

    def __init__(
        self,
        market_slug: str,
        start_ts: int,
        prediction: int,
        probability: float,
        signal_price: float,
        signal_time: str,
    ) -> None:
        self.market_slug = market_slug
        self.start_ts = start_ts
        self.end_ts = start_ts + PREDICT_HORIZON_SECONDS
        self.prediction = prediction
        self.probability = probability
        self.signal_price = signal_price
        self.signal_time = signal_time


# ─────────────────────────────────────────────────────────────────────────────
# Bot
# ─────────────────────────────────────────────────────────────────────────────

class PolymarketBot:
    """
    Main trading bot orchestrator.

    Candle-triggered logic runs inside the Binance WebSocket callback thread.
    """

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._dry_run = cfg.dry_run
        self._lock = threading.Lock()
        self._pending: Dict[str, _PendingTrade] = {}
        self._shutdown = threading.Event()

        # Components
        self._model_manager = ModelManager(cfg.model_path)

        self._poly_client = PolymarketClient(
            private_key=cfg.polymarket_private_key,
            funder_address=cfg.polymarket_funder_address,
        )

        self._monitor = PerformanceMonitor(
            accuracy_window=cfg.accuracy_window,
            accuracy_threshold=cfg.accuracy_threshold,
            alert_cooldown_minutes=cfg.alert_cooldown_minutes,
            telegram_bot_token=cfg.telegram_bot_token,
            telegram_chat_id=cfg.telegram_chat_id,
            dry_run=cfg.dry_run,
        )

        self._feed = BinanceFeed(
            buffer_size=cfg.buffer_size,
            on_closed_candle=self._on_candle,
        )

        self._retrain_scheduler = MonthlyRetrainScheduler(self._model_manager)

        self._predictions_csv = Path("predictions.csv")
        self._init_predictions_csv()

    # ── Predictions CSV ───────────────────────────────────────────────────────

    _PREDICTIONS_HEADER = ["ts", "close", "prediction", "p_up"]

    def _init_predictions_csv(self) -> None:
        if not self._predictions_csv.exists():
            with self._predictions_csv.open("w", newline="") as f:
                csv.writer(f).writerow(self._PREDICTIONS_HEADER)
            log.info("Created %s", self._predictions_csv)

    def _log_prediction(self, candle: dict) -> None:
        """Run model on current buffer and append a row to predictions.csv."""
        buffer_df = self._feed.get_buffer_df()
        if buffer_df.empty:
            return
        try:
            pred, prob = self._model_manager.predict(buffer_df)
        except Exception as exc:
            log.error("Per-minute prediction failed: %s", exc)
            return

        ts = pd.Timestamp(candle["ts"], unit="ms", tz="UTC").strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        with self._predictions_csv.open("a", newline="") as f:
            csv.writer(f).writerow([ts, f"{candle['close']:.2f}", pred, f"{prob:.4f}"])

        log.debug(
            "Prediction logged: ts=%s close=%.2f pred=%d p_up=%.4f",
            ts, candle["close"], pred, prob,
        )

    # ── Startup / shutdown ────────────────────────────────────────────────────

    def start(self) -> None:
        log.info("=" * 60)
        if self._dry_run:
            log.info("  Polymarket BTC 5-min Bot  |  DRY RUN MODE")
            log.info("  Predictions will be made but NO orders will be placed.")
            log.info("  Outcomes recorded to: dry_run_trades.csv")
        else:
            log.info("  Polymarket BTC 5-min Bot  |  LIVE TRADING")
        log.info("  Buffer size: %d candles", self._cfg.buffer_size)
        log.info("=" * 60)

        # Load model (will train new if model.joblib not found)
        self._model_manager.load()

        if not self._model_manager.is_ready:
            log.critical("Model could not be loaded or trained. Exiting.")
            sys.exit(1)

        # Connect Polymarket CLOB (skipped in dry-run)
        if self._dry_run:
            log.info("Dry-run mode: skipping Polymarket CLOB connection.")
        else:
            self._poly_client.connect()

        # Start background threads
        self._retrain_scheduler.start()
        self._feed.start()

        if not self._feed.warmed_up:
            log.info(
                "Warmup phase — buffer has %d/%d candles, "
                "waiting for live candles…",
                self._feed.buffer_len, self._cfg.buffer_size,
            )

        # Block main thread
        try:
            while not self._shutdown.is_set():
                time.sleep(1)
        except KeyboardInterrupt:
            log.info("KeyboardInterrupt — shutting down.")
            self.stop()

    def stop(self) -> None:
        self._shutdown.set()
        self._feed.stop()
        self._retrain_scheduler.stop()
        log.info("Bot stopped.")

    # ── Candle callback ───────────────────────────────────────────────────────

    def _on_candle(self, candle: dict) -> None:
        """Called by BinanceFeed for every closed 1-minute candle."""
        if not self._feed.warmed_up:
            return

        if not self._model_manager.is_ready:
            log.warning("Model not ready — skipping candle.")
            return

        # candle["ts"] is open time in ms; close time = open + 60s
        close_epoch = int(candle["ts"] / 1000) + 60

        self._log_prediction(candle)

        with self._lock:
            self._try_place_trade(candle, close_epoch)
            self._resolve_pending(candle, close_epoch)

    # ── Trade placement ───────────────────────────────────────────────────────

    def _try_place_trade(self, candle: dict, close_epoch: int) -> None:
        """
        If the next 5-minute market starts in exactly 60 seconds,
        make a prediction and place a Polymarket order.
        """
        next_start = next_market_start_ts(after_ts=close_epoch - 1)
        seconds_until_start = next_start - close_epoch

        if seconds_until_start != 60:
            return

        slug = market_slug(next_start)

        if slug in self._pending:
            log.debug("Already have a pending trade for %s — skipping.", slug)
            return

        mode_tag = "[DRY RUN] " if self._dry_run else ""
        log.info(
            "%sPrediction window open — market '%s' starts in 60s",
            mode_tag, slug,
        )

        if not self._dry_run:
            market = self._poly_client.fetch_market(slug)
            if market is None:
                log.warning(
                    "Market '%s' not found on Polymarket — skipping trade.", slug,
                )
                return

            if not market.get("active") or not market.get("acceptingOrders"):
                log.warning(
                    "Market '%s' is not active/accepting orders — skipping.", slug,
                )
                return

        # Build features and predict
        buffer_df = self._feed.get_buffer_df()
        if buffer_df.empty:
            log.error("Buffer DataFrame is empty — cannot predict.")
            return

        try:
            pred, prob = self._model_manager.predict(buffer_df)
        except Exception as exc:
            log.error("Prediction failed: %s — skipping trade.", exc)
            return

        direction = "UP" if pred == 1 else "DOWN"
        log.info(
            "%sSIGNAL  %s  close=%.2f  pred=%s  p(up)=%.3f",
            mode_tag, slug, candle["close"], direction, prob,
        )

        if self._dry_run:
            log.info(
                "[DRY RUN] Would bet %.2f USDC on %s — order skipped.",
                self._cfg.trade_amount_usdc, direction,
            )
        else:
            resp = self._poly_client.place_order_for_prediction(
                market=market,
                prediction=pred,
                amount_usdc=self._cfg.trade_amount_usdc,
            )

            if resp is None:
                log.error("Order placement returned None for market '%s'.", slug)
                return

        # Register pending trade for outcome tracking
        signal_time = pd.Timestamp(candle["ts"], unit="ms", tz="UTC").strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        trade = _PendingTrade(
            market_slug=slug,
            start_ts=next_start,
            prediction=pred,
            probability=prob,
            signal_price=float(candle["close"]),
            signal_time=signal_time,
        )
        self._pending[slug] = trade

        log.info(
            "%sTrade registered: %s  pred=%s  signal_price=%.2f  "
            "outcome expected at %s UTC",
            mode_tag, slug, direction, trade.signal_price,
            pd.Timestamp(trade.end_ts, unit="s", tz="UTC").strftime("%H:%M:%S"),
        )

    # ── Outcome resolution ────────────────────────────────────────────────────

    def _resolve_pending(self, candle: dict, close_epoch: int) -> None:
        """
        Check each pending trade: if the market's 5-minute window has closed,
        determine the outcome using Binance price and record it.
        """
        outcome_price = float(candle["close"])
        to_remove: list[str] = []

        for slug, trade in self._pending.items():
            if close_epoch < trade.end_ts:
                continue

            went_up = outcome_price > trade.signal_price
            correct = (
                (trade.prediction == 1 and went_up)
                or (trade.prediction == 0 and not went_up)
            )

            mode_tag = "[DRY RUN] " if self._dry_run else ""
            log.info(
                "%sRESOLVE  %s  %.2f -> %.2f  pred=%d  correct=%s",
                mode_tag, slug, trade.signal_price, outcome_price,
                trade.prediction, "YES" if correct else "NO",
            )

            self._monitor.record_outcome(
                market_slug=slug,
                signal_time=trade.signal_time,
                signal_price=trade.signal_price,
                prediction=trade.prediction,
                probability=trade.probability,
                outcome_price=outcome_price,
                correct=correct,
            )
            to_remove.append(slug)

        for slug in to_remove:
            del self._pending[slug]


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polymarket BTC 5-minute trading bot",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run in simulation mode: predictions only, no Polymarket orders.",
    )
    args = parser.parse_args()

    cfg = load_config(dry_run_override=args.dry_run)
    _setup_logging(cfg.log_level)

    bot = PolymarketBot(cfg)

    def _handle_sigterm(signum, frame):
        log.info("SIGTERM received — shutting down gracefully.")
        bot.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    bot.start()


if __name__ == "__main__":
    main()
