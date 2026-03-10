"""
model_manager.py — Model loading, inference, and monthly retraining.

Uses model.py's build_features(), predict(), train_model(), save_model(),
and load_model() directly.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import requests
from sklearn.pipeline import Pipeline

from model import (
    build_features,
    predict as model_predict,
    train_model,
    save_model,
    load_model,
)

log = logging.getLogger("bot.model_manager")

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
BINANCE_LIMIT = 1000
MIN_TRAINING_ROWS = 400_000


# ── Binance data fetching for retraining ─────────────────────────────────────

def _fetch_binance_klines(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    """Paginate Binance REST klines API and return a DataFrame."""
    rows = []
    current_start = start_ms
    request_count = 0

    log.info(
        "Fetching Binance klines %s %s from %s to %s …",
        symbol, interval,
        pd.Timestamp(start_ms, unit="ms", tz="UTC"),
        pd.Timestamp(end_ms, unit="ms", tz="UTC"),
    )

    while current_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "endTime": end_ms,
            "limit": BINANCE_LIMIT,
        }

        try:
            resp = requests.get(BINANCE_KLINES_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            log.error("Binance REST error: %s — retrying in 5s", exc)
            time.sleep(5)
            continue

        if not data:
            break

        for k in data:
            combined_vol = float(k[5])
            buy_vol = float(k[9])
            combined_quote_vol = float(k[7])
            buy_quote_vol = float(k[10])

            rows.append({
                "ts":                    k[0],
                "open":                  float(k[1]),
                "high":                  float(k[2]),
                "low":                   float(k[3]),
                "close":                 float(k[4]),
                "combined_volume":       combined_vol,
                "buy_volume":            buy_vol,
                "sell_volume":           combined_vol - buy_vol,
                "combined_quote_volume": combined_quote_vol,
                "buy_quote_volume":      buy_quote_vol,
                "sell_quote_volume":     combined_quote_vol - buy_quote_vol,
            })

        current_start = data[-1][0] + 60_000
        request_count += 1

        if request_count % 50 == 0:
            log.info("  … %d requests done, %d candles so far", request_count, len(rows))

        time.sleep(0.12)  # rate limiting

    df = pd.DataFrame(rows)
    if df.empty:
        log.warning("No klines returned for %s %s", symbol, interval)
        return df

    # Convert ts to datetime so model.build_features() can use pd.to_datetime(df['ts'])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["ts"], keep="last")
    df = df.sort_values("ts").reset_index(drop=True)

    log.info("Fetched %d candles", len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ModelManager
# ─────────────────────────────────────────────────────────────────────────────

class ModelManager:
    """
    Loads, serves, and periodically retrains the prediction model.

    Uses model.py's build_features() and predict() for inference,
    and train_model() for retraining.
    """

    def __init__(self, model_path: Path) -> None:
        self._model_path = model_path
        self._model: Optional[Pipeline] = None
        self._lock = threading.RLock()

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._model is not None

    def load(self) -> bool:
        """
        Load model from disk. Returns True if loaded.
        If not found, triggers a fresh training run.
        """
        if self._model_path.exists():
            with self._lock:
                self._model = load_model()
            log.info("Model loaded from %s", self._model_path)
            return True

        log.warning(
            "model.joblib not found at '%s' — will train a new model.",
            self._model_path,
        )
        self.retrain()
        return self.is_ready

    def predict(self, buffer_df: pd.DataFrame) -> Tuple[int, float]:
        """
        Build features from buffer_df using model.build_features() and predict.

        Returns (prediction, probability_of_up).
        """
        with self._lock:
            if self._model is None:
                raise RuntimeError("Model not loaded. Call load() first.")
            current_model = self._model

        feat_df = build_features(buffer_df)
        if feat_df is None or feat_df.empty:
            raise ValueError(
                f"Feature engineering returned empty result. "
                f"Buffer has {len(buffer_df)} rows (need >= 1000)."
            )

        pred, prob = model_predict(current_model, feat_df)
        return int(pred), float(prob)

    def retrain(self, symbol: str = "BTCUSDT", months: int = 12) -> None:
        """
        Fetch 12 months of Binance klines, train model via model.train_model(),
        and hot-swap.
        """
        log.info("=" * 60)
        log.info("  Retrain starting — fetching %d months of data", months)
        log.info("=" * 60)

        now_ms = int(time.time() * 1000)
        start_ms = now_ms - months * 30 * 24 * 3600 * 1000

        try:
            df = _fetch_binance_klines(symbol, "1m", start_ms, now_ms)
        except Exception as exc:
            log.error("Failed to fetch historical data: %s — retrain aborted.", exc)
            return

        if len(df) < MIN_TRAINING_ROWS:
            log.error(
                "Too few candles returned (%d, need %d) — retrain aborted.",
                len(df), MIN_TRAINING_ROWS,
            )
            return

        try:
            result = train_model(df)
        except Exception as exc:
            log.error("Training failed: %s — retrain aborted.", exc)
            return

        # train_model returns a string on validation errors
        if isinstance(result, str):
            log.error("Training rejected: %s — retrain aborted.", result)
            return

        new_model = result

        try:
            save_model(new_model)
            log.info("New model saved to %s", self._model_path)
        except Exception as exc:
            log.error("Failed to save model: %s", exc)
            return

        # Hot-swap
        with self._lock:
            self._model = new_model

        log.info("Model hot-swapped successfully. Retrain complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Monthly Retraining Scheduler
# ─────────────────────────────────────────────────────────────────────────────

class MonthlyRetrainScheduler:
    """
    Background thread that triggers ModelManager.retrain() on the 1st of each
    month at 00:05 UTC.
    """

    def __init__(self, model_manager: ModelManager) -> None:
        self._mm = model_manager
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="retrain-scheduler",
            daemon=True,
        )
        self._thread.start()
        log.info("MonthlyRetrainScheduler started.")

    def stop(self) -> None:
        self._stop.set()

    def _seconds_until_next_retrain(self) -> float:
        now = pd.Timestamp.utcnow()
        if now.month == 12:
            next_month = now.replace(
                year=now.year + 1, month=1, day=1,
                hour=0, minute=5, second=0, microsecond=0,
            )
        else:
            next_month = now.replace(
                month=now.month + 1, day=1,
                hour=0, minute=5, second=0, microsecond=0,
            )
        delta = (next_month - now).total_seconds()
        return max(delta, 0)

    def _run(self) -> None:
        while not self._stop.is_set():
            wait_secs = self._seconds_until_next_retrain()
            next_retrain = pd.Timestamp.utcnow() + pd.Timedelta(seconds=wait_secs)
            log.info(
                "Next scheduled retrain: %s UTC (in %.1fh)",
                next_retrain.strftime("%Y-%m-%d %H:%M"),
                wait_secs / 3600,
            )

            elapsed = 0.0
            while elapsed < wait_secs and not self._stop.is_set():
                time.sleep(min(60.0, wait_secs - elapsed))
                elapsed += 60.0

            if self._stop.is_set():
                break

            log.info("Monthly retrain triggered.")
            try:
                self._mm.retrain()
            except Exception as exc:
                log.exception("Retrain raised an unhandled exception: %s", exc)
