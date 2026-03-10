"""
binance_feed.py — Binance 1-minute BTCUSDT kline WebSocket with a configurable FIFO buffer.

The WebSocket runs in a dedicated daemon thread.  On every closed candle it:
  1. Appends the parsed candle dict to a thread-safe deque.
  2. Fires the registered on_closed_candle callback (if any).

Buffer DataFrame columns:
    ts, open, high, low, close,
    buy_volume, sell_volume, combined_volume,
    buy_quote_volume, sell_quote_volume, combined_quote_volume
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from typing import Callable, Optional

import pandas as pd
import requests
import websocket

log = logging.getLogger("bot.binance_feed")

WS_URL = "wss://stream.binance.com:9443/ws/btcusdt@kline_1m"
REST_URL = "https://api.binance.com/api/v3/klines"
_BINANCE_MAX_LIMIT = 1000
_BACKOFF_INITIAL = 2
_BACKOFF_MAX = 60


class BinanceFeed:
    """
    Thread-safe Binance 1m kline subscriber with configurable FIFO buffer.

    Usage
    -----
    feed = BinanceFeed(buffer_size=2000, on_closed_candle=my_callback)
    feed.start()          # fetches history then launches WebSocket thread
    df = feed.get_buffer_df()
    """

    def __init__(
        self,
        buffer_size: int = 2000,
        on_closed_candle: Optional[Callable[[dict], None]] = None,
    ) -> None:
        self._buffer_size = buffer_size
        self._buffer: deque[dict] = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._callback = on_closed_candle
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    # ── public ────────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Pre-populate buffer with historical data, then launch the WebSocket."""
        if self._thread and self._thread.is_alive():
            log.warning("BinanceFeed already running — ignoring start() call.")
            return
        self._prefetch_historical()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_forever,
            name="binance-ws",
            daemon=True,
        )
        self._thread.start()
        log.info(
            "BinanceFeed started — buffer has %d/%d candles.",
            self.buffer_len, self._buffer_size,
        )

    def stop(self) -> None:
        self._stop_event.set()
        log.info("BinanceFeed stop requested.")

    @property
    def buffer_len(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def warmed_up(self) -> bool:
        return self.buffer_len >= self._buffer_size

    def get_buffer_df(self) -> pd.DataFrame:
        """
        Return a copy of the current buffer as a DataFrame.

        Columns: ts, open, high, low, close,
                 buy_volume, sell_volume, combined_volume,
                 buy_quote_volume, sell_quote_volume, combined_quote_volume

        Note: ts is returned as a regular column (not index) to match
        model.features() expectations.
        """
        with self._lock:
            rows = list(self._buffer)
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)

        # Convert ts from milliseconds to datetime so model.features()
        # can call pd.to_datetime(df['ts']) without needing unit='ms'
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)

        numeric_cols = [
            "open", "high", "low", "close",
            "buy_volume", "sell_volume", "combined_volume",
            "buy_quote_volume", "sell_quote_volume", "combined_quote_volume",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].astype(float)

        return df

    def latest_candle(self) -> Optional[dict]:
        with self._lock:
            return self._buffer[-1] if self._buffer else None

    # ── internal ──────────────────────────────────────────────────────────────

    def _prefetch_historical(self) -> None:
        """Fetch the last buffer_size closed 1m candles from Binance REST API."""
        needed = self._buffer_size + 1  # +1 to drop the still-open last candle
        log.info(
            "Fetching %d historical candles from Binance REST API…",
            self._buffer_size,
        )

        now_ms = int(time.time() * 1000)
        start_ms = now_ms - (needed + 5) * 60_000

        all_klines: list = []
        current_start = start_ms

        try:
            while len(all_klines) < needed:
                remaining = needed - len(all_klines)
                chunk_limit = min(remaining + 5, _BINANCE_MAX_LIMIT)
                resp = requests.get(
                    REST_URL,
                    params={
                        "symbol": "BTCUSDT",
                        "interval": "1m",
                        "startTime": current_start,
                        "limit": chunk_limit,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                chunk = resp.json()
                if not chunk:
                    break
                all_klines.extend(chunk)
                current_start = chunk[-1][0] + 60_000
                if len(chunk) < chunk_limit:
                    break
                time.sleep(0.1)  # rate limiting
        except Exception as exc:
            log.error(
                "Failed to fetch historical candles: %s — starting with empty buffer.",
                exc,
            )
            return

        # Keep only the most recent entries, drop the last (may be open)
        all_klines = all_klines[-needed:]
        if all_klines:
            all_klines = all_klines[:-1]

        candles = []
        for k in all_klines:
            combined_volume = float(k[5])
            buy_volume = float(k[9])
            combined_quote_volume = float(k[7])
            buy_quote_volume = float(k[10])
            candles.append({
                "ts":                    int(k[0]),
                "open":                  float(k[1]),
                "high":                  float(k[2]),
                "low":                   float(k[3]),
                "close":                 float(k[4]),
                "combined_volume":       combined_volume,
                "buy_volume":            buy_volume,
                "sell_volume":           combined_volume - buy_volume,
                "combined_quote_volume": combined_quote_volume,
                "buy_quote_volume":      buy_quote_volume,
                "sell_quote_volume":     combined_quote_volume - buy_quote_volume,
            })

        with self._lock:
            for candle in candles:
                self._buffer.append(candle)

        log.info(
            "Historical prefetch complete — %d candles loaded into buffer.",
            len(candles),
        )

    def _run_forever(self) -> None:
        backoff = _BACKOFF_INITIAL

        def on_open(ws: websocket.WebSocketApp) -> None:
            nonlocal backoff
            backoff = _BACKOFF_INITIAL
            log.info("Binance WebSocket connected → %s", WS_URL)

        def on_message(ws: websocket.WebSocketApp, raw: str) -> None:
            try:
                msg = json.loads(raw)
                k = msg.get("k", {})
                if not k.get("x"):  # x=True only on candle close
                    return
                self._handle_closed_candle(k)
            except Exception as exc:
                log.exception("on_message error: %s", exc)

        def on_error(ws: websocket.WebSocketApp, err: Exception) -> None:
            log.error("WebSocket error: %s", err)

        def on_close(ws: websocket.WebSocketApp, code: int, msg: str) -> None:
            log.warning("WebSocket closed (code=%s) — will reconnect", code)

        while not self._stop_event.is_set():
            ws = websocket.WebSocketApp(
                WS_URL,
                on_open=on_open,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
            )
            try:
                ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as exc:
                log.error("run_forever raised: %s", exc)

            if self._stop_event.is_set():
                break

            log.info("Reconnecting in %ds…", backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, _BACKOFF_MAX)

    def _handle_closed_candle(self, k: dict) -> None:
        """Parse a closed kline payload and append to buffer (FIFO)."""
        combined_volume = float(k["v"])
        buy_volume = float(k["V"])
        combined_quote_volume = float(k["q"])
        buy_quote_volume = float(k["Q"])

        candle = {
            "ts":                    int(k["t"]),
            "open":                  float(k["o"]),
            "high":                  float(k["h"]),
            "low":                   float(k["l"]),
            "close":                 float(k["c"]),
            "combined_volume":       combined_volume,
            "buy_volume":            buy_volume,
            "sell_volume":           combined_volume - buy_volume,
            "combined_quote_volume": combined_quote_volume,
            "buy_quote_volume":      buy_quote_volume,
            "sell_quote_volume":     combined_quote_volume - buy_quote_volume,
        }

        with self._lock:
            self._buffer.append(candle)
            buf_len = len(self._buffer)

        log.debug(
            "Candle closed  ts=%s  close=%.2f  buffer=%d/%d",
            pd.Timestamp(candle["ts"], unit="ms", tz="UTC"),
            candle["close"],
            buf_len,
            self._buffer_size,
        )

        if buf_len < self._buffer_size:
            if buf_len % 50 == 0 or buf_len == 1:
                log.info(
                    "Warmup: %d/%d candles in buffer…",
                    buf_len, self._buffer_size,
                )
        elif buf_len == self._buffer_size:
            log.info(
                "Buffer full (%d candles) — predictions are now active.",
                self._buffer_size,
            )

        if self._callback is not None:
            try:
                self._callback(candle)
            except Exception as exc:
                log.exception("on_closed_candle callback raised: %s", exc)
