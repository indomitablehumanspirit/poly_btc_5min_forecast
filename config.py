"""
config.py — Load all configuration from .env into a typed dataclass.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _require(key: str) -> str:
    val = os.getenv(key, "").strip()
    if not val:
        raise EnvironmentError(
            f"Required environment variable '{key}' is missing or empty. "
            f"Copy .env.example to .env and fill in the values."
        )
    return val


def _optional(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


@dataclass(frozen=True)
class Config:
    dry_run: bool
    polymarket_private_key: str
    polymarket_funder_address: str
    trade_amount_usdc: float
    telegram_bot_token: str
    telegram_chat_id: str
    accuracy_window: int
    accuracy_threshold: float
    alert_cooldown_minutes: int
    model_path: Path
    log_level: int
    buffer_size: int


def load_config(dry_run_override: bool = False) -> Config:
    """Read all settings from environment variables (populated from .env)."""
    log_level_str = _optional("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)

    dry_run = dry_run_override or _optional("DRY_RUN", "false").lower() in (
        "1", "true", "yes",
    )

    if dry_run:
        poly_key = _optional("POLYMARKET_PRIVATE_KEY", "")
        poly_funder = _optional("POLYMARKET_FUNDER_ADDRESS", "")
    else:
        poly_key = _require("POLYMARKET_PRIVATE_KEY")
        poly_funder = _optional("POLYMARKET_FUNDER_ADDRESS", "")

    return Config(
        dry_run=dry_run,
        polymarket_private_key=poly_key,
        polymarket_funder_address=poly_funder,
        trade_amount_usdc=float(_optional("TRADE_AMOUNT_USDC", "10.0")),
        telegram_bot_token=_require("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=_require("TELEGRAM_CHAT_ID"),
        accuracy_window=int(_optional("ACCURACY_WINDOW", "20")),
        accuracy_threshold=float(_optional("ACCURACY_THRESHOLD", "0.5")),
        alert_cooldown_minutes=int(_optional("ALERT_COOLDOWN_MINUTES", "60")),
        model_path=Path(_optional("MODEL_PATH", "model.joblib")),
        log_level=log_level,
        buffer_size=int(_optional("BUFFER_SIZE", "2000")),
    )
