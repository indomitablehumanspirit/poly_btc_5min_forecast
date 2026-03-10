"""
polymarket_client.py — Polymarket Gamma API + CLOB client integration.

Market slug format: btc-updown-5m-{unix_timestamp_seconds}
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional, Tuple

import requests

log = logging.getLogger("bot.polymarket_client")

GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_HOST = "https://clob.polymarket.com"
CHAIN_ID = 137
MARKET_INTERVAL = 300  # 5 minutes in seconds
_REQUEST_TIMEOUT = 15


def next_market_start_ts(after_ts: Optional[float] = None) -> int:
    """Return Unix timestamp of the next 5-minute market boundary after `after_ts`."""
    now = after_ts if after_ts is not None else time.time()
    return int(math.ceil((now + 1) / MARKET_INTERVAL) * MARKET_INTERVAL)


def market_slug(start_ts: int) -> str:
    return f"btc-updown-5m-{start_ts}"


class PolymarketClient:
    """
    Wrapper around Polymarket Gamma API (market discovery) and
    py-clob-client (authenticated order placement).
    """

    def __init__(self, private_key: str, funder_address: str = "") -> None:
        self._private_key = private_key
        self._funder_address = funder_address or None
        self._clob_client = None
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "polymarket-btc-bot/1.0"})

    def connect(self) -> None:
        """Initialise the CLOB client and derive API credentials."""
        try:
            from py_clob_client.client import ClobClient
        except ImportError as exc:
            raise ImportError(
                "py-clob-client is not installed. Run: pip install py-clob-client"
            ) from exc

        kwargs: dict = {
            "host": CLOB_HOST,
            "key": self._private_key,
            "chain_id": CHAIN_ID,
            "signature_type": 0,
        }
        if self._funder_address:
            kwargs["funder"] = self._funder_address
            kwargs["signature_type"] = 1

        self._clob_client = ClobClient(**kwargs)
        creds = self._clob_client.create_or_derive_api_creds()
        self._clob_client.set_api_creds(creds)

        log.info(
            "Polymarket CLOB client connected (chain_id=%d, funder=%s)",
            CHAIN_ID, self._funder_address or "EOA",
        )

    def fetch_market(self, slug: str) -> Optional[dict]:
        """Fetch market metadata from the Gamma API by slug."""
        url = f"{GAMMA_API}/markets"
        params = {"slug": slug}

        try:
            resp = self._session.get(url, params=params, timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            log.error("Gamma API request failed for slug '%s': %s", slug, exc)
            return None

        if not data:
            log.warning("No market found for slug: %s", slug)
            return None

        market = data[0] if isinstance(data, list) else data

        log.info(
            "Market found: slug=%s  active=%s  acceptingOrders=%s  prices=%s",
            market.get("slug"),
            market.get("active"),
            market.get("acceptingOrders"),
            market.get("outcomePrices"),
        )
        return market

    def fetch_next_market(self) -> Tuple[Optional[dict], int]:
        """Compute the next 5-minute market slug and fetch it."""
        start_ts = next_market_start_ts()
        slug = market_slug(start_ts)
        market = self.fetch_market(slug)
        return market, start_ts

    def place_market_buy(
        self,
        token_id: str,
        amount_usdc: float,
    ) -> Optional[dict]:
        """Place a Fill-Or-Kill market buy order."""
        if self._clob_client is None:
            raise RuntimeError("Call connect() before placing orders.")

        try:
            from py_clob_client.clob_types import MarketOrderArgs, OrderType
            from py_clob_client.order_builder.constants import BUY
        except ImportError as exc:
            raise ImportError("py-clob-client missing required types.") from exc

        args = MarketOrderArgs(
            token_id=token_id,
            amount=amount_usdc,
            side=BUY,
        )

        try:
            signed = self._clob_client.create_market_order(args)
            resp = self._clob_client.post_order(signed, OrderType.FOK)
        except Exception as exc:
            log.error("Order placement failed for token %s: %s", token_id, exc)
            return None

        log.info(
            "Order placed: token=%s…  amount=%.2f USDC  response=%s",
            token_id[:16], amount_usdc, resp,
        )
        return resp

    def place_order_for_prediction(
        self,
        market: dict,
        prediction: int,
        amount_usdc: float,
    ) -> Optional[dict]:
        """Choose UP or DOWN token based on prediction and place order."""
        clob_token_ids = market.get("clobTokenIds")
        if not clob_token_ids or len(clob_token_ids) < 2:
            log.error(
                "Market '%s' has no valid clobTokenIds: %s",
                market.get("slug"), clob_token_ids,
            )
            return None

        if not market.get("acceptingOrders", False):
            log.warning(
                "Market '%s' is not accepting orders — skipping trade.",
                market.get("slug"),
            )
            return None

        # clobTokenIds: index 0 = YES/UP, index 1 = NO/DOWN
        token_id = clob_token_ids[0] if prediction == 1 else clob_token_ids[1]
        direction = "UP" if prediction == 1 else "DOWN"

        log.info(
            "Placing %s order for market '%s'  token=%s…  amount=%.2f USDC",
            direction, market.get("slug"), token_id[:16], amount_usdc,
        )

        return self.place_market_buy(token_id, amount_usdc)
