# Polymarket BTC 5-Minute Predictor Bot

Automated trading bot for Polymarket's BTC 5-minute up/down markets. Uses a HistGradientBoosting classifier trained on Binance 1-minute BTCUSDT data to predict whether BTC will go up or down over the next 6 minutes, then places bets accordingly.

## How It Works

1. **Startup** — Loads `model.joblib` (or trains a new model if unavailable). Fetches 2000 historical 1m BTCUSDT candles from Binance REST API, then subscribes to the Binance WebSocket for live candle updates.

2. **Every minute** — A new closed candle arrives via WebSocket. The buffer is updated (FIFO — oldest candle dropped, newest appended). The model runs a prediction and logs it to `predictions.csv`.

3. **1 minute before each 5-min market** — The bot detects the upcoming Polymarket `btc-updown-5m-{timestamp}` market, computes 21 technical features from the buffer using `model.build_features()`, and feeds them to `model.predict()`. If the prediction is UP (1), it buys UP shares; if DOWN (0), it buys DOWN shares.

4. **After the market closes** — The bot resolves the trade using the Binance close price, records whether the prediction was correct, and updates rolling accuracy.

5. **Monthly retraining** — On the 1st of each month at 00:05 UTC, the bot fetches 12 months of historical data from Binance, retrains the model via `model.train_model()`, and hot-swaps the new model without downtime.

6. **Accuracy monitoring** — Rolling accuracy is tracked over a configurable window (default 20 trades). If accuracy drops below the threshold (default 50%), a Telegram alert is sent. A recovery alert fires when accuracy returns above threshold.

## Project Structure

```
poly_btc_5min_predictor/
├── model.py                 # ML model — feature engineering, training, prediction
├── bot.py                   # Main orchestrator (entry point)
├── config.py                # Loads configuration from .env
├── binance_feed.py          # Binance 1m WebSocket + 2000-candle FIFO buffer
├── polymarket_client.py     # Polymarket Gamma API + CLOB order placement
├── model_manager.py         # Model load/save/predict/retrain + monthly scheduler
├── performance_monitor.py   # Rolling accuracy tracker + Telegram alerts
├── requirements.txt         # Python dependencies
├── .env.example             # Configuration template
├── bot.log                  # Runtime log (created on first run)
├── predictions.csv          # Per-minute prediction log (created on first run)
├── trades.csv               # Resolved trade outcomes (created on first run)
└── model.joblib             # Trained model (loaded or auto-generated)
```

## Prerequisites

- Python 3.10+
- A Polygon (MATIC) wallet with USDC funded on Polymarket (not needed for dry-run)
- A Telegram bot token + chat ID (for accuracy alerts)

## Setup

### 1. Clone and install

```bash
git clone <repo-url> poly_btc_5min_predictor
cd poly_btc_5min_predictor
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Edit `.env` and fill in your values:

| Variable | Required | Description |
|---|---|---|
| `POLYMARKET_PRIVATE_KEY` | Live only | Polygon wallet private key (0x-prefixed) |
| `POLYMARKET_FUNDER_ADDRESS` | No | Proxy/funder address (leave empty for EOA wallets) |
| `TRADE_AMOUNT_USDC` | No | USDC to spend per trade (default: 10.0) |
| `TELEGRAM_BOT_TOKEN` | Yes | Telegram bot API token |
| `TELEGRAM_CHAT_ID` | Yes | Telegram chat/user ID for alerts |
| `ACCURACY_WINDOW` | No | Rolling window size for accuracy (default: 20) |
| `ACCURACY_THRESHOLD` | No | Alert if accuracy drops below this (default: 0.5) |
| `ALERT_COOLDOWN_MINUTES` | No | Minimum gap between alerts (default: 60) |
| `MODEL_PATH` | No | Path to model file (default: model.joblib) |
| `BUFFER_SIZE` | No | Candle buffer size (default: 2000) |
| `LOG_LEVEL` | No | DEBUG, INFO, WARNING, ERROR (default: INFO) |
| `DRY_RUN` | No | true/false (default: false) |

### 3. Run

```bash
# Dry run — predictions only, no orders placed
python bot.py --dry-run

# Live trading
python bot.py
```

On first run without a `model.joblib`, the bot will automatically train a new model by fetching 12 months of historical data from Binance. This takes 15-45 minutes depending on hardware.

## VPS Deployment

### DigitalOcean / any Ubuntu VPS

```bash
# SSH into your server
ssh user@your-server-ip

# Install Python
sudo apt update && sudo apt install -y python3.10 python3.10-venv python3-pip

# Clone and setup
git clone <repo-url> ~/poly_btc_5min_predictor
cd ~/poly_btc_5min_predictor
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Configure
cp .env.example .env
nano .env  # fill in your values

# Test with dry run first
python bot.py --dry-run
```

### systemd Service (auto-restart)

Create `/etc/systemd/system/poly-btc-bot.service`:

```ini
[Unit]
Description=Polymarket BTC 5-min Predictor Bot
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=your-username
WorkingDirectory=/home/your-username/poly_btc_5min_predictor
ExecStart=/home/your-username/poly_btc_5min_predictor/venv/bin/python bot.py
Restart=always
RestartSec=10
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

Then enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable poly-btc-bot
sudo systemctl start poly-btc-bot

# Check status
sudo systemctl status poly-btc-bot

# View logs
sudo journalctl -u poly-btc-bot -f
```

## Monitoring

### Real-time logs

```bash
# If running directly
tail -f bot.log

# If running via systemd
sudo journalctl -u poly-btc-bot -f
```

### Trade history

```bash
# View recent trades
tail -20 trades.csv          # live mode
tail -20 dry_run_trades.csv  # dry-run mode

# Count win rate
awk -F',' 'NR>1 {total++; if($7==1) wins++} END {printf "%.1f%% (%d/%d)\n", wins/total*100, wins, total}' trades.csv
```

### Predictions log

```bash
tail -20 predictions.csv
```

## Telegram Alerts

The bot sends alerts when:
- Rolling accuracy drops below the threshold (default 50%)
- Accuracy recovers back above threshold

Alerts respect a cooldown period (default 60 minutes) to prevent spam.

To set up a Telegram bot:
1. Message `@BotFather` on Telegram, create a new bot, copy the token
2. Message your bot, then visit `https://api.telegram.org/bot<TOKEN>/getUpdates` to find your chat ID

## Troubleshooting

| Issue | Solution |
|---|---|
| `model.joblib not found` | Bot will auto-train on first run. Wait 15-45 min. |
| `Buffer has X rows (need >= 1000)` | Buffer is still warming up. Wait for 2000 candles (~33 hours if starting from empty, but historical prefetch fills it instantly). |
| WebSocket disconnects | Normal — the bot auto-reconnects with exponential backoff (2s to 60s). |
| `Gamma API request failed` | Polymarket API may be down or the market hasn't been listed yet. The bot skips and retries next cycle. |
| `Order placement failed` | Check your wallet has USDC on Polygon. Verify `POLYMARKET_PRIVATE_KEY` is correct. |
| Low accuracy alerts | The model may need retraining, or market conditions changed. Consider triggering a manual retrain or reviewing recent trades. |
| High memory usage during retraining | Retraining processes ~525k candles. 2-4 GB RAM recommended. |
