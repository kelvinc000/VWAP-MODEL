# VWAP Pullback Strategy — Backtesting & Signal Analysis Framework

An end-to-end Python pipeline for detecting and evaluating VWAP pullback setups in pre-market small-cap movers. It downloads historical US equity data from S3 flat files, scans minute bars for signals, labels trade outcomes, and trains models to score signal quality.

## Pipeline

```
downloader_flatfile.py  →  signals_flatfile.py  →  models_flatfile.py
   (raw market data)         (signals.csv)          (signals_scored.csv + models)
```

| File | Purpose |
|---|---|
| `downloader_flatfile.py` | Downloads daily and minute OHLCV bars from S3 flat files (one file per day covers all US tickers), plus float, short interest, ticker reference, and news via the REST API. Computes EMAs locally. |
| `signals_flatfile.py` | Scans pre-market minute bars for the strategy setup, records entries, and labels each signal's outcome (target hit / stopped out). |
| `models_flatfile.py` | Trains a logistic regression and a random forest on the labeled signals, runs walk-forward validation, and produces a 0–100 trade score per signal. |
| `debug_ticker.py` | Traces step-by-step why a specific ticker on a specific day did or didn't produce a signal. |
| `progress_monitor.py` | Optional Tkinter dashboard showing live download progress (speed, ETA, errors, log tail). |

## Strategy rules

**Fresh mover detection**
- First appearance at or after 7:00 AM ET
- Price spikes ≥ 30% within a few candles (vs. the average of the previous 5 bars)
- Spark bar volume ≥ 10× the average pre-spark volume; pre-spark bars are quiet (< 1,000 volume each)

**Filters**
- Float ≤ 40M shares, price ≤ $100
- Not already active in the previous day's after-hours session (> 20% move)
- Post-spark pre-market volume ≥ 500K; pre-spark volume < 500K (otherwise the stock is already in play)

**Setup**
- High of day locks at the first red candle closing below VWAP (or within 2% above it) after the spark run
- Pullback starts at the first red candle after the HOD bar
- VWAP resets at 4:00 AM and accumulates from the first bar

**Entries**
- *Case 1 — pullback breaks below VWAP:* break → reclaim → red/doji retest within 2% of VWAP → next green candle closing above VWAP. Entry = candle open × 1.01 (valid only if the candle's high reaches it).
- *Case 2 — pullback holds above VWAP:* 2+ consecutive candles tapping VWAP but closing above it, then the next green candle above VWAP.
- Hard cutoff: no entries after 9:00 AM ET. Max 2 pullback attempts per ticker-day.

**Risk**
- Stop: close below VWAP (soft) or −10% from entry (hard)
- Target: HOD or +10% from entry, with a minimum 5% room from entry to target

## Requirements

- Python 3.9+
- A market data subscription that includes S3 flat file access and REST API access (the pipeline uses the `us_stocks_sip` day and minute aggregate flat files)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Setup

1. Open `downloader_flatfile.py` and fill in your credentials:

```python
API_KEY       = "YOUR_API_KEY"          # REST API key
S3_ACCESS_KEY = "YOUR_S3_ACCESS_KEY"    # S3 flat file credentials
S3_SECRET_KEY = "YOUR_S3_SECRET_KEY"
```

2. Set the data and output directories. They appear near the top of each script — update them for your machine:

```python
DATA_DIR   = Path("/path/to/trading_data_flatfile")   # downloader, signals, debug_ticker, progress_monitor
OUTPUT_DIR = Path("/path/to/model_output")            # signals, models
```

3. Set the date range for the backtest inside `downloader_flatfile.py` (see the `main()` section).

## How to run

Run the three stages in order:

```bash
# 1. Download historical data (can take a while — one flat file per trading day)
python3 downloader_flatfile.py

# Optional: watch progress in a second terminal
python3 progress_monitor.py

# 2. Scan for signals and label outcomes → signals/signals.csv
python3 signals_flatfile.py

# 3. Train models and score signals → signals/signals_scored.csv, models/*.pkl
python3 models_flatfile.py
```

To investigate a specific ticker-day:

```bash
python3 debug_ticker.py CEI 2021-09-23
```

## Output

- `signals/signals.csv` — every detected signal with entry, stop, target, features, and outcome label
- `signals/signals_scored.csv` — the same signals with a 0–100 model score
- `models/model_a.pkl`, `models/model_b.pkl` — trained logistic regression and random forest
- Console reports: win rate by feature bucket, feature importance, walk-forward validation results

## Notes

- Flat file timestamps (`window_start`) are nanoseconds since epoch (UTC); the pipeline converts them to milliseconds for signal processing.
- The downloader caches minute files and REST "not found" results, so re-runs skip work that's already done.
- All times are US/Eastern.

## Disclaimer

This project is for research and educational purposes only. It is not financial advice, and past backtested performance does not guarantee future results.
