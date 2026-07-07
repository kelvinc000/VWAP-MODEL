"""Data pipeline: downloads daily/minute OHLCV bars from S3 flat files,
plus float, short interest, reference data, and news via the REST API.

Flat file paths:
    s3://flatfiles/us_stocks_sip/day_aggs_v1/YYYY/MM/YYYY-MM-DD.csv.gz
    s3://flatfiles/us_stocks_sip/minute_aggs_v1/YYYY/MM/YYYY-MM-DD.csv.gz

Flat file schema: ticker, volume, open, close, high, low, window_start, transactions
window_start is nanoseconds since epoch (UTC); signals expects milliseconds.

Usage:
    python3 downloader_flatfile.py
"""

import io
import gzip
import time
import threading
import logging
import pytz
import pandas as pd
import numpy as np

from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# --- CONFIG ---

# REST API (float, short interest, reference, news)
API_KEY          = "YOUR_API_KEY"

# S3 Flat File credentials
S3_ACCESS_KEY    = "YOUR_S3_ACCESS_KEY"
S3_SECRET_KEY    = "YOUR_S3_SECRET_KEY"
S3_ENDPOINT      = "https://files.massive.com"
S3_BUCKET        = "flatfiles"
S3_PREFIX_DAY    = "us_stocks_sip/day_aggs_v1"
S3_PREFIX_MINUTE = "us_stocks_sip/minute_aggs_v1"

DATA_DIR         = Path("/Users/kelvinchow/Desktop/trading_data_flatfile")
MIN_VOLUME       = 10_000
EST              = pytz.timezone("America/New_York")
RATE_LIMIT_SLEEP = 0.12   # REST API calls only

# --- STATUS WRITER ---

import json as _status_json
import time as _status_time

_STATUS_PATH  = None
_STATUS_START = [0.0]
_STATUS_LAST  = [0.0]

def _write_step_status(step, done, total, speed=0, errors=0):
    global _STATUS_PATH
    if _STATUS_PATH is None:
        return
    now = _status_time.time()
    if now - _STATUS_LAST[0] < 1.5 and done < total:
        return
    _STATUS_LAST[0] = now
    pct       = done / total * 100 if total > 0 else 0
    elapsed   = now - _STATUS_START[0]
    remaining = (total - done) / speed if speed > 0 and done < total else 0
    try:
        _STATUS_PATH.write_text(_status_json.dumps({
            "step": step, "done": done, "total": total,
            "pct": round(pct, 2), "speed": round(speed, 2),
            "errors": errors, "elapsed": round(elapsed, 1),
            "eta_secs": round(remaining, 0), "ts": round(now, 1),
        }))
    except:
        pass

# --- LOGGING ---

DATA_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(DATA_DIR / "download.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# --- NOT-FOUND CACHE  (REST API only — flat files never 404 per-ticker) ---

NOT_FOUND_FILE = DATA_DIR / "not_found_tickers.txt"

def load_not_found() -> set:
    if NOT_FOUND_FILE.exists():
        return set(NOT_FOUND_FILE.read_text().splitlines())
    return set()

def save_not_found(ticker: str):
    with open(NOT_FOUND_FILE, "a") as f:
        f.write(ticker + "\n")

# --- FOLDER STRUCTURE ---

def setup_folders():
    folders = [
        DATA_DIR / "raw" / "grouped_daily",
        DATA_DIR / "raw" / "candles_premarket",
        DATA_DIR / "raw" / "candles_afterhours",
        DATA_DIR / "raw" / "float",
        DATA_DIR / "raw" / "short_interest",
        DATA_DIR / "raw" / "reference",
        DATA_DIR / "raw" / "ema",
        DATA_DIR / "raw" / "news",
        DATA_DIR / "raw" / "_minute_cache",
        DATA_DIR / "processed" / "gainer_timeline",
        DATA_DIR / "processed" / "candles",
        DATA_DIR / "processed" / "signals",
        DATA_DIR / "models",
    ]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    log.info(f"Folder structure ready at: {DATA_DIR}")

# --- UTILITIES ---

def save_parquet(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)

def load_parquet(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()

def prev_business_day(date: datetime, holidays: set) -> datetime:
    d = date - timedelta(days=1)
    while d.weekday() >= 5 or d.strftime("%Y-%m-%d") in holidays:
        d -= timedelta(days=1)
    return d

def ns_to_ms(ns) -> int:
    """Flat file window_start is nanoseconds; signals.py expects milliseconds."""
    return int(ns) // 1_000_000

def premarket_window_ns(date: datetime):
    """Return (from_ns, to_ns) for 4:00 AM – 9:30 AM EST."""
    open_4am = EST.localize(date.replace(hour=4,  minute=0,  second=0, microsecond=0))
    open_930 = EST.localize(date.replace(hour=9,  minute=30, second=0, microsecond=0))
    return int(open_4am.timestamp() * 1e9), int(open_930.timestamp() * 1e9)

def afterhours_window_ns(date: datetime):
    """Return (from_ns, to_ns) for 4:00 PM – 8:00 PM EST."""
    close_4pm = EST.localize(date.replace(hour=16, minute=0, second=0, microsecond=0))
    close_8pm = EST.localize(date.replace(hour=20, minute=0, second=0, microsecond=0))
    return int(close_4pm.timestamp() * 1e9), int(close_8pm.timestamp() * 1e9)

# --- S3 CLIENT ---

def make_s3_client():
    import boto3
    from botocore.config import Config
    session = boto3.Session(
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
    )
    return session.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        config=Config(signature_version="s3v4"),
    )

_tl_s3 = threading.local()

def get_s3_client():
    """Thread-local S3 client — one connection per worker thread."""
    if not hasattr(_tl_s3, "client"):
        _tl_s3.client = make_s3_client()
    return _tl_s3.client

def s3_key(prefix: str, date_str: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    return f"{prefix}/{dt.year}/{dt.month:02d}/{date_str}.csv.gz"

def fetch_flat_file(date_str: str, prefix: str) -> pd.DataFrame:
    """
    Download one day's flat file from S3 and return as a DataFrame.
    Returns empty DataFrame if the file doesn't exist or download fails.
    window_start column is kept in nanoseconds — callers convert as needed.
    """
    key = s3_key(prefix, date_str)
    s3  = get_s3_client()
    for attempt in range(3):
        try:
            resp = s3.get_object(Bucket=S3_BUCKET, Key=key)
            raw  = resp["Body"].read()
            with gzip.open(io.BytesIO(raw), "rt") as f:
                df = pd.read_csv(f)
            df["date"] = date_str
            return df
        except Exception as e:
            err = str(e)
            if "NoSuchKey" in err or "404" in err:
                return pd.DataFrame()   # Not available yet — normal for recent dates
            log.warning(f"S3 fetch failed {key} attempt {attempt+1}: {e}")
            time.sleep(5 * (attempt + 1))
    return pd.DataFrame()

# --- REST API WRAPPER  (float / SI / reference / news only) ---

def api_call(func, *args, not_found_ticker: str = None, **kwargs):
    not_found_cache = load_not_found()
    if not_found_ticker and not_found_ticker in not_found_cache:
        return None
    for attempt in range(5):
        try:
            result = func(*args, **kwargs)
            time.sleep(RATE_LIMIT_SLEEP)
            return result
        except Exception as e:
            err = str(e)
            if "NOT_FOUND" in err or "Ticker not found" in err:
                if not_found_ticker:
                    save_not_found(not_found_ticker)
                return None
            if "429" in err or "rate limit" in err.lower():
                log.warning("Rate limited — waiting 60s...")
                time.sleep(60)
                continue
            if ("timeout" in err.lower() or "ReadTimeout" in err
                    or "ConnectTimeout" in err or "timed out" in err.lower()):
                wait = 10 * (attempt + 1)
                log.warning(f"Timeout attempt {attempt+1}/5 — waiting {wait}s...")
                time.sleep(wait)
                continue
            log.warning(f"API error attempt {attempt+1}/5: {e}")
            if attempt < 4:
                time.sleep(3 * (attempt + 1))
    log.error(f"API call failed after 5 attempts: {func.__name__}")
    return None

_tl_rest = threading.local()

def get_rest_client():
    if not hasattr(_tl_rest, "c"):
        from massive import RESTClient
        _tl_rest.c = RESTClient(API_KEY)
    return _tl_rest.c

# --- STEP 1: TRADING DAYS ---

def get_trading_days():
    log.info("Building trading day list...")
    end_date   = datetime.now(EST) - timedelta(days=1)
    start_date = datetime(2021, 7, 1, tzinfo=EST)

    holidays = set()
    try:
        from massive import RESTClient
        from massive.rest.models import MarketHoliday
        client = RESTClient(API_KEY)
        raw_holidays = api_call(client.get_market_holidays)
        if raw_holidays:
            for h in raw_holidays:
                if isinstance(h, MarketHoliday):
                    if h.status == "closed" and h.exchange in ("NYSE", "NASDAQ"):
                        holidays.add(str(h.date))
    except Exception as e:
        log.warning(f"Could not fetch holidays: {e} — using weekdays only")

    trading_days = []
    current = start_date.replace(hour=0, minute=0, second=0, microsecond=0)
    while current <= end_date:
        date_str = current.strftime("%Y-%m-%d")
        if current.weekday() < 5 and date_str not in holidays:
            trading_days.append(current)
        current += timedelta(days=1)

    log.info(f"Found {len(trading_days)} trading days: "
             f"{trading_days[0].strftime('%Y-%m-%d')} -> {trading_days[-1].strftime('%Y-%m-%d')}")
    return trading_days, holidays

# --- STEP 2: DAILY GROUPED BARS  — one S3 file per day, all tickers ---

def download_grouped_daily(trading_days: list, max_workers: int = 20):
    """
    Download day_aggs flat files from S3. Each file has all US stocks for
    that day. We save a per-day parquet that downstream steps (Step 3) read
    to find top gainers. max_workers=20 is deliberate — files are ~10-50 MB
    each and too many concurrent S3 downloads can cause timeouts.
    """
    log.info("=" * 60)
    log.info("STEP 2: Downloading daily grouped bars from S3 flat files...")
    _write_step_status("Step 2: Grouped daily bars", 0, 1)

    todo = []
    for day in trading_days:
        date_str = day.strftime("%Y-%m-%d")
        out_path = DATA_DIR / "raw" / "grouped_daily" / f"{date_str}.parquet"
        if not out_path.exists():
            todo.append((date_str, out_path))

    log.info(f"{len(todo)} days to download "
             f"(skipping {len(trading_days) - len(todo)} already done) | {max_workers} workers")

    if not todo:
        return

    def fetch_day(args):
        date_str, out_path = args
        df = fetch_flat_file(date_str, S3_PREFIX_DAY)
        if df.empty:
            return date_str

        # Convert window_start (ns) -> timestamp (ms) for codebase consistency
        df["timestamp"] = df["window_start"].apply(ns_to_ms)
        df = df.dropna(subset=["ticker", "close"])
        df = df[df["volume"] >= MIN_VOLUME]

        save_parquet(df, out_path)
        return date_str

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_day, item): item for item in todo}
        pbar    = tqdm(total=len(todo), desc="Grouped daily bars (S3)")
        done    = 0
        for future in as_completed(futures):
            future.result()
            done += 1
            pbar.update(1)
            _write_step_status("Step 2: Grouped daily bars", done, len(todo),
                               done / max(time.time() - pbar.start_t, 0.001))
        pbar.close()

def check_and_backfill_coverage(trading_days: list, max_workers: int = 20):
    """
    After download_grouped_daily runs, check which trading days are still
    missing their daily parquet file. Prints a full report and retries
    downloading the missing ones from S3.

    A day can be missing because:
      - S3 flat file wasn't available yet when the downloader first ran
      - Download failed silently (S3 timeout, network blip)
      - Day was added to the trading_days list after the initial run

    Days that are missing AND unavailable on S3 are flagged separately
    (e.g. very recent dates where Massive hasn't published the file yet).
    """
    log.info("=" * 60)
    log.info("COVERAGE CHECK: Verifying all trading days are downloaded...")

    daily_dir = DATA_DIR / "raw" / "grouped_daily"
    missing   = []
    present   = []

    for day in trading_days:
        date_str = day.strftime("%Y-%m-%d")
        path     = daily_dir / f"{date_str}.parquet"
        if path.exists():
            present.append(date_str)
        else:
            missing.append((date_str, path))

    coverage_pct = len(present) / len(trading_days) * 100
    log.info(f"  Present : {len(present):,} / {len(trading_days):,} days  ({coverage_pct:.1f}%)")
    log.info(f"  Missing : {len(missing):,} days")

    if not missing:
        log.info("  ✓ Full coverage — no gaps")
        return

    # Print the missing dates
    log.info(f"\n  Missing dates:")
    for date_str, _ in missing:
        log.info(f"    {date_str}")

    # Retry downloading the missing ones
    log.info(f"\n  Retrying {len(missing)} missing days from S3...")
    still_missing = []

    def retry_fetch(args):
        date_str, out_path = args
        df = fetch_flat_file(date_str, S3_PREFIX_DAY)
        if df.empty:
            return date_str, False   # Not available on S3
        df["timestamp"] = df["window_start"].apply(ns_to_ms)
        df = df.dropna(subset=["ticker", "close"])
        df = df[df["volume"] >= MIN_VOLUME]
        save_parquet(df, out_path)
        return date_str, True

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(retry_fetch, item): item for item in missing}
        pbar    = tqdm(total=len(missing), desc="Backfilling missing days")
        recovered = 0
        for future in as_completed(futures):
            date_str, success = future.result()
            if success:
                recovered += 1
            else:
                still_missing.append(date_str)
            pbar.update(1)
        pbar.close()

    log.info(f"\n  Recovered : {recovered} days")
    log.info(f"  Still missing (not on S3 yet): {len(still_missing)} days")
    if still_missing:
        log.info("  The following dates are not yet available on S3:")
        for d in sorted(still_missing):
            log.info(f"    {d}  ← S3 file unavailable (too recent or market holiday)")

    log.info("=" * 60)


# --- STEP 3: IDENTIFY TOP GAINERS  — pure local computation, no network ---

def identify_top_gainers(trading_days: list, holidays: set) -> dict:
    log.info("=" * 60)
    log.info("STEP 3: Identifying top gainers per day...")
    _write_step_status("Step 3: Finding top gainers", 0, 1)

    universe_path = DATA_DIR / "raw" / "grouped_daily" / "gainers_universe.parquet"
    existing_df   = load_parquet(universe_path)
    completed     = set(existing_df["date"].unique()) if not existing_df.empty else set()

    gainer_universe = {}
    if not existing_df.empty:
        for date_str, group in existing_df.groupby("date"):
            gainer_universe[date_str] = group["ticker"].tolist()

    new_rows        = []
    days_to_process = [d for d in trading_days if d.strftime("%Y-%m-%d") not in completed]
    log.info(f"{len(days_to_process)} days to process (skipping {len(completed)} already done)")

    for i, day in enumerate(tqdm(days_to_process, desc="Finding top gainers")):
        date_str = day.strftime("%Y-%m-%d")
        prev_day = prev_business_day(day, holidays)
        prev_str = prev_day.strftime("%Y-%m-%d")

        today_path = DATA_DIR / "raw" / "grouped_daily" / f"{date_str}.parquet"
        if not today_path.exists():
            continue

        # Walk back from prev_day until we find a daily file that actually exists
        # (handles missing files due to holidays, S3 gaps, or failed downloads)
        lookback_day = prev_day
        prev_path    = None
        for _ in range(10):   # look back up to 10 trading days
            candidate = DATA_DIR / "raw" / "grouped_daily" / f"{lookback_day.strftime('%Y-%m-%d')}.parquet"
            if candidate.exists():
                prev_path = candidate
                break
            lookback_day = prev_business_day(lookback_day, holidays)

        if prev_path is None:
            continue

        today_df = load_parquet(today_path)
        prev_df  = load_parquet(prev_path)
        if today_df.empty or prev_df.empty:
            continue

        prev_closes = dict(zip(prev_df["ticker"], prev_df["close"]))

        candidates = []
        for _, row in today_df.iterrows():
            ticker     = str(row.get("ticker", "") or "")
            open_price = row.get("open") or 0
            volume     = row.get("volume") or 0
            prev_close = prev_closes.get(ticker, 0)

            if not prev_close or prev_close <= 0:
                continue
            if volume < MIN_VOLUME:
                continue
            if len(ticker) > 5 or any(c in ticker for c in [".", "/", "+"]):
                continue

            gap_pct        = (open_price - prev_close) / prev_close * 100
            day_high       = row.get("high", open_price) or open_price
            intraday_move  = (day_high - prev_close) / prev_close * 100 if prev_close > 0 else 0
            move_from_open = (day_high - open_price)  / open_price  * 100 if open_price > 0 else 0

            # Qualify if ANY of:
            #  1. Opened with 5%+ gap
            #  2. Moved 20%+ from prev close intraday
            #  3. Moved 15%+ from open intraday (catches pre-market spikes with flat open)
            if not (gap_pct >= 5.0 or intraday_move >= 20.0 or move_from_open >= 15.0):
                continue

            candidates.append({
                "ticker"        : ticker,
                "date"          : date_str,
                "prev_close"    : prev_close,
                "open"          : open_price,
                "close"         : row.get("close"),
                "volume"        : volume,
                "gap_pct"       : gap_pct,
                "intraday_move" : round(intraday_move, 2),
                "move_from_open": round(move_from_open, 2),
            })

        if not candidates:
            continue

        candidates.sort(key=lambda x: x.get("intraday_move", x["gap_pct"]), reverse=True)
        gainer_universe[date_str] = [c["ticker"] for c in candidates]
        new_rows.extend(candidates)

        if new_rows and i % 50 == 0:
            checkpoint = pd.concat(
                [existing_df, pd.DataFrame(new_rows)], ignore_index=True
            ).drop_duplicates(subset=["ticker", "date"])
            save_parquet(checkpoint, universe_path)
            _write_step_status("Step 3: Finding top gainers", i, len(days_to_process))

    if new_rows:
        final_df = pd.concat(
            [existing_df, pd.DataFrame(new_rows)], ignore_index=True
        ).drop_duplicates(subset=["ticker", "date"])
        save_parquet(final_df, universe_path)

    total = sum(len(v) for v in gainer_universe.values())
    log.info(f"Gainer universe: {len(gainer_universe)} days, {total} ticker-days")
    return gainer_universe

# --- MINUTE FILE CACHE  — download once, reuse for pre-market and after-hours ---

def load_minute_flat_file(date_str: str) -> pd.DataFrame:
    """
    Download and cache the full minute flat file for a given date.
    Saved to raw/_minute_cache/YYYY-MM-DD.parquet so pre-market (Step 4)
    and after-hours (Step 5) can reuse the same download.
    window_start kept in nanoseconds in the cache; callers filter on it.
    """
    cache_path = DATA_DIR / "raw" / "_minute_cache" / f"{date_str}.parquet"

    if cache_path.exists():
        return pd.read_parquet(cache_path)

    df = fetch_flat_file(date_str, S3_PREFIX_MINUTE)
    if df.empty:
        return df

    # Add ms timestamp column for compatibility with signals.py
    df["timestamp"] = df["window_start"].apply(ns_to_ms)
    df = df.dropna(subset=["ticker", "close"])
    save_parquet(df, cache_path)
    return df


def slice_and_save_tickers(
    full_df: pd.DataFrame,
    tickers: list,
    date_str: str,
    from_ns: int,
    to_ns: int,
    out_dir: Path,
) -> int:
    """
    Filter full_df to [from_ns, to_ns] window and write one parquet per ticker.
    Skips tickers whose output file already exists.
    Returns count of files written.
    """
    written = 0
    window  = full_df[
        (full_df["window_start"] >= from_ns) &
        (full_df["window_start"] <= to_ns)
    ]
    for ticker in tickers:
        out_path = out_dir / date_str / f"{ticker}.parquet"
        if out_path.exists():
            continue
        ticker_df = window[window["ticker"] == ticker]
        if ticker_df.empty:
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ticker_df.to_parquet(out_path, index=False)
        written += 1
    return written

# --- STEP 4: PRE-MARKET BARS  — sliced from minute flat file, 4AM-9:30AM ---

def download_premarket_bars(gainer_universe: dict, max_workers: int = 20):
    """
    For each trading day in the gainer universe:
      1. Download (or load from cache) the full minute flat file for that day
      2. Filter to 4:00 AM - 9:30 AM EST
      3. Write one parquet per gainer ticker

    One S3 download covers ALL tickers for the day — no per-ticker API calls.
    """
    log.info("=" * 60)
    log.info("STEP 4: Slicing pre-market bars (4AM-9:30AM) from minute flat files...")
    _write_step_status("Step 4: Pre-market bars", 0, 1)

    unique_dates = sorted(gainer_universe.keys())
    out_base     = DATA_DIR / "raw" / "candles_premarket"
    log.info(f"{len(unique_dates)} dates to process | {max_workers} workers")

    def process_date(date_str):
        day     = datetime.strptime(date_str, "%Y-%m-%d")
        from_ns, to_ns = premarket_window_ns(day)
        tickers = gainer_universe[date_str]

        missing = [t for t in tickers
                   if not (out_base / date_str / f"{t}.parquet").exists()]
        if not missing:
            return 0

        df = load_minute_flat_file(date_str)
        if df.empty:
            return 0

        return slice_and_save_tickers(df, missing, date_str, from_ns, to_ns, out_base)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_date, d): d for d in unique_dates}
        pbar    = tqdm(total=len(unique_dates), desc="Pre-market bars (S3)")
        done    = 0; total_written = 0
        for future in as_completed(futures):
            total_written += future.result() or 0
            done += 1
            pbar.update(1)
            _write_step_status("Step 4: Pre-market bars", done, len(unique_dates),
                               done / max(time.time() - pbar.start_t, 0.001))
        pbar.close()

    log.info(f"Pre-market bars complete: {total_written} ticker files written")

# --- STEP 5: AFTER-HOURS BARS  — sliced from prev-day minute flat file, 4PM-8PM ---

def download_afterhours_bars(gainer_universe: dict, holidays: set,
                              max_workers: int = 20):
    """
    For each ticker that appeared as a gainer on a given day, fetch
    the PREVIOUS day's after-hours session (4PM-8PM EST).
    Uses the same minute flat file cache as Step 4.
    """
    log.info("=" * 60)
    log.info("STEP 5: Slicing after-hours bars (4PM-8PM prev day) from minute flat files...")
    _write_step_status("Step 5: After-hours bars", 0, 1)

    # Build prev_date -> tickers mapping (deduplicated)
    prev_date_map: dict = {}
    for date_str, tickers in gainer_universe.items():
        day      = datetime.strptime(date_str, "%Y-%m-%d")
        prev_day = prev_business_day(day, holidays)
        prev_str = prev_day.strftime("%Y-%m-%d")
        prev_date_map.setdefault(prev_str, set()).update(tickers)

    unique_prev_dates = sorted(prev_date_map.keys())
    out_base          = DATA_DIR / "raw" / "candles_afterhours"
    log.info(f"{len(unique_prev_dates)} prev-dates to process | {max_workers} workers")

    def process_prev_date(prev_str):
        day     = datetime.strptime(prev_str, "%Y-%m-%d")
        from_ns, to_ns = afterhours_window_ns(day)
        tickers = list(prev_date_map[prev_str])

        missing = [t for t in tickers
                   if not (out_base / prev_str / f"{t}.parquet").exists()]
        if not missing:
            return 0

        df = load_minute_flat_file(prev_str)
        if df.empty:
            return 0

        return slice_and_save_tickers(df, missing, prev_str, from_ns, to_ns, out_base)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_prev_date, d): d for d in unique_prev_dates}
        pbar    = tqdm(total=len(unique_prev_dates), desc="After-hours bars (S3)")
        done    = 0; total_written = 0
        for future in as_completed(futures):
            total_written += future.result() or 0
            done += 1
            pbar.update(1)
            _write_step_status("Step 5: After-hours bars", done, len(unique_prev_dates),
                               done / max(time.time() - pbar.start_t, 0.001))
        pbar.close()

    log.info(f"After-hours bars complete: {total_written} ticker files written")

# --- STEP 6: FREE FLOAT  — REST API (unchanged) ---

def download_float(gainer_universe: dict, max_workers: int = 100):
    log.info("=" * 60)
    log.info("STEP 6: Fetching free float data (REST API)...")
    _write_step_status("Step 6: Float data", 0, 1)

    float_path  = DATA_DIR / "raw" / "float" / "float_data.parquet"
    existing    = load_parquet(float_path)
    fetched     = set(existing["ticker"].tolist()) if not existing.empty else set()
    not_found   = load_not_found()
    all_tickers = set(t for tickers in gainer_universe.values() for t in tickers)
    todo        = list(all_tickers - fetched - not_found)
    log.info(f"{len(todo)} tickers need float data | {max_workers} workers")

    _lock    = threading.Lock()
    new_rows = []

    def fetch_float(ticker):
        for attempt in range(4):
            try:
                tc     = get_rest_client()
                result = api_call(tc.list_stocks_floats, ticker=ticker,
                                  limit="10", sort="ticker.asc",
                                  not_found_ticker=ticker)
                if not result:
                    return None
                for item in result:
                    row = {
                        "ticker"            : getattr(item, "ticker", ticker),
                        "free_float"        : getattr(item, "free_float", None),
                        "free_float_percent": getattr(item, "free_float_percent", None),
                        "effective_date"    : getattr(item, "effective_date", None),
                    }
                    with _lock:
                        new_rows.append(row)
                    return row
            except Exception as e:
                err = str(e)
                if "429" in err:             time.sleep(10 * (attempt + 1)); continue
                if "timeout" in err.lower(): time.sleep(5  * (attempt + 1)); continue
                time.sleep(2 * (attempt + 1))
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_float, t): t for t in todo}
        pbar    = tqdm(total=len(todo), desc="Fetching float")
        done    = 0
        for future in as_completed(futures):
            future.result(); done += 1; pbar.update(1)
            _write_step_status("Step 6: Float data", done, len(todo),
                               done / max(time.time() - pbar.start_t, 0.001))
        pbar.close()

    if new_rows:
        updated = pd.concat([existing, pd.DataFrame(new_rows)],
                            ignore_index=True).drop_duplicates(subset=["ticker"], keep="last")
        save_parquet(updated, float_path)
        log.info(f"Float data saved: {len(updated)} tickers")

# --- STEP 7: SHORT INTEREST  — REST API (unchanged) ---

def download_short_interest(gainer_universe: dict, max_workers: int = 100):
    log.info("=" * 60)
    log.info("STEP 7: Fetching short interest data (REST API)...")
    _write_step_status("Step 7: Short interest", 0, 1)

    si_path     = DATA_DIR / "raw" / "short_interest" / "short_interest.parquet"
    existing    = load_parquet(si_path)
    fetched     = set(existing["ticker"].tolist()) if not existing.empty else set()
    not_found   = load_not_found()
    all_tickers = set(t for tickers in gainer_universe.values() for t in tickers)
    todo        = list(all_tickers - fetched - not_found)
    log.info(f"{len(todo)} tickers need short interest | {max_workers} workers")

    _lock    = threading.Lock()
    new_rows = []

    def fetch_si(ticker):
        for attempt in range(4):
            try:
                tc     = get_rest_client()
                result = api_call(tc.list_short_interest, ticker=ticker,
                                  limit=10, sort="settlement_date.desc",
                                  not_found_ticker=ticker)
                if not result:
                    return None
                for item in result:
                    row = {
                        "ticker"          : getattr(item, "ticker", ticker),
                        "short_interest"  : getattr(item, "short_interest", None),
                        "days_to_cover"   : getattr(item, "days_to_cover", None),
                        "avg_daily_volume": getattr(item, "avg_daily_volume", None),
                        "settlement_date" : getattr(item, "settlement_date", None),
                    }
                    with _lock:
                        new_rows.append(row)
                    return row
            except Exception as e:
                err = str(e)
                if "429" in err:             time.sleep(10 * (attempt + 1)); continue
                if "timeout" in err.lower(): time.sleep(5  * (attempt + 1)); continue
                time.sleep(2 * (attempt + 1))
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_si, t): t for t in todo}
        pbar    = tqdm(total=len(todo), desc="Fetching short interest")
        done    = 0
        for future in as_completed(futures):
            future.result(); done += 1; pbar.update(1)
            _write_step_status("Step 7: Short interest", done, len(todo),
                               done / max(time.time() - pbar.start_t, 0.001))
        pbar.close()

    if new_rows:
        updated = pd.concat([existing, pd.DataFrame(new_rows)],
                            ignore_index=True).drop_duplicates(subset=["ticker"], keep="last")
        save_parquet(updated, si_path)
        log.info(f"Short interest saved: {len(updated)} tickers")

# --- STEP 8: TICKER REFERENCE  — REST API (unchanged) ---

def download_ticker_reference(gainer_universe: dict, max_workers: int = 100):
    log.info("=" * 60)
    log.info("STEP 8: Fetching ticker reference data (REST API)...")
    _write_step_status("Step 8: Reference data", 0, 1)

    ref_path    = DATA_DIR / "raw" / "reference" / "ticker_reference.parquet"
    existing    = load_parquet(ref_path)
    fetched     = set(existing["ticker"].tolist()) if not existing.empty else set()
    not_found   = load_not_found()
    all_tickers = set(t for tickers in gainer_universe.values() for t in tickers)
    todo        = list(all_tickers - fetched - not_found)
    log.info(f"{len(todo)} tickers to fetch | {max_workers} workers")

    _lock    = threading.Lock()
    new_rows = []
    _ckpt    = [0]

    def checkpoint():
        if new_rows:
            updated = pd.concat([existing, pd.DataFrame(new_rows)],
                                ignore_index=True).drop_duplicates(subset=["ticker"], keep="last")
            save_parquet(updated, ref_path)

    def fetch_ref(ticker):
        for attempt in range(4):
            try:
                tc     = get_rest_client()
                result = api_call(tc.get_ticker_details, ticker, not_found_ticker=ticker)
                if not result:
                    return None
                row = {
                    "ticker"          : ticker,
                    "name"            : getattr(result, "name", None),
                    "type"            : getattr(result, "type", None),
                    "primary_exchange": getattr(result, "primary_exchange", None),
                    "market_cap"      : getattr(result, "market_cap", None),
                    "sic_description" : getattr(result, "sic_description", None),
                    "active"          : getattr(result, "active", None),
                }
                with _lock:
                    new_rows.append(row)
                    _ckpt[0] += 1
                    if _ckpt[0] % 500 == 0:
                        checkpoint()
                return row
            except Exception as e:
                err = str(e)
                if "429" in err:             time.sleep(10 * (attempt + 1)); continue
                if "timeout" in err.lower(): time.sleep(5  * (attempt + 1)); continue
                time.sleep(2 * (attempt + 1))
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_ref, t): t for t in todo}
        pbar    = tqdm(total=len(todo), desc="Fetching ticker reference")
        done    = 0
        for future in as_completed(futures):
            future.result(); done += 1; pbar.update(1)
            _write_step_status("Step 8: Reference data", done, len(todo),
                               done / max(time.time() - pbar.start_t, 0.001))
        pbar.close()

    checkpoint()
    log.info(f"Ticker reference saved: {len(new_rows)} new tickers")

# --- STEP 9: EMA  — computed locally from pre-market minute bars (no API) ---

def compute_ema_local(gainer_universe: dict, max_workers: int = 50):
    """
    Compute EMA(9), EMA(20), EMA(200) locally from the pre-market minute bars
    saved in Step 4. No API calls needed at all.

    Uses the standard exponential moving average formula:
        EMA_t = close_t * k + EMA_(t-1) * (1 - k),  k = 2 / (window + 1)
    Seeded from the first bar's close price.

    Output format: parquet with [ticker, date, timestamp, value, window]
    which matches what signals.py's load_ema200() expects.
    """
    log.info("=" * 60)
    log.info("STEP 9: Computing EMA (9, 20, 200) locally from pre-market bars...")
    _write_step_status("Step 9: EMA indicators", 0, 1)

    windows        = [9, 20, 200]
    premarket_base = DATA_DIR / "raw" / "candles_premarket"

    todo = [
        (date_str, ticker, w,
         DATA_DIR / "raw" / "ema" / date_str / f"{ticker}_ema{w}.parquet")
        for date_str, tickers in gainer_universe.items()
        for ticker in tickers
        for w in windows
    ]
    todo = [(d, t, w, p) for d, t, w, p in todo if not p.exists()]
    log.info(f"{len(todo)} EMA series to compute | {max_workers} workers")

    def compute_one(args):
        date_str, ticker, window, out_path = args
        bars_path = premarket_base / date_str / f"{ticker}.parquet"
        if not bars_path.exists():
            return False
        try:
            df = pd.read_parquet(bars_path).sort_values("timestamp")
            if df.empty or len(df) < 2:
                return False

            closes = df["close"].values.astype(float)
            k      = 2.0 / (window + 1)
            ema    = np.empty(len(closes))
            ema[0] = closes[0]
            for i in range(1, len(closes)):
                ema[i] = closes[i] * k + ema[i - 1] * (1 - k)

            result = pd.DataFrame({
                "ticker"   : ticker,
                "date"     : date_str,
                "timestamp": df["timestamp"].values,
                "value"    : ema,
                "window"   : window,
            })
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result.to_parquet(out_path, index=False)
            return True
        except Exception as e:
            log.warning(f"EMA compute failed {ticker} {date_str} w={window}: {e}")
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(compute_one, item): item for item in todo}
        pbar    = tqdm(total=len(todo), desc="Computing EMA")
        done    = 0
        for future in as_completed(futures):
            future.result(); done += 1; pbar.update(1)
            _write_step_status("Step 9: EMA indicators", done, len(todo),
                               done / max(time.time() - pbar.start_t, 0.001))
        pbar.close()

    log.info("EMA computation complete")

# --- STEP 10: NEWS  — REST API (unchanged) ---

def download_news(gainer_universe: dict, max_workers: int = 20):
    log.info("=" * 60)
    log.info("STEP 10: Fetching news (REST API)...")
    _write_step_status("Step 10: News", 0, 1)

    todo = [
        (date_str, ticker,
         DATA_DIR / "raw" / "news" / date_str / f"{ticker}.parquet")
        for date_str, tickers in gainer_universe.items()
        for ticker in tickers
        if not (DATA_DIR / "raw" / "news" / date_str / f"{ticker}.parquet").exists()
    ]
    log.info(f"{len(todo)} news files to download | {max_workers} workers")

    def fetch_news(args):
        date_str, ticker, out_path = args
        from massive.rest.models import TickerNews
        for attempt in range(4):
            try:
                tc   = get_rest_client()
                rows = []
                for item in tc.list_ticker_news(ticker=ticker, published_utc=date_str,
                                                order="asc", limit="50",
                                                sort="published_utc"):
                    if isinstance(item, TickerNews):
                        sentiment = None
                        if hasattr(item, "insights") and item.insights:
                            for ins in item.insights:
                                if getattr(ins, "ticker", None) == ticker:
                                    sentiment = getattr(ins, "sentiment", None)
                                    break
                        rows.append({
                            "ticker"       : ticker,
                            "date"         : date_str,
                            "published_utc": getattr(item, "published_utc", None),
                            "title"        : getattr(item, "title", None),
                            "description"  : getattr(item, "description", None),
                            "sentiment"    : sentiment,
                            "keywords"     : str(getattr(item, "keywords", [])),
                            "publisher"    : getattr(item.publisher, "name", None)
                                            if hasattr(item, "publisher") else None,
                            "article_url"  : getattr(item, "article_url", None),
                        })
                save_parquet(
                    pd.DataFrame(rows) if rows
                    else pd.DataFrame(columns=["ticker", "date"]),
                    out_path,
                )
                return True
            except Exception as e:
                err = str(e)
                if "429" in err:             time.sleep(10 * (attempt + 1)); continue
                if "timeout" in err.lower(): time.sleep(5  * (attempt + 1)); continue
                time.sleep(2 * (attempt + 1))
        return False

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_news, item): item for item in todo}
        pbar    = tqdm(total=len(todo), desc="Fetching news")
        done    = 0
        for future in as_completed(futures):
            future.result(); done += 1; pbar.update(1)
            _write_step_status("Step 10: News", done, len(todo),
                               done / max(time.time() - pbar.start_t, 0.001))
        pbar.close()

# --- MAIN ---

def main():
    import sys
    setup_folders()

    if "--fresh" in sys.argv:
        import shutil
        print("--fresh flag detected: clearing all previous data...")
        for d in [
            DATA_DIR / "raw" / "grouped_daily",
            DATA_DIR / "raw" / "candles_premarket",
            DATA_DIR / "raw" / "candles_afterhours",
            DATA_DIR / "raw" / "float",
            DATA_DIR / "raw" / "short_interest",
            DATA_DIR / "raw" / "reference",
            DATA_DIR / "raw" / "ema",
            DATA_DIR / "raw" / "news",
            DATA_DIR / "raw" / "_minute_cache",
            DATA_DIR / "processed",
        ]:
            if d.exists():
                shutil.rmtree(d)
                print(f"Cleared {d}")
        for f in [DATA_DIR / "download.log", DATA_DIR / "not_found_tickers.txt"]:
            if f.exists():
                f.unlink()
                print(f"Cleared {f}")
        setup_folders()
        print("Folder structure recreated — starting fresh download")
    else:
        print("Resuming download (skipping existing files)...")
        print("  Use --fresh to clear all data and restart from scratch")

    # Verify boto3
    try:
        import boto3
    except ImportError:
        print("ERROR: boto3 not installed. Run:  pip install boto3")
        return

    # Verify S3 connectivity before doing anything else
    try:
        s3   = make_s3_client()
        resp = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=S3_PREFIX_DAY + "/", MaxKeys=1)
        log.info(f"S3 connection OK — bucket '{S3_BUCKET}' accessible")
    except Exception as e:
        log.error(f"S3 connection failed: {e}")
        log.error("Check S3_ACCESS_KEY, S3_SECRET_KEY, and S3_ENDPOINT")
        return

    # Status writer
    global _STATUS_PATH, _STATUS_START
    _STATUS_PATH  = DATA_DIR / "download_status.json"
    _STATUS_START = [time.time()]
    try:
        if _STATUS_PATH.exists():
            _STATUS_PATH.unlink()
    except:
        pass
    _write_step_status("Starting...", 0, 1)

    # Fresh log handler
    log_path = DATA_DIR / "download.log"
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )

    # Raise macOS file descriptor limit
    import resource
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 8192), hard))
        new_soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        log.info(f"File descriptor limit: {soft} -> {new_soft}")
    except Exception as e:
        log.warning(f"Could not increase file descriptor limit: {e}")

    log.info("=" * 60)
    log.info("MASSIVE FLAT FILE DATA PIPELINE — STARTING (v3)")
    log.info(f"Data directory : {DATA_DIR}")
    log.info(f"S3 endpoint    : {S3_ENDPOINT}")
    log.info(f"S3 bucket      : {S3_BUCKET}")
    log.info("Steps 2-5 use S3 flat files. Steps 6-10 use REST API.")
    log.info("Step 9 (EMA) computed locally — no API calls.")
    log.info("=" * 60)

    trading_days, holidays = get_trading_days()
    download_grouped_daily(trading_days)
    check_and_backfill_coverage(trading_days)
    gainer_universe = identify_top_gainers(trading_days, holidays)
    download_premarket_bars(gainer_universe)
    download_afterhours_bars(gainer_universe, holidays)
    download_float(gainer_universe)
    download_short_interest(gainer_universe)
    download_ticker_reference(gainer_universe)
    compute_ema_local(gainer_universe)
    download_news(gainer_universe)

    total_ticker_days = sum(len(v) for v in gainer_universe.values())
    unique_tickers    = set(t for v in gainer_universe.values() for t in v)
    not_found_count   = len(load_not_found())

    log.info("=" * 60)
    log.info("DOWNLOAD COMPLETE")
    log.info(f"Trading days       : {len(trading_days)}")
    log.info(f"Total ticker-days  : {total_ticker_days}")
    log.info(f"Unique tickers     : {len(unique_tickers)}")
    log.info(f"Delisted (skipped) : {not_found_count}")
    log.info(f"Data saved at      : {DATA_DIR}")
    log.info("=" * 60)
    log.info("Next step: run signals.py")


if __name__ == "__main__":
    main()
