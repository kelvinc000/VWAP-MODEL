"""VWAP pullback signal detector.

Scans pre-market minute bars for fresh movers, locks the high of day,
tracks the pullback to VWAP, and records entries with outcome labels.
Full strategy rules are documented in the README.

Usage:
    python3 signals_flatfile.py
"""

import pandas as pd
import numpy as np
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import pytz
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import tqdm

# --- CONFIG ---

DATA_DIR              = Path("/Users/kelvinchow/Desktop/trading_data_flatfile")
OUTPUT_DIR            = Path("/Users/kelvinchow/Desktop/DT model")
SIGNALS_PATH          = OUTPUT_DIR / "signals" / "signals.csv"
EST                   = pytz.timezone("America/New_York")
VWAP_RETEST_PCT       = 0.01    # 1% threshold (used in vwap_retest function)
ENTRY_SLIPPAGE        = 0.01    # Enter at 1% above open
MIN_ROOM_TO_TARGET    = 5.0     # Minimum 5% room to target
STOP_PCT              = 0.10    # 10% hard stop
TARGET_PCT            = 0.10    # 10% profit target
MAX_FLOAT             = 50_000_000
MAX_PRICE             = 100.0   # Skip stocks over $100
CUTOFF_HOUR           = 9       # Hard cutoff 9:00 AM
CUTOFF_MIN            = 0

# Filter counters — reset each run, logged at completion
_fc = {
    "too_short"          : 0,
    "warrant"            : 0,
    "price_over_100"     : 0,
    "float_over_40m"     : 0,
    "afterhours_active"  : 0,
    "pre7am_move"        : 0,
    "no_spark"           : 0,
    "late_spark_pos"     : 0,
    "no_post_spark"      : 0,
    "lod_break"          : 0,
    "low_reclaim_vol"    : 0,
    "high_pre_spark_vol" : 0,
    "too_late_45m"       : 0,
    "high_vol_ratio"     : 0,
    "no_room"            : 0,
}

# --- LOGGING ---

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "signals").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT_DIR / "signals.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# --- LOAD SUPPORT DATA ---

def load_support_data():
    float_df = pd.DataFrame()
    si_df    = pd.DataFrame()
    ref_df   = pd.DataFrame()

    fp = DATA_DIR / "raw" / "float"          / "float_data.parquet"
    sp = DATA_DIR / "raw" / "short_interest" / "short_interest.parquet"
    rp = DATA_DIR / "raw" / "reference"      / "ticker_reference.parquet"

    if fp.exists(): float_df = pd.read_parquet(fp).set_index("ticker")
    if sp.exists(): si_df    = pd.read_parquet(sp).set_index("ticker")
    if rp.exists(): ref_df   = pd.read_parquet(rp).set_index("ticker")

    log.info(f"Support data — float:{len(float_df)} SI:{len(si_df)} ref:{len(ref_df)}")
    return float_df, si_df, ref_df


def load_gainer_universe() -> dict:
    path = DATA_DIR / "raw" / "grouped_daily" / "gainers_universe.parquet"
    if not path.exists():
        raise FileNotFoundError("Run downloader.py first")
    df = pd.read_parquet(path)
    universe = {}
    for date_str, group in df.groupby("date"):
        universe[str(date_str)] = group["ticker"].tolist()
    log.info(f"Gainer universe: {len(universe)} trading days")
    return universe

# --- LOAD + PREPARE BARS ---

def load_bars(ticker: str, date_str: str) -> pd.DataFrame:
    path = DATA_DIR / "raw" / "candles_premarket" / date_str / f"{ticker}.parquet"
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_parquet(path)
    if df.empty:
        return pd.DataFrame()

    # Normalise timestamp — flat files use window_start (nanoseconds, 16-digit)
    # Downloader cache adds timestamp (milliseconds, 13-digit)
    # Detect and convert to ms
    if "timestamp" not in df.columns and "window_start" in df.columns:
        df = df.rename(columns={"window_start": "timestamp"})
    if "timestamp" not in df.columns:
        return pd.DataFrame()
    if int(df["timestamp"].iloc[0]) > 1e15:   # nanoseconds → milliseconds
        df["timestamp"] = df["timestamp"] // 1_000_000

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Datetime in Eastern
    df["dt"] = (pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                  .dt.tz_convert(EST))

    # Keep 4AM–9:30AM bars
    df = df[
        (df["dt"].dt.hour >= 4) &
        (
            (df["dt"].dt.hour < 9) |
            ((df["dt"].dt.hour == 9) & (df["dt"].dt.minute <= 30))
        )
    ].reset_index(drop=True)

    if df.empty:
        return pd.DataFrame()

    df["volume"] = df["volume"].fillna(0)

    # Cumulative VWAP from 4AM
    tp          = (df["high"] + df["low"] + df["close"]) / 3
    cum_tpv     = (tp * df["volume"]).cumsum()
    cum_vol     = df["volume"].cumsum().replace(0, np.nan)
    df["vwap"]  = (cum_tpv / cum_vol).fillna(df["close"])

    # Candle flags
    df["is_green"] = df["close"] > df["open"]
    df["is_red"]   = df["close"] < df["open"]
    df["is_doji"]  = (
        (df["open"] > 0) &
        (abs(df["close"] - df["open"]) / df["open"] < 0.01) &
        (df["high"] > df[["open","close"]].max(axis=1) * 1.01) &
        (df["low"]  < df[["open","close"]].min(axis=1) * 0.99)
    )

    # Minutes since midnight
    df["minute_of_day"] = df["dt"].dt.hour * 60 + df["dt"].dt.minute

    return df


def load_afterhours(ticker: str, prev_date_str: str) -> pd.DataFrame:
    path = DATA_DIR / "raw" / "candles_afterhours" / prev_date_str / f"{ticker}.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    if df.empty:
        return df
    # Normalise timestamp column (ns -> ms if needed)
    if "timestamp" not in df.columns and "window_start" in df.columns:
        df = df.rename(columns={"window_start": "timestamp"})
    if "timestamp" in df.columns and int(df["timestamp"].iloc[0]) > 1e15:
        df["timestamp"] = df["timestamp"] // 1_000_000
    return df


def load_ema200(ticker: str, date_str: str) -> pd.Series:
    """
    Load 1-minute EMA200 for ticker on date_str.
    Returns a Series indexed by timestamp (ms) → ema200 value.
    Returns empty Series if not available.
    """
    path = DATA_DIR / "raw" / "ema" / date_str / f"{ticker}_ema200.parquet"
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_parquet(path)
    if df.empty or "timestamp" not in df.columns or "value" not in df.columns:
        return pd.Series(dtype=float)
    return pd.Series(df["value"].values, index=df["timestamp"].values)

# --- FRESH MOVER DETECTION ---

def find_spark_index(df: pd.DataFrame) -> int:
    """
    Find the first bar >= 7AM where price touches 15%+ above base price
    within a rolling 10-bar window, with the window having meaningful volume.

    Rules:
      1. Must start at or after 7:00 AM
      2. For each candidate start bar, look at the next 10 bars
      3. ANY bar in that window whose HIGH touches 15%+ above base qualifies
      4. Volume check (either condition passes):
           a. If pre-7AM avg volume > 0: window must have at least one bar >= 5x avg
           b. If no pre-7AM volume: window total volume must be >= 50,000 shares
      5. Returns the FIRST bar that touches 15%
    """
    seven_am   = 7 * 60
    candidates = df[df["minute_of_day"] >= seven_am]
    if candidates.empty:
        return -1

    WINDOW        = 10
    THRESHOLD     = 15.0
    VOL_MULT      = 5       # reduced from 10x — catches more real movers
    MIN_ABS_VOL   = 50_000  # minimum window volume when no pre-7AM baseline

    pre_7am            = df[df["minute_of_day"] < seven_am]
    base_price_global  = pre_7am.tail(5)["close"].mean() if not pre_7am.empty else None
    avg_pre_vol_global = pre_7am["volume"].mean()        if not pre_7am.empty else 0

    for start_pos, start_idx in enumerate(candidates.index):
        if base_price_global is not None and base_price_global > 0:
            base_price = base_price_global
        else:
            base_price = df.at[candidates.index[0], "open"]

        if base_price <= 0:
            continue

        window_end     = candidates.index[min(start_pos + WINDOW, len(candidates) - 1)]
        window         = df.loc[start_idx:window_end]
        window_max_vol = window["volume"].max()
        window_tot_vol = window["volume"].sum()

        # Volume check
        if avg_pre_vol_global > 0:
            # Has pre-7AM baseline — require 5x that average in window
            if window_max_vol < avg_pre_vol_global * VOL_MULT:
                continue
        else:
            # No pre-7AM baseline — require minimum absolute volume
            if window_tot_vol < MIN_ABS_VOL:
                continue

        # Find the FIRST bar in the window that touches 15% above base
        for idx in window.index:
            if (df.at[idx, "high"] - base_price) / base_price * 100 >= THRESHOLD:
                return idx

    return -1

# --- PULLBACK START DETECTION ---

def find_pullback_start(df: pd.DataFrame, hod_idx: int) -> int:
    """
    Pullback starts at the FIRST red candle after the HOD bar.
    (HOD is already locked by the first red candle closing at/below VWAP,
    so the pullback begins on that same triggering candle — i.e. hod_idx + 1
    is the first bar to scan, and the first red found is the pullback start.)
    Returns the index of that first red candle, or -1 if not found.
    """
    post_hod = df.loc[hod_idx + 1:]

    for idx, row in post_hod.iterrows():
        if row["is_red"]:
            return idx

    return -1

# --- VWAP RETEST CHECK ---

def vwap_retest(row) -> bool:
    """
    Valid retest = price comes FROM ABOVE VWAP, touches/approaches VWAP, bounces.

    Requirements:
      1. open must be ABOVE VWAP (candle started from above — coming down to test)
      2. low must be within 2% of VWAP (either just above or small wick below)
      3. If low dips below VWAP: dip <= 2% AND close must recover >= VWAP

    Invalid:
      - open below VWAP (candle started from below — that's a recovery, not retest)
    """
    vwap = row["vwap"]
    if vwap <= 0:
        return False

    # Open must be above VWAP — candle must come from above
    if row["open"] <= vwap:
        return False

    low   = row["low"]
    close = row["close"]

    if low >= vwap:
        # Low stayed above VWAP — within 2% above = touching from above
        return (low - vwap) / vwap <= 0.02
    else:
        # Low dipped below VWAP — small wick only (< 2%) and close recovered
        dip_pct = (vwap - low) / vwap
        return dip_pct <= 0.02 and close >= vwap


def retest_candle_type(row) -> str:
    if row["is_doji"]: return "doji"
    if row["is_red"]:  return "red"
    return "green"


def doji_near_vwap(row) -> bool:
    """Rule 1: doji whose open AND close are both within +-2% of VWAP.
    Entry deferred — next candle must break above doji high."""
    vwap = row["vwap"]
    if vwap <= 0 or not row["is_doji"]:
        return False
    return (abs(row["open"]  - vwap) / vwap <= 0.02 and
            abs(row["close"] - vwap) / vwap <= 0.02)

# --- LABEL OUTCOME ---

def label_outcome(df: pd.DataFrame, entry_idx: int,
                  entry_price: float, target_price: float,
                  stop_pct: float = None) -> dict:
    if stop_pct is None:
        stop_pct = STOP_PCT
    stop_10pct = entry_price * (1 - stop_pct)

    room_to_target = (target_price - entry_price) / entry_price * 100
    target_10pct   = entry_price * (1 + TARGET_PCT)

    post = df.loc[entry_idx + 1:]
    if post.empty:
        return {"exit_reason": "timeout", "exit_price": entry_price,
                "exit_time": str(df.iloc[-1]["dt"]),
                "hit_target": 0, "return_pct": 0.0,
                "r_multiple": 0.0, "bars_to_exit": 0}

    exit_reason  = "timeout"
    exit_price   = df.iloc[-1]["close"]
    exit_time    = str(df.iloc[-1]["dt"])
    bars_to_exit = len(post)

    sideways_threshold = entry_price * 1.04  # 4% above entry
    post_list          = list(post.iterrows())
    max_profit_pct     = 0.0
    prev_row           = None   # Previous bar for doji flip check
    doji_exit_price    = None   # 2% below doji close — triggers if next green doesn't flip

    for i, (idx, row) in enumerate(post_list):
        # Track max favorable excursion
        bar_profit = (row["high"] - entry_price) / entry_price * 100
        if bar_profit > max_profit_pct:
            max_profit_pct = bar_profit

        # Force exit at 9:30AM
        if row["dt"].hour == 9 and row["dt"].minute >= 30:
            exit_reason  = "market_open_exit"
            exit_price   = row["open"]
            exit_time    = str(row["dt"])
            bars_to_exit = i + 1
            break

        # Doji exit rule
        # If previous candle was doji AND this candle is GREEN
        # but CLOSE is below doji close (couldn't hold the level)
        # → sell at 2% below doji close
        if doji_exit_price is not None and prev_row is not None:
            doji_close = prev_row["close"]
            if row["is_green"] and row["close"] < doji_close:
                # Green candle but failed to hold doji close → exit
                exit_reason  = "doji_unflipped_exit"
                exit_price   = round(doji_exit_price, 4)
                exit_time    = str(row["dt"])
                bars_to_exit = i + 1
                break
            else:
                # Held or exceeded doji close → cancel exit, keep holding
                doji_exit_price = None

        # Check if current bar is a doji
        # Body within 1% AND both upper and lower wicks > 1%
        if row["open"] > 0:
            body_pct  = abs(row["close"] - row["open"]) / row["open"]
            candle_max = max(row["open"], row["close"])
            candle_min = min(row["open"], row["close"])
            upper_wick = (row["high"] - candle_max) / row["open"]
            lower_wick = (candle_min - row["low"])  / row["open"]
            is_doji_bar = (body_pct < 0.01 and upper_wick > 0.01 and lower_wick > 0.01)
        else:
            is_doji_bar = False
        doji_exit_price = row["close"] * 0.98 if is_doji_bar else None
        prev_row        = row

        # Hard stop — 10% drop
        if row["low"] <= stop_10pct:
            exit_reason  = "stop_10pct"
            exit_price   = stop_10pct
            exit_time    = str(row["dt"])
            bars_to_exit = i + 1
            break
        # VWAP stop — price breaks 5% below VWAP
        if row["low"] <= row["vwap"] * 0.95:
            exit_reason  = "stop_vwap"
            exit_price   = row["vwap"] * 0.95
            exit_time    = str(row["dt"])
            bars_to_exit = i + 1
            break
        # 10% profit target
        if row["high"] >= target_10pct:
            exit_reason  = "target_10pct"
            exit_price   = target_10pct
            exit_time    = str(row["dt"])
            bars_to_exit = i + 1
            break
        # HOD target
        if row["high"] >= target_price:
            exit_reason  = "target_hod"
            exit_price   = target_price
            exit_time    = str(row["dt"])
            bars_to_exit = i + 1
            break
        # Sideways exit: after 3 candles, if price never moved up 4% from entry
        if i == 2:
            max_high_3bars = max(r["high"] for _, r in post_list[:3])
            if max_high_3bars < sideways_threshold:
                exit_reason  = "sideways_stall"
                exit_price   = row["close"]
                exit_time    = str(row["dt"])
                bars_to_exit = 3
                break

        # Rule 2: 4-candle momentum exit — never moved 3% above entry in 4 bars
        if i == 3:
            if max(r["high"] for _, r in post_list[:4]) < entry_price * 1.03:
                exit_reason  = "momentum_exit_4bar"
                exit_price   = row["close"]
                exit_time    = str(row["dt"])
                bars_to_exit = 4
                break

    hit_target  = 1 if "target" in exit_reason else 0
    return_pct  = (exit_price - entry_price) / entry_price * 100
    r_multiple  = return_pct / (STOP_PCT * 100)

    # Reversal loss: trade was profitable (>3% up) but ended as a loss
    # between VWAP and HOD — was a winner that turned into a loser
    reversal_loss = 1 if (hit_target == 0 and max_profit_pct >= 3.0) else 0

    return {
        "exit_reason"    : exit_reason,
        "exit_price"     : round(exit_price, 4),
        "exit_time"      : exit_time,
        "hit_target"     : hit_target,
        "return_pct"     : round(return_pct, 4),
        "r_multiple"     : round(r_multiple, 4),
        "bars_to_exit"   : bars_to_exit,
        "max_profit_pct" : round(max_profit_pct, 4),
        "reversal_loss"  : reversal_loss,
    }

# --- CORE SIGNAL DETECTOR ---

def detect_signals_for_ticker(ticker, date_str, df, prev_date_str,
                               float_df, si_df, ref_df) -> list:
    signals = []
    if df.empty or len(df) < 5:
        _fc["too_short"] += 1
        return signals

    # Filter: skip warrants, preferred, rights, units
    if (ticker.endswith("W") or ticker.endswith("R") or
        ticker.endswith("U") or ticker[-1] == "p" or
        "W" in ticker[-2:] and len(ticker) > 4):
        _fc["warrant"] += 1
        return signals

    # Filter: price <= $100
    max_price = df["high"].max()
    if max_price > MAX_PRICE:
        _fc["price_over_100"] += 1
        return signals

    # Filter: float <= 40M
    free_float = None
    if ticker in float_df.index:
        free_float = float_df.at[ticker, "free_float"]
        try:
            if pd.notna(free_float) and float(free_float) > MAX_FLOAT:
                _fc["float_over_40m"] += 1
                return signals
        except:
            pass

    # Filter: 4AM-7AM activity
    # If price already moved 20%+ between 4AM and 7AM it is not a fresh mover
    pre_7am_bars = df[df["minute_of_day"] < 420]
    if not pre_7am_bars.empty and len(pre_7am_bars) >= 2:
        pre_open  = pre_7am_bars["open"].iloc[0]
        pre_close = pre_7am_bars["close"].iloc[-1]
        if pre_open > 0:
            pre_change = abs(pre_close - pre_open) / pre_open * 100
            if pre_change >= 20.0:
                _fc["pre7am_move"] += 1
                return signals

    # Find fresh spark
    spark_idx = find_spark_index(df)
    if spark_idx == -1:
        _fc["no_spark"] += 1
        return signals

    # Filter: if ALL bars start after 7AM, spark must be within first 10 bars
    first_bar_time = df.at[0, "dt"]
    if first_bar_time.hour >= 7:
        pre_7am = df[df["minute_of_day"] < 420]
        if pre_7am.empty:
            spark_pos = list(df.index).index(spark_idx)
            if spark_pos > 10:
                _fc["late_spark_pos"] += 1
                return signals

    # Detect explosive move: >= 100% in 3 candles around spark
    # Check max move in any 3-candle window around spark
    spark_window = df.loc[max(0, spark_idx - 2): spark_idx + 3]
    if len(spark_window) >= 2:
        window_base = spark_window["low"].min()
        window_high = spark_window["high"].max()
        spark_move_pct = (window_high - window_base) / window_base * 100 if window_base > 0 else 0
    else:
        spark_move_pct = 0

    is_explosive   = spark_move_pct >= 100.0
    stop_pct_trade = 0.15 if is_explosive else STOP_PCT

    # HOD = highest high from spark up to pullback start
    # Pullback starts at second consecutive red candle after the high
    # So HOD is the peak BEFORE the pullback, not the all-time pre-market high
    post_spark = df.loc[spark_idx:]
    if post_spark.empty:
        _fc["no_post_spark"] += 1
        return signals

    # HOD = highest high of the consecutive spark run
    # Scan forward from spark bar tracking the run peak.
    # HOD is locked on the FIRST red candle whose close is at or below VWAP
    # (either closes below VWAP, or closes within 2% above VWAP — touching VWAP).
    hod_price   = post_spark["high"].iloc[0]
    hod_idx     = post_spark.index[0]

    for idx, row in post_spark.iterrows():
        if row["high"] > hod_price:
            hod_price = row["high"]
            hod_idx   = idx
        if row["is_red"]:
            vwap_val = row["vwap"]
            close    = row["close"]
            # Close below VWAP — clear break
            if close < vwap_val:
                break
            # Close within 2% above VWAP — touching/kissing VWAP
            if vwap_val > 0 and (close - vwap_val) / vwap_val <= 0.02:
                break

    lod_price = df["low"].min()  # LOD from 4AM

    # Context features
    gap_pct = 0.0
    try:
        prev_path = DATA_DIR / "raw" / "grouped_daily" / f"{prev_date_str}.parquet"
        if prev_path.exists():
            prev_df    = pd.read_parquet(prev_path)
            prev_match = prev_df[prev_df["ticker"] == ticker]
            if not prev_match.empty and df.at[0, "open"] > 0:
                pc      = prev_match["close"].iloc[0]
                gap_pct = (df.at[0, "open"] - pc) / pc * 100 if pc > 0 else 0
    except:
        pass

    premarket_vol  = float(post_spark["volume"].sum())
    pre_spark_vol  = float(df.loc[:spark_idx - 1, "volume"].sum()) if spark_idx > 0 else 0.0
    spark_dt       = df.at[spark_idx, "dt"]
    short_interest = float(si_df.at[ticker, "short_interest"]) if ticker in si_df.index else None
    days_to_cover  = float(si_df.at[ticker, "days_to_cover"])  if ticker in si_df.index else None
    exchange       = str(ref_df.at[ticker, "primary_exchange"]) if ticker in ref_df.index else None
    hod_to_open    = (hod_price - df.at[0, "open"]) / df.at[0, "open"] * 100 if df.at[0, "open"] > 0 else 0

    def make_row(pb_num, pb_type, entry_idx, entry_price, target_price,
                 pb_depth, pb_bars, vol_ratio, vwap_dist, rt_type, new_hod,
                 spark_to_reclaim_vol, outcome):
        entry_dt = df.at[entry_idx, "dt"]
        return {
            "ticker"                  : ticker,
            "date"                    : date_str,
            "gap_pct"                 : round(gap_pct, 4),
            "free_float"              : free_float,
            "short_interest"          : short_interest,
            "days_to_cover"           : days_to_cover,
            "premarket_volume"        : premarket_vol,
            "pre_spark_volume"        : pre_spark_vol,
            "spark_to_reclaim_volume" : round(spark_to_reclaim_vol, 0),
            "exchange"                : exchange,
            "hod_to_open_pct"         : round(hod_to_open, 4),
            "spark_time"              : str(df.at[spark_idx, "dt"]),
            "hod_price"               : round(hod_price, 4),
            "hod_time"                : str(df.at[hod_idx, "dt"]),
            "pullback_number"         : pb_num,
            "pullback_type"           : pb_type,
            "pullback_depth_pct"      : round(pb_depth, 4),
            "pullback_duration_bars"  : pb_bars,
            "volume_ratio"            : round(vol_ratio, 4),
            "vwap_distance_pct"       : round(vwap_dist, 4),
            "retest_candle_type"      : rt_type,
            "new_hod_formed"          : new_hod,
            "entry_price"             : round(entry_price, 4),
            "entry_time"              : str(entry_dt),
            "target_price"            : round(target_price, 4),
            "room_to_target_pct"      : round((target_price - entry_price) / entry_price * 100, 4),
            "risk_reward"             : round(((target_price - entry_price) / entry_price) / STOP_PCT, 4),
            "time_since_7am_min"      : round(entry_dt.hour * 60 + entry_dt.minute - 420, 1),
            "time_since_spark_min"    : round((entry_dt - spark_dt).total_seconds() / 60, 1),
            "is_explosive"            : int(is_explosive),
            "spark_move_pct"          : round(spark_move_pct, 2),
            "stop_pct_used"           : round(stop_pct_trade * 100, 1),
            **outcome,
        }

    # --- PULLBACK LOOP (max 2 valid pullbacks) ---
    # Rule 3: after HOD, if price reclaims VWAP but goes straight back to
    # HOD without a retest -> continuation, not a pullback. Skip it and
    # wait for the next real pullback. Allow up to 4 price drops from HOD
    # to find 2 valid tradeable setups.
    pullback_count  = 0
    pullback_seen   = 0
    current_hod     = hod_price
    current_hod_idx = hod_idx
    scan_from_hod   = hod_idx
    had_loss        = False

    while pullback_count < 2 and pullback_seen < 4:

        if had_loss:
            break

        pb_start_idx = find_pullback_start(df, scan_from_hod)
        if pb_start_idx == -1:
            break

        if df.at[pb_start_idx, "minute_of_day"] >= CUTOFF_HOUR * 60:
            break

        pb_df = df.loc[pb_start_idx:]
        pb_df = pb_df[pb_df["minute_of_day"] < CUTOFF_HOUR * 60]
        if pb_df.empty:
            break
        if (pb_df["close"] < lod_price).any():
            _fc["lod_break"] += 1
            break

        pb_low     = pb_df["low"].min()
        pb_depth   = (current_hod - pb_low) / current_hod * 100 if current_hod > 0 else 0
        avg_pb_vol = pb_df["volume"].mean() if len(pb_df) > 0 else 1
        broke_vwap = (pb_df["close"] < pb_df["vwap"]).any()
        pullback_seen += 1

        # --- CASE 1: Pullback broke below VWAP ---
        if broke_vwap:
            break_idx = pb_df[pb_df["close"] < pb_df["vwap"]].index[0]

            post_break = df.loc[break_idx + 1:]
            post_break = post_break[post_break["minute_of_day"] < CUTOFF_HOUR * 60]
            if post_break.empty:
                break

            reclaim_bars = post_break[
                (post_break["close"] > post_break["vwap"]) &
                (post_break["is_green"])
            ]
            if reclaim_bars.empty:
                break
            reclaim_idx = reclaim_bars.index[0]

            # Volume filter: spark → reclaim
            # This is knowable at entry time — we've seen all bars from spark
            # up to and including the reclaim candle.
            # Total volume in this window measures genuine participation.
            # Low volume = weak move, high probability of failure.
            # Pre-spark volume check: was the stock already active before the spike?
            # Both filters derived from backtest data.
            spark_to_reclaim_vol = float(df.loc[spark_idx:reclaim_idx, "volume"].sum())
            if spark_to_reclaim_vol < 100_000:
                _fc["low_reclaim_vol"] += 1
                scan_from_hod = reclaim_idx
                continue
            if pre_spark_vol > 500_000:
                _fc["high_pre_spark_vol"] += 1
                scan_from_hod = reclaim_idx
                continue
            post_reclaim_check = df.loc[reclaim_idx + 1:]
            post_reclaim_check = post_reclaim_check[post_reclaim_check["minute_of_day"] < CUTOFF_HOUR * 60]
            straight_to_hod = False
            if not post_reclaim_check.empty:
                for chk_idx, chk_row in post_reclaim_check.iterrows():
                    if chk_row["high"] >= current_hod:
                        new_hod_c     = post_reclaim_check["high"].max()
                        new_hod_c_idx = post_reclaim_check["high"].idxmax()
                        if new_hod_c > current_hod:
                            current_hod     = new_hod_c
                            current_hod_idx = new_hod_c_idx
                        scan_from_hod   = new_hod_c_idx
                        straight_to_hod = True
                        break
                    if vwap_retest(chk_row):
                        break
            if straight_to_hod:
                continue

            post_reclaim = df.loc[reclaim_idx + 1:]
            post_reclaim = post_reclaim[post_reclaim["minute_of_day"] < CUTOFF_HOUR * 60]
            if post_reclaim.empty:
                break

            retest_idx  = None
            rt_type     = None
            entry_idx   = None
            entry_price = None

            for idx, row in post_reclaim.iterrows():
                if row["high"] >= current_hod:
                    break
                if vwap_retest(row):
                    retest_idx = idx
                    rt_type    = retest_candle_type(row)
                    if doji_near_vwap(row):
                        pass  # Rule 1: entry deferred to Step 4
                    elif row["is_green"] and row["close"] > row["vwap"]:
                        ep = row["open"] * (1 + ENTRY_SLIPPAGE)
                        if row["high"] >= ep:
                            entry_idx   = idx
                            entry_price = ep
                    break

            if retest_idx is None:
                scan_from_hod = reclaim_idx
                continue

            if entry_idx is None:
                post_retest         = df.loc[retest_idx + 1:]
                post_retest         = post_retest[post_retest["minute_of_day"] < CUTOFF_HOUR * 60]
                retest_row          = df.loc[retest_idx]
                retest_is_doji_vwap = doji_near_vwap(retest_row)
                retest_is_doji      = retest_row["is_doji"]
                doji_high           = retest_row["high"] if retest_is_doji else None

                for idx, row in post_retest.iterrows():
                    if row["high"] >= current_hod:
                        break
                    if row["close"] < row["vwap"]:
                        break
                    if row["is_green"] and row["close"] > row["vwap"] and row["open"] * (1 + ENTRY_SLIPPAGE) > row["vwap"]:
                        if retest_is_doji_vwap:
                            # Rule 1: entry only if next candle breaks doji high; re-check room
                            ep = doji_high
                            if row["high"] >= ep:
                                if (current_hod * 0.99 - ep) / ep * 100 >= MIN_ROOM_TO_TARGET:
                                    entry_idx   = idx
                                    entry_price = ep
                        elif retest_is_doji:
                            ep = doji_high
                            if row["high"] >= ep:
                                entry_idx   = idx
                                entry_price = ep
                        else:
                            ep = row["open"] * (1 + ENTRY_SLIPPAGE)
                            if row["high"] >= ep:
                                entry_idx   = idx
                                entry_price = ep
                        break

            if entry_idx is None or entry_price is None:
                scan_from_hod = retest_idx
                continue

            # Time since spark cutoff — win rate collapses after 45 minutes
            mins_since_spark = (df.at[entry_idx, "dt"] - spark_dt).total_seconds() / 60
            if mins_since_spark > 45:
                _fc["too_late_45m"] += 1
                scan_from_hod = entry_idx
                continue

            reclaim_vol_check = df.at[reclaim_idx, "volume"] if reclaim_idx in df.index else 0
            vol_ratio = reclaim_vol_check / avg_pb_vol if avg_pb_vol > 0 else 1.0
            if vol_ratio > 3.0:
                _fc["high_vol_ratio"] += 1
                scan_from_hod = entry_idx
                continue

            target_price = current_hod * 0.99
            room = (target_price - entry_price) / entry_price * 100
            if room < MIN_ROOM_TO_TARGET:
                _fc["no_room"] += 1
                scan_from_hod = entry_idx
                continue

            vwap_dist = abs(entry_price - df.at[entry_idx, "vwap"]) / df.at[entry_idx, "vwap"] * 100
            pb_bars   = int(entry_idx - pb_start_idx)
            outcome   = label_outcome(df, entry_idx, entry_price, target_price, stop_pct_trade)
            signals.append(make_row(
                pullback_count + 1, 1, entry_idx, entry_price, target_price,
                pb_depth, pb_bars, vol_ratio, vwap_dist, rt_type, 0,
                spark_to_reclaim_vol, outcome
            ))
            pullback_count += 1
            if outcome["hit_target"] == 0:
                had_loss = True

            exit_bar = min(entry_idx + outcome["bars_to_exit"], len(df) - 1)
            if "target" in outcome["exit_reason"]:
                post_exit = df.loc[exit_bar:]
                if not post_exit.empty:
                    new_high_idx = post_exit["high"].idxmax()
                    new_high     = post_exit.at[new_high_idx, "high"]
                    if new_high > current_hod:
                        current_hod     = new_high
                        current_hod_idx = new_high_idx
                        scan_from_hod   = new_high_idx
                    else:
                        scan_from_hod = exit_bar
                else:
                    scan_from_hod = exit_bar
            else:
                recovery_high = df.loc[entry_idx:exit_bar, "high"].max()
                recovery_idx  = df.loc[entry_idx:exit_bar, "high"].idxmax()
                if recovery_high > current_hod:
                    current_hod     = recovery_high
                    current_hod_idx = recovery_idx
                scan_from_hod = exit_bar

        # --- CASE 2: Pullback held above VWAP (2+ consecutive taps) ---
        else:
            pb_drop_pct = (current_hod - pb_low) / current_hod * 100
            if pb_drop_pct < 3.0:
                post_shallow = pb_df[pb_df["high"] >= current_hod]
                if not post_shallow.empty:
                    new_s     = pb_df["high"].max()
                    new_s_idx = pb_df["high"].idxmax()
                    if new_s > current_hod:
                        current_hod     = new_s
                        current_hod_idx = new_s_idx
                    scan_from_hod = new_s_idx
                else:
                    scan_from_hod = pb_df.index[-1]
                continue

            tap_count    = 0
            last_tap_idx = None
            prev_was_tap = False

            for idx, row in pb_df.iterrows():
                if row["minute_of_day"] >= CUTOFF_HOUR * 60:
                    break
                open_above  = row["open"]  > row["vwap"]
                close_above = row["close"] >= row["vwap"]
                low_touches = vwap_retest(row)
                is_tap      = open_above and close_above and low_touches
                if is_tap:
                    if prev_was_tap:
                        tap_count += 1
                        last_tap_idx = idx
                        if tap_count >= 2:
                            break
                    else:
                        tap_count    = 1
                        last_tap_idx = idx
                    prev_was_tap = True
                else:
                    tap_count    = 0
                    prev_was_tap = False

            if tap_count < 2 or last_tap_idx is None:
                scan_from_hod = pb_df.index[-1]
                continue

            # Volume filter: spark → last tap (knowable at entry time)
            spark_to_tap_vol = float(df.loc[spark_idx:last_tap_idx, "volume"].sum())
            if spark_to_tap_vol < 100_000:
                _fc["low_reclaim_vol"] += 1
                scan_from_hod = pb_df.index[-1]
                continue
            if pre_spark_vol > 500_000:
                _fc["high_pre_spark_vol"] += 1
                scan_from_hod = pb_df.index[-1]
                continue
            post_tap_check = df.loc[last_tap_idx + 1:]
            post_tap_check = post_tap_check[post_tap_check["minute_of_day"] < CUTOFF_HOUR * 60]
            straight_c2 = False
            if not post_tap_check.empty:
                for chk_idx, chk_row in post_tap_check.iterrows():
                    if chk_row["high"] >= current_hod:
                        new_c2     = post_tap_check["high"].max()
                        new_c2_idx = post_tap_check["high"].idxmax()
                        if new_c2 > current_hod:
                            current_hod     = new_c2
                            current_hod_idx = new_c2_idx
                        scan_from_hod = new_c2_idx
                        straight_c2   = True
                        break
                    if not chk_row["is_green"]:
                        break
            if straight_c2:
                continue

            post_tap    = df.loc[last_tap_idx + 1:]
            post_tap    = post_tap[post_tap["minute_of_day"] < CUTOFF_HOUR * 60]
            entry_idx   = None
            entry_price = None

            for idx, row in post_tap.iterrows():
                if row["high"] >= current_hod:
                    break
                if row["is_green"] and row["close"] > row["vwap"]:
                    ep = row["open"] * (1 + ENTRY_SLIPPAGE)
                    if row["high"] >= ep:
                        entry_idx   = idx
                        entry_price = ep
                        break

            if entry_idx is None:
                scan_from_hod = pb_df.index[-1]
                continue

            # Time since spark cutoff
            mins_since_spark = (df.at[entry_idx, "dt"] - spark_dt).total_seconds() / 60
            if mins_since_spark > 45:
                _fc["too_late_45m"] += 1
                scan_from_hod = entry_idx
                continue

            target_price = current_hod * 0.99
            room         = (target_price - entry_price) / entry_price * 100
            if room < MIN_ROOM_TO_TARGET:
                _fc["no_room"] += 1
                scan_from_hod = entry_idx
                continue

            tap_vol   = pb_df.loc[:last_tap_idx, "volume"].mean()
            vol_ratio = tap_vol / avg_pb_vol if avg_pb_vol > 0 else 1
            vwap_dist = abs(entry_price - df.at[entry_idx, "vwap"]) / df.at[entry_idx, "vwap"] * 100
            pb_bars   = int(entry_idx - pb_start_idx)
            outcome   = label_outcome(df, entry_idx, entry_price, target_price, stop_pct_trade)
            signals.append(make_row(
                pullback_count + 1, 2, entry_idx, entry_price, target_price,
                pb_depth, pb_bars, vol_ratio, vwap_dist, "red", 0,
                spark_to_tap_vol, outcome
            ))
            pullback_count += 1
            if outcome["hit_target"] == 0:
                had_loss = True
            scan_from_hod = entry_idx + outcome["bars_to_exit"]

    return signals

# --- MAIN ---

def main():
    SIGNALS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Reset filter counters for this run
    for k in _fc:
        _fc[k] = 0

    import resource
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 4096), hard))
    except:
        pass

    # Clear previous output on every run
    if SIGNALS_PATH.exists():
        SIGNALS_PATH.unlink()
        print("Cleared previous signals.csv")

    log_path = OUTPUT_DIR / "signals.log"
    if log_path.exists():
        log_path.unlink()
        print("Cleared previous signals.log")

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        handler.close()
        root_logger.removeHandler(handler)
    root_logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh  = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    sh  = logging.StreamHandler()
    sh.setFormatter(fmt)
    root_logger.addHandler(fh)
    root_logger.addHandler(sh)

    float_df, si_df, ref_df = load_support_data()
    gainer_universe         = load_gainer_universe()

    all_signals  = []
    stats        = {"no_bars": 0, "processed": 0, "empty_days": 0}
    sorted_dates = sorted(gainer_universe.keys())
    IO_WORKERS   = 300  # I/O workers — keep 100 CPU workers fully fed
    CPU_WORKERS  = 100  # high thread count — GIL released during numpy/parquet ops
    _lock        = threading.Lock()
    _ckpt        = [0]

    # Build flat list of (date_str, ticker) work items
    work_items = []
    for date_str in sorted_dates:
        day       = datetime.strptime(date_str, "%Y-%m-%d")
        prev_day  = day - timedelta(days=1)
        while prev_day.weekday() >= 5:
            prev_day -= timedelta(days=1)
        prev_str = prev_day.strftime("%Y-%m-%d")
        for ticker in gainer_universe[date_str]:
            work_items.append((date_str, ticker, prev_str))

    import queue as _queue, time as _time

    log.info(f"Processing {len(work_items)} ticker-days — PIPELINE PARALLELISM")
    log.info(f"  I/O  workers (load bars)    : {IO_WORKERS} threads")
    log.info(f"  CPU  workers (detect signals): {CPU_WORKERS} threads")
    log.info(f"  Phases overlap continuously")

    # Bounded queue — I/O feeds it, CPU drains it simultaneously
    QUEUE_SIZE      = 200  # buffer for 100 CPU workers
    pipe_q          = _queue.Queue(maxsize=QUEUE_SIZE)
    SENTINEL        = ("__DONE__", None, None, None)
    _done_io        = threading.Event()
    total_loaded    = [0]
    total_detected  = [0]
    total_sigs      = [0]

    # I/O WORKER: read parquet → push to queue
    def io_load(args):
        date_str, ticker, prev_str = args
        df = load_bars(ticker, date_str)
        if df.empty:
            with _lock:
                stats["no_bars"] += 1
            return
        pipe_q.put((ticker, date_str, df, prev_str))  # blocks if queue full
        with _lock:
            total_loaded[0] += 1

    # CPU WORKER: pull from queue → detect signals
    def cpu_detect():
        while True:
            item = pipe_q.get()
            if item[0] == "__DONE__":
                pipe_q.put(item)   # re-broadcast so other CPU workers see it
                break
            ticker, date_str, df, prev_str = item
            try:
                sigs = detect_signals_for_ticker(
                    ticker, date_str, df, prev_str,
                    float_df, si_df, ref_df
                )
                if sigs:
                    with _lock:
                        all_signals.extend(sigs)
                        total_sigs[0] += len(sigs)
                        _ckpt[0] += 1
                        if _ckpt[0] % 500 == 0:
                            pd.DataFrame(all_signals).drop_duplicates(
                                subset=["ticker","date","pullback_number"]
                            ).to_csv(SIGNALS_PATH, index=False)
            except Exception as e:
                log.error(f"Signal error {ticker} {date_str}: {e}")
            finally:
                with _lock:
                    total_detected[0] += 1
                stats["processed"] = total_detected[0]

    # Start CPU workers — they block waiting for queue items
    cpu_threads = [threading.Thread(target=cpu_detect, daemon=True)
                   for _ in range(CPU_WORKERS)]
    for t in cpu_threads:
        t.start()

    # Progress bar driven by detection count
    pbar      = tqdm(total=len(work_items), desc="Pipeline (I/O+CPU)")
    _last_n   = [0]

    def update_pbar():
        while not (_done_io.is_set() and total_detected[0] >= total_loaded[0]):
            n = total_detected[0]
            delta = n - _last_n[0]
            if delta > 0:
                pbar.update(delta)
                pbar.set_postfix({
                    "loaded" : total_loaded[0],
                    "signals": total_sigs[0],
                    "queue"  : pipe_q.qsize(),
                })
                _last_n[0] = n
            _time.sleep(0.05)
        # Final flush
        remaining = total_detected[0] - _last_n[0]
        if remaining > 0:
            pbar.update(remaining)

    progress_thread = threading.Thread(target=update_pbar, daemon=True)
    progress_thread.start()

    # Run I/O in thread pool — feeds the pipeline queue
    with ThreadPoolExecutor(max_workers=IO_WORKERS) as io_pool:
        io_futs = [io_pool.submit(io_load, item) for item in work_items]
        for f in as_completed(io_futs):
            pass

    _done_io.set()

    # Signal CPU workers that no more data is coming
    pipe_q.put(SENTINEL)

    # Wait for all CPU workers to drain the queue
    for t in cpu_threads:
        t.join()

    progress_thread.join(timeout=2)
    pbar.close()

    log.info(f"Pipeline complete: loaded={total_loaded[0]} "
             f"detected={total_detected[0]} signals={total_sigs[0]}")
    # Track empty days
    date_signal_counts = {}
    for sig in all_signals:
        date_signal_counts[sig.get("date","")] = date_signal_counts.get(sig.get("date",""), 0) + 1
    stats["empty_days"] = sum(1 for d in sorted_dates if d not in date_signal_counts)

    # Final save
    if all_signals:
        final = pd.DataFrame(all_signals).drop_duplicates(
            subset=["ticker", "date", "pullback_number"]
        )
    else:
        final = pd.DataFrame()

    final.to_csv(SIGNALS_PATH, index=False)

    log.info("=" * 60)
    log.info("SIGNAL DETECTION COMPLETE")
    log.info(f"Signals found    : {len(final)}")
    log.info(f"Ticker-days done : {stats['processed']}")
    log.info(f"No bars          : {stats['no_bars']}")
    log.info(f"Empty days       : {stats.get('empty_days', 0)}")
    if not final.empty:
        log.info(f"Win rate         : {final['hit_target'].mean()*100:.1f}%")
        log.info(f"Avg return       : {final['return_pct'].mean():.2f}%")
        log.info(f"Case 1 signals   : {(final['pullback_type']==1).sum()}")
        log.info(f"Case 2 signals   : {(final['pullback_type']==2).sum()}")
        log.info(f"1st pullback     : {(final['pullback_number']==1).sum()}")
        log.info(f"2nd pullback     : {(final['pullback_number']==2).sum()}")
        if "reversal_loss" in final.columns:
            rev = final[final["reversal_loss"]==1]
            log.info(f"Reversal losses  : {len(rev)} ({len(rev)/len(final)*100:.1f}% of all trades)")
            log.info(f"  Avg max profit before reversal: {rev['max_profit_pct'].mean():.2f}%")
            log.info(f"  Avg final return: {rev['return_pct'].mean():.2f}%")
    log.info(f"CSV saved to     : {SIGNALS_PATH}")
    log.info("=" * 60)

    # Filter breakdown report
    total_processed = sum(_fc.values()) + len(final)
    log.info("FILTER BREAKDOWN (why tickers were skipped)")
    log.info("-" * 60)
    log.info(f"  {'Filter':<28}  {'Count':>7}  {'% of processed':>14}")
    log.info(f"  {'-'*28}  {'-'*7}  {'-'*14}")
    for name, count in sorted(_fc.items(), key=lambda x: -x[1]):
        if count == 0:
            continue
        pct_str = f"{count / total_processed * 100:.1f}%" if total_processed > 0 else "—"
        log.info(f"  {name:<28}  {count:>7,}  {pct_str:>14}")
    log.info(f"  {'signals_found':<28}  {len(final):>7,}  {len(final)/total_processed*100:.1f}%")
    log.info("=" * 60)

    if not final.empty:
        print("\nSample signals:")
        print(final[["ticker", "date", "pullback_number", "pullback_type",
                     "entry_price", "target_price", "return_pct",
                     "hit_target", "exit_reason"]].head(10).to_string())


if __name__ == "__main__":
    main()
