"""Trace exactly why a ticker was or wasn't detected on a given day.

Usage:
    python3 debug_ticker.py TICKER YYYY-MM-DD

Example:
    python3 debug_ticker.py CEI 2021-09-23
"""

import sys
import pandas as pd
import numpy as np
import pytz
from pathlib import Path
from datetime import datetime, timedelta

# --- CONFIG — must match signals_flatfile.py exactly ---

DATA_DIR           = Path("/Users/kelvinchow/Desktop/trading_data_flatfile")
EST                = pytz.timezone("America/New_York")
MAX_FLOAT          = 50_000_000
MAX_PRICE          = 100.0
MIN_ROOM_TO_TARGET = 5.0
ENTRY_SLIPPAGE     = 0.01
STOP_PCT           = 0.10
CUTOFF_HOUR        = 9
SPARK_THRESHOLD    = 15.0
VOLUME_WINDOW      = 10
PRE_SPARK_VOL_MAX  = 500_000
MIN_RECLAIM_VOL    = 500_000
MAX_MINS_SINCE_SPARK = 45

OK   = "  ✓"
FAIL = "  ✗"
WARN = "  ?"

def hdr(title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")

def step(ok, label, detail=""):
    icon = OK if ok else FAIL
    detail_str = f"  → {detail}" if detail else ""
    print(f"{icon}  {label}{detail_str}")

def warn(label, detail=""):
    detail_str = f"  → {detail}" if detail else ""
    print(f"{WARN}  {label}{detail_str}")


def load_bars(ticker, date_str):
    path = DATA_DIR / "raw" / "candles_premarket" / date_str / f"{ticker}.parquet"
    if not path.exists():
        return None, f"File not found: {path}"
    df = pd.read_parquet(path)
    if df.empty:
        return None, "Parquet file is empty"

    if "timestamp" not in df.columns and "window_start" in df.columns:
        df = df.rename(columns={"window_start": "timestamp"})
    if "timestamp" not in df.columns:
        return None, "No timestamp column"
    if int(df["timestamp"].iloc[0]) > 1e15:
        df["timestamp"] = df["timestamp"] // 1_000_000

    df = df.sort_values("timestamp").reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert(EST)
    df = df[
        (df["dt"].dt.hour >= 4) &
        ((df["dt"].dt.hour < 9) | ((df["dt"].dt.hour == 9) & (df["dt"].dt.minute <= 30)))
    ].reset_index(drop=True)

    if df.empty:
        return None, "No bars in 4AM-9:30AM window after timestamp conversion"

    df["volume"] = df["volume"].fillna(0)
    tp = (df["high"] + df["low"] + df["close"]) / 3
    cum_tpv = (tp * df["volume"]).cumsum()
    cum_vol = df["volume"].cumsum().replace(0, np.nan)
    df["vwap"] = (cum_tpv / cum_vol).fillna(df["close"])
    df["is_green"] = df["close"] > df["open"]
    df["is_red"]   = df["close"] < df["open"]
    df["is_doji"]  = (
        (df["open"] > 0) &
        (abs(df["close"] - df["open"]) / df["open"] < 0.01) &
        (df["high"] > df[["open","close"]].max(axis=1) * 1.01) &
        (df["low"]  < df[["open","close"]].min(axis=1) * 0.99)
    )
    df["minute_of_day"] = df["dt"].dt.hour * 60 + df["dt"].dt.minute
    return df, None


def prev_business_day(date_str):
    d = datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 debug_ticker.py TICKER YYYY-MM-DD")
        sys.exit(1)

    ticker   = sys.argv[1].upper()
    date_str = sys.argv[2]
    prev_str = prev_business_day(date_str)

    print(f"\n{'='*65}")
    print(f"  SIGNAL DEBUG: {ticker}  {date_str}")
    print(f"  Prev date: {prev_str}")
    print(f"{'='*65}")

    # Step 1: Load bars
    hdr("STEP 1: LOAD BARS")
    df, err = load_bars(ticker, date_str)
    if df is None:
        step(False, "Load bars", err)
        print("\n  → Cannot proceed. Check if downloader ran for this date.")
        return
    step(True, f"Loaded {len(df)} bars from {df['dt'].iloc[0].strftime('%H:%M')} to {df['dt'].iloc[-1].strftime('%H:%M')}")
    print(f"\n  First 5 bars:")
    print(f"  {'Time':<8} {'Open':>8} {'High':>8} {'Low':>8} {'Close':>8} {'Volume':>10} {'VWAP':>8}")
    print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*8}")
    for _, r in df.head(5).iterrows():
        print(f"  {r['dt'].strftime('%H:%M'):<8} {r['open']:>8.3f} {r['high']:>8.3f} "
              f"{r['low']:>8.3f} {r['close']:>8.3f} {int(r['volume']):>10,} {r['vwap']:>8.3f}")

    # Step 2: Ticker filters
    hdr("STEP 2: TICKER FILTERS")

    is_warrant = (ticker.endswith("W") or ticker.endswith("R") or
                  ticker.endswith("U") or ticker[-1] == "p" or
                  ("W" in ticker[-2:] and len(ticker) > 4))
    step(not is_warrant, "Not a warrant/right/unit/preferred", ticker)
    if is_warrant:
        print("\n  → Stopped: ticker looks like a warrant/right.")
        return

    max_price = df["high"].max()
    step(max_price <= MAX_PRICE, f"Price <= ${MAX_PRICE}", f"max high = ${max_price:.2f}")
    if max_price > MAX_PRICE:
        print(f"\n  → Stopped: price ${max_price:.2f} exceeds ${MAX_PRICE} limit.")
        return

    # Float check
    float_path = DATA_DIR / "raw" / "float" / "float_data.parquet"
    free_float = None
    if float_path.exists():
        float_df = pd.read_parquet(float_path)
        float_df = float_df.set_index("ticker") if "ticker" in float_df.columns else float_df
        if ticker in float_df.index:
            free_float = float_df.at[ticker, "free_float"]
            try:
                ff = float(free_float)
                ok = ff <= MAX_FLOAT
                step(ok, f"Float <= {MAX_FLOAT/1e6:.0f}M", f"float = {ff/1e6:.1f}M shares")
                if not ok:
                    print(f"\n  → Stopped: float {ff/1e6:.1f}M > {MAX_FLOAT/1e6:.0f}M limit.")
                    return
            except:
                warn("Float data unreadable", str(free_float))
        else:
            warn("Float data not found for this ticker — filter skipped")
    else:
        warn("Float parquet not found — filter skipped")

    # Step 3: 4AM-7AM activity
    hdr("STEP 3: 4AM-7AM ACTIVITY CHECK")
    pre_7am_bars = df[df["minute_of_day"] < 420]
    if pre_7am_bars.empty:
        step(True, "No 4AM-7AM bars — stock was quiet before 7AM")
    elif len(pre_7am_bars) < 2:
        step(True, f"Only {len(pre_7am_bars)} pre-7AM bar — treated as quiet")
    else:
        pre_open  = pre_7am_bars["open"].iloc[0]
        pre_close = pre_7am_bars["close"].iloc[-1]
        pre_change = abs(pre_close - pre_open) / pre_open * 100 if pre_open > 0 else 0
        ok = pre_change < 20.0
        step(ok, f"4AM-7AM move < 20%",
             f"open={pre_open:.3f} close={pre_close:.3f} move={pre_change:.1f}%")
        if not ok:
            print(f"\n  → Stopped: stock moved {pre_change:.1f}% before 7AM — not a fresh mover.")
            print(f"  Bar count 4AM-7AM: {len(pre_7am_bars)}")
            print(f"  4AM-7AM volume: {int(pre_7am_bars['volume'].sum()):,}")
            return

    # Step 4: Spark detection
    hdr("STEP 4: SPARK DETECTION (first bar touching 15%+ in 10-bar window)")
    seven_am   = 7 * 60
    candidates = df[df["minute_of_day"] >= seven_am]
    pre_7am    = df[df["minute_of_day"] < seven_am]
    base_price = pre_7am.tail(5)["close"].mean() if not pre_7am.empty else df["open"].iloc[0]
    avg_pre_vol = pre_7am["volume"].mean() if not pre_7am.empty else 0

    print(f"\n  Base price (avg last 5 pre-7AM closes): ${base_price:.3f}")
    print(f"  Avg pre-7AM volume: {int(avg_pre_vol):,}")
    print(f"  Spark threshold: {SPARK_THRESHOLD}% above base = ${base_price * (1 + SPARK_THRESHOLD/100):.3f}")
    print(f"  Volume threshold: {int(avg_pre_vol * 10):,} (10x avg)")
    print(f"  Candidates after 7AM: {len(candidates)} bars")
    print(f"\n  {'Time':<8} {'High':>8} {'Move%':>7} {'Volume':>10} {'MaxVol':>10}  Window vol check")
    print(f"  {'-'*8} {'-'*8} {'-'*7} {'-'*10} {'-'*10}  {'-'*20}")

    spark_idx = -1
    for start_pos, start_idx in enumerate(candidates.index):
        window_end = candidates.index[min(start_pos + VOLUME_WINDOW, len(candidates) - 1)]
        window     = df.loc[start_idx:window_end]
        window_max_vol = window["volume"].max()
        vol_ok = (avg_pre_vol == 0) or (window_max_vol >= avg_pre_vol * 10)

        for idx in window.index:
            move = (df.at[idx, "high"] - base_price) / base_price * 100
            if move >= SPARK_THRESHOLD:
                if vol_ok:
                    spark_idx = idx
                    t = df.at[idx, "dt"].strftime("%H:%M")
                    print(f"  {t:<8} {df.at[idx,'high']:>8.3f} {move:>6.1f}% "
                          f"{int(df.at[idx,'volume']):>10,} {int(window_max_vol):>10,}  "
                          f"{'✓ SPARK FOUND' if vol_ok else '✗ vol too low'}")
                    break
                else:
                    t = df.at[idx, "dt"].strftime("%H:%M")
                    print(f"  {t:<8} {df.at[idx,'high']:>8.3f} {move:>6.1f}% "
                          f"{int(df.at[idx,'volume']):>10,} {int(window_max_vol):>10,}  "
                          f"✗ touches 15% but vol too low ({int(window_max_vol):,} < {int(avg_pre_vol*10):,})")
                break
        if spark_idx != -1:
            break

    if spark_idx == -1:
        step(False, f"No spark found (no bar touches {SPARK_THRESHOLD}%+ with 10x volume after 7AM)")
        # Show the best move seen anyway
        if not candidates.empty:
            best_move = (candidates["high"] - base_price) / base_price * 100
            best_bar  = best_move.idxmax()
            print(f"\n  Best move seen after 7AM: {best_move.max():.1f}% at "
                  f"{df.at[best_bar,'dt'].strftime('%H:%M')} "
                  f"(${df.at[best_bar,'high']:.3f}, vol={int(df.at[best_bar,'volume']):,})")
            print(f"  Max volume after 7AM: {int(candidates['volume'].max()):,}")
            print(f"  Volume needed: {int(avg_pre_vol * 10):,}")
        print("\n  → Stopped: no spark detected.")
        return

    spark_dt = df.at[spark_idx, "dt"]
    step(True, f"Spark at {spark_dt.strftime('%H:%M')}", f"price=${df.at[spark_idx,'high']:.3f}")

    # Step 5: HOD locking
    hdr("STEP 5: HOD DETECTION")
    post_spark = df.loc[spark_idx:]
    hod_price  = post_spark["high"].iloc[0]
    hod_idx    = post_spark.index[0]

    print(f"\n  Scanning for HOD (stops at first red candle closing at/below VWAP):")
    print(f"  {'Time':<8} {'High':>8} {'Close':>8} {'VWAP':>8} {'Color':<6} {'Decision'}")
    print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*30}")

    for idx, row in post_spark.iterrows():
        if row["high"] > hod_price:
            hod_price = row["high"]
            hod_idx   = idx
        color = "green" if row["is_green"] else ("red" if row["is_red"] else "doji")
        decision = ""
        if row["is_red"]:
            if row["close"] < row["vwap"]:
                decision = "→ HOD LOCKED (close below VWAP)"
            elif row["vwap"] > 0 and (row["close"] - row["vwap"]) / row["vwap"] <= 0.02:
                decision = "→ HOD LOCKED (close within 2% of VWAP)"
        print(f"  {row['dt'].strftime('%H:%M'):<8} {row['high']:>8.3f} {row['close']:>8.3f} "
              f"{row['vwap']:>8.3f} {color:<6} {decision}")
        if decision:
            break

    print(f"\n  HOD: ${hod_price:.3f} at {df.at[hod_idx,'dt'].strftime('%H:%M')}")
    lod_price = df["low"].min()
    print(f"  LOD: ${lod_price:.3f}")

    # Pre-spark volume
    pre_spark_vol = float(df.loc[:spark_idx - 1, "volume"].sum()) if spark_idx > 0 else 0.0
    print(f"  Pre-spark volume: {int(pre_spark_vol):,} (limit: {PRE_SPARK_VOL_MAX:,})")

    # Step 6: Pullback loop
    hdr("STEP 6: PULLBACK DETECTION")
    print(f"\n  Scanning for pullbacks from HOD at {df.at[hod_idx,'dt'].strftime('%H:%M')}...")
    print(f"  Pre-spark vol filter: {'FAIL' if pre_spark_vol > PRE_SPARK_VOL_MAX else 'PASS'} "
          f"({int(pre_spark_vol):,} vs max {PRE_SPARK_VOL_MAX:,})")

    pullback_count = 0
    pullback_seen  = 0
    current_hod    = hod_price
    scan_from      = hod_idx

    while pullback_count < 2 and pullback_seen < 4:
        # Find first red candle after scan_from
        post_hod = df.loc[scan_from + 1:]
        pb_start_idx = -1
        for idx, row in post_hod.iterrows():
            if row["is_red"]:
                pb_start_idx = idx
                break

        if pb_start_idx == -1:
            print(f"\n  No red candle found after {df.at[scan_from,'dt'].strftime('%H:%M')} — no pullback")
            break

        pb_time = df.at[pb_start_idx, "dt"]
        if df.at[pb_start_idx, "minute_of_day"] >= CUTOFF_HOUR * 60:
            print(f"\n  Pullback starts at {pb_time.strftime('%H:%M')} — after {CUTOFF_HOUR}AM cutoff")
            break

        pb_df = df.loc[pb_start_idx:]
        pb_df = pb_df[pb_df["minute_of_day"] < CUTOFF_HOUR * 60]
        pullback_seen += 1

        print(f"\n  --- Pullback #{pullback_seen} starting at {pb_time.strftime('%H:%M')} ---")

        # LOD check
        if (pb_df["close"] < lod_price).any():
            bad = pb_df[pb_df["close"] < lod_price].iloc[0]
            print(f"  ✗ LOD break: close ${bad['close']:.3f} < LOD ${lod_price:.3f} at {bad['dt'].strftime('%H:%M')}")
            break

        pb_low   = pb_df["low"].min()
        pb_depth = (current_hod - pb_low) / current_hod * 100
        avg_pb_vol = pb_df["volume"].mean()
        broke_vwap = (pb_df["close"] < pb_df["vwap"]).any()

        print(f"  Pullback depth: {pb_depth:.1f}%  avg bar vol: {int(avg_pb_vol):,}  broke VWAP: {broke_vwap}")

        if broke_vwap:
            # Find reclaim
            break_idx = pb_df[pb_df["close"] < pb_df["vwap"]].index[0]
            print(f"  Broke VWAP at {df.at[break_idx,'dt'].strftime('%H:%M')} (close=${df.at[break_idx,'close']:.3f})")

            post_break = df.loc[break_idx + 1:]
            post_break = post_break[post_break["minute_of_day"] < CUTOFF_HOUR * 60]
            reclaim_bars = post_break[(post_break["close"] > post_break["vwap"]) & post_break["is_green"]]

            if reclaim_bars.empty:
                print(f"  ✗ No reclaim found — price never closed back above VWAP")
                break

            reclaim_idx = reclaim_bars.index[0]
            reclaim_dt  = df.at[reclaim_idx, "dt"]
            print(f"  Reclaim at {reclaim_dt.strftime('%H:%M')} close=${df.at[reclaim_idx,'close']:.3f} VWAP=${df.at[reclaim_idx,'vwap']:.3f}")

            # Spark-to-reclaim volume
            s2r_vol = float(df.loc[spark_idx:reclaim_idx, "volume"].sum())
            vol_ok  = s2r_vol >= MIN_RECLAIM_VOL
            print(f"  Spark→reclaim volume: {int(s2r_vol):,} (min: {MIN_RECLAIM_VOL:,}) → {'✓ PASS' if vol_ok else '✗ FAIL'}")
            if not vol_ok:
                scan_from = reclaim_idx
                continue

            # Pre-spark filter
            if pre_spark_vol > PRE_SPARK_VOL_MAX:
                print(f"  ✗ Pre-spark vol {int(pre_spark_vol):,} > {PRE_SPARK_VOL_MAX:,} — filtered")
                scan_from = reclaim_idx
                continue

            # Straight-to-HOD check
            post_reclaim = df.loc[reclaim_idx + 1:]
            post_reclaim = post_reclaim[post_reclaim["minute_of_day"] < CUTOFF_HOUR * 60]
            went_straight = False
            for chk_idx, chk_row in post_reclaim.iterrows():
                if chk_row["high"] >= current_hod:
                    print(f"  ✗ Straight to HOD at {chk_row['dt'].strftime('%H:%M')} — continuation, not pullback")
                    new_hod = post_reclaim["high"].max()
                    if new_hod > current_hod:
                        current_hod = new_hod
                        scan_from   = post_reclaim["high"].idxmax()
                    went_straight = True
                    break
                # check vwap_retest
                vwap  = chk_row["vwap"]
                if vwap > 0 and chk_row["open"] > vwap:
                    low = chk_row["low"]
                    if low >= vwap and (low - vwap)/vwap <= 0.02:
                        break
                    elif low < vwap and (vwap - low)/vwap <= 0.02 and chk_row["close"] >= vwap:
                        break
            if went_straight:
                continue

            # Scan for retest
            print(f"  Scanning for VWAP retest after reclaim...")
            retest_idx = -1
            for idx, row in post_reclaim.iterrows():
                if row["high"] >= current_hod:
                    print(f"    Price hit HOD at {row['dt'].strftime('%H:%M')} before retest found")
                    break
                vwap = row["vwap"]
                if vwap > 0 and row["open"] > vwap:
                    low = row["low"]
                    if (low >= vwap and (low - vwap)/vwap <= 0.02) or \
                       (low < vwap and (vwap - low)/vwap <= 0.02 and row["close"] >= vwap):
                        retest_idx = idx
                        color = "doji" if row["is_doji"] else ("green" if row["is_green"] else "red")
                        print(f"    Retest at {row['dt'].strftime('%H:%M')} — {color} candle  "
                              f"open={row['open']:.3f} low={row['low']:.3f} close={row['close']:.3f} VWAP={vwap:.3f}")
                        break

            if retest_idx == -1:
                print(f"  ✗ No VWAP retest found")
                scan_from = reclaim_idx
                continue

            # Find entry
            post_retest = df.loc[retest_idx + 1:]
            post_retest = post_retest[post_retest["minute_of_day"] < CUTOFF_HOUR * 60]
            entry_idx   = -1
            entry_price = None

            retest_row = df.loc[retest_idx]
            is_doji_vwap = (retest_row["is_doji"] and
                            abs(retest_row["open"] - retest_row["vwap"]) / retest_row["vwap"] <= 0.02 and
                            abs(retest_row["close"] - retest_row["vwap"]) / retest_row["vwap"] <= 0.02)
            is_doji = retest_row["is_doji"]
            doji_high = retest_row["high"] if is_doji else None

            # Green retest = enter immediately
            if retest_row["is_green"] and not is_doji and retest_row["close"] > retest_row["vwap"]:
                ep = retest_row["open"] * (1 + ENTRY_SLIPPAGE)
                if retest_row["high"] >= ep:
                    entry_idx   = retest_idx
                    entry_price = ep
                    print(f"    Green retest → immediate entry at ${ep:.3f}")

            if entry_idx == -1:
                for idx, row in post_retest.iterrows():
                    if row["high"] >= current_hod:
                        break
                    if row["close"] < row["vwap"]:
                        print(f"    Price fell below VWAP at {row['dt'].strftime('%H:%M')} — no entry")
                        break
                    if row["is_green"] and row["close"] > row["vwap"]:
                        if is_doji_vwap:
                            ep = doji_high
                            if row["high"] >= ep:
                                room_chk = (current_hod * 0.99 - ep) / ep * 100
                                if room_chk >= MIN_ROOM_TO_TARGET:
                                    entry_idx   = idx
                                    entry_price = ep
                                    print(f"    Doji-VWAP flip entry at ${ep:.3f}")
                                else:
                                    print(f"    ✗ Doji flip but room only {room_chk:.1f}% < {MIN_ROOM_TO_TARGET}%")
                        elif is_doji:
                            ep = doji_high
                            if row["high"] >= ep:
                                entry_idx   = idx
                                entry_price = ep
                                print(f"    Doji flip entry at ${ep:.3f}")
                        else:
                            ep = row["open"] * (1 + ENTRY_SLIPPAGE)
                            if row["high"] >= ep:
                                entry_idx   = idx
                                entry_price = ep
                                print(f"    Entry at ${ep:.3f} on {row['dt'].strftime('%H:%M')} green candle")
                        break

            if entry_idx == -1:
                print(f"  ✗ No entry candle found")
                scan_from = retest_idx
                continue

            entry_dt = df.at[entry_idx, "dt"]
            mins_since_spark = (entry_dt - spark_dt).total_seconds() / 60
            time_ok = mins_since_spark <= MAX_MINS_SINCE_SPARK
            print(f"  Time since spark: {mins_since_spark:.0f} min (limit: {MAX_MINS_SINCE_SPARK}) → {'✓ PASS' if time_ok else '✗ FAIL'}")
            if not time_ok:
                scan_from = entry_idx
                continue

            reclaim_vol = df.at[reclaim_idx, "volume"]
            vol_ratio = reclaim_vol / avg_pb_vol if avg_pb_vol > 0 else 1.0
            vr_ok = vol_ratio <= 3.0
            print(f"  Reclaim vol ratio: {vol_ratio:.2f}x (limit 3x) → {'✓ PASS' if vr_ok else '✗ FAIL'}")
            if not vr_ok:
                scan_from = entry_idx
                continue

            target_price = current_hod * 0.99
            room = (target_price - entry_price) / entry_price * 100
            room_ok = room >= MIN_ROOM_TO_TARGET
            print(f"  Room to target: {room:.1f}% (min {MIN_ROOM_TO_TARGET}%) → {'✓ PASS' if room_ok else '✗ FAIL'}")
            if not room_ok:
                scan_from = entry_idx
                continue

            print(f"\n  ✓ VALID SIGNAL FOUND")
            print(f"    Entry:  ${entry_price:.4f} at {entry_dt.strftime('%H:%M')}")
            print(f"    Target: ${target_price:.4f} (HOD ${current_hod:.4f} × 0.99)")
            print(f"    Stop:   ${entry_price * (1 - STOP_PCT):.4f} (-{STOP_PCT*100:.0f}%)")
            print(f"    Room:   {room:.1f}%")
            pullback_count += 1
            scan_from = entry_idx

        else:
            # Case 2: held above VWAP
            print(f"  Case 2 (held above VWAP) — depth {pb_depth:.1f}%")
            if pb_depth < 3.0:
                print(f"  ✗ Pullback too shallow (<3%) — not a real pullback")
                scan_from = pb_df.index[-1]
                continue
            # Count taps
            taps = 0
            for idx, row in pb_df.iterrows():
                vwap = row["vwap"]
                if vwap > 0 and row["open"] > vwap and row["close"] >= vwap:
                    low = row["low"]
                    if (low >= vwap and (low - vwap)/vwap <= 0.02) or \
                       (low < vwap and (vwap - low)/vwap <= 0.02 and row["close"] >= vwap):
                        taps += 1
                        print(f"    Tap #{taps} at {row['dt'].strftime('%H:%M')}")
                        if taps >= 2:
                            break
                    else:
                        taps = 0
                else:
                    taps = 0
            if taps < 2:
                print(f"  ✗ Only {taps} VWAP tap(s) found — need 2")
                scan_from = pb_df.index[-1]
                continue
            print(f"  ✓ 2 VWAP taps found — Case 2 setup valid (not fully traced here)")
            scan_from = pb_df.index[-1]

    if pullback_count == 0:
        print(f"\n{'='*65}")
        print(f"  RESULT: NO SIGNAL DETECTED for {ticker} {date_str}")
        print(f"{'='*65}")
    else:
        print(f"\n{'='*65}")
        print(f"  RESULT: {pullback_count} SIGNAL(S) DETECTED for {ticker} {date_str}")
        print(f"{'='*65}")


if __name__ == "__main__":
    main()
