"""Trains models on signals.csv: logistic regression and random forest.

Outputs feature importance, win rate by feature bucket, walk-forward
validation results, a 0-100 trade score per signal (signals_scored.csv),
and pickled models.

Usage:
    python3 models_flatfile.py
"""

import pandas as pd
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
import pickle
from pathlib import Path

warnings.filterwarnings("ignore")

OUTPUT_DIR   = Path("/Users/kelvinchow/Desktop/DT model")
SIGNALS_PATH = OUTPUT_DIR / "signals" / "signals.csv"
MODELS_DIR   = OUTPUT_DIR / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "signals").mkdir(parents=True, exist_ok=True)

# --- LOAD AND PREPARE DATA ---

def load_data():
    df = pd.read_csv(SIGNALS_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print(f"\n{'='*65}")
    print(f"  MODEL TRAINING — VWAP Pullback Strategy")
    print(f"{'='*65}")
    print(f"  Total signals    : {len(df)}")
    print(f"  Date range       : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Win rate         : {df['hit_target'].mean()*100:.1f}%")
    print(f"  Avg return       : {df['return_pct'].mean():.2f}%")
    print(f"  Case 1 (VWAP)    : {(df['pullback_type']==1).sum()}")
    print(f"  Case 2 (Hold)    : {(df['pullback_type']==2).sum()}")
    print(f"{'='*65}\n")

    return df


def prepare_features(df):
    """Build feature matrix X and target y."""

    features = {}

    # Numeric features
    num_cols = [
        "gap_pct", "free_float", "short_interest", "days_to_cover",
        "premarket_volume", "pre_spark_volume", "hod_to_open_pct",
        "pullback_depth_pct", "pullback_duration_bars", "volume_ratio",
        "vwap_distance_pct", "room_to_target_pct", "risk_reward",
        "time_since_7am_min", "spark_move_pct",
        # max_profit_pct removed — outcome column (data leakage)
    ]
    for col in num_cols:
        if col in df.columns:
            features[col] = pd.to_numeric(df[col], errors="coerce")

    # Categorical features → encoded
    features["pullback_number"] = df["pullback_number"].astype(int)
    features["pullback_type"]   = df["pullback_type"].astype(int)
    features["is_explosive"]    = df["is_explosive"].astype(int) if "is_explosive" in df.columns else 0
    # reversal_loss is an OUTCOME column — not a feature (data leakage)

    # volume_ratio: INVERTED — lower is better (data shows <0.5x = 54% WR, 3x+ = 18% WR)
    # Bucket: <0.5=3(best), 0.5-1=2, 1-2=1, 2+=0(worst)
    def vol_bucket(v):
        try:
            v = float(v)
            if v < 0.5:  return 3   # best: 54% WR
            if v < 1.0:  return 2   # good: 45% WR
            if v < 2.0:  return 1   # ok:   39% WR
            return 0                 # bad:  25% WR
        except: return 1
    features["vol_ratio_bucket"] = df["volume_ratio"].apply(vol_bucket)

    # Remove volume_ratio raw (model was learning wrong direction)
    if "volume_ratio" in features:
        del features["volume_ratio"]

    # Remove noise features identified in permutation test
    # (removing them improves generalization)
    noise_cols = ["float_bucket", "time_bucket", "hod_to_open_pct",
                  "days_to_cover", "gap_pct", "free_float"]
    for col in noise_cols:
        if col in features:
            del features[col]

    # pullback_duration_bars: shorter = better (14 bars wins vs 18 bars loses)
    # Keep but flag direction for model awareness
    if "pullback_duration_bars" in features:
        # Already included above — model will learn the direction
        pass

    # Retest candle type: red=0, doji=1, green=2, other=3
    retest_map = {"red": 0, "doji": 1, "green_retest_entry": 2,
                  "green_consolidation": 2, "reclaim_retest": 2}
    features["retest_type_enc"] = df["retest_candle_type"].map(
        lambda x: retest_map.get(str(x).lower(), 3) if pd.notna(x) else 3
    )

    # Float buckets: <5M=0, 5-10M=1, 10-20M=2, 20-40M=3, unknown=4
    def float_bucket(f):
        try:
            f = float(f)
            if f < 5e6:   return 0
            if f < 10e6:  return 1
            if f < 20e6:  return 2
            return 3
        except:
            return 4
    features["float_bucket"] = df["free_float"].apply(float_bucket)

    # Time buckets: 7-7:30=0, 7:30-8=1, 8-8:30=2, 8:30-9=3
    def time_bucket(t):
        try:
            t = float(t)
            if t < 30:  return 0
            if t < 60:  return 1
            if t < 90:  return 2
            return 3
        except:
            return 2
    if "time_since_7am_min" in df.columns:
        features["time_bucket"] = df["time_since_7am_min"].apply(time_bucket)

    X = pd.DataFrame(features)
    y = df["hit_target"].astype(int)

    # Fill NaN with median
    X = X.fillna(X.median(numeric_only=True))
    X = X.fillna(0)

    return X, y


# --- EXPLORATORY ANALYSIS ---

def exploratory_analysis(df):
    print(f"\n{'─'*65}")
    print(f"  EXPLORATORY ANALYSIS")
    print(f"{'─'*65}")

    # Win rate by pullback type
    print(f"\n  Win Rate by Pullback Type:")
    for pt, label in [(1,"Case 1 (broke VWAP)"), (2,"Case 2 (held VWAP)")]:
        sub = df[df["pullback_type"] == pt]
        if len(sub) > 0:
            wr = sub["hit_target"].mean() * 100
            ar = sub["return_pct"].mean()
            print(f"    {label:<25}: {len(sub):>4} trades  WR={wr:.1f}%  AvgRet={ar:+.2f}%")

    # Win rate by pullback number
    print(f"\n  Win Rate by Pullback Number:")
    for pn in [1, 2]:
        sub = df[df["pullback_number"] == pn]
        if len(sub) > 0:
            wr = sub["hit_target"].mean() * 100
            ar = sub["return_pct"].mean()
            print(f"    Pullback #{pn:<22}: {len(sub):>4} trades  WR={wr:.1f}%  AvgRet={ar:+.2f}%")

    # Win rate by exit reason
    print(f"\n  Performance by Exit Reason:")
    for reason in df["exit_reason"].value_counts().index:
        sub = df[df["exit_reason"] == reason]
        ar  = sub["return_pct"].mean()
        print(f"    {reason:<22}: {len(sub):>4} trades  AvgRet={ar:+.2f}%")

    # Win rate by time bucket
    if "time_since_7am_min" in df.columns:
        print(f"\n  Win Rate by Signal Time:")
        buckets = [(0,30,"7:00-7:30"),(30,60,"7:30-8:00"),(60,90,"8:00-8:30"),(90,200,"8:30-9:00")]
        for lo, hi, label in buckets:
            sub = df[(df["time_since_7am_min"] >= lo) & (df["time_since_7am_min"] < hi)]
            if len(sub) > 0:
                wr = sub["hit_target"].mean() * 100
                ar = sub["return_pct"].mean()
                print(f"    {label:<12}: {len(sub):>4} trades  WR={wr:.1f}%  AvgRet={ar:+.2f}%")

    # Win rate by float bucket
    if "free_float" in df.columns:
        print(f"\n  Win Rate by Float Size:")
        float_buckets = [
            (0,       5e6,  "< 5M"),
            (5e6,     10e6, "5M-10M"),
            (10e6,    20e6, "10M-20M"),
            (20e6,    40e6, "20M-40M"),
        ]
        for lo, hi, label in float_buckets:
            try:
                sub = df[(pd.to_numeric(df["free_float"], errors="coerce") >= lo) &
                         (pd.to_numeric(df["free_float"], errors="coerce") < hi)]
                if len(sub) > 0:
                    wr = sub["hit_target"].mean() * 100
                    ar = sub["return_pct"].mean()
                    print(f"    Float {label:<10}: {len(sub):>4} trades  WR={wr:.1f}%  AvgRet={ar:+.2f}%")
            except:
                pass

    # Win rate by room to target
    if "room_to_target_pct" in df.columns:
        print(f"\n  Win Rate by Room to Target:")
        room_buckets = [(5,10,"5-10%"),(10,20,"10-20%"),(20,35,"20-35%"),(35,100,"35%+")]
        for lo, hi, label in room_buckets:
            sub = df[(df["room_to_target_pct"] >= lo) & (df["room_to_target_pct"] < hi)]
            if len(sub) > 0:
                wr = sub["hit_target"].mean() * 100
                ar = sub["return_pct"].mean()
                print(f"    Room {label:<10}: {len(sub):>4} trades  WR={wr:.1f}%  AvgRet={ar:+.2f}%")

    # Reversal losses
    if "reversal_loss" in df.columns:
        rev = df[df["reversal_loss"] == 1]
        print(f"\n  Reversal Losses (was winning, then reversed):")
        print(f"    Count            : {len(rev)} ({len(rev)/len(df)*100:.1f}% of all trades)")
        if len(rev) > 0:
            print(f"    Avg max profit   : {rev['max_profit_pct'].mean():.2f}%")
            print(f"    Avg final return : {rev['return_pct'].mean():.2f}%")


# --- MODEL A: LOGISTIC REGRESSION ---

def train_logistic(X_train, y_train, X_test, y_test, feature_names):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, classification_report

    scaler  = StandardScaler()
    Xs_train = scaler.fit_transform(X_train)
    Xs_test  = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(Xs_train, y_train)

    y_pred = model.predict(Xs_test)
    y_prob = model.predict_proba(Xs_test)[:, 1]
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'─'*65}")
    print(f"  MODEL A: LOGISTIC REGRESSION")
    print(f"{'─'*65}")
    print(f"  Test accuracy    : {acc*100:.1f}%")
    print(f"  Baseline (guess all wins): {y_test.mean()*100:.1f}%")

    # Coefficients
    coefs = sorted(zip(feature_names, model.coef_[0]), key=lambda x: abs(x[1]), reverse=True)
    print(f"\n  Feature Coefficients (larger = more predictive):")
    print(f"  {'Feature':<30} {'Coefficient':>12} {'Direction'}")
    print(f"  {'─'*55}")
    for feat, coef in coefs[:15]:
        direction = "↑ helps win" if coef > 0 else "↓ hurts win"
        print(f"  {feat:<30} {coef:>+12.4f}  {direction}")

    return model, scaler, y_prob


# --- MODEL B: RANDOM FOREST ---

def train_random_forest(X_train, y_train, X_test, y_test, feature_names):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'─'*65}")
    print(f"  MODEL B: RANDOM FOREST")
    print(f"{'─'*65}")
    print(f"  Test accuracy    : {acc*100:.1f}%")

    # Feature importance
    importances = sorted(zip(feature_names, model.feature_importances_),
                         key=lambda x: x[1], reverse=True)
    print(f"\n  Feature Importance Ranking:")
    print(f"  {'Rank':<6} {'Feature':<30} {'Importance':>12} {'Bar'}")
    print(f"  {'─'*60}")
    for rank, (feat, imp) in enumerate(importances[:15], 1):
        bar = "█" * int(imp * 200)
        print(f"  {rank:<6} {feat:<30} {imp:>12.4f}  {bar}")

    return model, y_prob


# --- WALK-FORWARD VALIDATION ---

def walk_forward_validation(df, X, y):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    print(f"\n{'─'*65}")
    print(f"  WALK-FORWARD VALIDATION")
    print(f"{'─'*65}")
    print(f"  (Train on past months, test on next month)")
    print(f"  {'Period':<20} {'Train':>6} {'Test':>6} {'WR%':>7} {'Model WR%':>10} {'Improvement':>12}")
    print(f"  {'─'*65}")

    df_wf  = df.copy()
    months = df_wf["date"].dt.to_period("M").unique()

    if len(months) < 4:
        print("  Not enough months for walk-forward validation")
        return

    results  = []
    _lock_wf = threading.Lock()
    _printed = []

    def run_fold(i):
        train_months = months[:i]
        test_month   = months[i]
        train_mask   = df_wf["date"].dt.to_period("M").isin(train_months)
        test_mask    = df_wf["date"].dt.to_period("M") == test_month
        X_tr, y_tr   = X[train_mask], y[train_mask]
        X_te, y_te   = X[test_mask],  y[test_mask]
        if len(X_te) < 3 or len(y_tr) < 10:
            return None
        m = RandomForestClassifier(n_estimators=100, max_depth=4,
                                   min_samples_leaf=3, random_state=42,
                                   class_weight="balanced")
        m.fit(X_tr, y_tr)
        y_prob      = m.predict_proba(X_te)[:, 1]
        baseline    = y_te.mean() * 100
        high_conf   = y_te[y_prob >= 0.55]
        model_wr    = high_conf.mean() * 100 if len(high_conf) > 0 else 0
        improvement = model_wr - baseline
        return {
            "period": str(test_month), "train_size": len(X_tr),
            "test_size": len(X_te), "baseline_wr": baseline,
            "model_wr": model_wr, "improvement": improvement,
        }

    fold_indices = list(range(3, len(months)))
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(run_fold, i): i for i in fold_indices}
        fold_results = []
        for future in as_completed(futures):
            r = future.result()
            if r: fold_results.append(r)

    # Print in chronological order
    fold_results.sort(key=lambda x: x["period"])
    for r in fold_results:
        sign = "+" if r["improvement"] >= 0 else ""
        print(f"  {r['period']:<20} {r['train_size']:>6} {r['test_size']:>6} "
              f"{r['baseline_wr']:>6.1f}% {r['model_wr']:>9.1f}% {sign}{r['improvement']:>10.1f}%")
        results.append(r)

    if results:
        avg_imp  = np.mean([r["improvement"] for r in results])
        positive = sum(1 for r in results if r["improvement"] > 0)
        print(f"  {'─'*65}")
        print(f"  Avg improvement  : {avg_imp:+.1f}%")
        print(f"  Positive months  : {positive}/{len(results)}")
        if avg_imp > 2:
            print(f"  ✅ Strategy shows consistent alpha across time periods")
        elif avg_imp > 0:
            print(f"  ⚠️  Marginal alpha — consider more data before trading live")
        else:
            print(f"  ❌ No consistent alpha detected — revisit strategy rules")

    return results


# --- TRADE SCORING ---

def score_trades(df, X, model_a, scaler_a, model_b):
    """
    Assign a score 0-100 to each trade combining both models.
    Score = average of logistic regression probability + RF probability
    """
    from sklearn.preprocessing import StandardScaler

    Xs = scaler_a.transform(X)
    prob_a = model_a.predict_proba(Xs)[:, 1]
    prob_b = model_b.predict_proba(X)[:, 1]

    # Combined score
    combined = (prob_a + prob_b) / 2
    scores   = (combined * 100).round(1)

    df_scored = df.copy()
    df_scored["trade_score"]   = scores
    df_scored["prob_logistic"] = (prob_a * 100).round(1)
    df_scored["prob_rf"]       = (prob_b * 100).round(1)

    print(f"\n{'─'*65}")
    print(f"  TRADE SCORING ANALYSIS")
    print(f"{'─'*65}")

    thresholds = [40, 50, 55, 60, 65, 70]
    print(f"  {'Score Threshold':<20} {'Trades':>7} {'Win Rate':>10} {'Avg Return':>12} {'vs Baseline':>13}")
    print(f"  {'─'*65}")

    baseline_wr  = df["hit_target"].mean() * 100
    baseline_ret = df["return_pct"].mean()

    for thresh in thresholds:
        sub = df_scored[df_scored["trade_score"] >= thresh]
        if len(sub) < 3:
            continue
        wr    = sub["hit_target"].mean() * 100
        ar    = sub["return_pct"].mean()
        vs_bl = wr - baseline_wr
        sign  = "+" if vs_bl >= 0 else ""
        print(f"  Score >= {thresh:<11} {len(sub):>7} {wr:>9.1f}% {ar:>+11.2f}% "
              f"{sign}{vs_bl:>11.1f}%")

    # Save scored CSV
    out_path = OUTPUT_DIR / "signals" / "signals_scored.csv"
    df_scored.to_csv(out_path, index=False)
    print(f"\n  Scored signals saved to: {out_path}")

    return df_scored


# --- EXPECTANCY ---

def compute_expectancy(df, label="All signals"):
    wins   = df[df["hit_target"] == 1]["return_pct"]
    losses = df[df["hit_target"] == 0]["return_pct"]

    wr     = len(wins) / len(df) if len(df) > 0 else 0
    lr     = 1 - wr
    avg_w  = wins.mean()  if len(wins)   > 0 else 0
    avg_l  = losses.mean() if len(losses) > 0 else 0
    ev     = (wr * avg_w) + (lr * avg_l)

    print(f"\n  Expectancy — {label}:")
    print(f"    Win rate    : {wr*100:.1f}%")
    print(f"    Avg win     : {avg_w:+.2f}%")
    print(f"    Avg loss    : {avg_l:+.2f}%")
    print(f"    Expectancy  : {ev:+.3f}% per trade")
    if ev > 0:
        print(f"    ✅ Positive expectancy — strategy makes money over time")
    else:
        print(f"    ❌ Negative expectancy — strategy loses money over time")
    return ev


# --- MAIN ---

def main():
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        print("Install sklearn: pip3 install scikit-learn")
        return

    # Load data
    df = load_data()

    if len(df) < 30:
        print(f"⚠️  Only {len(df)} signals — need at least 30 for reliable modeling")
        print("   Run signals.py first to generate more signals")
        return

    # Exploratory analysis
    exploratory_analysis(df)

    # Prepare features
    X, y = prepare_features(df)
    feature_names = list(X.columns)
    print(f"\n  Features used: {len(feature_names)}")
    print(f"  {feature_names}")

    # Chronological train/test split (80/20)
    split = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    print(f"\n  Train size: {len(X_train)} signals ({df['date'].iloc[0].date()} → {df['date'].iloc[split-1].date()})")
    print(f"  Test size : {len(X_test)} signals ({df['date'].iloc[split].date()} → {df['date'].iloc[-1].date()})")

    # Overall expectancy
    print(f"\n{'─'*65}")
    print(f"  EXPECTANCY ANALYSIS")
    print(f"{'─'*65}")
    compute_expectancy(df, "All signals")
    compute_expectancy(df[df["pullback_type"]==1], "Case 1 (broke VWAP)")
    compute_expectancy(df[df["pullback_type"]==2], "Case 2 (held VWAP)")
    compute_expectancy(df[df["pullback_number"]==1], "1st pullback")
    compute_expectancy(df[df["pullback_number"]==2], "2nd pullback")

    # Train models
    model_a, scaler_a, prob_a = train_logistic(X_train, y_train, X_test, y_test, feature_names)
    model_b, prob_b           = train_random_forest(X_train, y_train, X_test, y_test, feature_names)

    # Walk-forward validation
    walk_forward_validation(df, X, y)

    # Score all trades
    df_scored = score_trades(df, X, model_a, scaler_a, model_b)

    # Save models
    with open(MODELS_DIR / "model_a_logistic.pkl", "wb") as f:
        pickle.dump({"model": model_a, "scaler": scaler_a, "features": feature_names}, f)
    with open(MODELS_DIR / "model_b_rf.pkl", "wb") as f:
        pickle.dump({"model": model_b, "features": feature_names}, f)

    print(f"\n{'='*65}")
    print(f"  MODELS SAVED")
    print(f"  {MODELS_DIR / 'model_a_logistic.pkl'}")
    print(f"  {MODELS_DIR / 'model_b_rf.pkl'}")
    print(f"{'='*65}")

    # Final recommendations
    print(f"\n{'─'*65}")
    print(f"  KEY INSIGHTS")
    print(f"{'─'*65}")

    # Best time window
    if "time_since_7am_min" in df.columns:
        best_time = df.groupby(pd.cut(df["time_since_7am_min"],
                    bins=[0,30,60,90,120],
                    labels=["7:00-7:30","7:30-8:00","8:00-8:30","8:30-9:00"])
                    )["hit_target"].mean()
        best_window = best_time.idxmax()
        print(f"  Best entry window : {best_window} AM ({best_time.max()*100:.1f}% win rate)")

    # Best pullback type
    c1_wr = df[df["pullback_type"]==1]["hit_target"].mean()
    c2_wr = df[df["pullback_type"]==2]["hit_target"].mean()
    print(f"  Best pullback type: {'Case 1 (broke VWAP)' if c1_wr > c2_wr else 'Case 2 (held VWAP)'} "
          f"({max(c1_wr,c2_wr)*100:.1f}% win rate)")

    # High score threshold recommendation
    for thresh in [60, 55, 50]:
        high = df_scored[df_scored["trade_score"] >= thresh]
        if len(high) >= 10:
            wr = high["hit_target"].mean() * 100
            ev = compute_expectancy(high, f"Score >= {thresh}")
            if ev > 0:
                print(f"\n  ✅ RECOMMENDATION: Only take trades with score >= {thresh}")
                print(f"     This filters to {len(high)} trades with {wr:.1f}% win rate")
                break

    print(f"\n{'='*65}\n")


if __name__ == "__main__":
    main()
