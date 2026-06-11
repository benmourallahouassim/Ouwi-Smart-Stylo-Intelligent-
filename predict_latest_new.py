# predict_latest_new.py (GOOD/BAD ONLY - STABLE RULES)
# - Template (wordcheck) is the main decision for GOOD.
# - BAD has priority for strong bad gates (chaos/pause/jerk/low-energy/etc).
# - motion_proba_good is NOT trusted unless it is EXTREMELY low + strong evidence.

import os, glob, sys
import numpy as np
import pandas as pd
import joblib

ROOT = "dataset"
SENS = ["Ax", "Ay", "Az", "Gx", "Gy", "Gz"]

# ---------- Activity Detection ----------
MIN_SAMPLES = 20
ACC_STD_THR = 0.015
GYR_STD_THR = 0.80

# ---------- Wordcheck / safety ----------
WORD_OK_MARGIN = 1.00
JERK_MEAN_THR  = 0.015
DEFAULT_RATIO_THR = 0.80

# ---------- Chaos/Fast BAD gate ----------
GYR_STD_FAST_THR = 7.0
GYR_PATH_THR     = 220.0
ACC_PATH_THR     = 3.0

# ---------- Still/Pause BAD gate ----------
STILL_GYR_THR = 0.35
STILL_RATIO_BAD_THR = 0.40

ACC_STILL_THR = 0.15
ACC_STILL_RATIO_BAD_THR = 0.50

# ---------- Low-energy BAD gate ----------
GYR_ENERGY_BAD_THR = 1.20
ACC_ENERGY_BAD_THR = 0.80

# ---------- Slow/bad gates ----------
GYR_STD_BADSLOW_THR = 2.70
RATIO_LOW_THR       = 0.30
SLOW_ACC_PATH_THR   = 0.80

# ---------- Borderline slow bad ----------
SLOW_BAD_BORDERLINE_RATIO_MIN = 0.95
SLOW_BAD_BORDERLINE_PROBA_MAX = 0.08  # (kept, but proba is not trusted alone)

# ---------- gyro/acc ratio gate ----------
GYR_ACC_RATIO_BAD_THR = 350.0

# ---------- Template tolerance ----------
TEMPLATE_RATIO_TOL = 0.08   # allow passing if ratio <= ratio_thr + tol
# extra: if failure is "big", treat as truly failed
TEMPLATE_FAIL_HARD_MARGIN = 0.20  # if ratio > ratio_thr + tol + this => hard fail

# ---------- Proba usage (very conservative) ----------
# Only used as extra BAD evidence if extremely low + hard template fail + suspicious motion
PROBA_EXTREME_LOW = 0.02
SUSP_SLOW_STRONG  = 0.35
SUSP_GYR_STD_STRONG = 3.20

# ---------- Load models ----------
motion = joblib.load("motion_model.joblib")
motion_model = motion["model"]
MOTION_FEATS = motion["feature_cols"]

wc = joblib.load("wordcheck.joblib")
WC_FEATS   = wc["feature_cols"]
TEMPLATES  = wc["templates"]
THRESHOLDS = wc["thresholds"]
RATIO_THRS = wc.get("ratio_thrs", {})
WC_MU      = wc.get("mu", None)
WC_SIGMA   = wc.get("sigma", None)

def latest_csv():
    files = glob.glob(os.path.join(ROOT, "**", "*.csv"), recursive=True)
    if not files:
        return None
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files[0]

def extract_features(csv_path):
    df = pd.read_csv(csv_path).dropna()
    if len(df) < MIN_SAMPLES:
        return None, df

    for c in SENS:
        if c not in df.columns:
            raise KeyError(f"Missing column '{c}' in {csv_path}. Columns={list(df.columns)}")

    X = df[SENS].astype(float).values
    acc = X[:, :3]
    gyr = X[:, 3:]

    acc_mag = np.linalg.norm(acc, axis=1)
    gyr_mag = np.linalg.norm(gyr, axis=1)
    jerk = np.diff(acc_mag)

    feats = {}
    for i, c in enumerate(SENS):
        feats[c + "_mean"] = float(X[:, i].mean())
        feats[c + "_std"]  = float(X[:, i].std(ddof=0))

    feats["accMag_mean"] = float(acc_mag.mean())
    feats["accMag_std"]  = float(acc_mag.std(ddof=0))
    feats["gyrMag_mean"] = float(gyr_mag.mean())
    feats["gyrMag_std"]  = float(gyr_mag.std(ddof=0))

    feats["jerk_mean"] = float(np.abs(jerk).mean()) if len(jerk) else 0.0
    feats["jerk_std"]  = float(jerk.std(ddof=0)) if len(jerk) else 0.0

    feats["acc_path"] = float(np.sum(np.abs(np.diff(acc_mag)))) if len(acc_mag) > 1 else 0.0
    feats["gyr_path"] = float(np.sum(np.abs(np.diff(gyr_mag)))) if len(gyr_mag) > 1 else 0.0

    feats["still_ratio_gyr"] = float((gyr_mag < STILL_GYR_THR).mean())
    feats["still_ratio_acc"] = float((acc_mag < ACC_STILL_THR).mean())

    feats["gyr_energy"] = float(np.mean(gyr_mag ** 2))
    feats["acc_energy"] = float(np.mean(acc_mag ** 2))

    feats["gyr_acc_ratio"] = float((feats["gyr_path"] + 1e-6) / (feats["acc_path"] + 1e-6))

    feats["meta_n_samples"] = float(len(df))
    return feats, df

def activity_detection(df):
    X = df[SENS].astype(float).values
    acc_mag = np.linalg.norm(X[:, :3], axis=1)
    gyr_mag = np.linalg.norm(X[:, 3:], axis=1)
    acc_std = float(acc_mag.std(ddof=0))
    gyr_std = float(gyr_mag.std(ddof=0))
    is_writing = (acc_std >= ACC_STD_THR) or (gyr_std >= GYR_STD_THR)
    return is_writing, acc_std, gyr_std

def infer_word(csv_path):
    parts = os.path.normpath(csv_path).split(os.sep)
    return parts[-3] if len(parts) >= 3 else "unknown"

def motion_proba_good(feats):
    X_motion = pd.DataFrame([[feats.get(c, 0.0) for c in MOTION_FEATS]], columns=MOTION_FEATS)
    proba = motion_model.predict_proba(X_motion)[0]
    classes = list(motion_model.classes_)
    good_idx = classes.index(1) if 1 in classes else 1
    return float(proba[good_idx])

if __name__ == "__main__":
    # Optional path argument
    if len(sys.argv) > 1:
        path = sys.argv[1]
        if not os.path.exists(path):
            print("❌ File not found:", path)
            raise SystemExit(1)
    else:
        path = latest_csv()
        if path is None:
            print("❌ No CSV found in dataset/")
            raise SystemExit(1)

    feats, df = extract_features(path)
    if feats is None:
        print("🚫 NOT_WRITING (session too short)")
        print("📄 file:", path)
        raise SystemExit(0)

    writing, acc_std, gyr_std_activity = activity_detection(df)
    if not writing:
        print("🚫 NOT_WRITING (pen idle / too small motion)")
        print("📄 file:", path)
        print("acc_std:", acc_std, "| gyr_std:", gyr_std_activity)
        raise SystemExit(0)

    word = infer_word(path)
    proba_good = motion_proba_good(feats)

    gyr_std_feat = float(feats.get("gyrMag_std", 0.0))
    gyr_path = float(feats.get("gyr_path", 0.0))
    acc_path = float(feats.get("acc_path", 0.0))
    jerk_mean = float(feats.get("jerk_mean", 0.0))

    slow = acc_path < SLOW_ACC_PATH_THR
    smooth = (jerk_mean < JERK_MEAN_THR)

    chaos_flag = (gyr_std_feat > GYR_STD_FAST_THR) or (gyr_path > GYR_PATH_THR) or (acc_path > ACC_PATH_THR)

    still_ratio_gyr = float(feats.get("still_ratio_gyr", 0.0))
    still_ratio_acc = float(feats.get("still_ratio_acc", 0.0))
    pause_gyr = (still_ratio_gyr > STILL_RATIO_BAD_THR)
    pause_acc = (still_ratio_acc > ACC_STILL_RATIO_BAD_THR)

    gyr_energy = float(feats.get("gyr_energy", 0.0))
    acc_energy = float(feats.get("acc_energy", 0.0))
    low_energy = (gyr_energy < GYR_ENERGY_BAD_THR) and (acc_energy < ACC_ENERGY_BAD_THR)

    # ---------- Wordcheck ----------
    dist = thr = thr_ok = ratio = None
    ratio_thr = float(RATIO_THRS.get(word, DEFAULT_RATIO_THR))

    word_ok = False
    near_template = False
    hard_template_fail = False

    if word in TEMPLATES:
        X_wc = np.array([feats.get(c, 0.0) for c in WC_FEATS], dtype=float)
        if WC_MU is not None and WC_SIGMA is not None:
            X_wc = (X_wc - WC_MU) / WC_SIGMA

        dist = float(np.linalg.norm(X_wc - TEMPLATES[word]))
        thr = float(THRESHOLDS[word])
        thr_ok = float(WORD_OK_MARGIN * thr)
        ratio = (dist / thr) if (thr and thr > 0) else 999.0

        # base pass
        word_ok = (dist <= thr_ok) and (ratio <= ratio_thr)

        # tolerate small ratio overshoot
        near_template = (dist <= thr_ok) and (ratio <= (ratio_thr + TEMPLATE_RATIO_TOL))
        # hard fail only if far beyond tolerance
        hard_template_fail = (ratio > (ratio_thr + TEMPLATE_RATIO_TOL + TEMPLATE_FAIL_HARD_MARGIN))

        # if near template and smooth and no chaos/pause -> treat as OK
        if near_template and smooth and (not chaos_flag) and (not pause_gyr) and (not pause_acc):
            word_ok = True
    else:
        hard_template_fail = True  # no template for this word

    jerk_flag = (jerk_mean > JERK_MEAN_THR)

    # ---------- Extra gates ----------
    slow_bad_old = (gyr_std_activity > GYR_STD_BADSLOW_THR) and (ratio is not None) and (ratio < RATIO_LOW_THR)

    slow_bad_borderline = (
        slow and
        (ratio is not None) and (ratio >= SLOW_BAD_BORDERLINE_RATIO_MIN) and
        (proba_good <= SLOW_BAD_BORDERLINE_PROBA_MAX)
    )

    gyr_acc_ratio = float(feats.get("gyr_acc_ratio", 0.0))
    bad_gyr_acc_ratio = slow and (gyr_acc_ratio > GYR_ACC_RATIO_BAD_THR)

    # forgive chaos only if slow+smooth+template OK
    forgive_slow_chaos = False
    if (dist is not None) and (thr_ok is not None):
        template_ok_dist = (dist <= thr_ok)
        forgive_slow_chaos = slow and smooth and template_ok_dist

    # ---------- Conservative proba BAD (only if extremely low + hard fail + suspicious motion) ----------
    suspicious_motion = (acc_path <= SUSP_SLOW_STRONG) or (gyr_std_activity >= SUSP_GYR_STD_STRONG) or chaos_flag
    proba_extreme_bad = (proba_good <= PROBA_EXTREME_LOW) and hard_template_fail and suspicious_motion

    # ---------- FINAL BAD ----------
    bad_strong = (
        (chaos_flag and (not forgive_slow_chaos)) or
        pause_gyr or
        pause_acc or
        low_energy or
        jerk_flag or
        slow_bad_old or
        bad_gyr_acc_ratio or
        slow_bad_borderline or
        proba_extreme_bad
    )

    final = "BAD" if bad_strong else "GOOD"

    # ---------- DEBUG ----------
    reasons = []
    if chaos_flag and (not forgive_slow_chaos): reasons.append("chaos_fast_gate")
    if pause_gyr: reasons.append("pause_gyr")
    if pause_acc: reasons.append("pause_acc")
    if low_energy: reasons.append("low_energy")
    if jerk_flag: reasons.append(f"jerk_mean>{JERK_MEAN_THR}")
    if slow_bad_old: reasons.append("slow_bad_old")
    if slow_bad_borderline: reasons.append("slow_bad_borderline")
    if bad_gyr_acc_ratio: reasons.append("gyr_acc_ratio_bad")
    if proba_extreme_bad: reasons.append("proba_extreme_bad")
    if (word not in TEMPLATES): reasons.append("no_template_for_word")
    if near_template and final == "GOOD": reasons.append("near_template_forgiven")
    if forgive_slow_chaos and chaos_flag and final == "GOOD": reasons.append("forgive_slow_chaos")

    dist_ratio = ratio if ratio is not None else 999.0

    print("🧾 REASONS:", " | ".join(reasons) if reasons else "NONE")
    print("📄 file:", path)
    print("✍️ word:", word)

    print("📌 motion_proba_good:", proba_good)
    print("🌀 chaos:", chaos_flag, "| gyrMag_std:", gyr_std_feat, "| gyr_path:", gyr_path, "| acc_path:", acc_path)

    print("⏸️ still_ratio_gyr:", still_ratio_gyr, "| thr:", STILL_RATIO_BAD_THR)
    print("⏸️ still_ratio_acc:", still_ratio_acc, "| thr:", ACC_STILL_RATIO_BAD_THR)

    print("🔋 energy:", "| gyr_energy:", gyr_energy, "thr:", GYR_ENERGY_BAD_THR,
          "| acc_energy:", acc_energy, "thr:", ACC_ENERGY_BAD_THR, "| low_energy:", low_energy)

    print("🔎 dist:", dist, "| thr:", thr, "| thr_ok:", thr_ok)
    print("📏 dist_ratio:", dist_ratio, "| ratio_thr:", ratio_thr,
          "| word_ok:", word_ok, "| near_template:", near_template,
          "| hard_template_fail:", hard_template_fail)

    print("🧷 slow_bad_old:", slow_bad_old, "| gyr_std_activity:", gyr_std_activity, "thr:", GYR_STD_BADSLOW_THR,
          "| ratio:", dist_ratio, "thr:", RATIO_LOW_THR)

    print("🧷 gyr_acc_ratio:", gyr_acc_ratio, "| thr:", GYR_ACC_RATIO_BAD_THR, "| bad:", bad_gyr_acc_ratio)

    print("🧷 proba_extreme_bad:", proba_extreme_bad,
          "| proba_thr:", PROBA_EXTREME_LOW, "| suspicious_motion:", suspicious_motion)

    print("⚡ jerk_mean:", jerk_mean, "| jerk_thr:", JERK_MEAN_THR, "| jerk_flag:", jerk_flag)
    print("📉 activity: acc_std =", acc_std, "| gyr_std =", gyr_std_activity)
    print("✅ FINAL:", final)
