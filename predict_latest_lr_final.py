import os, glob, sys, warnings
import numpy as np
import pandas as pd
import joblib

# ===================== CONFIG =====================
ROOT = "dataset"
SENS = ["Ax","Ay","Az","Gx","Gy","Gz"]
MIN_SAMPLES = 20

# NOT_WRITING (خفيف)
ACC_STD_THR = 0.015
GYR_STD_THR = 0.80

# WordCheck
WORD_OK_MARGIN = 1.00
DEFAULT_RATIO_THR = 0.80
RATIO_THR_CAP = 0.55  # شدّ: 0.50 / رخّي: 0.60

# Model decision
PROBA_GOOD_THR = 0.65  # شدّ: 0.70 / رخّي: 0.60

warnings.filterwarnings("ignore", category=UserWarning, message="X has feature names")

# ===================== LOAD =====================
motion = joblib.load("motion_model_lr_final.joblib")
motion_model = motion["model"]
MOTION_FEATS = motion["feature_cols"]

wc = joblib.load("wordcheck.joblib")
WC_FEATS   = wc["feature_cols"]
TEMPLATES  = wc["templates"]
THRESHOLDS = wc["thresholds"]
RATIO_THRS = wc.get("ratio_thrs", {})
WC_MU      = wc.get("mu", None)
WC_SIGMA   = wc.get("sigma", None)

# ===================== HELPERS =====================
def latest_csv():
    files = glob.glob(os.path.join(ROOT, "**", "*.csv"), recursive=True)
    if not files:
        return None
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files[0]

def infer_word(csv_path):
    parts = os.path.normpath(csv_path).split(os.sep)
    return parts[-3] if len(parts) >= 3 else "unknown"

def activity_detection(df):
    X = df[SENS].astype(float).values
    acc_mag = np.linalg.norm(X[:, :3], axis=1)
    gyr_mag = np.linalg.norm(X[:, 3:], axis=1)
    acc_std = float(acc_mag.std(ddof=0))
    gyr_std = float(gyr_mag.std(ddof=0))
    is_writing = (acc_std >= ACC_STD_THR) or (gyr_std >= GYR_STD_THR)
    return is_writing, acc_std, gyr_std

def _get_classes(model):
    # Pipeline(clf=...) أو model مباشرة
    if hasattr(model, "named_steps") and "clf" in model.named_steps:
        clf = model.named_steps["clf"]
        if hasattr(clf, "classes_"):
            return list(clf.classes_)
    if hasattr(model, "classes_"):
        return list(model.classes_)
    return None

def _prepare_arrays(df):
    X = df[SENS].astype(float).values
    acc = X[:, :3]
    gyr = X[:, 3:]
    acc_mag = np.linalg.norm(acc, axis=1)
    gyr_mag = np.linalg.norm(gyr, axis=1)
    jerk = np.diff(acc_mag)
    return X, acc, gyr, acc_mag, gyr_mag, jerk

def build_feature_dict(df):
    """
    نحسب باك كبير من features، وبعدها أي feature يطلبو الموديل نطلّعوه.
    """
    X, acc, gyr, acc_mag, gyr_mag, jerk = _prepare_arrays(df)

    feats = {}

    # axis mean/std
    for i, c in enumerate(SENS):
        feats[f"{c}_mean"] = float(X[:, i].mean())
        feats[f"{c}_std"]  = float(X[:, i].std(ddof=0))

    # magnitudes
    feats["accMag_mean"] = float(acc_mag.mean())
    feats["accMag_std"]  = float(acc_mag.std(ddof=0))
    feats["gyrMag_mean"] = float(gyr_mag.mean())
    feats["gyrMag_std"]  = float(gyr_mag.std(ddof=0))

    # jerk
    feats["jerk_mean"] = float(np.abs(jerk).mean()) if len(jerk) else 0.0
    feats["jerk_std"]  = float(jerk.std(ddof=0)) if len(jerk) else 0.0

    # paths
    feats["acc_path"] = float(np.sum(np.abs(np.diff(acc_mag)))) if len(acc_mag) > 1 else 0.0
    feats["gyr_path"] = float(np.sum(np.abs(np.diff(gyr_mag)))) if len(gyr_mag) > 1 else 0.0

    # energy
    feats["acc_energy"] = float(np.mean(acc_mag ** 2))
    feats["gyr_energy"] = float(np.mean(gyr_mag ** 2))

    # still ratios (if needed)
    feats["still_ratio_acc"] = float((acc_mag < 0.15).mean())
    feats["still_ratio_gyr"] = float((gyr_mag < 0.35).mean())

    # ratio helper
    feats["gyr_acc_ratio"] = float((feats["gyr_path"] + 1e-6) / (feats["acc_path"] + 1e-6))

    feats["meta_n_samples"] = float(len(df))
    return feats

def vector_from_feats(feats, cols):
    return np.array([[feats.get(c, 0.0) for c in cols]], dtype=float)

def motion_proba_good(feats):
    x = vector_from_feats(feats, MOTION_FEATS)
    proba_vec = motion_model.predict_proba(x)[0]
    classes = _get_classes(motion_model)
    if classes is None:
        return float(proba_vec[-1]), proba_vec, classes
    good_idx = classes.index(1) if 1 in classes else (len(classes) - 1)
    return float(proba_vec[good_idx]), proba_vec, classes

def wordcheck_eval(word, feats):
    ratio_thr_raw = float(RATIO_THRS.get(word, DEFAULT_RATIO_THR))
    ratio_thr = min(ratio_thr_raw, RATIO_THR_CAP)

    if word not in TEMPLATES:
        return {
            "word_ok": False,
            "dist": None, "thr": None, "thr_ok": None,
            "ratio": 999.0,
            "ratio_thr_raw": ratio_thr_raw,
            "ratio_thr_cap": ratio_thr,
            "note": "no_template"
        }

    x = np.array([feats.get(c, 0.0) for c in WC_FEATS], dtype=float)

    # نفس normalization تاع التدريب (إذا موجود)
    if WC_MU is not None and WC_SIGMA is not None:
        x = (x - WC_MU) / WC_SIGMA

    centroid = np.array(TEMPLATES[word], dtype=float)
    dist = float(np.linalg.norm(x - centroid))
    thr = float(THRESHOLDS[word])
    thr_ok = float(WORD_OK_MARGIN * thr)
    ratio = float(dist / (thr + 1e-9))

    word_ok = (dist <= thr_ok) and (ratio <= ratio_thr)

    return {
        "word_ok": bool(word_ok),
        "dist": dist, "thr": thr, "thr_ok": thr_ok,
        "ratio": ratio,
        "ratio_thr_raw": ratio_thr_raw,
        "ratio_thr_cap": ratio_thr,
        "note": "ok"
    }

# ===================== MAIN =====================
if __name__ == "__main__":
    print("RUNNING:", __file__)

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

    df = pd.read_csv(path).dropna()
    if any(c not in df.columns for c in SENS) or len(df) < MIN_SAMPLES:
        print("🚫 NOT_WRITING (short/missing columns)")
        print("📄 file:", path)
        raise SystemExit(0)

    writing, acc_std, gyr_std = activity_detection(df)
    if not writing:
        print("🚫 NOT_WRITING (idle)")
        print("📄 file:", path)
        print("📉 activity: acc_std =", acc_std, "| gyr_std =", gyr_std)
        raise SystemExit(0)

    feats = build_feature_dict(df)
    word = infer_word(path)

    wc_res = wordcheck_eval(word, feats)
    proba_good, proba_vec, classes = motion_proba_good(feats)

    # FINAL (clean)
    if not wc_res["word_ok"]:
        final = "BAD"
        reasons = ["wordcheck_reject"]
    else:
        final = "GOOD" if (proba_good >= PROBA_GOOD_THR) else "BAD"
        reasons = [] if final == "GOOD" else [f"proba<{PROBA_GOOD_THR}"]

    # PRINT
    print("🧾 REASONS:", " | ".join(reasons) if reasons else "NONE")
    print("📄 file:", path)
    print("✍️ word:", word)

    print("DBG classes:", classes)
    print("DBG proba_vec:", proba_vec)
    print("📌 proba_good:", proba_good, "| thr:", PROBA_GOOD_THR)

    print("🔎 wordcheck:",
          "ok:", wc_res["word_ok"],
          "| dist:", wc_res["dist"],
          "| thr:", wc_res["thr"],
          "| ratio:", wc_res["ratio"],
          "| ratio_thr_cap:", wc_res["ratio_thr_cap"],
          "| note:", wc_res["note"])

    print("📉 activity: acc_std =", acc_std, "| gyr_std =", gyr_std)
    print("✅ FINAL:", final)
