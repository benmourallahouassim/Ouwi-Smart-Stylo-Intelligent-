import os, glob
import numpy as np
import pandas as pd

ROOT = "dataset"
EXCLUDE_PERSONS = {"chikh"}   # إذا تحب دخلو، حيدو من هنا
CLASSES = ["good", "bad"]
SENS = ["Ax","Ay","Az","Gx","Gy","Gz"]
MIN_SAMPLES = 20

def extract_features(csv_path):
    try:
        df = pd.read_csv(csv_path).dropna()
    except Exception:
        return None

    # لازم الأعمدة كامل
    if any(c not in df.columns for c in SENS):
        return None

    if len(df) < MIN_SAMPLES:
        return None

    X = df[SENS].astype(float).values
    acc = X[:, :3]
    gyr = X[:, 3:]

    acc_mag = np.linalg.norm(acc, axis=1)
    gyr_mag = np.linalg.norm(gyr, axis=1)
    jerk = np.diff(acc_mag)

    feats = {}
    for i, c in enumerate(SENS):
        feats[c+"_mean"] = float(X[:, i].mean())
        feats[c+"_std"]  = float(X[:, i].std(ddof=0))

    feats["accMag_mean"] = float(acc_mag.mean())
    feats["accMag_std"]  = float(acc_mag.std(ddof=0))
    feats["gyrMag_mean"] = float(gyr_mag.mean())
    feats["gyrMag_std"]  = float(gyr_mag.std(ddof=0))
    feats["jerk_mean"]   = float(np.abs(jerk).mean()) if len(jerk) else 0.0
    feats["jerk_std"]    = float(jerk.std(ddof=0)) if len(jerk) else 0.0

    feats["meta_n_samples"] = float(len(df))
    return feats

rows = []

for cls in CLASSES:
    cls_dir = os.path.join(ROOT, cls)
    if not os.path.isdir(cls_dir):
        continue

    for word in os.listdir(cls_dir):
        word_dir = os.path.join(cls_dir, word)
        if not os.path.isdir(word_dir):
            continue

        for person in os.listdir(word_dir):
            if person in EXCLUDE_PERSONS:
                continue

            folder = os.path.join(word_dir, person)
            if not os.path.isdir(folder):
                continue

            for f in glob.glob(os.path.join(folder, "*.csv")):
                feats = extract_features(f)
                if feats is None:
                    continue
                feats["label"] = cls
                feats["word"] = word
                feats["person"] = person
                rows.append(feats)

data = pd.DataFrame(rows)
print("Samples:", len(data))
if len(data):
    print(data["label"].value_counts())

data.to_csv("features.csv", index=False)
print("✅ features.csv created (excluded:", EXCLUDE_PERSONS, ")")
