import numpy as np
import pandas as pd
import joblib

df = pd.read_csv("features.csv")

# clean NaN/inf (important)
df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

cols_map = {c.lower().strip(): c for c in df.columns}

def pick_col(candidates):
    for k in candidates:
        if k in cols_map:
            return cols_map[k]
    return None

quality_col = pick_col(["quality", "qualite", "label", "class", "target", "y"])
word_col    = pick_col(["word", "mot", "token"])
person_col  = pick_col(["person", "person_id", "subject", "user"])

print("Detected:", {"quality": quality_col, "word": word_col, "person": person_col}, flush=True)

if quality_col is None or word_col is None:
    raise ValueError("❌ لازم يكون عندك عمود word وعمود quality/label فيه good/bad.")

df[quality_col] = df[quality_col].astype(str).str.lower().str.strip()
df[word_col]    = df[word_col].astype(str).str.lower().str.strip()

META = {quality_col.lower(), word_col.lower(), (person_col.lower() if person_col else ""), "y"}
DROP_FEATS = {"n_samples", "nsamples", "samples"}

feat_cols = [
    c for c in df.columns
    if c.lower().strip() not in META
    and c.lower().strip() not in DROP_FEATS
    and not c.lower().strip().startswith("meta_")
]

good = df[df[quality_col] == "good"].copy()
if len(good) == 0:
    raise ValueError("❌ ماكانش حتى سطر good في features.csv")

# scaling on GOOD
X_all = good[feat_cols].to_numpy(dtype=float)
mu = X_all.mean(axis=0)
sigma = X_all.std(axis=0, ddof=0) + 1e-6

templates = {}
thresholds = {}
ratio_thrs = {}

THR_PCTL = 95
RATIO_PCTL = 95

RATIO_MIN = 0.25
RATIO_MAX = 0.75

# fallback values (safe, not too permissive)
FALLBACK_THR = 3.0
FALLBACK_RATIO_THR = 0.55

for w, g in good.groupby(word_col):
    X = g[feat_cols].to_numpy(dtype=float)
    Xs = (X - mu) / sigma

    if len(Xs) < 5:
        centroid = Xs.mean(axis=0) if len(Xs) else np.zeros(len(feat_cols))
        thr = float(FALLBACK_THR)
        ratio_thr = float(FALLBACK_RATIO_THR)
    else:
        centroid = Xs.mean(axis=0)
        dists = np.linalg.norm(Xs - centroid, axis=1)

        thr = float(np.percentile(dists, THR_PCTL))

        ratio_good = dists / (thr + 1e-9)
        ratio_thr = float(np.percentile(ratio_good, RATIO_PCTL))
        ratio_thr = float(np.clip(ratio_thr, RATIO_MIN, RATIO_MAX))

    templates[str(w)] = centroid
    thresholds[str(w)] = thr
    ratio_thrs[str(w)] = ratio_thr

    print(f"{w}: n={len(Xs)} thr={thr:.4f} | ratio_thr={ratio_thr:.3f}", flush=True)

joblib.dump(
    {
        "feature_cols": feat_cols,
        "templates": templates,
        "thresholds": thresholds,
        "ratio_thrs": ratio_thrs,
        "mu": mu,
        "sigma": sigma,
        "thr_pctl": THR_PCTL,
        "ratio_pctl": RATIO_PCTL,
        "ratio_min": RATIO_MIN,
        "ratio_max": RATIO_MAX,
        "fallback_thr": FALLBACK_THR,
        "fallback_ratio_thr": FALLBACK_RATIO_THR,
    },
    "wordcheck.joblib"
)

print("✅ Saved wordcheck.joblib", flush=True)
