import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ===================== CONFIG =====================
CSV_PATH = "features.csv"
RANDOM_SEED = 42

# model "خفيف"
C_VALUE = 0.3

# exclude outlier
EXCLUDE_PERSONS = {"hamza"}

# split
TEST_SIZE_PERSONS = 0.25   # 25% من الأشخاص (تقريباً شخص واحد في هذي الحالة)

# ===================== LOAD =====================
df = pd.read_csv(CSV_PATH)
df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

# ---- detect columns (case-insensitive) ----
cols_map = {c.lower().strip(): c for c in df.columns}

def pick_col(candidates):
    for k in candidates:
        if k in cols_map:
            return cols_map[k]
    return None

quality_col = pick_col(["quality", "qualite", "label", "class", "target", "y"])
person_col  = pick_col(["person", "person_id", "subject", "user"])
word_col    = pick_col(["word", "mot", "token"])

print("Detected:", {"quality": quality_col, "person": person_col, "word": word_col}, flush=True)

if quality_col is None:
    raise ValueError("❌ لازم عمود label/quality فيه good/bad.")
if person_col is None:
    raise ValueError("❌ لازم عمود person باش split يكون by-person.")

# normalize
df[quality_col] = df[quality_col].astype(str).str.lower().str.strip()
df[person_col]  = df[person_col].astype(str).str.strip()
if word_col:
    df[word_col] = df[word_col].astype(str).str.lower().str.strip()

# map good/bad to y
df["y"] = (df[quality_col] == "good").astype(int)

# ===================== FILTER: persons with BOTH classes =====================
tab = df.pivot_table(index=person_col, columns="y", values=quality_col, aggfunc="count", fill_value=0)
if 0 not in tab.columns: tab[0] = 0
if 1 not in tab.columns: tab[1] = 0

both_people = sorted(tab[(tab[0] > 0) & (tab[1] > 0)].index.tolist())
print("\nPersons with BOTH good+bad (before exclude):", len(both_people), both_people, flush=True)

# keep only both-people
df = df[df[person_col].isin(both_people)].copy().reset_index(drop=True)

# ===================== EXCLUDE OUTLIER PERSON(S) =====================
before = len(df)
df = df[~df[person_col].isin(EXCLUDE_PERSONS)].copy().reset_index(drop=True)
after = len(df)
print(f"\nExcluded persons {EXCLUDE_PERSONS}: removed {before-after} rows", flush=True)

# refresh persons
persons = sorted(df[person_col].unique().tolist())
n_persons = len(persons)

print("Persons used for training:", n_persons, persons, flush=True)
print("Label counts:\n", df["y"].value_counts(), flush=True)

if n_persons < 3:
    raise ValueError("❌ بعد الاستثناء ما بقاش عدد كافي من الأشخاص (لازم ≥3).")

# ===================== FEATURES =====================
META = {quality_col.lower().strip(), person_col.lower().strip(), "y"}
if word_col:
    META.add(word_col.lower().strip())

DROP_FEATS = {"n_samples", "nsamples", "samples"}
feat_cols = [
    c for c in df.columns
    if c.lower().strip() not in META
    and c.lower().strip() not in DROP_FEATS
    and not c.lower().strip().startswith("meta_")
]

# clean NaN/inf inside features (extra safety)
Xtmp = df[feat_cols].replace([np.inf, -np.inf], np.nan)
df = df.loc[~Xtmp.isna().any(axis=1)].reset_index(drop=True)

X = df[feat_cols].to_numpy(dtype=float)
y = df["y"].to_numpy(dtype=int)

# ===================== SPLIT BY PERSON (random) =====================
rng = np.random.RandomState(RANDOM_SEED)
shuffled = persons.copy()
rng.shuffle(shuffled)

test_n = max(1, int(round(n_persons * TEST_SIZE_PERSONS)))
if test_n >= n_persons:
    test_n = n_persons - 1

test_people  = sorted(shuffled[:test_n])
train_people = sorted(shuffled[test_n:])

tr = df.index[df[person_col].isin(train_people)].to_numpy()
te = df.index[df[person_col].isin(test_people)].to_numpy()

print(f"\nSplit by person: train={len(train_people)} test={len(test_people)}", flush=True)
print("Train persons:", train_people, flush=True)
print("Test persons :", test_people, flush=True)
print("\nTrain label counts:\n", pd.Series(y[tr]).value_counts().to_string(), flush=True)
print("Test  label counts:\n", pd.Series(y[te]).value_counts().to_string(), flush=True)

if len(np.unique(y[tr])) < 2:
    raise ValueError("❌ Train فيه class وحدة فقط.")
if len(np.unique(y[te])) < 2:
    raise ValueError("❌ Test فيه class وحدة فقط. بدّل RANDOM_SEED أو TEST_SIZE_PERSONS.")

# ===================== TRAIN (LOGREG) =====================
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        max_iter=5000,
        C=C_VALUE,
        class_weight="balanced",
        random_state=RANDOM_SEED
    ))
])

pipe.fit(X[tr], y[tr])

# ===================== EVAL =====================
proba_good = pipe.predict_proba(X[te])[:, 1]
y_pred = (proba_good >= 0.5).astype(int)

auc = roc_auc_score(y[te], proba_good) if len(np.unique(y[te])) == 2 else float("nan")

print("\n=== FINAL MODEL (LogReg, BOTH-only, hamza excluded) ===", flush=True)
print("ROC-AUC:", auc, flush=True)
print("Accuracy:", accuracy_score(y[te], y_pred), flush=True)
print("Balanced Accuracy:", balanced_accuracy_score(y[te], y_pred), flush=True)
print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y[te], y_pred, labels=[0,1]), flush=True)
print(classification_report(y[te], y_pred, target_names=["bad", "good"], zero_division=0), flush=True)

# per-person accuracy (test)
test_df = df.iloc[te][[person_col]].copy()
test_df["y"] = y[te]
test_df["pred"] = y_pred

print("\n=== Per-person accuracy (TEST) ===", flush=True)
for p, g in test_df.groupby(person_col):
    accp = float((g["pred"] == g["y"]).mean())
    print(f"{p}: n={len(g)} acc={accp:.3f} y_counts={g['y'].value_counts().to_dict()}", flush=True)

# ===================== SAVE =====================
joblib.dump(
    {
        "model": pipe,
        "feature_cols": feat_cols,
        "persons_with_both_used": persons,
        "excluded_persons": sorted(list(EXCLUDE_PERSONS)),
        "train_persons": train_people,
        "test_persons": test_people,
        "C": C_VALUE,
        "note": "LogReg trained on persons with BOTH good+bad only, excluding outlier hamza."
    },
    "motion_model_lr_final.joblib"
)

print("\n✅ Saved motion_model_lr_final.joblib", flush=True)
