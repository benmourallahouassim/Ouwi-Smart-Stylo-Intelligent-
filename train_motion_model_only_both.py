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

df = pd.read_csv("features.csv")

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
    raise ValueError("❌ لازم عمود person باش Group split.")

# normalize
df[quality_col] = df[quality_col].astype(str).str.lower().str.strip()
df[person_col] = df[person_col].astype(str).str.strip()
if word_col:
    df[word_col] = df[word_col].astype(str).str.lower().str.strip()

# map good/bad to y
df["y"] = (df[quality_col] == "good").astype(int)

# ===================== FILTER: persons with BOTH classes =====================
tab = df.pivot_table(index=person_col, columns="y", values=quality_col, aggfunc="count", fill_value=0)
if 0 not in tab.columns: tab[0] = 0
if 1 not in tab.columns: tab[1] = 0

both_people = tab[(tab[0] > 0) & (tab[1] > 0)].index.tolist()

print("\nPersons with BOTH good+bad:", len(both_people), both_people, flush=True)
if len(both_people) < 3:
    raise ValueError("❌ لازم على الأقل 3 أشخاص باش split يكون معقول.")

df = df[df[person_col].isin(both_people)].copy()
print("Filtered dataset shape:", df.shape, flush=True)
print("Label counts after filter:\n", df["y"].value_counts(), flush=True)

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

# clean NaN/inf
Xtmp = df[feat_cols].replace([np.inf, -np.inf], np.nan)
df = df.loc[~Xtmp.isna().any(axis=1)].reset_index(drop=True)

X = df[feat_cols]
y = df["y"]

# ✅ after cleaning, update actual persons
persons = sorted(df[person_col].unique().tolist())
n_persons = len(persons)

print("\nSamples after cleaning:", len(df), flush=True)
print("Persons (filtered):", n_persons, flush=True)

if n_persons < 3:
    raise ValueError("❌ بعد التنظيف ما بقاش عدد كافي من الأشخاص.")

# ===================== SPLIT (GUARANTEED by PERSON LIST) =====================
rng = np.random.RandomState(42)

test_persons_target = max(2, int(round(n_persons * 0.25)))
if test_persons_target >= n_persons:
    test_persons_target = n_persons - 1

shuffled = persons.copy()
rng.shuffle(shuffled)

test_people  = sorted(shuffled[:test_persons_target])
train_people = sorted(shuffled[test_persons_target:])

print(f"\nSplit by person: train={len(train_people)} test={len(test_people)}", flush=True)
print("Train persons:", train_people, flush=True)
print("Test persons :", test_people, flush=True)

tr = df.index[df[person_col].isin(train_people)].to_numpy()
te = df.index[df[person_col].isin(test_people)].to_numpy()

# ===================== TRAIN =====================
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))
])

pipe.fit(X.loc[tr], y.loc[tr])

# ===================== EVAL =====================
y_pred = pipe.predict(X.loc[te])
proba = pipe.predict_proba(X.loc[te])[:, 1]
auc = roc_auc_score(y.loc[te], proba) if len(np.unique(y.loc[te])) == 2 else float("nan")

print("\n=== OFFLINE RESULTS (persons with BOTH good+bad only) ===", flush=True)
print("ROC-AUC:", auc, flush=True)
print("Accuracy:", accuracy_score(y.loc[te], y_pred), flush=True)
print("Balanced Accuracy:", balanced_accuracy_score(y.loc[te], y_pred), flush=True)
print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y.loc[te], y_pred, labels=[0,1]), flush=True)
print(classification_report(y.loc[te], y_pred, target_names=["bad", "good"], zero_division=0), flush=True)

if word_col:
    test_df = df.loc[te].copy()
    test_df["pred"] = y_pred
    print("\n=== Per-word accuracy (TEST) ===", flush=True)
    for w, g in test_df.groupby(word_col):
        acc_w = (g["pred"] == g["y"]).mean()
        print(f"{w}: n={len(g)} acc={acc_w:.3f}", flush=True)

# ===================== SAVE =====================
joblib.dump(
    {
        "model": pipe,
        "feature_cols": feat_cols,
        "filtered_persons_with_both": persons,
        "train_persons": train_people,
        "test_persons": test_people,
        "test_size": len(test_people) / n_persons
    },
    "motion_model.joblib"
)

print("\n✅ Saved motion_model.joblib", flush=True)
