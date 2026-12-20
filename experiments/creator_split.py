"""
creator_split.py – Agent D
==========================
Re-runs all models under a GROUP split by `contract_creator`.
Tests whether model performance is inflated by memorizing near-duplicate
contracts from the same deployer.

Models run (seeds 0, 1, 2 each):
  - XGB opcode only
  - RF raw
  - LinearSVM

GNN-based models (XGB hybrid) are skipped because torch_geometric is not
compatible with the installed torch version (see notes in output JSON).
"""

import json
import hashlib
import random
import warnings
import os
from datetime import date

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_fscore_support,
    precision_recall_curve, confusion_matrix,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PARQUET = "datasets/forta/malicious-smart-contract-dataset/malicious_contract_training_dataset_final.parquet"
N_BENIGN = 20_000
SEEDS = [0, 1, 2]
SVD_DIMS = 256

HOT_OPS = [
    "DELEGATECALL", "CALL", "STATICCALL", "CALLCODE", "SELFDESTRUCT",
    "CREATE", "CREATE2", "ORIGIN", "CALLER", "SSTORE", "SLOAD",
    "BALANCE", "SELFBALANCE", "GAS", "TIMESTAMP", "NUMBER", "COINBASE",
    "EXTCODESIZE", "EXTCODEHASH", "CALLVALUE", "LOG1", "LOG2", "LOG3",
    "REVERT", "INVALID",
]  # 25 risky opcodes; hand_features adds 2 more (log_length, log_distinct_ops) = 27 total

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ops_only(text):
    """Keep opcode mnemonics, drop the 0x.. operands."""
    if not isinstance(text, str):
        return []
    return [t for t in text.split() if not t.startswith("0x")]


def hand_features(ops):
    n = max(len(ops), 1)
    counts = pd.Series(ops).value_counts()
    return [np.log1p(len(ops)), np.log1p(len(counts))] + [
        1000.0 * counts.get(o, 0) / n for o in HOT_OPS
    ]


def pick_threshold(y_val, p_val):
    p, r, t = precision_recall_curve(y_val, p_val)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[np.argmax(f1)]) if len(t) else 0.5


def set_seed(s):
    random.seed(s)
    np.random.seed(s)


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("=== Loading data via HuggingFace ===")
fs = HfFileSystem()
pf = pq.ParquetFile(fs.open(PARQUET))
meta = pf.read(columns=["contract_address", "contract_creator", "malicious"]).to_pandas()
print(f"Total: {len(meta)} contracts, {int(meta.malicious.sum())} malicious")

rng = np.random.default_rng(0)
bad = np.where(meta.malicious.values)[0]
good = rng.choice(
    np.where(~meta.malicious.values)[0],
    size=min(N_BENIGN, int((~meta.malicious).sum())),
    replace=False,
)
keep = np.zeros(len(meta), bool)
keep[bad] = True
keep[good] = True

texts_for_hash, rows, hand, docs, seen = [], [], [], [], set()
pos = 0
for batch in pf.iter_batches(batch_size=1000, columns=["decompiled_opcodes"]):
    col = batch.column(0).to_pylist()
    for j, text in enumerate(col):
        i = pos + j
        if not keep[i] or not text:
            continue
        ops = ops_only(text)
        h = hashlib.md5(" ".join(ops).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        rows.append(i)
        hand.append(hand_features(ops))
        docs.append(" ".join(ops))
    pos += len(col)

print(f"{len(rows)} unique contracts kept after MD5 dedup")
df = meta.iloc[rows].reset_index(drop=True)
y = df.malicious.values.astype(np.int64)
print(f"malicious: {y.sum()} ({y.mean():.2%})")

# ---------------------------------------------------------------------------
# 2. Feature extraction (fit on train only – done after split below)
# ---------------------------------------------------------------------------
# First build the full feature matrix, then split, then fit scalers on train.

print("\n=== Building opcode features ===")
hv = HashingVectorizer(
    n_features=2**14,
    token_pattern=r"\S+",
    ngram_range=(1, 2),
    alternate_sign=False,
    norm=None,
    lowercase=False,
)
tf = hv.transform(docs)
tf.data = np.log1p(tf.data)
tf = normalize(tf)

# SVD and scaler will be fit after split; for now keep tf and hand separately.
hand_arr = np.array(hand, dtype=np.float32)  # (n, 27)

# ---------------------------------------------------------------------------
# 3. Group split by contract_creator
# ---------------------------------------------------------------------------
print("\n=== Group split by contract_creator ===")
groups = df.contract_creator.values
idx = np.arange(len(y))

# First split: train+val vs test  (test_size=0.20)
gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
trainval_idx, test_idx = next(gss_outer.split(idx, y, groups))

# Second split: train vs val  (test_size=0.25 of trainval ≈ 0.20 of total)
gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
groups_tv = groups[trainval_idx]
train_rel, val_rel = next(gss_inner.split(trainval_idx, y[trainval_idx], groups_tv))
train_idx = trainval_idx[train_rel]
val_idx = trainval_idx[val_rel]

SPLITS = {"train": train_idx, "val": val_idx, "test": test_idx}

for split_name, split_idx in SPLITS.items():
    n_mal = int(y[split_idx].sum())
    n_creators = len(set(groups[split_idx]))
    print(f"  {split_name:5s}: {len(split_idx):6d} contracts, {n_mal:3d} malicious, {n_creators} unique creators")

# Verify no creator overlap between train and test
train_creators = set(groups[train_idx])
val_creators = set(groups[val_idx])
test_creators = set(groups[test_idx])
print(f"\n  Train ∩ Test creator overlap: {len(train_creators & test_creators)}")
print(f"  Val  ∩ Test creator overlap: {len(val_creators & test_creators)}")

# Record split counts
group_split_counts = {
    "train": {
        "contracts": int(len(train_idx)),
        "malicious": int(y[train_idx].sum()),
        "creators": int(len(train_creators)),
    },
    "val": {
        "contracts": int(len(val_idx)),
        "malicious": int(y[val_idx].sum()),
        "creators": int(len(val_creators)),
    },
    "test": {
        "contracts": int(len(test_idx)),
        "malicious": int(y[test_idx].sum()),
        "creators": int(len(test_creators)),
    },
}

# ---------------------------------------------------------------------------
# 4. Fit feature transformers on train only
# ---------------------------------------------------------------------------
print("\n=== Fitting SVD + scaler on train split ===")
svd = TruncatedSVD(SVD_DIMS, random_state=0).fit(tf[train_idx])
Z = svd.transform(tf).astype(np.float32)
X_raw = np.hstack([Z, hand_arr])  # (n, 256+27=283)

scaler = StandardScaler().fit(X_raw[train_idx])
X = scaler.transform(X_raw).astype(np.float32)
print(f"  X shape: {X.shape}")

# TF-IDF for SVM (fit on train only)
print("  Fitting TF-IDF for SVM...")
tfidf_docs = [docs[i] for i in train_idx]
tfidf = TfidfVectorizer(
    tokenizer=str.split,
    token_pattern=None,
    lowercase=False,
    ngram_range=(1, 4),
    min_df=2,
    max_features=100_000,
    norm="l2",
    dtype=np.float32,
)
X_tfidf_train = tfidf.fit_transform(tfidf_docs)
X_tfidf_val = tfidf.transform([docs[i] for i in val_idx])
X_tfidf_test = tfidf.transform([docs[i] for i in test_idx])
print(f"  TF-IDF vocab: {len(tfidf.vocabulary_)}")

# ---------------------------------------------------------------------------
# 5. Train / eval functions
# ---------------------------------------------------------------------------
tr_i, va_i, te_i = train_idx, val_idx, test_idx

RESULTS = []
ERRORS = []


def eval_model_probs(name, seed, p_val, p_test, is_decision_function=False):
    """Compute metrics and append to RESULTS. Returns the row dict."""
    thr = pick_threshold(y[va_i], p_val)
    yt = y[te_i]
    pred = (p_test >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
    pr_auc = average_precision_score(yt, p_test)
    roc = roc_auc_score(yt, p_test)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    row = dict(
        seed=seed, model=name,
        precision=round(float(pr), 6),
        recall=round(float(rc), 6),
        f1=round(float(f1), 6),
        pr_auc=round(float(pr_auc), 6),
        roc_auc=round(float(roc), 6),
        threshold=round(float(thr), 6),
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
    )
    RESULTS.append(row)
    print(f"  {name:<18} seed {seed}: P {pr:.3f}  R {rc:.3f}  F1 {f1:.3f}  "
          f"PR-AUC {pr_auc:.3f}  ROC-AUC {roc:.3f}  thr {thr:.3f}")
    return row


def run_xgb_opcode(seed):
    print(f"\n--- XGB opcode only  seed {seed} ---")
    set_seed(seed)
    spw = float((y[tr_i] == 0).sum()) / max(float((y[tr_i] == 1).sum()), 1)
    base = dict(
        tree_method="hist",
        eval_metric="aucpr",
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        n_jobs=-1,
        random_state=seed,
    )
    grid = [
        dict(n_estimators=300, max_depth=4, learning_rate=0.05),
        dict(n_estimators=400, max_depth=6, learning_rate=0.05),
    ]
    best, best_ap = None, -1
    for g in grid:
        m = XGBClassifier(**base, **g)
        m.fit(X[tr_i], y[tr_i])
        ap = average_precision_score(y[va_i], m.predict_proba(X[va_i])[:, 1])
        if ap > best_ap:
            best, best_ap = m, ap
    p_val = best.predict_proba(X[va_i])[:, 1]
    p_test = best.predict_proba(X[te_i])[:, 1]
    eval_model_probs("XGB opcode only", seed, p_val, p_test)


def run_rf_raw(seed):
    print(f"\n--- RF raw  seed {seed} ---")
    set_seed(seed)
    base = dict(
        n_estimators=600,
        max_features="sqrt",
        class_weight="balanced_subsample",
        oob_score=True,
        n_jobs=-1,
        random_state=seed,
    )
    grid = [dict(min_samples_leaf=1), dict(min_samples_leaf=3)]
    best, best_ap = None, -1
    for g in grid:
        m = RandomForestClassifier(**{**base, **g})
        m.fit(X[tr_i], y[tr_i])
        ap = average_precision_score(y[va_i], m.predict_proba(X[va_i])[:, 1])
        if ap > best_ap:
            best, best_ap = m, ap
    p_val = best.predict_proba(X[va_i])[:, 1]
    p_test = best.predict_proba(X[te_i])[:, 1]
    eval_model_probs("RF raw", seed, p_val, p_test)


def run_linear_svm(seed):
    print(f"\n--- LinearSVM  seed {seed} ---")
    set_seed(seed)
    C_GRID = [0.01, 0.1, 1.0, 10.0]
    best, best_c, best_ap = None, None, -np.inf
    for C in C_GRID:
        m = LinearSVC(C=C, class_weight="balanced", max_iter=10_000, tol=1e-4, random_state=seed)
        m.fit(X_tfidf_train, y[tr_i])
        val_scores = m.decision_function(X_tfidf_val)
        ap = average_precision_score(y[va_i], val_scores)
        print(f"    C={C}  val PR-AUC={ap:.4f}")
        if ap > best_ap:
            best, best_c, best_ap = m, C, ap
    print(f"  Selected C={best_c}")
    p_val = best.decision_function(X_tfidf_val)
    p_test = best.decision_function(X_tfidf_test)
    eval_model_probs("LinearSVM", seed, p_val, p_test)


# ---------------------------------------------------------------------------
# 6. Run all models
# ---------------------------------------------------------------------------
print("\n=== Running models ===")
print(f"Test split: {len(te_i)} contracts, {int(y[te_i].sum())} malicious")

for seed in SEEDS:
    try:
        run_xgb_opcode(seed)
    except Exception as e:
        msg = f"XGB opcode only seed {seed} failed: {e}"
        print(f"ERROR: {msg}")
        ERRORS.append(msg)

for seed in SEEDS:
    try:
        run_rf_raw(seed)
    except Exception as e:
        msg = f"RF raw seed {seed} failed: {e}"
        print(f"ERROR: {msg}")
        ERRORS.append(msg)

for seed in SEEDS:
    try:
        run_linear_svm(seed)
    except Exception as e:
        msg = f"LinearSVM seed {seed} failed: {e}"
        print(f"ERROR: {msg}")
        ERRORS.append(msg)

# ---------------------------------------------------------------------------
# 7. Aggregate stats
# ---------------------------------------------------------------------------
frame = pd.DataFrame(RESULTS)
model_names = frame["model"].unique().tolist() if len(frame) else []

mean_stats = {}
std_stats = {}
for mname in model_names:
    sub = frame[frame["model"] == mname]
    mean_stats[mname] = {
        "precision": round(float(sub["precision"].mean()), 6),
        "recall": round(float(sub["recall"].mean()), 6),
        "f1": round(float(sub["f1"].mean()), 6),
        "pr_auc": round(float(sub["pr_auc"].mean()), 6),
        "roc_auc": round(float(sub["roc_auc"].mean()), 6),
    }
    std_stats[mname] = {
        "precision": round(float(sub["precision"].std()), 6),
        "recall": round(float(sub["recall"].std()), 6),
        "f1": round(float(sub["f1"].std()), 6),
        "pr_auc": round(float(sub["pr_auc"].std()), 6),
        "roc_auc": round(float(sub["roc_auc"].std()), 6),
    }

print("\n=== Summary (mean over seeds) ===")
if len(frame):
    summary = frame.drop(columns=["seed", "tp", "fp", "fn", "tn", "threshold"]).groupby("model").mean()
    print(summary.round(3).to_string())

# ---------------------------------------------------------------------------
# 8. Write JSON
# ---------------------------------------------------------------------------
notes_parts = [
    "torch_geometric is incompatible with installed torch 2.16.0 (AttributeError: module torch.jit has no attribute 'script'); XGB hybrid (GNN) model skipped.",
]
if ERRORS:
    notes_parts.append("Run errors: " + "; ".join(ERRORS))

output = {
    "protocol_version": "experiments-v2",
    "run_date": str(date.today()),
    "split_type": "group_by_contract_creator",
    "dgi_epochs": None,
    "seeds": SEEDS,
    "group_split_counts": group_split_counts,
    "per_seed": RESULTS,
    "mean": mean_stats,
    "std": std_stats,
    "notes": " | ".join(notes_parts),
}

out_path = os.path.join(os.path.dirname(__file__), "results", "creator_split.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nResults written to {out_path}")
