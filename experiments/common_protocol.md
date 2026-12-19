# Shared Experimental Protocol — experiments-v2

Every agent and notebook that is part of the `experiments-v2` effort must follow this document.
Deviations must be documented with an explicit justification.

---

## 1. Dataset and sampling (do not change)

- Source: `forta/malicious-smart-contract-dataset` (HuggingFace), read with `HfFileSystem` via pyarrow batch streaming.
- Columns used: `contract_address`, `contract_creator`, `malicious`, `decompiled_opcodes`.
- All 149 malicious contracts are kept.
- 20,000 benign contracts are sampled with `np.random.default_rng(0)` (seed 0).
- Exact-duplicate opcode sequences are removed by MD5 hash of the opcode-only text (after stripping `0x..` operands).
- After deduplication: **12,033 contracts**, **127 malicious** (1.06% — _not_ 0.1–0.7%, which is the raw dataset rate before dedup and sampling).

---

## 2. Stratified split (do not change)

```python
tr, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=42)
tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=42)
```

Expected counts:

| Split | Contracts | Malicious | Benign |
|-------|-----------|-----------|--------|
| train | 7,219     | 76        | 7,143  |
| val   | 2,407     | 26        | 2,381  |
| test  | 2,407     | 25        | 2,382  |

The test set has **25 malicious contracts** (not "about 30").
One extra catch moves recall ≈ 4 points.

---

## 3. Seeds

Run every model with seeds **0, 1, 2**.  Report per-seed numbers and **mean ± std** over seeds.

For models whose data loading and split are deterministic (fixed `random_state=42`), seed affects only the
model's own randomness (RF tree sampling, XGBoost subsampling, LinearSVC solver). Record the seed used for
each row in the results JSON.

---

## 4. Threshold rule

The decision threshold is chosen on the **validation set only**, using best F1 on the precision-recall curve:

```python
def pick_threshold(y_val, scores_val):
    p, r, t = precision_recall_curve(y_val, scores_val)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[np.argmax(f1)]) if len(t) else 0.5
```

The test set is **scored exactly once**, after the threshold is fixed.
Never tune or select a threshold based on test-set scores.

---

## 5. Flagging operator — `>=` everywhere

A contract is flagged when its score is **at or above** the threshold:

```python
flagged = score >= threshold
```

This applies in every notebook, every script, and the stream simulator.

> **Bug fixed (experiments-v2):** The hybrid GNN notebook originally used `pred = p_test > thr`
> (strict `>`). This has been corrected to `>=` to match the stream script and the other notebooks.

---

## 6. Metrics to report

Report all of the following on the **test set** at the chosen threshold:

| Metric | Notes |
|--------|-------|
| Precision | malicious class |
| Recall | malicious class |
| F1 | malicious class |
| PR-AUC | `average_precision_score` |
| ROC-AUC | `roc_auc_score` |
| Confusion matrix | TP / FP / FN / TN counts |
| Threshold | chosen on validation |

Also record per-stage wall-clock times (data loading, featurization/SVD, model training, inference).

---

## 7. No fitting on test data

- SVD: fit on train only.
- Scalers: fit on train only.
- TF-IDF vectorizer: fit on train only.
- DGI encoder: trained without labels (unsupervised), on the **whole graph** (all splits). This is intentional and must be documented as "transductive: test-node features and edges are in the DGI graph, but their labels are not used during training." The SVD also sees all contracts (it is unsupervised dimensionality reduction). Both are acceptable for this setting.
- Classifiers (XGBoost, RF, SVM): trained on train split only.
- Threshold: chosen on val split only.
- Test set: touched once, at the end.

---

## 8. DGI epochs decision

This machine runs Python 3.14 on Apple Silicon (MPS). `torch` 2.16.0 is installable but
`torch_geometric` MPS support is limited. Full 500-epoch DGI runs with 3 seeds would likely
exceed 1 hour per notebook on this hardware (500 epochs × 3 seeds, without confirmed CUDA).

**Decision:** Use **150 DGI epochs** (the FAST setting) with **3 seeds** on this machine.
The DGI encoder convergence at 150 epochs was adequate for the original FAST run.
Full 500-epoch runs can be reproduced on a Colab GPU by setting `DGI_EPOCHS = 500`.

---

## 9. File ownership (no cross-agent edits)

| Agent | Owned paths |
|-------|-------------|
| A | `elliptic_hybrid_gnn/` |
| B | `linear_svm/` |
| C | `random_forest/` |
| D | `experiments/creator_split.py` (new) |
| E | `results/*.png`, `README.md`, `*/README.md`, `papers/*.md` |
| F (verifier) | read-only; reports to lead |

Agents must not edit files outside their owned paths.

---

## 10. Results JSON schema

Each agent writes `experiments/results/<model>.json` with this structure:

```json
{
  "protocol_version": "experiments-v2",
  "run_date": "YYYY-MM-DD",
  "dgi_epochs": 150,
  "seeds": [0, 1, 2],
  "per_seed": [
    {
      "seed": 0,
      "model": "XGB hybrid",
      "precision": 0.0,
      "recall": 0.0,
      "f1": 0.0,
      "pr_auc": 0.0,
      "roc_auc": 0.0,
      "threshold": 0.0,
      "tp": 0, "fp": 0, "fn": 0, "tn": 0,
      "runtime_seconds": {}
    }
  ],
  "mean": { "precision": 0.0, "recall": 0.0, "f1": 0.0, "pr_auc": 0.0, "roc_auc": 0.0 },
  "std":  { "precision": 0.0, "recall": 0.0, "f1": 0.0, "pr_auc": 0.0, "roc_auc": 0.0 },
  "split_counts": {
    "train": {"contracts": 7219, "malicious": 76},
    "val":   {"contracts": 2407, "malicious": 26},
    "test":  {"contracts": 2407, "malicious": 25}
  },
  "notes": ""
}
```

Superseded results go to `experiments/results/old/` (not deleted).

---

## 11. Known doc errors to fix (Agent E)

| Location | Current (wrong) | Correct |
|----------|-----------------|---------|
| `papers/hybrid_gnn_explained.md` §5 | "The deployed stream model does not use the GNN." | "The deployed stream model uses XGBoost on opcode features + the saved GNN embedding (looked up by address). A new contract without a saved embedding cannot be scored by this model." |
| `papers/hybrid_gnn_explained.md` §3 | "0.1-0.7%" | "1.06% after dedup and benign sampling" |
| `papers/hybrid_gnn_explained.md` §5 | "about 30 malicious" | "25 malicious" |
| `random_forest/README.md` | threshold 0.273, stream numbers 19/6/1 | replace with numbers from `experiments/results/rf.json` |
| `README.md` stream results table | 19 caught / 6 missed / 1 false alarm (RF) | replace with numbers from experiments-v2 runs |
| All docs | "about 30 test positives" | "25 test positives" |
