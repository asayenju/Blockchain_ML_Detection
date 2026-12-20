# Graph-based model in the stream demo and the charts

## Why
The `gnn` model in `simulate_stream.py` is an opcode-only XGBoost: the notebook trains the GNN but its save cell
leaves it out. The demo and the metrics chart must both come from the graph-based model (XGBoost on opcode
features + GNN embedding, the notebook's "XGB hybrid").

## Goals
- `simulate_stream.py gnn` scores with XGB hybrid.
- The notebook reports XGB hybrid and an opcode-only XGBoost baseline on the test split, and saves the numbers.
- Charts label the model as graph-based.

## Non-goals
- Scoring contracts that were not in the training graph (`--contracts` with the `gnn` model). It fails with a
  clear message instead.
- Retraining the encoder without the test contracts (option A, not chosen).

## Approaches
- **A. Add each new contract to the graph live.** Honest for new contracts and works with any file, but needs a
  new notebook export, a new scoring path and a bigger zip.
- **B. Look up the embeddings the notebook already computed (chosen).** The stream sample comes from the test
  split, and every test contract is already a node in the graph, so each has an embedding. Quick to build.
  Trade-off: the encoder saw these contracts (never their labels) during training, so scores are a little
  optimistic, and only contracts in the saved sample can be scored.

## Design
**Notebook (`elliptic_hybrid_gnn.ipynb`)**
- Cell 15: also run an opcode-only baseline, `run("XGB raw", seed, ..., X)`, next to XGB hybrid.
- Save cell (20): save XGB hybrid tuned for `SEEDS[0]` and its validation threshold instead of a new opcode-only
  model. Add `"embeddings"`: a dict from contract address to its 256-number embedding (`EMB[SEEDS[0]]`), for
  the stream-sample contracts only. Keep svd, scaler, hot_ops, hash_features. Assert the addresses are unique.
- Also write `metrics.json` (per model: precision, recall, F1, PR-AUC, ROC-AUC and the confusion matrix on the
  test split) into the zip.

**Stream script (`simulate_stream.py`)**
- If the bundle has `"embeddings"`, the score is the hybrid model's probability on
  `[opcode features computed live from the bytecode, embedding looked up by address]`.
- A contract whose address is not in the embeddings stops the run with: this graph model can only score
  contracts that were in its graph, use the held-out sample.
- Old zips without embeddings still work as before.

**Tests (`test_simulate_stream.py`)**: a tiny fake hybrid bundle checks the embedding is appended and that an
unknown address gives the clear error.

**Charts and README**: the chart and README call it "XGBoost + GNN embedding (graph-based)", and show the
graph-based model next to the opcode-only baseline from `metrics.json`.

## Needs the user
Re-run the notebook on Colab after the change and put the new `contract_model.zip` in `elliptic_hybrid_gnn/`.

## Left to the builder
Exact chart layout; README wording.
