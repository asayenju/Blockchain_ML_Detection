# Hybrid GNN for malicious smart-contract detection: explainer and defense notes

## 1. Source paper

**Inspection-L: Self-Supervised GNN Node Embeddings for Money Laundering Detection in Bitcoin**
Lo, Kulatilleke, Sarhan, Layeghy, Portmann (University of Queensland), arXiv 2203.10465.
Local copy: `inspection_l_2203.10465.pdf` (same folder).

Built on:
- **Elliptic dataset** (Weber et al., 2019): 203k Bitcoin transactions as a graph, 166 anonymised features, labels illicit / licit / unknown.
- **GIN** (Xu et al., 2019): the graph encoder.
- **DGI**, Deep Graph Infomax (Velickovic et al., 2019): the label-free training objective.

Core idea: train a GIN encoder with DGI (no labels), then give the node embeddings (**DNE**) to a normal
classifier (Random Forest / XGBoost) next to the raw features.

## 2. History of this repo

| Version | Data | Task |
|---|---|---|
| Original | Elliptic Bitcoin | illicit transactions (the paper's setup) |
| Current (commit `f565692`) | Forta malicious smart contract dataset | malicious Ethereum contracts |

The folder is still named `elliptic_hybrid_gnn`. The notebook, README and stream simulator now describe the Forta version.

Elliptic results (old version, temporal split train steps 1-34, test 35-49, illicit-class F1):
AF + DNE (paper setup) 0.83, tuned XGBoost on raw features 0.81. Embeddings added little. Recall collapsed after
step 43 (3 of 169 illicit caught), when a dark market shut down.

## 3. Current pipeline (Forta contracts)

Data: 139,600 contracts, 149 malicious (0.1%). All 149 kept, 20,000 benign sampled, exact-duplicate bytecode dropped.

### Node features (283)
- 256 from opcode 1-2-gram frequencies (hashed to 2^14 buckets, log-scaled, L2-normalised), compressed with SVD.
- 27 hand-made: log opcode count, log distinct opcodes, rate per 1,000 opcodes of 25 risky opcodes
  (DELEGATECALL, SELFDESTRUCT, CREATE2, ORIGIN, ...).
- Standardised with a scaler fit on the train split only.

Never used (they leak the label): `contract_name`, `source`, `notes`, `contract_tag`, etherscan labels, creator tags.

### Graph (built by us, no labels used)
Contracts have no natural transaction graph, so two kinds of edge are created:
1. **Same creator.** Group of 2-8 contracts is fully connected. Group of more than 8 is joined in a ring.
2. **Similar bytecode.** Each contract is linked to its 5 nearest neighbours (cosine distance in the 256-d SVD
   space, exact brute force).

All edges are added in both directions (undirected).

### Encoder
- 2-layer **GIN**: `h = MLP((1 + eps) * h + sum of neighbours)`, eps learnable.
- 283 to 128 to 128. Each MLP is Linear, BatchNorm, ReLU, Linear, BatchNorm, ReLU.
- Embedding = concatenation of both layer outputs = **256 dimensions** (1-hop and 2-hop views).

### DGI training (no labels)
- Corruption: shuffle feature rows across nodes, keep edges.
- Summary vector: `sigmoid(mean of node embeddings)`.
- Discriminator: PyG bilinear scorer, tells real embeddings from corrupted ones.
- AdamW, lr 1e-3, weight decay 1e-4, cosine schedule, gradient clip 2.0.
- 150 epochs (fast) or 500 (full). Whole graph in one pass.

### Classifier (the hybrid)
XGBoost on 283 raw + 256 embedding = 539 inputs. Only train-node labels used. `scale_pos_weight` for imbalance,
small grid chosen on validation PR-AUC, threshold chosen on validation F1.

### Streaming
`simulate_stream.py` scores each held-out contract from opcodes alone with XGBoost. A new contract has no
neighbours yet, so the embedding is not used at stream time.

## 4. Why this approach (for the professor)

1. **Very few labels.** 149 of 139,600. A supervised GNN would overfit. DGI uses all contracts without labels;
   only the last classifier uses the few labels.
2. **Contracts are related.** Attackers redeploy clones and deploy from the same address. Graph structure can use that.
3. **Published recipe with a built-in ablation.** Raw features vs raw features + embedding tests whether the graph helps.
4. **Component choices.**
   - GIN over GCN: sum aggregation plus MLP is as discriminative as the 1-WL test; GCN mean-aggregation is not.
   - XGBoost: handles imbalance and mixed scales, easy to threshold.
   - Opcodes: exist for every contract and capture risky behaviour (DELEGATECALL, SELFDESTRUCT, CREATE2).
5. **Leakage guarded against.** Label-correlated columns dropped, duplicates removed, thresholds picked on validation.

## 5. Limitations to state honestly

- The GNN may add little. On Elliptic the gain over plain XGBoost was small. Check the Forta results table before claiming a gain.
- The test set has about 30 malicious contracts, so one catch moves recall about 3 points. Small gaps are noise.
- The graph is our assumption (same creator, 5 nearest neighbours), not observed transactions. k = 5 was not tuned.
- Similarity edges mostly link clones. This helps catch copies of known scams, not necessarily new attack types.
- Transductive: test contracts' features and edges are in the DGI graph (labels hidden).
- The deployed stream model does not use the GNN.
- The Elliptic version failed under distribution shift after step 43. The contract model may too.

## 6. Likely questions

| Question | Short answer |
|---|---|
| Why not a supervised GNN? | Too few labels. The paper shows self-supervised embeddings beat supervised GNNs. |
| Why not just XGBoost? | It is the baseline. The hybrid tests whether the graph adds anything. |
| Why 5 neighbours? | A modelling choice, not tuned. Future work. |
| Why PR-AUC, not accuracy? | Predicting everything benign gives 99.9% accuracy. PR-AUC and malicious-class recall matter. |
| Does it generalise to new attacks? | Not shown. Future work: time-based split, more seeds or cross-validation. |
