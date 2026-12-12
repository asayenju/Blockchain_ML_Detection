# GNN embedding + XGBoost

Notebook: `elliptic_hybrid_gnn.ipynb` (made for Google Colab with a GPU). Its last cell downloads
`contract_model.zip`; put it in this folder. Follows the Inspection-L recipe ([Lo et al.](https://arxiv.org/abs/2203.10465)).

How it was implemented:

1. **Opcode features.** Each contract's opcodes are hashed into 1-2-gram counts, log-scaled and compressed to
   256 numbers with SVD. 27 hand-made features are added: length, number of distinct opcodes, and the rate of
   risky opcodes such as DELEGATECALL, SELFDESTRUCT and CREATE2.
2. **Graph.** Contracts are linked when they share a creator, and each contract is linked to its 5 nearest
   neighbours by bytecode similarity.
3. **GNN embedding.** A GIN encoder is trained on that graph with Deep Graph Infomax, which never sees a label: it
   learns to tell the real graph from a shuffled one, so each contract gets an embedding of itself and its neighbours.
4. **Classifier.** XGBoost is trained on opcode features + embedding (XGB hybrid), with the
   imbalance handled by `scale_pos_weight`.
5. **Saved for the stream.** The last cell saves XGB hybrid (opcode features + GNN embedding) with its threshold,
   the GNN embedding of each stream-sample contract, and `metrics.json` with the test-split scores.
