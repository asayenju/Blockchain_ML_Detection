# Random forest

Notebook: `random_forest.ipynb` (Google Colab). Its last cell downloads `contract_model.zip`; rename it to
`contract_random_forest_model.zip` and put it in this folder.

How it was implemented:

1. **Same features as the XGBoost notebook:** hashed opcode 1-2-grams compressed to 256 numbers with SVD, plus
   27 hand-made counts (length, distinct opcodes, rate of risky opcodes). The GNN embedding is also built the same
   way, for the "hybrid" comparison.
2. **Model.** scikit-learn `RandomForestClassifier`: 600 trees (300 with `FAST = True`), `sqrt` features per
   split, and `class_weight="balanced_subsample"` so the 149 malicious contracts count as much as the benign ones.
   A small grid over `min_samples_leaf` (and more settings when not in fast mode) is compared on validation PR-AUC.
3. **Score.** The fraction of trees voting "malicious" is the score; the threshold (0.205 for the saved model) is the one with the best
   F1 on validation.
4. **Saved model.** The opcode-only forest ("RF raw"), with its SVD, scaler and threshold, plus the held-out sample.
   The notebook also plots which features the forest relies on most.
