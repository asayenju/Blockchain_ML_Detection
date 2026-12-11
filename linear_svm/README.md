# Linear SVM + TF-IDF

Notebook: `linear_svm.ipynb` (Google Colab; a CPU is enough). Its last cell downloads
`contract_linear_svm_model.zip`; put it in this folder.

How it was implemented:

1. **Features.** Each contract's opcode sequence is treated as a text document. A `TfidfVectorizer` turns it into
   counts of 1-4 opcode n-grams (kept if seen in at least 2 contracts, up to 100,000 of them), weighted by TF-IDF
   and normalised. The vectorizer is fitted on the training split only.
2. **Model.** scikit-learn `LinearSVC` with `class_weight="balanced"`, so mistakes on the rare malicious class cost
   more. `C` (regularisation strength) is picked from a small grid by validation PR-AUC.
3. **Score.** The SVM's decision function: the signed distance from the boundary, so it can be negative. The
   threshold (0.389) is the one with the best F1 on validation.
4. **Saved model.** The fitted vectorizer, the SVM, the threshold and the settings, plus the held-out sample.
