# Malicious smart-contract detection

Detects malicious Ethereum contracts in the
[Forta malicious smart contract dataset](https://huggingface.co/datasets/forta/malicious-smart-contract-dataset)
(139,600 contracts, only 149 malicious). Three models are trained on the same data and split, and one script
replays a stream of contracts through any of them.

## Layout

| Path | What it is |
|---|---|
| `elliptic_hybrid_gnn/` | GNN embedding + XGBoost notebook and its `contract_model.zip` |
| `random_forest/` | Random forest notebook and its `contract_random_forest_model.zip` |
| `linear_svm/` | Linear SVM notebook and its `contract_linear_svm_model.zip` |
| `simulate_stream.py` | Streams contracts one at a time through a chosen model and flags malicious ones |
| `test_simulate_stream.py` | Tests for the script |
| `requirements.txt` | Libraries the script needs |
| `papers/` | The Inspection-L paper and notes |

Each model folder has a short README on how that model was built.

## Shared setup in every notebook

- **Input:** only the opcodes in `decompiled_opcodes`, with the `0x..` operands removed.
- **Never used (they leak the label):** `contract_name`, `source`, `notes`, `contract_tag`, the etherscan labels and
  the creator tags. They are filled for only one class.
- Exact duplicate bytecode is dropped, all 149 malicious contracts are kept and 20,000 benign ones are sampled.
- Stratified 60/20/20 train / validation / test split (seed 42). The alert threshold is picked on validation (best
  F1), and the scores are reported on test.
- Each notebook's last cells save the model plus a sample of about 1,500 held-out test contracts (all the
  malicious ones included) into a zip.

## Setup on a Mac

Tested on an Apple Silicon Mac with Python 3.14. You need about 2 GB of free disk space.

1. Install [Homebrew](https://brew.sh) if you do not have it.
2. Install Python, Git and the OpenMP library that xgboost needs:

   ```bash
   brew install python@3.14 git libomp
   ```

3. Get the code, create a virtual environment and install the libraries:

   ```bash
   git clone https://github.com/asayenju/Blockchain_ML_Detection.git
   cd Blockchain_ML_Detection
   python3.14 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. Check that it works:

   ```bash
   python -m unittest test_simulate_stream
   python simulate_stream.py gnn --limit 20
   ```

In a new terminal, run `source .venv/bin/activate` again. Type `deactivate` to leave the environment.

| Problem | Fix |
|---|---|
| `Library not loaded: @rpath/libomp.dylib` | `brew install libomp` |
| `command not found: python` | Activate the environment: `source .venv/bin/activate` |
| `ModuleNotFoundError` | Activate the environment, then `pip install -r requirements.txt` |
| Warning about unauthenticated requests to the HF Hub | Safe to ignore |

## Simulate a stream of contracts

```bash
python simulate_stream.py gnn                                # live view, Ctrl-C for the summary
python simulate_stream.py random_forest                      # the model is required: gnn, random_forest, linear_svm
python simulate_stream.py linear_svm --alerts-only           # print only flagged contracts
python simulate_stream.py gnn --delay 0 --alerts-only        # the whole stream without pauses
python simulate_stream.py gnn --shuffle 7 --limit 200        # a different random stream of 200 contracts
python simulate_stream.py random_forest --contracts my_contracts.csv   # stream your own contracts
python simulate_stream.py path/to/other_model.zip            # any zip the notebooks produce
```

`gnn` is the graph-based model saved by `elliptic_hybrid_gnn/`: XGBoost on a contract's opcode features plus its
GNN embedding. By default the stream is the held-out sample inside the chosen model's zip, so the summary at the end is an honest
estimate. With only 25 malicious contracts in it, expect noisy numbers.

`--contracts` takes a `.csv` or `.parquet` file with an `ops` or `decompiled_opcodes` column (raw opcode text is
fine; operands are stripped). `contract_address` and `malicious` (1 or 0) are optional; without labels the summary
shows how many were flagged but not accuracy.

The GNN embeddings were computed in the notebook, where every held-out contract was a node of the graph (the
encoder never saw their labels). The zip carries the embeddings of the stream-sample contracts only, so `gnn`
streams that sample and refuses `--contracts`; use `random_forest` or `linear_svm`, which score any contract from
its opcodes alone, for your own contracts. The score is a
probability for XGBoost and the random forest, and the SVM's signed distance from its boundary for the linear SVM
(it can be negative). A contract is flagged when its score is at or above the model's saved threshold.

Results on the default held-out stream (1,525 contracts, 25 malicious):

| Model | Caught | Missed | False alarms |
|---|---|---|---|
| `gnn` (XGBoost + GNN embedding) | 21 | 4 | 0 |
| `random_forest` | 19 | 6 | 1 |
| `linear_svm` | 21 | 4 | 0 |
