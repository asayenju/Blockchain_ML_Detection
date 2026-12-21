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
| `experiments/` | The shared experiment protocol, the creator-split script and the results JSON files |
| `results/` | Charts: confusion matrices, model metrics and the GNN comparison |
| `papers/` | The Inspection-L paper and notes |

Each model folder has a short README on how that model was built.

## Quick start

1. Do the [setup on a Mac](#setup-on-a-mac) below, once.
2. Replay a stream through a model: `python simulate_stream.py random_forest --alerts-only`.
3. Read the numbers in `experiments/results/` and the charts in `results/`.
4. To retrain a model, follow [Retrain a model on Colab](#retrain-a-model-on-colab).

The trained models are already in the repository, so you do not need to retrain anything to run the stream.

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
| `gnn` (XGBoost + GNN embedding) | 21 | 4 | 2 |
| `random_forest` | 23 | 2 | 3 |
| `linear_svm` | 21 | 4 | 0 |

## Retrain a model on Colab

The notebooks are heavy: running one on a laptop can freeze it. Run them on [Google Colab](https://colab.research.google.com).
They download the dataset from Hugging Face and install their own libraries in the first cell.

| Notebook | Colab runtime | What you get |
|---|---|---|
| `elliptic_hybrid_gnn/elliptic_hybrid_gnn.ipynb` | T4 GPU | `contract_model.zip` and `hybrid.json` |
| `random_forest/random_forest.ipynb` | T4 GPU | `contract_random_forest_model.zip` and `rf.json` |
| `linear_svm/linear_svm.ipynb` | CPU | `contract_linear_svm_model.zip` |

1. In Colab, choose **File > Upload notebook** and pick the notebook from your clone, so you run your own copy.
2. Choose **Runtime > Change runtime type** and select the runtime from the table.
3. Choose **Runtime > Run all**. The GNN and SVM notebooks ask for Google Drive access near the start.
4. Collect the outputs. The GNN and SVM notebooks copy their files to
   `MyDrive/Blockchain_ML_Detection/<model folder>/` when they finish. The random forest notebook downloads `rf.json`
   to your computer; its zip stays in Colab's file panel on the left, so download it from there before closing the
   session, because Colab deletes the files when the session ends.
5. Put each zip in its model folder, with the name in the table, replacing the old one. Put the JSON files in
   `experiments/results/`.
6. Check the new zip: `python simulate_stream.py <model> --delay 0 --alerts-only`.

Each notebook has a `FAST` switch near the top. `FAST = True` runs one seed with a smaller search, for a quick test;
the saved results use `FAST = False` (three seeds, 150 GNN training epochs).

## Results

`experiments/common_protocol.md` is the protocol every run follows: the same sampled contracts, the same split,
seeds 0, 1 and 2, and a threshold picked on validation only. Each model writes its scores to
`experiments/results/`: `hybrid.json` (XGBoost, with and without the GNN embedding), `rf.json` (random forest, with
and without the GNN embedding) and `svm.json` (linear SVM). Each file has per-seed scores, their mean and standard
deviation, and the split sizes.

Average test scores over the three seeds (25 malicious contracts in the test set):

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| XGBoost + GNN | 0.957 | 0.853 | 0.902 | 0.976 |
| XGBoost, opcodes only | 0.985 | 0.853 | 0.914 | 0.969 |
| Linear SVM | 1.000 | 0.840 | 0.913 | 0.960 |
| Random forest + GNN | 0.793 | 0.933 | 0.855 | 0.957 |
| Random forest, opcodes only | 0.943 | 0.733 | 0.814 | 0.933 |

One missed contract changes recall by 4 points, so treat small gaps as noise. The GNN embedding helps the random
forest clearly and the XGBoost model very little. `experiments/creator_split.py` re-runs the models with contracts
grouped by their creator, to test whether the scores come from memorising one deployer's near-copies. Its output file,
`creator_split.json`, has not been produced yet.
