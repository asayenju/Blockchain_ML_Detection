# Malicious smart-contract detection

Detects malicious Ethereum contracts in the
[Forta malicious smart contract dataset](https://huggingface.co/datasets/forta/malicious-smart-contract-dataset)
(139,600 contracts, only 149 malicious), using the Inspection-L recipe
([Lo et al.](https://arxiv.org/abs/2203.10465)): a GIN graph encoder trained without labels
(Deep Graph Infomax) plus a classifier, compared with an SVM and plain XGBoost.

## Files

| File | What it is |
|---|---|
| `elliptic_hybrid_gnn.ipynb` | Trains and compares the models (made for Google Colab with a GPU) |
| `simulate_stream.py` | Replays held-out contracts one at a time and flags malicious ones |
| `test_simulate_stream.py` | Tests for the script |
| `contract_model.zip` | **Produced by the notebook's last cell.** Download it from Colab into this folder |
| `requirements.txt` | Libraries the script needs |

(`inspection_l_model.zip` and the PDF are left over from the earlier Elliptic Bitcoin version.)

## What the models learn from

- **Used:** the opcodes in `decompiled_opcodes` (1-2-gram frequencies compressed with SVD, plus counts of risky
  opcodes such as DELEGATECALL, SELFDESTRUCT, CREATE2), and a graph with edges between contracts of the same
  creator and between near-identical bytecode.
- **Never used (they leak the label):** `contract_name`, `source`, `notes`, `contract_tag`, the etherscan labels and the
  creator tags. They are filled for only one class.
- Exact duplicate bytecode is dropped, and 20,000 benign contracts are sampled (all 149 malicious kept).

## Setup on a Mac

Tested on an Apple Silicon Mac with Python 3.14. You need about 2 GB of free disk space.

1. Install [Homebrew](https://brew.sh) if you do not have it.
2. Install Python, Git and the OpenMP library that xgboost needs:

   ```bash
   brew install python@3.14 git libomp
   ```

3. Get the code:

   ```bash
   git clone https://github.com/asayenju/Blockchain_ML_Detection.git
   cd Blockchain_ML_Detection/elliptic_hybrid_gnn
   ```

4. Create a virtual environment and install the libraries:

   ```bash
   python3.14 -m venv ../.venv
   source ../.venv/bin/activate
   pip install -r requirements.txt
   ```

5. Check that it works:

   ```bash
   python -m unittest test_simulate_stream
   python simulate_stream.py --limit 20
   ```

In a new terminal, go back to the `elliptic_hybrid_gnn` folder and run
`source ../.venv/bin/activate`. Type `deactivate` to leave the environment.

### Troubleshooting

| Problem | Fix |
|---|---|
| `Library not loaded: @rpath/libomp.dylib` | `brew install libomp` |
| `command not found: python` | Activate the environment: `source ../.venv/bin/activate` |
| `ModuleNotFoundError` | Activate the environment, then `pip install -r requirements.txt` |
| Warning about unauthenticated requests to the HF Hub | Safe to ignore |

## Run the simulation

1. Run the notebook in Colab; the last cell downloads `contract_model.zip`. Put it in this folder.
2. Then:

```bash
python simulate_stream.py                           # live view
python simulate_stream.py --alerts-only             # only flagged contracts
python simulate_stream.py --delay 0 --alerts-only   # whole sample without pauses
```

The stream scores each contract from its opcodes alone (a new contract has no graph neighbours yet), using XGBoost.
The sample is held-out contracts, so the summary at the end is an honest estimate. With about 30 malicious
contracts in the test set, expect noisy numbers.
