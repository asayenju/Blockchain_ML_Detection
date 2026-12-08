# Illicit Bitcoin transaction detection

Detects suspected money laundering in the
[Elliptic Bitcoin dataset](https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset),
following [Lo et al., *Inspection-L*](https://arxiv.org/abs/2203.10465). Includes the training
notebook, the saved models and a script that simulates a live stream of transactions.

## Files

| File | What it is |
|---|---|
| `elliptic_hybrid_gnn.ipynb` | Trains and compares the models (made for Google Colab with a GPU) |
| `elliptic_hybrid_gnn.ipynb - Colab.pdf` | A saved run of the notebook, with its tables and charts |
| `inspection_l_model.zip` | Saved classifiers, graph encoder weights and thresholds |
| `simulate_stream.py` | Replays transactions one at a time and flags illicit ones |
| `test_simulate_stream.py` | Tests for the script |
| `requirements.txt` | Libraries the script needs (not the full notebook) |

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

```bash
python simulate_stream.py                           # live view
python simulate_stream.py --alerts-only             # only flagged transactions
python simulate_stream.py --delay 0 --alerts-only   # whole test period without pauses
python simulate_stream.py --limit 100               # stop after 100 transactions
```

Press **Ctrl-C** to stop and see the summary. The first run downloads about 700 MB of data.

Example alert:

```
step 35  tx   70384401  score 0.989  ILLICIT  (actual: illicit)
```

The script uses the temporal **Tuned AF** model (XGBoost on the raw features) and flags scores
above 0.419. It replays time steps 35-49, which the model did not train on. The true labels are
only used to report how well it did.

## The data

203,769 transactions linked into a graph, over 49 time steps: 4,545 illicit, 42,019 licit and
157,205 unknown. Each has 166 anonymised features (**AF**), of which the first 94 are local to
the transaction (**LF**).

## The models

A GIN graph network, trained without labels using Deep Graph Infomax, turns each transaction and
its neighbours into an embedding (**DNE**). A Random Forest or XGBoost classifier then makes the
decision. F1 for the illicit class:

| Model | Inputs | Classifier | Temporal split | Random split |
|---|---|---|---|---|
| DNE | embedding only | Random Forest | 0.22 | 0.56 |
| LF | local features | Random Forest | 0.80 | 0.91 |
| LF + DNE | local features + embedding | Random Forest | 0.80 | 0.90 |
| AF | all features | Random Forest | 0.82 | 0.93 |
| AF + DNE | all features + embedding (paper) | Random Forest | 0.83 | 0.92 |
| Tuned AF | all features | XGBoost | 0.81 | 0.96 |
| Improved | all features + improved embedding | XGBoost | 0.78 | 0.95 |

- **Temporal split:** train on steps 1-34, test on 35-49. This shows how well it predicts the future.
- **Random split:** 70/30 across all periods. Scores are higher, but it does not show that.

These come from the notebook's quick mode (`FAST = True`: one seed, shorter training, fewer
tuning options), so small differences may be noise. The embeddings add little.

## Simulation results

Over all 67,504 transactions, 5,889 are flagged. Counting only those with a known label:

| Accuracy | Precision | Recall | Caught | Missed | False alarms |
|---|---|---|---|---|---|
| 97.7% | 90.0% | 73.1% | 792 | 291 | 88 |

Accuracy looks high mainly because most transactions are licit.

## Limitations

- **Performance collapses after step 43.** It catches 789 of 914 illicit transactions in steps
  35-42, but only 3 of 169 in steps 43-49. A dark market shut down at step 43, which likely
  changed laundering patterns.
- **Most alerts cannot be checked.** The majority are on transactions labelled unknown, so the
  precision above says nothing about them.
- **It cannot score real Bitcoin transactions.** The features are anonymised and there is no
  published way to compute them for a new transaction.
