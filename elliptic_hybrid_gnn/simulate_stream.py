"""Replay Elliptic transactions one at a time and flag the ones the model thinks are illicit.

Uses the temporal "Tuned AF" classifier from inspection_l_model.zip. It was trained on time
steps 1-34, so the replay covers steps 35-49, which it never saw. The first run downloads the
dataset (about 700 MB).

    python simulate_stream.py                      # watch it live, Ctrl-C for the summary
    python simulate_stream.py --alerts-only        # print only the flagged transactions
    python simulate_stream.py --delay 0 --alerts-only    # the whole test period, no waiting
"""

import argparse
import io
import json
import time
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_ZIP = Path(__file__).with_name("inspection_l_model.zip")
REPO = "yhoma/elliptic-bitcoin-dataset"
N_FEATURES = 166  # the time step plus 165 anonymised features
FIRST_TEST_STEP, LAST_STEP = 35, 49


def load_model(path=MODEL_ZIP):
    """Return the classifier and the threshold chosen for it during training."""
    with zipfile.ZipFile(path) as z, warnings.catch_warnings():
        # Expected: xgboost warns that a GPU-trained model is being loaded without a GPU.
        warnings.filterwarnings("ignore", category=UserWarning, message="(?s).*(GPU|gpu_hist)")
        model = joblib.load(io.BytesIO(z.read("inspection_l_model/temporal_Tuned_AF.joblib")))
        config = json.loads(z.read("inspection_l_model/config.json"))
    model.set_params(device="cpu")  # it was trained on a Colab GPU
    return model, config["thresholds"]["temporal/Tuned AF"]


def stream_transactions(features_csv, first_step, last_step, chunk_size=1000):
    """Yield (tx_id, time_step, features) in file order, which is time order."""
    # No header: column 0 = txId, column 1 = time step, columns 2.. = other features.
    dtypes = {0: np.int64, **{i: np.float32 for i in range(1, N_FEATURES + 1)}}
    with pd.read_csv(features_csv, header=None, dtype=dtypes, chunksize=chunk_size) as chunks:
        for chunk in chunks:
            chunk = chunk[chunk[1].between(first_step, last_step)]
            ids = chunk[0].to_numpy()
            values = chunk.iloc[:, 1:].to_numpy(dtype=np.float32)
            for tx_id, x in zip(ids, values):
                yield int(tx_id), int(x[0]), x


def detect(stream, model, threshold):
    """Score each transaction as it arrives: yield (tx_id, time_step, probability, flagged)."""
    for tx_id, step, x in stream:
        prob = float(model.predict_proba(x[None, :])[0, 1])
        yield tx_id, step, prob, prob > threshold


class Tally:
    """Running counts. A label is 1 (illicit), 0 (licit) or None (unknown)."""

    def __init__(self):
        self.seen = self.flagged = 0
        self.true_pos = self.false_pos = self.missed = self.true_neg = 0

    def add(self, flagged, label):
        self.seen += 1
        self.flagged += flagged
        if label == 1:
            self.true_pos += flagged
            self.missed += not flagged
        elif label == 0:
            self.false_pos += flagged
            self.true_neg += not flagged

    @property
    def precision(self):
        total = self.true_pos + self.false_pos
        return self.true_pos / total if total else None

    @property
    def recall(self):
        total = self.true_pos + self.missed
        return self.true_pos / total if total else None

    @property
    def accuracy(self):
        correct = self.true_pos + self.true_neg
        total = correct + self.false_pos + self.missed
        return correct / total if total else None


def fetch(name):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=REPO, filename=name, repo_type="dataset")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delay", type=float, default=0.05,
                        help="seconds between transactions (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="stop after this many transactions")
    parser.add_argument("--alerts-only", action="store_true", help="print only flagged transactions")
    args = parser.parse_args()

    model, threshold = load_model()
    print("Loading data (the first run downloads about 700 MB)...")
    features_csv = fetch("elliptic_txs_features.csv")
    classes = pd.read_csv(fetch("elliptic_txs_classes.csv"), dtype={"class": str})
    # The true labels are only used to show how well the model did, never as model input.
    known = classes[classes["class"] != "unknown"]
    labels = dict(zip(known["txId"], (known["class"] == "1").astype(int)))
    names = {1: "illicit", 0: "licit", None: "unknown"}

    stream = stream_transactions(features_csv, FIRST_TEST_STEP, LAST_STEP)
    tally = Tally()
    print(f"Streaming time steps {FIRST_TEST_STEP}-{LAST_STEP}, flagging scores above {threshold:.3f}\n")
    try:
        for tx_id, step, prob, flagged in detect(stream, model, threshold):
            label = labels.get(tx_id)
            tally.add(flagged, label)
            if flagged or not args.alerts_only:
                mark = "ILLICIT" if flagged else "ok"
                print(f"step {step:2d}  tx {tx_id:>10}  score {prob:.3f}  {mark:7s}"
                      f"  (actual: {names[label]})", flush=True)
            if args.limit and tally.seen >= args.limit:
                break
            time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nStopped.")

    def pct(value):
        return "n/a" if value is None else f"{value:.1%}"

    print(f"\n{tally.seen:,} transactions, {tally.flagged:,} flagged as illicit")
    print(f"Against the known labels: {tally.true_pos:,} caught, {tally.missed:,} missed, "
          f"{tally.false_pos:,} false alarms")
    print(f"Accuracy {pct(tally.accuracy)}, precision {pct(tally.precision)}, recall {pct(tally.recall)}")


if __name__ == "__main__":
    main()
