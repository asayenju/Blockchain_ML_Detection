"""Replay Ethereum contract deployments one at a time and flag the ones that look malicious.

Uses contract_model.zip, which the notebook's last cell produces (download it from Colab and put it
next to this script). It holds the opcode featurizer, the XGBoost classifier with its threshold, and a
sample of held-out contracts that the model never trained on. A brand-new contract has no graph
neighbours yet, so it is scored from its opcodes alone.

    python simulate_stream.py                      # watch it live, Ctrl-C for the summary
    python simulate_stream.py --alerts-only        # print only the flagged contracts
    python simulate_stream.py --delay 0 --alerts-only    # the whole sample, no waiting
"""

import argparse
import io
import time
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

MODEL_ZIP = Path(__file__).with_name("contract_model.zip")


def load_bundle(path=MODEL_ZIP):
    """Return the saved featurizer + classifier bundle and the sample of held-out contracts."""
    with zipfile.ZipFile(path) as z, warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message="(?s).*(GPU|gpu_hist)")
        bundle = joblib.load(io.BytesIO(z.read("contract_detector.joblib")))
        sample = pd.read_parquet(io.BytesIO(z.read("stream_sample.parquet")))
    bundle["model"].set_params(device="cpu")  # it was trained on a Colab GPU
    return bundle, sample


def featurize(ops_text, bundle):
    """Turn one contract's opcode text into the model's input row. Must match the notebook exactly."""
    ops = [t for t in ops_text.split() if not t.startswith("0x")]
    n = max(len(ops), 1)
    counts = pd.Series(ops, dtype=object).value_counts()
    hand = [np.log1p(len(ops)), np.log1p(len(counts))] + [1000.0 * counts.get(o, 0) / n for o in bundle["hot_ops"]]
    hv = HashingVectorizer(n_features=bundle["hash_features"], token_pattern=r"\S+", ngram_range=(1, 2),
                           alternate_sign=False, norm=None, lowercase=False)
    tf = hv.transform([" ".join(ops)])
    tf.data = np.log1p(tf.data)
    z = bundle["svd"].transform(normalize(tf)).astype(np.float32)
    row = np.hstack([z, np.array([hand], dtype=np.float32)])
    return bundle["scaler"].transform(row).astype(np.float32)


def detect(stream, bundle):
    """Score each contract as it arrives: yield (address, probability, flagged, label)."""
    for address, ops_text, label in stream:
        prob = float(bundle["model"].predict_proba(featurize(ops_text, bundle))[0, 1])
        yield address, prob, prob > bundle["threshold"], label


class Tally:
    """Running counts. A label is 1 (malicious), 0 (benign) or None (unknown)."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delay", type=float, default=0.05, help="seconds between contracts (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="stop after this many contracts")
    parser.add_argument("--alerts-only", action="store_true", help="print only flagged contracts")
    args = parser.parse_args()

    bundle, sample = load_bundle()
    stream = zip(sample["contract_address"], sample["ops"], sample["malicious"].astype(int))
    names = {1: "malicious", 0: "benign", None: "unknown"}
    tally = Tally()
    print(f"Streaming {len(sample):,} held-out contracts, flagging scores above {bundle['threshold']:.3f}\n")
    try:
        for address, prob, flagged, label in detect(stream, bundle):
            tally.add(flagged, label)
            if flagged or not args.alerts_only:
                mark = "MALICIOUS" if flagged else "ok"
                print(f"{address}  score {prob:.3f}  {mark:9s}  (actual: {names[label]})", flush=True)
            if args.limit and tally.seen >= args.limit:
                break
            time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nStopped.")

    def pct(value):
        return "n/a" if value is None else f"{value:.1%}"

    print(f"\n{tally.seen:,} contracts, {tally.flagged:,} flagged as malicious")
    print(f"Against the known labels: {tally.true_pos:,} caught, {tally.missed:,} missed, "
          f"{tally.false_pos:,} false alarms")
    print(f"Accuracy {pct(tally.accuracy)}, precision {pct(tally.precision)}, recall {pct(tally.recall)}")


if __name__ == "__main__":
    main()
