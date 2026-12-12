"""Replay Ethereum contract deployments one at a time and flag the ones that look malicious.

Name the model as the first argument (each model's notebook produces its zip; the zip lives in that model's
folder). By default the stream is the sample of held-out contracts saved inside that zip, which the model
never trained on. Use --contracts to stream your own contracts instead, and --shuffle to change the order.

The gnn model is graph-based: XGBoost on a contract's opcode features plus its GNN embedding. The embeddings
were computed in the notebook for the contracts in the held-out sample only, so gnn streams that sample and
cannot score other contracts. The random forest and linear SVM score any contract from its opcodes alone.

    python simulate_stream.py gnn                              # live view, Ctrl-C for the summary
    python simulate_stream.py random_forest --alerts-only
    python simulate_stream.py linear_svm --delay 0 --alerts-only
    python simulate_stream.py random_forest --contracts my_contracts.csv   # your own contracts
    python simulate_stream.py gnn --shuffle 7 --limit 200          # a different random stream of 200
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

ROOT = Path(__file__).resolve().parent
MODELS = {
    "gnn": ROOT / "elliptic_hybrid_gnn" / "contract_model.zip",
    "random_forest": ROOT / "random_forest" / "contract_random_forest_model.zip",
    "linear_svm": ROOT / "linear_svm" / "contract_linear_svm_model.zip",
}


def load_bundle(path):
    """Return the saved model bundle and the sample of held-out contracts stored next to it in the zip.

    Two layouts exist: contract_detector.joblib (opcode SVD features + a classifier with predict_proba,
    used by XGBoost and the random forest) and linear_svm_tfidf.joblib (TF-IDF + LinearSVC).
    """
    with zipfile.ZipFile(path) as z, warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message="(?s).*(GPU|gpu_hist)")
        # The zips were saved on Colab with an older scikit-learn; these models load and score the same.
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        name = "linear_svm_tfidf.joblib" if "linear_svm_tfidf.joblib" in z.namelist() else "contract_detector.joblib"
        bundle = joblib.load(io.BytesIO(z.read(name)))
        sample = pd.read_parquet(io.BytesIO(z.read("stream_sample.parquet")))
    if "device" in bundle["model"].get_params():
        bundle["model"].set_params(device="cpu")  # XGBoost was trained on a Colab GPU
    return bundle, sample


def opcodes(ops_text):
    """Opcode mnemonics only: drop the 0x.. operands, as every notebook does."""
    return [t for t in ops_text.split() if not t.lower().startswith("0x")]


def featurize(ops_text, bundle):
    """Opcode SVD + hand-made counts for one contract. Must match the XGBoost / random forest notebooks."""
    ops = opcodes(ops_text)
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


class NotInGraph(Exception):
    """A graph-based model was asked to score a contract that has no saved GNN embedding."""


def score(ops_text, bundle, address=None):
    """The model's malicious score for one contract: a probability, or the SVM's signed distance.

    A graph-based bundle (one with "embeddings") appends the contract's saved GNN embedding, looked up by
    address, to its opcode features, the same layout as the notebook's XGB hybrid.
    """
    if "vectorizer" in bundle:
        x = bundle["vectorizer"].transform([" ".join(opcodes(ops_text))])
        return float(bundle["model"].decision_function(x)[0])
    x = featurize(ops_text, bundle)
    if "embeddings" in bundle:
        if address not in bundle["embeddings"]:
            raise NotInGraph(address)
        x = np.hstack([x, bundle["embeddings"][address].reshape(1, -1)]).astype(np.float32)
    return float(bundle["model"].predict_proba(x)[0, 1])


def detect(stream, bundle):
    """Score each contract as it arrives: yield (address, score, flagged, label)."""
    for address, ops_text, label in stream:
        s = score(ops_text, bundle, address)
        yield address, s, s >= bundle["threshold"], label


def read_contracts(path):
    """Load contracts from .parquet or .csv. Needs an `ops` or `decompiled_opcodes` column;
    `contract_address` and `malicious` (1/0) are optional."""
    path = Path(path)
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
    if "ops" not in df.columns:
        if "decompiled_opcodes" not in df.columns:
            raise SystemExit(f"{path} needs an 'ops' or 'decompiled_opcodes' column")
        df = df.rename(columns={"decompiled_opcodes": "ops"})
    if "contract_address" not in df.columns:
        df["contract_address"] = [f"contract_{i}" for i in range(len(df))]
    df = df[df["ops"].apply(lambda t: isinstance(t, str) and t.strip() != "")]
    return df.reset_index(drop=True)


def make_stream(contracts):
    """(address, opcode text, label) per contract; the label is None when unknown."""
    labels = contracts["malicious"] if "malicious" in contracts.columns else [None] * len(contracts)
    for address, ops_text, label in zip(contracts["contract_address"], contracts["ops"], labels):
        yield address, ops_text, (None if pd.isna(label) else int(label))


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
    parser.add_argument("model", help=f"one of {', '.join(MODELS)}, or a path to a model zip")
    parser.add_argument("--contracts", help="a .parquet or .csv of contracts to stream "
                        "(default: the held-out sample inside the model zip)")
    parser.add_argument("--shuffle", type=int, metavar="SEED", help="shuffle the stream with this seed")
    parser.add_argument("--delay", type=float, default=0.05, help="seconds between contracts (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="stop after this many contracts")
    parser.add_argument("--alerts-only", action="store_true", help="print only flagged contracts")
    args = parser.parse_args()

    model_zip = MODELS.get(args.model, Path(args.model))
    if not model_zip.exists():
        raise SystemExit(f"Model zip not found: {model_zip}\nUse one of {', '.join(MODELS)} or the path to a model "
                         "zip. If the name is right, run that model's notebook and put its zip there.")
    bundle, contracts = load_bundle(model_zip)
    source = "held-out"
    if args.contracts:
        contracts, source = read_contracts(args.contracts), Path(args.contracts).name
    if "embeddings" in bundle:
        missing = int((~contracts["contract_address"].isin(bundle["embeddings"].keys())).sum())
        if missing:
            raise SystemExit(f"{missing:,} of {len(contracts):,} contracts have no GNN embedding. This graph-based "
                             "model can only score contracts that were in its graph: drop --contracts to stream "
                             "its held-out sample, or use random_forest or linear_svm for other contracts.")
    if args.shuffle is not None:
        contracts = contracts.sample(frac=1, random_state=args.shuffle).reset_index(drop=True)

    names = {1: "malicious", 0: "benign", None: "unknown"}
    tally = Tally()
    kind = "graph-based: opcode features + GNN embedding" if "embeddings" in bundle else "opcode features only"
    print(f"Model {args.model} ({kind}): streaming {len(contracts):,} {source} contracts, "
          f"flagging scores of {bundle['threshold']:.3f} and above\n")
    try:
        for address, s, flagged, label in detect(make_stream(contracts), bundle):
            tally.add(flagged, label)
            if flagged or not args.alerts_only:
                mark = "MALICIOUS" if flagged else "ok"
                print(f"{address}  score {s:7.3f}  {mark:9s}  (actual: {names[label]})", flush=True)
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
