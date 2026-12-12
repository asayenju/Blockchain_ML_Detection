import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

import simulate_stream as sim

HOT = ["DELEGATECALL", "SELFDESTRUCT"]
DOCS = ["PUSH1 0x80 MSTORE CALL SSTORE", "PUSH1 0x40 DELEGATECALL SELFDESTRUCT REVERT", "SLOAD SSTORE CALL CALL JUMPI"]


class ScoreByDelegatecall:
    """Stand-in classifier: the 'malicious' probability is high when the DELEGATECALL rate is high."""

    def predict_proba(self, x):
        p = 1 / (1 + np.exp(-x[:, -2]))
        return np.column_stack([1 - p, p])


def make_bundle():
    hv = HashingVectorizer(n_features=2**10, token_pattern=r"\S+", ngram_range=(1, 2), alternate_sign=False,
                           norm=None, lowercase=False)
    ops = [" ".join(t for t in d.split() if not t.startswith("0x")) for d in DOCS]
    tf = hv.transform(ops); tf.data = np.log1p(tf.data)
    svd = TruncatedSVD(2, random_state=0).fit(normalize(tf))
    hand = np.array([[1, 1, 0, 0], [2, 2, 200, 200], [1, 1, 0, 0]], dtype=np.float32)
    raw = np.hstack([svd.transform(normalize(tf)), hand])
    return {"svd": svd, "scaler": StandardScaler().fit(raw), "model": ScoreByDelegatecall(),
            "threshold": 0.5, "hot_ops": HOT, "hash_features": 2**10}


class FeaturizeTest(unittest.TestCase):
    def test_row_matches_scaler_width_and_ignores_operands(self):
        b = make_bundle()
        row = sim.featurize(DOCS[1], b)
        self.assertEqual(row.shape, (1, b["scaler"].n_features_in_))
        np.testing.assert_allclose(row, sim.featurize("PUSH1 0xdeadbeef DELEGATECALL SELFDESTRUCT REVERT", b), atol=1e-5)


class DetectTest(unittest.TestCase):
    def test_flags_only_scores_above_the_threshold_and_passes_labels_through(self):
        b = make_bundle()
        stream = [("0xa", DOCS[0], 0), ("0xb", DOCS[1], 1)]
        got = list(sim.detect(stream, b))
        self.assertEqual([(a, f, l) for a, _, f, l in got], [("0xa", False, 0), ("0xb", True, 1)])


class ScoreByEmbedding:
    """Stand-in hybrid classifier: the 'malicious' probability comes from the last column, the GNN embedding."""

    def predict_proba(self, x):
        p = 1 / (1 + np.exp(-x[:, -1]))
        return np.column_stack([1 - p, p])


class GraphModelTest(unittest.TestCase):
    def make_graph_bundle(self):
        b = make_bundle()
        b["model"] = ScoreByEmbedding()
        b["embeddings"] = {"0xa": np.array([0.0, -5.0], dtype=np.float32), "0xb": np.array([0.0, 5.0], dtype=np.float32)}
        return b

    def test_scores_from_the_embedding_appended_to_the_opcode_features(self):
        b = self.make_graph_bundle()
        # Same bytecode for both: only the embedding, looked up by address, separates them.
        got = list(sim.detect([("0xa", DOCS[1], 0), ("0xb", DOCS[1], 1)], b))
        self.assertEqual([f for _, _, f, _ in got], [False, True])

    def test_a_contract_outside_the_graph_is_refused(self):
        with self.assertRaises(sim.NotInGraph):
            sim.score(DOCS[0], self.make_graph_bundle(), "0xnew")


class LinearSvmTest(unittest.TestCase):
    def test_svm_bundle_scores_with_the_decision_function(self):
        vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
        ops = [" ".join(sim.opcodes(d)) for d in DOCS]
        model = LinearSVC().fit(vec.fit_transform(ops), [0, 1, 0])
        bundle = {"vectorizer": vec, "model": model, "threshold": 0.0}
        got = list(sim.detect([("0xa", DOCS[0], 0), ("0xb", DOCS[1], 1)], bundle))
        self.assertEqual([f for _, _, f, _ in got], [False, True])


class ContractsFileTest(unittest.TestCase):
    def test_reads_raw_opcode_column_and_fills_missing_fields(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.csv"
            pd.DataFrame({"decompiled_opcodes": [DOCS[0], "", DOCS[1]]}).to_csv(path, index=False)
            stream = list(sim.make_stream(sim.read_contracts(path)))
        self.assertEqual(stream, [("contract_0", DOCS[0], None), ("contract_2", DOCS[1], None)])


class SummaryTest(unittest.TestCase):
    def test_scores_only_labelled_contracts(self):
        tally = sim.Tally()
        for flagged, label in [(True, 1), (True, 0), (False, 1), (True, None), (False, 0)]:
            tally.add(flagged, label)
        self.assertEqual((tally.seen, tally.flagged), (5, 3))
        self.assertEqual((tally.precision, tally.recall, tally.accuracy), (0.5, 0.5, 0.5))

    def test_precision_and_recall_are_unknown_without_labels(self):
        tally = sim.Tally()
        tally.add(False, None)
        self.assertEqual((tally.precision, tally.recall, tally.accuracy), (None, None, None))


if __name__ == "__main__":
    unittest.main()
