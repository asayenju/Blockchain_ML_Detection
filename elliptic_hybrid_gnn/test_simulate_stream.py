import unittest

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import StandardScaler, normalize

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
