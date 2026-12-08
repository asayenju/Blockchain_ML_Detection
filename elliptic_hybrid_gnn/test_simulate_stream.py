import tempfile
import unittest
from pathlib import Path

import numpy as np

import simulate_stream as sim


class FirstFeatureModel:
    """Stand-in classifier: the illicit probability is the second input column."""

    def predict_proba(self, x):
        return np.column_stack([1 - x[:, 1], x[:, 1]])


def write_csv(rows):
    path = Path(tempfile.mkdtemp()) / "features.csv"
    path.write_text("".join(",".join(map(str, r)) + "\n" for r in rows))
    return path


def row(tx_id, step, score):
    return [tx_id, step, score] + [0] * 164


class StreamTest(unittest.TestCase):
    def test_yields_only_requested_steps_in_file_order_across_chunks(self):
        path = write_csv([row(10, 34, 0.1), row(11, 35, 0.2), row(12, 35, 0.3), row(13, 36, 0.4)])
        got = list(sim.stream_transactions(path, first_step=35, last_step=35, chunk_size=2))
        self.assertEqual([(t, s) for t, s, _ in got], [(11, 35), (12, 35)])

    def test_features_are_the_166_columns_after_the_id(self):
        path = write_csv([row(11, 35, 0.25)])
        _, _, x = next(sim.stream_transactions(path, 35, 49))
        self.assertEqual(x.shape, (166,))
        self.assertEqual((x[0], x[1]), (35, 0.25))


class DetectTest(unittest.TestCase):
    def test_flags_only_probabilities_above_the_threshold(self):
        stream = [(i, 35, np.array([35, p] + [0] * 164, dtype=np.float32))
                  for i, p in enumerate([0.25, 0.5, 0.75])]
        got = list(sim.detect(stream, FirstFeatureModel(), threshold=0.5))
        self.assertEqual([flagged for *_, flagged in got], [False, False, True])


class SummaryTest(unittest.TestCase):
    def test_scores_only_labelled_transactions(self):
        tally = sim.Tally()
        for flagged, label in [(True, 1), (True, 0), (False, 1), (True, None), (False, 0)]:
            tally.add(flagged, label)
        self.assertEqual((tally.seen, tally.flagged), (5, 3))
        self.assertEqual((tally.precision, tally.recall), (0.5, 0.5))
        self.assertEqual(tally.accuracy, 0.5)  # 2 of the 4 labelled ones are right

    def test_precision_and_recall_are_unknown_without_labels(self):
        tally = sim.Tally()
        tally.add(False, None)
        self.assertEqual((tally.precision, tally.recall, tally.accuracy), (None, None, None))


if __name__ == "__main__":
    unittest.main()
