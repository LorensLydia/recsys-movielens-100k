import unittest

import numpy as np
import pandas as pd

from recsys import ranking_metrics, temporal_split


class RecsysTests(unittest.TestCase):
    def test_temporal_split_preserves_user_order(self):
        frame = pd.DataFrame({
            "user": [0] * 10 + [1] * 10,
            "item": list(range(10)) * 2,
            "rating": [5] * 20,
            "timestamp": list(range(10)) * 2,
        })
        train, val, test = temporal_split(frame)
        for user in [0, 1]:
            self.assertLess(train[train.user == user].timestamp.max(), val[val.user == user].timestamp.min())
            self.assertLess(val[val.user == user].timestamp.max(), test[test.user == user].timestamp.min())

    def test_seen_items_are_excluded(self):
        scores = np.array([[100., 2., 1.]])
        history = pd.DataFrame({"user": [0, 0], "item": [0, 2], "rating": [5, 4]})
        target = pd.DataFrame({"user": [0], "item": [2], "rating": [5]})
        # Item 2 is already seen, so it cannot be counted as a held-out hit.
        result = ranking_metrics(scores, history, target, k=1)
        self.assertEqual(result["recall_at_10"], 0.)


if __name__ == "__main__":
    unittest.main()
