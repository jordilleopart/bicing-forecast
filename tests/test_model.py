import unittest

import numpy as np
import pandas as pd

from bicing.features import FEATURES
from bicing.model import predict_bikes, train_models


def rows(n, seed):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.uniform(0, 10, (n, len(FEATURES))), columns=FEATURES)
    data["station_id"] = rng.integers(1, 5, n)
    data["capacity"] = 20.0
    data["bikes_now"] = rng.integers(0, 21, n)
    data["docks_now"] = 20 - data.bikes_now
    data["target"] = (data.bikes_now + rng.integers(-2, 3, n)).clip(0, 20)
    data["target_docks"] = 20 - data.target
    return data


class Constant:
    def __init__(self, change):
        self.change = change

    def predict(self, features):
        return np.full(len(features), self.change)


class ModelTest(unittest.TestCase):
    def test_prediction_stays_between_zero_and_station_size(self):
        data = rows(50, 0)
        self.assertTrue((predict_bikes(Constant(-100.0), data) == 0).all())
        self.assertTrue((predict_bikes(Constant(100.0), data) == 20).all())
        self.assertTrue((predict_bikes(Constant(0.0), data) == data.bikes_now).all())

    def test_training_returns_probabilities_for_both_events(self):
        models = train_models(rows(2000, 1), rows(500, 2), rounds=5)
        self.assertEqual(set(models), {"bikes", "empty", "full"})
        probabilities = models["empty"].predict(rows(100, 3)[FEATURES])
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())


if __name__ == "__main__":
    unittest.main()
