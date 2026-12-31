"""The simplest model that learns: a weighted sum of the features, with small weights.

It is not here to trade. It learns in a second, so the tests use it to check the lab itself: that a
real pattern is found, and that nothing is found in noise."""

import numpy as np

from lab import Forecast


class Ridge(Forecast):
    penalty = 1000.0

    def fit(self, x, y):
        self._mean, self._scale = x.mean(axis=0), x.std(axis=0) + 1e-9
        self._start = y.mean()
        z = (x - self._mean) / self._scale
        products = z.T @ z + self.penalty * np.eye(z.shape[1])
        self._weights = np.linalg.solve(products, z.T @ (y - self._start))

    def predict(self, x):
        return (x - self._mean) / self._scale @ self._weights + self._start
