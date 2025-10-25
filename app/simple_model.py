import numpy as np


class SimpleRiskModel:
    """A tiny heuristic model with a scikit-learn-like interface.

    Provides predict and predict_proba to interoperate with the API contract.
    """
    def __init__(self, weights=None, bias=0.0):
        if weights is None:
            # simple hand-tuned weights for demonstration
            self.weights = np.array([
                0.03, 0.1, 0.05, 0.02, 0.02, 0.05, 0.02,
                -0.02, 0.1, 0.15, 0.05, 0.08, 0.06,
            ])
        else:
            self.weights = np.array(weights)
        self.bias = float(bias)

    def _logit(self, X):
        z = X @ self.weights + self.bias
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p1 = self._logit(X)
        p0 = 1 - p1
        return np.column_stack([p0, p1])

    def predict(self, X):
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= 0.5).astype(int)
