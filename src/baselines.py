"""
baselines.py
============
Two baseline models for cascade prediction:

1. NetInfBaseline  – mimics the deterministic NetInf approach by computing
   simple edge-weight scores from the retweet graph and thresholding.
   (Full SNAP NetInf is a C++ binary; this Python surrogate captures
   the core scoring logic.)

2. LogisticBaseline – standard logistic regression on aggregate
   engagement features (no temporal structure).
"""

import numpy as np
import networkx as nx
from scipy.special import expit
from typing import List, Dict


# ─────────────────────────────────────────────
# NetInf-style baseline
# ─────────────────────────────────────────────

class NetInfBaseline:
    """
    Scores each user by the sum of incoming retweet edge weights from the
    retweet graph — a proxy for how strongly the network "points to" them
    as a cascade source.  Sigmoid-normalised for probability output.
    """

    def __init__(self, scale: float = 0.01):
        self.scale = scale
        self.scores_: Dict[int, float] = {}

    def fit(self, retweet_graph: nx.DiGraph, users: List[int]) -> "NetInfBaseline":
        # in-degree weighted score: sum of incoming retweet weights
        for u in users:
            if retweet_graph.has_node(u):
                total = sum(
                    data.get("weight", 1.0)
                    for _, _, data in retweet_graph.in_edges(u, data=True)
                )
                self.scores_[u] = total
            else:
                self.scores_[u] = 0.0

        # Normalise by max score
        max_score = max(self.scores_.values()) if self.scores_ else 1.0
        if max_score > 0:
            self.scores_ = {u: v / max_score for u, v in self.scores_.items()}
        return self

    def predict_proba(self, users: List[int]) -> np.ndarray:
        return np.array([self.scores_.get(u, 0.0) for u in users])

    def predict(self, users: List[int], threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(users) >= threshold).astype(int)


# ─────────────────────────────────────────────
# Logistic regression baseline
# ─────────────────────────────────────────────

class LogisticBaseline:
    """
    Logistic regression on simple aggregate features extracted from E:
      - total engagement count
      - max engagement in any single bin
      - mean engagement
      - std engagement
      - number of active bins
    """

    def __init__(self, lr: float = 0.05, n_epochs: int = 300, l2: float = 1e-3):
        self.lr       = lr
        self.n_epochs = n_epochs
        self.l2       = l2
        self.w_: np.ndarray = None
        self.b_: float      = 0.0
        self.mu_f_: np.ndarray = None
        self.std_f_: np.ndarray = None

    # ------------------------------------------------------------------
    @staticmethod
    def _featurise(E: np.ndarray) -> np.ndarray:
        """E: (n_users, T) → X: (n_users, 5)"""
        total  = E.sum(axis=1)
        max_e  = E.max(axis=1)
        mean_e = E.mean(axis=1)
        std_e  = E.std(axis=1) + 1e-9
        active = (E > 0).sum(axis=1).astype(float)
        return np.stack([total, max_e, mean_e, std_e, active], axis=1)

    def _normalise(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mu_f_  = X.mean(axis=0)
            self.std_f_ = X.std(axis=0) + 1e-9
        return (X - self.mu_f_) / self.std_f_

    # ------------------------------------------------------------------
    def fit(self, E: np.ndarray, labels: np.ndarray) -> "LogisticBaseline":
        X = self._featurise(E)
        X = self._normalise(X, fit=True)
        n, d = X.shape
        self.w_ = np.zeros(d)
        self.b_ = 0.0

        for epoch in range(self.n_epochs):
            logit = X @ self.w_ + self.b_
            prob  = expit(logit)
            err   = prob - labels.astype(float)
            self.w_ -= self.lr * (X.T @ err / n + self.l2 * self.w_)
            self.b_ -= self.lr * err.mean()

        return self

    def predict_proba(self, E: np.ndarray) -> np.ndarray:
        X = self._featurise(E)
        X = self._normalise(X, fit=False)
        return expit(X @ self.w_ + self.b_)

    def predict(self, E: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(E) >= threshold).astype(int)
