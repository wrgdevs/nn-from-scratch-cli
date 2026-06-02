"""Loss functions."""

from __future__ import annotations

import numpy as np


class CategoricalCrossEntropy:
    """Categorical cross-entropy loss for one-hot labels and softmax probabilities."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        y_pred = np.clip(y_pred, 1e-12, 1.0)
        return float(-np.mean(np.sum(y_true * np.log(y_pred), axis=1)))
