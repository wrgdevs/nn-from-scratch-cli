"""Activation functions used by the NumPy neural network."""

from __future__ import annotations

import numpy as np


class ReLU:
    def forward(self, z: np.ndarray) -> np.ndarray:
        self.z = z
        return np.maximum(0, z)

    def backward(self, dA: np.ndarray) -> np.ndarray:
        dZ = dA.copy()
        dZ[self.z <= 0] = 0
        return dZ


class LeakyReLU:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha

    def forward(self, z: np.ndarray) -> np.ndarray:
        self.z = z
        return np.where(z > 0, z, self.alpha * z)

    def backward(self, dA: np.ndarray) -> np.ndarray:
        return dA * np.where(self.z > 0, 1.0, self.alpha)


class Sigmoid:
    def forward(self, z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -500, 500)
        self.a = 1 / (1 + np.exp(-z))
        return self.a

    def backward(self, dA: np.ndarray) -> np.ndarray:
        return dA * self.a * (1 - self.a)


class Tanh:
    def forward(self, z: np.ndarray) -> np.ndarray:
        self.a = np.tanh(z)
        return self.a

    def backward(self, dA: np.ndarray) -> np.ndarray:
        return dA * (1 - self.a**2)


class Softmax:
    def forward(self, z: np.ndarray) -> np.ndarray:
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        self.a = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return self.a


class Dropout:
    def __init__(self, rate: float = 0.5):
        if not 0 <= rate < 1:
            raise ValueError("dropout rate must be in [0, 1).")
        self.rate = rate
        self.mask: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if not training or self.rate == 0:
            self.mask = None
            return x
        self.mask = (np.random.rand(*x.shape) > self.rate) / (1 - self.rate)
        return x * self.mask

    def backward(self, dA: np.ndarray) -> np.ndarray:
        return dA * self.mask if self.mask is not None else dA
