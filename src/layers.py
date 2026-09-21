"""Trainable layers for the NumPy neural network."""

from __future__ import annotations

import numpy as np


class Dense:
    """Fully connected layer with cached gradients and optimizer state."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        initialization: str = "he",
        dtype: np.dtype | type = np.float32,
    ):
        if initialization == "he":
            scale = np.sqrt(2.0 / input_size)
        elif initialization == "xavier":
            scale = np.sqrt(1.0 / input_size)
        else:
            scale = 0.01

        self.dtype = np.dtype(dtype)
        self.weights = (np.random.randn(input_size, output_size) * scale).astype(self.dtype)
        self.biases = np.zeros((1, output_size), dtype=self.dtype)
        self.input: np.ndarray | None = None
        self.dW: np.ndarray | None = None
        self.db: np.ndarray | None = None

        self.vW = np.zeros_like(self.weights)
        self.vb = np.zeros_like(self.biases)
        self.mW = np.zeros_like(self.weights)
        self.mb = np.zeros_like(self.biases)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.input = x
        return x @ self.weights + self.biases

    def backward(self, dZ: np.ndarray, lambda_l2: float = 0.0) -> np.ndarray:
        if self.input is None:
            raise RuntimeError("forward must be called before backward.")

        batch_size = self.input.shape[0]
        self.dW = self.input.T @ dZ / batch_size
        self.db = np.sum(dZ, axis=0, keepdims=True) / batch_size

        if lambda_l2 > 0:
            self.dW += (lambda_l2 / batch_size) * self.weights

        return dZ @ self.weights.T

    def step_sgd(self, learning_rate: float) -> None:
        if self.dW is None or self.db is None:
            raise RuntimeError("backward must be called before optimizer step.")
        self.weights -= learning_rate * self.dW
        self.biases -= learning_rate * self.db

    def step_momentum(self, learning_rate: float, momentum: float) -> None:
        if self.dW is None or self.db is None:
            raise RuntimeError("backward must be called before optimizer step.")
        self.vW = momentum * self.vW - learning_rate * self.dW
        self.vb = momentum * self.vb - learning_rate * self.db
        self.weights += self.vW
        self.biases += self.vb

    def step_adam(self, learning_rate: float, beta1: float, beta2: float, epsilon: float, timestep: int) -> None:
        if self.dW is None or self.db is None:
            raise RuntimeError("backward must be called before optimizer step.")

        self.mW = beta1 * self.mW + (1 - beta1) * self.dW
        self.mb = beta1 * self.mb + (1 - beta1) * self.db
        self.vW = beta2 * self.vW + (1 - beta2) * (self.dW**2)
        self.vb = beta2 * self.vb + (1 - beta2) * (self.db**2)

        mW_hat = self.mW / (1 - beta1**timestep)
        mb_hat = self.mb / (1 - beta1**timestep)
        vW_hat = self.vW / (1 - beta2**timestep)
        vb_hat = self.vb / (1 - beta2**timestep)

        self.weights -= learning_rate * mW_hat / (np.sqrt(vW_hat) + epsilon)
        self.biases -= learning_rate * mb_hat / (np.sqrt(vb_hat) + epsilon)
