"""Fully connected neural network implemented in NumPy."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from .activations import Dropout, LeakyReLU, ReLU, Sigmoid, Softmax, Tanh
from .layers import Dense


ACTIVATIONS = {
    "relu": ReLU,
    "leaky_relu": LeakyReLU,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
}


class NeuralNetwork:
    def __init__(
        self,
        layer_sizes: list[int],
        hidden_activation: str = "relu",
        dropout_rate: float = 0.0,
        initialization: str = "he",
        dtype: np.dtype | type = np.float32,
    ):
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output sizes.")
        if hidden_activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{hidden_activation}'. Choose from {sorted(ACTIVATIONS)}.")

        self.layer_sizes = layer_sizes
        self.hidden_activation_name = hidden_activation
        self.dropout_rate = dropout_rate
        self.initialization = initialization
        self.dtype = np.dtype(dtype)
        self.num_layers = len(layer_sizes) - 1
        self.layers = [Dense(layer_sizes[i], layer_sizes[i + 1], initialization, dtype=self.dtype) for i in range(self.num_layers)]
        self.hidden_activations = [ACTIVATIONS[hidden_activation]() for _ in range(self.num_layers - 1)]
        self.dropouts = [Dropout(dropout_rate) if dropout_rate > 0 else None for _ in range(self.num_layers - 1)]
        self.output_activation = Softmax()
        self.output: np.ndarray | None = None
        self.training_steps = 0

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        a = x
        for i, layer in enumerate(self.layers):
            z = layer.forward(a)
            if i < self.num_layers - 1:
                a = self.hidden_activations[i].forward(z)
                if self.dropouts[i] is not None:
                    a = self.dropouts[i].forward(a, training=training)
            else:
                a = self.output_activation.forward(z)
        self.output = a
        return a

    def backward(self, y: np.ndarray, lambda_l2: float = 0.0) -> None:
        if self.output is None:
            raise RuntimeError("forward must be called before backward.")
        dZ = self.output - y
        for i in range(self.num_layers - 1, -1, -1):
            dA = self.layers[i].backward(dZ, lambda_l2)
            if i > 0:
                if self.dropouts[i - 1] is not None:
                    dA = self.dropouts[i - 1].backward(dA)
                dZ = self.hidden_activations[i - 1].backward(dA)

    def step(self, learning_rate: float, optimizer: str = "sgd", momentum: float = 0.9, timestep: int = 1) -> None:
        for layer in self.layers:
            if optimizer == "sgd":
                layer.step_sgd(learning_rate)
            elif optimizer == "momentum":
                layer.step_momentum(learning_rate, momentum)
            elif optimizer == "adam":
                layer.step_adam(learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8, timestep=timestep)
            else:
                raise ValueError("optimizer must be one of: sgd, momentum, adam")

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x, training=False)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    def _metadata(self) -> dict[str, Any]:
        return {
            "layer_sizes": self.layer_sizes,
            "hidden_activation": self.hidden_activation_name,
            "dropout_rate": self.dropout_rate,
            "initialization": self.initialization,
        }

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        payload: dict[str, Any] = {"metadata": np.array(json.dumps(self._metadata()))}
        for i, layer in enumerate(self.layers):
            payload[f"W{i}"] = layer.weights
            payload[f"b{i}"] = layer.biases
            payload[f"vW{i}"] = layer.vW
            payload[f"vb{i}"] = layer.vb
            payload[f"mW{i}"] = layer.mW
            payload[f"mb{i}"] = layer.mb
        payload["training_steps"] = np.array(self.training_steps)
        np.savez_compressed(filepath, **payload)
        print(f"Model saved: {filepath}")

    @classmethod
    def load_from_file(cls, filepath: str) -> "NeuralNetwork":
        with np.load(filepath, allow_pickle=True) as data:
            metadata = json.loads(str(data["metadata"]))
            model = cls(**metadata)
            for i, layer in enumerate(model.layers):
                layer.weights = data[f"W{i}"]
                layer.biases = data[f"b{i}"]
                for name in ["vW", "vb", "mW", "mb"]:
                    key = f"{name}{i}"
                    if key in data:
                        setattr(layer, name, data[key])
            if "training_steps" in data:
                model.training_steps = int(data["training_steps"])
        print(f"Model loaded: {filepath}")
        return model

    def load(self, filepath: str) -> None:
        loaded = self.load_from_file(filepath)
        if loaded.layer_sizes != self.layer_sizes:
            raise ValueError(f"Checkpoint architecture {loaded.layer_sizes} does not match model {self.layer_sizes}.")
        self.__dict__.update(loaded.__dict__)
