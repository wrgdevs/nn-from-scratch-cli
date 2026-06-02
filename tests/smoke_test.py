"""Fast smoke test that does not download MNIST."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import accuracy
from src.model import NeuralNetwork
from src.utils import generate_toy_dataset, one_hot, set_seed


def main() -> None:
    set_seed(7)
    X, y = generate_toy_dataset(300, "xor")
    model = NeuralNetwork([2, 16, 16, 2], hidden_activation="tanh", initialization="xavier")
    y_onehot = one_hot(y, 2)

    for _ in range(120):
        model.forward(X, training=True)
        model.backward(y_onehot)
        model.training_steps += 1
        model.step(0.01, optimizer="adam", timestep=model.training_steps)

    preds = model.predict(X)
    acc = accuracy(y, preds)
    print(f"Smoke test accuracy: {acc:.2f}%")
    assert acc > 85, "Smoke test failed: model did not learn XOR."


if __name__ == "__main__":
    main()
