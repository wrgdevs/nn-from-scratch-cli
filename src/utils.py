"""Utility functions for data batching, encoding, history files, and visualization."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def set_seed(seed: int | None) -> None:
    if seed is not None:
        np.random.seed(seed)


def generate_toy_dataset(n_samples: int = 400, dataset_type: str = "linear"):
    """Generate simple 2D datasets for quick smoke tests and demos."""
    X = np.random.randn(n_samples, 2).astype(np.float32) * 2
    if dataset_type == "linear":
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
    elif dataset_type == "xor":
        y = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0).astype(int)
    elif dataset_type == "circle":
        y = ((X[:, 0] ** 2 + X[:, 1] ** 2) > 4).astype(int)
    else:
        y = np.random.randint(0, 2, n_samples).astype(int)
    return X, y


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    return np.eye(num_classes, dtype=np.float32)[y.astype(int).flatten()]


def get_batches(X: np.ndarray, y: np.ndarray, batch_size: int):
    indices = np.random.permutation(X.shape[0])
    for start in range(0, X.shape[0], batch_size):
        batch_idx = indices[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]


def save_history_csv(history: dict, save_path: str = "results/history.csv") -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history.keys()))
        writer.writeheader()
        for row in zip(*history.values()):
            writer.writerow(dict(zip(history.keys(), row)))
    print(f"🧾 History saved to: {save_path}")


def summarize_history(history: dict) -> dict[str, float]:
    """Return compact summary metrics useful for CLI experiment tables."""
    best_idx = int(np.argmax(history["val_acc"]))
    return {
        "best_epoch": float(history["epoch"][best_idx]),
        "best_val_acc": float(history["val_acc"][best_idx]),
        "final_val_acc": float(history["val_acc"][-1]),
        "final_train_acc": float(history["train_acc"][-1]),
        "total_seconds": float(np.sum(history.get("epoch_seconds", [0]))),
    }


def plot_training_history(history: dict, save_path: str = "results/plots/training_history.png"):
    """Save and return a Matplotlib figure with loss and accuracy curves."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history["epoch"], history["train_loss"], label="Train Loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss over Epochs")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["epoch"], history["train_acc"], label="Train Accuracy")
    axes[1].plot(history["epoch"], history["val_acc"], label="Val Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy over Epochs")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    print(f"📊 Training plots saved to: {save_path}")
    return fig


def plot_sample_predictions(images_flat, y_true, y_pred, probabilities=None, save_path: str = "results/plots/sample_predictions.png", n: int = 16):
    """Plot a small grid of MNIST predictions for README screenshots and UI display."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    n = min(n, len(images_flat))
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes = np.array(axes).reshape(-1)
    for ax in axes[n:]:
        ax.axis("off")
    for i in range(n):
        ax = axes[i]
        ax.imshow(images_flat[i].reshape(28, 28), cmap="gray")
        confidence = ""
        if probabilities is not None:
            confidence = f" ({np.max(probabilities[i]) * 100:.0f}%)"
        ax.set_title(f"pred {int(y_pred[i])}{confidence}\ntrue {int(y_true[i])}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    print(f"🖼️ Sample predictions saved to: {save_path}")
    return fig


def ensure_project_dirs() -> None:
    for path in ["data", "results/checkpoints", "results/plots", "results/experiments", "docs/screenshots"]:
        Path(path).mkdir(parents=True, exist_ok=True)
