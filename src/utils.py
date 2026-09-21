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
    """Generate simple 2D datasets for testing."""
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
    print(f"History saved: {save_path}")


def summarize_history(history: dict) -> dict[str, float]:
    """Return summary metrics for experiment tables."""
    best_idx = int(np.argmax(history["val_acc"]))
    return {
        "best_epoch": float(history["epoch"][best_idx]),
        "best_val_acc": float(history["val_acc"][best_idx]),
        "final_val_acc": float(history["val_acc"][-1]),
        "final_train_acc": float(history["train_acc"][-1]),
        "total_seconds": float(np.sum(history.get("epoch_seconds", [0]))),
    }


def plot_training_history(history: dict, save_path: str = "results/plots/training_history.png"):
    """Return a Matplotlib figure with loss and accuracy curves."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    with plt.rc_context({
        "figure.facecolor": "#edf1f4",
        "axes.facecolor": "#f5f7f8",
        "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dce4ea",
        "grid.alpha": 0.8,
        "grid.linestyle": "--",
        "lines.linewidth": 1.8,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": "#0f172a",
        "axes.labelcolor": "#475569",
        "xtick.color": "#64748b",
        "ytick.color": "#64748b",
    }):
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))

        axes[0].plot(history["epoch"], history["train_loss"], label="train", color="#2563eb", marker="o", markersize=2.5)
        axes[0].plot(history["epoch"], history["val_loss"], label="validation", color="#64748b", linestyle="--", marker="o", markersize=2.5)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Loss", loc="left", fontweight="600")
        axes[0].legend()

        axes[1].plot(history["epoch"], history["train_acc"], label="train", color="#2563eb", marker="o", markersize=2.5)
        axes[1].plot(history["epoch"], history["val_acc"], label="validation", color="#64748b", linestyle="--", marker="o", markersize=2.5)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].set_title("Accuracy", loc="left", fontweight="600")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Training history saved: {save_path}")
    return fig


def plot_sample_predictions(images_flat, y_true, y_pred, probabilities=None, save_path: str = "results/plots/sample_predictions.png", n: int = 16):
    """Plot a grid of MNIST predictions."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    n = min(n, len(images_flat))
    cols = 4
    rows = int(np.ceil(n / cols))
    with plt.rc_context({
        "figure.facecolor": "#edf1f4",
        "axes.facecolor": "#e8edf1",
        "text.color": "#0f172a",
        "font.size": 8,
    }):
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.95, rows * 2.05))
        axes = np.array(axes).reshape(-1)
        for ax in axes[n:]:
            ax.axis("off")
        for i in range(n):
            ax = axes[i]
            ax.imshow(images_flat[i].reshape(28, 28), cmap="gray_r", interpolation="nearest")
            confidence = f" · {np.max(probabilities[i]) * 100:.0f}%" if probabilities is not None else ""
            correct = int(y_pred[i]) == int(y_true[i])
            color = "#15803d" if correct else "#b42318"
            title = f"pred {int(y_pred[i])}{confidence}" if correct else f"true {int(y_true[i])} → pred {int(y_pred[i])}{confidence}"
            title_color = "#64748b" if correct else color
            ax.set_title(title, fontsize=7.5, color=title_color, pad=4)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(1.3)
            ax.axis("off")
        fig.tight_layout(pad=0.5)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Sample predictions saved: {save_path}")
    return fig


def plot_confidence_distribution(probabilities: np.ndarray, true_label: int, predicted_label: int):
    """Plot the highest-probability classes for compact inspection."""
    with plt.rc_context({
        "figure.facecolor": "#edf1f4",
        "axes.facecolor": "#f5f7f8",
        "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": "#0f172a",
        "axes.labelcolor": "#475569",
        "xtick.color": "#64748b",
        "ytick.color": "#64748b",
    }):
        top_indices = np.argsort(probabilities)[::-1][:5][::-1]
        values = probabilities[top_indices] * 100
        labels = [str(int(index)) for index in top_indices]
        colors = ["#2563eb" if index == predicted_label else "#94a3b8" for index in top_indices]
        if predicted_label != true_label:
            colors = ["#b42318" if index == true_label else color for index, color in zip(top_indices, colors)]

        fig, ax = plt.subplots(figsize=(6.2, 2.45))
        bars = ax.barh(labels, values, color=colors, height=0.56)
        ax.set_xlabel("Probability (%)")
        ax.set_xlim(0, max(100, float(np.max(values) * 1.08)))
        ax.grid(axis="x", color="#dce3e8", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_title("Top probabilities", loc="left", fontsize=9.5, fontweight="600")
        for bar, value in zip(bars, values):
            ax.text(value + 1.2, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", fontsize=8, color="#475569")
        fig.tight_layout()
        return fig


def ensure_project_dirs() -> None:
    for path in ["data", "results/checkpoints", "results/plots", "results/experiments"]:
        Path(path).mkdir(parents=True, exist_ok=True)
