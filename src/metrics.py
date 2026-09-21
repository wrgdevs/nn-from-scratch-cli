"""Evaluation metrics and confusion matrix plotting."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, pred_label in zip(y_true.astype(int), y_pred.astype(int)):
        cm[true_label, pred_label] += 1
    return cm


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred) * 100)


def plot_confusion_matrix(cm: np.ndarray, save_path: str = "results/plots/confusion_matrix.png"):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with plt.rc_context({
        "figure.facecolor": "#edf1f4",
        "axes.facecolor": "#f5f7f8",
        "text.color": "#0f172a",
        "axes.labelcolor": "#475569",
        "xtick.color": "#64748b",
        "ytick.color": "#64748b",
        "axes.titlesize": 10,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }):
        fig, ax = plt.subplots(figsize=(7.4, 5.5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.yaxis.set_tick_params(color="#94a3b8")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#64748b", fontsize=8)
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=range(cm.shape[1]),
            yticklabels=range(cm.shape[0]),
            xlabel="Predicted label",
            ylabel="True label",
            title="Confusion Matrix",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        threshold = im.norm(cm.max()) * 0.48
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if im.norm(cm[i, j]) > threshold else "#0f172a"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)

        ax.set_axisbelow(True)
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Confusion matrix saved: {save_path}")
    return fig
