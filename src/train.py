"""Training loop for MNIST classification."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .loss import CategoricalCrossEntropy
from .metrics import accuracy, confusion_matrix, plot_confusion_matrix
from .model import NeuralNetwork
from .utils import get_batches, one_hot, save_history_csv, set_seed

ProgressCallback = Callable[[dict], None]


def train_network(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    layers: list[int],
    epochs: int = 10,
    lr: float = 0.01,
    batch_size: int = 128,
    hidden_activation: str = "relu",
    dropout_rate: float = 0.0,
    lambda_l2: float = 0.0,
    early_stop_patience: int = 5,
    save_path: str | None = None,
    seed: int | None = 42,
    optimizer: str = "adam",
    momentum: float = 0.9,
    lr_decay: float = 0.0,
    eval_train_subset: int = 10_000,
    history_path: str = "results/history.csv",
    plot_outputs: bool = True,
    progress_callback: ProgressCallback | None = None,
):
    """Train a feed-forward network and return model, history, test accuracy, and confusion matrix.

    eval_train_subset speeds up epochs by measuring training metrics on a fixed subset instead of
    running a full forward pass through all 50k training examples every epoch.
    """
    set_seed(seed)
    if optimizer not in {"sgd", "momentum", "adam"}:
        raise ValueError("optimizer must be one of: sgd, momentum, adam")

    num_classes = int(max(np.max(y_train), np.max(y_val), np.max(y_test)) + 1)
    layer_sizes = [X_train.shape[1]] + layers + [num_classes]
    model = NeuralNetwork(layer_sizes, hidden_activation=hidden_activation, dropout_rate=dropout_rate)
    loss_fn = CategoricalCrossEntropy()

    y_train_onehot = one_hot(y_train, num_classes)
    y_val_onehot = one_hot(y_val, num_classes)

    train_eval_size = min(eval_train_subset, X_train.shape[0]) if eval_train_subset else X_train.shape[0]
    train_eval_idx = np.random.choice(X_train.shape[0], size=train_eval_size, replace=False)
    X_train_eval = X_train[train_eval_idx]
    y_train_eval = y_train[train_eval_idx]
    y_train_eval_onehot = y_train_onehot[train_eval_idx]

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_seconds": [],
    }
    best_val_acc = -np.inf
    patience_counter = 0
    best_epoch = 0

    print(
        f"Training: {' -> '.join(map(str, layer_sizes))} | "
        f"activation={hidden_activation} | optimizer={optimizer} | lr={lr} | batch={batch_size} | "
        f"L2={lambda_l2} | dropout={dropout_rate}"
    )

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = lr / (1.0 + lr_decay * (epoch - 1))

        for X_batch, y_batch in get_batches(X_train, y_train_onehot, batch_size):
            model.forward(X_batch, training=True)
            model.backward(y_batch, lambda_l2)
            model.training_steps += 1
            model.step(current_lr, optimizer=optimizer, momentum=momentum, timestep=max(1, model.training_steps))

        train_probs = model.forward(X_train_eval, training=False)
        train_loss = loss_fn.forward(train_probs, y_train_eval_onehot)
        train_acc = accuracy(y_train_eval, np.argmax(train_probs, axis=1))

        val_probs = model.forward(X_val, training=False)
        val_loss = loss_fn.forward(val_probs, y_val_onehot)
        val_acc = accuracy(y_val, np.argmax(val_probs, axis=1))
        epoch_seconds = time.perf_counter() - epoch_start

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)
        history["epoch_seconds"].append(epoch_seconds)

        row = {key: value[-1] for key, value in history.items()}
        row["best_val_acc"] = max(best_val_acc, val_acc)
        if progress_callback:
            progress_callback(row)

        print(
            f"Epoch {epoch:3d}/{epochs} | loss={train_loss:.4f} | train={train_acc:.2f}% | "
            f"val={val_acc:.2f}% | lr={current_lr:.5f} | {epoch_seconds:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            if save_path:
                model.save(save_path)
        else:
            patience_counter += 1
            if early_stop_patience and patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch}. Best: epoch {best_epoch} ({best_val_acc:.2f}% val)")
                break

    if save_path:
        model = NeuralNetwork.load_from_file(save_path)

    test_preds = model.predict(X_test)
    test_acc = accuracy(y_test, test_preds)
    cm = confusion_matrix(y_test, test_preds, num_classes=num_classes)
    if plot_outputs:
        plot_confusion_matrix(cm)
    save_history_csv(history, history_path)

    print(f"\nFinal test accuracy: {test_acc:.2f}%")
    return model, history, test_acc, cm
