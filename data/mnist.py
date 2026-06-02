"""MNIST loading and preprocessing."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np


MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load_mnist(data_dir: str = "data", val_size: int = 10_000):
    """Load MNIST, downloading it if needed, then flatten and normalize images."""
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    path = Path(data_dir) / "mnist.npz"

    if not path.exists():
        print("📥 Downloading MNIST dataset (~11 MB)...")
        urllib.request.urlretrieve(MNIST_URL, path)
        print("✅ Download complete")

    print("📂 Loading MNIST...")
    with np.load(path) as f:
        x_train = f["x_train"]
        y_train = f["y_train"]
        x_test = f["x_test"]
        y_test = f["y_test"]

    x_train = x_train.reshape(x_train.shape[0], -1).astype(np.float32) / 255.0
    x_test = x_test.reshape(x_test.shape[0], -1).astype(np.float32) / 255.0

    x_val = x_train[-val_size:]
    y_val = y_train[-val_size:]
    x_train = x_train[:-val_size]
    y_train = y_train[:-val_size]

    print(f"✅ MNIST ready → {len(x_train):,} train | {len(x_val):,} val | {len(x_test):,} test")
    return x_train, y_train, x_val, y_val, x_test, y_test
