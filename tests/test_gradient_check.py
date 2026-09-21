"""Tests for numerical gradient checking and backpropagation verification."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gradient_check import (
    build_verification_dataset,
    build_verification_network,
    ensure_differentiable_inputs,
    gradient_check,
)
from src.model import NeuralNetwork


def test_dense_layer_gradient_check() -> None:
    """Check all weights and biases in a 4 -> 5 -> 3 network."""
    layer_sizes = [4, 5, 3]
    model = build_verification_network(layer_sizes, hidden_activation="tanh", seed=42, dtype=np.float64)
    X, y = build_verification_dataset(layer_sizes, batch_size=6, seed=42, dtype=np.float64)

    summary = gradient_check(
        model=model,
        X=X,
        y=y,
        epsilon=1e-7,
        rtol=1e-5,
        atol=1e-7,
        samples_per_tensor=0,  # exhaustive check of all parameters
        seed=42,
    )

    assert summary.passed, f"Gradient check failed: max rel err={summary.max_rel_error:.2e}"
    assert summary.total_checked == (4 * 5 + 5 + 5 * 3 + 3)
    assert len(summary.tensor_results) == 4
    for t in summary.tensor_results:
        assert t.passed, f"Tensor {t.layer_name} {t.param_name} failed check."
        assert t.max_rel_error < 1e-5


@pytest.mark.parametrize("activation", ["relu", "leaky_relu", "sigmoid", "tanh"])
def test_activation_coverage(activation: str) -> None:
    """Check each supported hidden activation."""
    layer_sizes = [4, 6, 3]
    model = build_verification_network(layer_sizes, hidden_activation=activation, seed=101, dtype=np.float64)
    X, y = build_verification_dataset(layer_sizes, batch_size=8, seed=101, dtype=np.float64)

    if activation in ("relu", "leaky_relu"):
        ensure_differentiable_inputs(model, X, min_margin=0.08)
        # ReLU finite differences need pre-activations away from its kink.
        a = X
        for i, layer in enumerate(model.layers[:-1]):
            z = a @ layer.weights + layer.biases
            assert np.all(np.abs(z) > 1e-3), f"Pre-activations for {activation} too close to zero."
            a = model.hidden_activations[i].forward(z)

    summary = gradient_check(
        model=model,
        X=X,
        y=y,
        epsilon=1e-7,
        rtol=1e-5,
        atol=1e-7,
        samples_per_tensor=20,
        seed=101,
    )

    assert summary.passed, f"Activation {activation} failed verification: max err={summary.max_rel_error:.2e}"


def test_cross_entropy_output_check() -> None:
    """Check the softmax and cross-entropy output gradient."""
    layer_sizes = [5, 4, 3]
    model = build_verification_network(layer_sizes, hidden_activation="tanh", seed=77, dtype=np.float64)
    X, y = build_verification_dataset(layer_sizes, batch_size=5, seed=77, dtype=np.float64)

    summary = gradient_check(
        model=model,
        X=X,
        y=y,
        epsilon=1e-7,
        rtol=1e-5,
        atol=1e-7,
        samples_per_tensor=0,
    )

    output_weight_res = summary.tensor_results[2]
    output_bias_res = summary.tensor_results[3]

    assert output_weight_res.layer_name.startswith("Layer 1")
    assert output_weight_res.passed
    assert output_bias_res.passed
    assert summary.passed


def test_regularization_gradient_check() -> None:
    """Check gradient calculation with and without L2 regularization."""
    layer_sizes = [4, 5, 2]
    X, y = build_verification_dataset(layer_sizes, batch_size=6, seed=88, dtype=np.float64)

    model_no_l2 = build_verification_network(layer_sizes, hidden_activation="tanh", seed=88, dtype=np.float64)
    summary_no_l2 = gradient_check(
        model=model_no_l2,
        X=X,
        y=y,
        epsilon=1e-7,
        rtol=1e-5,
        atol=1e-7,
        lambda_l2=0.0,
        samples_per_tensor=0,
    )
    assert summary_no_l2.passed, f"L2=0.0 failed: max err={summary_no_l2.max_rel_error:.2e}"

    model_l2 = build_verification_network(layer_sizes, hidden_activation="tanh", seed=88, dtype=np.float64)
    summary_l2 = gradient_check(
        model=model_l2,
        X=X,
        y=y,
        epsilon=1e-7,
        rtol=1e-5,
        atol=1e-7,
        lambda_l2=0.35,
        samples_per_tensor=0,
    )
    assert summary_l2.passed, f"L2=0.35 failed: max err={summary_l2.max_rel_error:.2e}"


def test_determinism() -> None:
    """Check that sampled checks repeat with the same seeds."""
    layer_sizes = [6, 8, 4]
    X, y = build_verification_dataset(layer_sizes, batch_size=8, seed=42, dtype=np.float64)

    model1 = build_verification_network(layer_sizes, hidden_activation="tanh", seed=42, dtype=np.float64)
    res1 = gradient_check(model1, X, y, samples_per_tensor=10, seed=99)

    model2 = build_verification_network(layer_sizes, hidden_activation="tanh", seed=42, dtype=np.float64)
    res2 = gradient_check(model2, X, y, samples_per_tensor=10, seed=99)

    assert res1.passed and res2.passed
    assert res1.total_checked == res2.total_checked
    assert res1.layer_sizes == res2.layer_sizes
    assert res1.hidden_activation == res2.hidden_activation

    for t1, t2 in zip(res1.tensor_results, res2.tensor_results):
        coords1 = [d.coord for d in t1.details]
        coords2 = [d.coord for d in t2.details]
        assert coords1 == coords2, "Sampled coordinates must be identical with same seed."

        ana1 = np.array([d.analytical for d in t1.details])
        ana2 = np.array([d.analytical for d in t2.details])
        np.testing.assert_allclose(ana1, ana2, rtol=1e-12, atol=1e-12)

        num1 = np.array([d.numerical for d in t1.details])
        num2 = np.array([d.numerical for d in t2.details])
        np.testing.assert_allclose(num1, num2, rtol=1e-12, atol=1e-12)


def test_restoration_invariant() -> None:
    """Check that gradient checking restores model parameters."""
    layer_sizes = [4, 5, 3]
    model = build_verification_network(layer_sizes, hidden_activation="relu", seed=55, dtype=np.float64)
    X, y = build_verification_dataset(layer_sizes, batch_size=6, seed=55, dtype=np.float64)

    orig_weights = [l.weights.copy() for l in model.layers]
    orig_biases = [l.biases.copy() for l in model.layers]

    gradient_check(model, X, y, epsilon=1e-7, samples_per_tensor=15, seed=55)

    for i, layer in enumerate(model.layers):
        assert np.array_equal(layer.weights, orig_weights[i]), f"Layer {i} weights modified by checker!"
        assert np.array_equal(layer.biases, orig_biases[i]), f"Layer {i} biases modified by checker!"


def test_forward_pass_unmutated_regression() -> None:
    """Check that a later forward pass is unchanged."""
    layer_sizes = [4, 6, 3]
    model = build_verification_network(layer_sizes, hidden_activation="relu", seed=66, dtype=np.float64)
    X_fixed, y_fixed = build_verification_dataset(layer_sizes, batch_size=5, seed=66, dtype=np.float64)

    output_before = model.forward(X_fixed, training=False).copy()

    summary = gradient_check(model, X_fixed, y_fixed, seed=66)
    assert summary.passed

    output_after = model.forward(X_fixed, training=False)

    np.testing.assert_array_equal(
        output_before,
        output_after,
        err_msg="Forward pass output changed after running gradient checker!",
    )


def test_deliberate_failure_detection() -> None:
    """Check that a corrupted analytical gradient is rejected."""
    layer_sizes = [4, 5, 2]
    model = build_verification_network(layer_sizes, hidden_activation="tanh", seed=123, dtype=np.float64)
    X, y = build_verification_dataset(layer_sizes, batch_size=4, seed=123, dtype=np.float64)

    class CorruptedModel(NeuralNetwork):
        def backward(self, y: np.ndarray, lambda_l2: float = 0.0) -> None:
            super().backward(y, lambda_l2=lambda_l2)
            self.layers[0].dW[0, 0] += 0.25

    corrupted_model = CorruptedModel(layer_sizes, hidden_activation="tanh", dtype=np.float64)
    for src, dst in zip(model.layers, corrupted_model.layers):
        dst.weights = src.weights.copy()
        dst.biases = src.biases.copy()

    summary = gradient_check(
        model=corrupted_model,
        X=X,
        y=y,
        epsilon=1e-7,
        rtol=1e-5,
        atol=1e-7,
        samples_per_tensor=0,
    )

    assert not summary.passed, "Checker should have flagged intentionally corrupted gradient!"
    layer0_weights = summary.tensor_results[0]
    assert not layer0_weights.passed, "Layer 0 weights should have failed."
    assert any(not d.passed for d in layer0_weights.details)


def test_float32_precision_mode() -> None:
    """Check gradient verification with float32 tolerances."""
    layer_sizes = [4, 5, 3]
    model = build_verification_network(layer_sizes, hidden_activation="tanh", seed=321, dtype=np.float32)
    X, y = build_verification_dataset(layer_sizes, batch_size=6, seed=321, dtype=np.float32)

    summary = gradient_check(
        model=model,
        X=X,
        y=y,
        epsilon=1e-3,
        rtol=1e-2,
        atol=1e-3,
        samples_per_tensor=15,
        seed=321,
    )

    assert summary.passed, f"Float32 check failed: max rel err={summary.max_rel_error:.2e}"
    assert summary.dtype == "float32"
