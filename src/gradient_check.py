"""Finite-difference checks for NumPy backpropagation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .loss import CategoricalCrossEntropy
from .model import NeuralNetwork


@dataclass
class ParameterCheck:
    """Result for one checked parameter."""

    layer_index: int
    layer_name: str
    param_name: str
    coord: tuple[int, ...]
    analytical: float
    numerical: float
    abs_diff: float
    rel_error: float
    passed: bool


@dataclass
class TensorCheckResult:
    """Summary for one weight matrix or bias vector."""

    layer_index: int
    layer_name: str
    param_name: str
    total_params: int
    checked_params: int
    max_rel_error: float
    mean_rel_error: float
    median_rel_error: float
    max_abs_diff: float
    passed: bool
    details: list[ParameterCheck] = field(default_factory=list)


@dataclass
class GradientCheckSummary:
    """Summary of a gradient-check run."""

    passed: bool
    layer_sizes: list[int]
    hidden_activation: str
    lambda_l2: float
    epsilon: float
    rtol: float
    atol: float
    dtype: str
    total_checked: int
    max_rel_error: float
    mean_rel_error: float
    median_rel_error: float
    max_abs_diff: float
    tensor_results: list[TensorCheckResult] = field(default_factory=list)

    def format_report(self, verbose: bool = False) -> str:
        """Format a text report for the CLI."""
        arch_str = " -> ".join(map(str, self.layer_sizes))
        status_str = "PASS" if self.passed else "FAIL"

        lines = [
            "=" * 72,
            "Backpropagation Verification (Central Finite Differences)",
            f"Architecture: {arch_str} | activation={self.hidden_activation} | L2={self.lambda_l2}",
            f"Precision: {self.dtype} | epsilon={self.epsilon:.1e} | rtol={self.rtol:.1e} | atol={self.atol:.1e}",
            "-" * 72,
        ]

        for res in self.tensor_results:
            tag = "PASS" if res.passed else "FAIL"
            lines.append(
                f"{res.layer_name} {res.param_name:<7}: {tag:<4} "
                f"(checked: {res.checked_params:3d}/{res.total_params:3d}, "
                f"max rel err: {res.max_rel_error:.2e}, "
                f"median: {res.median_rel_error:.2e}, "
                f"max abs diff: {res.max_abs_diff:.2e})"
            )
            if verbose:
                for d in res.details:
                    status = "OK" if d.passed else "FAIL"
                    lines.append(
                        f"  [{status}] coord={d.coord}: "
                        f"analytical={d.analytical:+.6e}, "
                        f"numerical={d.numerical:+.6e}, "
                        f"abs_diff={d.abs_diff:.2e}, "
                        f"rel_error={d.rel_error:.2e}"
                    )

        lines.extend([
            "-" * 72,
            f"Overall: {status_str} "
            f"({self.total_checked} parameters checked, "
            f"max rel error: {self.max_rel_error:.2e}, "
            f"median: {self.median_rel_error:.2e})",
            "=" * 72,
        ])
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return values used by the Streamlit report."""
        return {
            "passed": self.passed,
            "layer_sizes": self.layer_sizes,
            "hidden_activation": self.hidden_activation,
            "lambda_l2": self.lambda_l2,
            "epsilon": self.epsilon,
            "rtol": self.rtol,
            "atol": self.atol,
            "dtype": self.dtype,
            "total_checked": self.total_checked,
            "max_rel_error": self.max_rel_error,
            "mean_rel_error": self.mean_rel_error,
            "median_rel_error": self.median_rel_error,
            "max_abs_diff": self.max_abs_diff,
            "tensors": [
                {
                    "layer": r.layer_name,
                    "parameter": r.param_name,
                    "checked": f"{r.checked_params}/{r.total_params}",
                    "max_rel_error": r.max_rel_error,
                    "median_rel_error": r.median_rel_error,
                    "max_abs_diff": r.max_abs_diff,
                    "passed": r.passed,
                }
                for r in self.tensor_results
            ],
        }


def check_gradient_tolerance(
    analytical: float,
    numerical: float,
    rtol: float,
    atol: float,
    eps_scale: float = 1e-12,
) -> tuple[float, float, bool]:
    """Calculate absolute difference, relative error, and pass/fail status.

    Pass condition:
        abs_diff <= atol or rel_error <= rtol
    where:
        rel_error = abs_diff / max(eps_scale, abs(analytical) + abs(numerical))

    This ensures gradients near zero (e.g. 1e-12 vs -1e-12) do not produce
    misleading failures when the absolute difference is negligible.
    """
    abs_diff = float(abs(analytical - numerical))
    scale = max(eps_scale, float(abs(analytical) + abs(numerical)))
    rel_error = float(abs_diff / scale)
    passed = bool(abs_diff <= atol or rel_error <= rtol)
    return abs_diff, rel_error, passed


def compute_objective_loss(
    model: NeuralNetwork,
    X: np.ndarray,
    y: np.ndarray,
    lambda_l2: float = 0.0,
    loss_fn: CategoricalCrossEntropy | None = None,
) -> float:
    """Compute the exact scalar objective differentiated by model.backward.

    Evaluates categorical cross-entropy loss plus regularized L2 penalty
    if lambda_l2 > 0:
        J_total = J_CE + (lambda_l2 / (2 * batch_size)) * sum(||W||^2)
    which matches the analytical derivative in Dense.backward:
        dW += (lambda_l2 / batch_size) * W
    """
    if loss_fn is None:
        loss_fn = CategoricalCrossEntropy()

    probs = model.forward(X, training=False)
    ce_loss = loss_fn.forward(probs, y)

    if lambda_l2 > 0.0:
        batch_size = X.shape[0]
        l2_sum = sum(float(np.sum(layer.weights ** 2)) for layer in model.layers)
        ce_loss += (lambda_l2 / (2.0 * batch_size)) * l2_sum

    return float(ce_loss)


def build_verification_dataset(
    layer_sizes: list[int],
    batch_size: int = 6,
    seed: int = 42,
    dtype: np.dtype | type = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic synthetic dataset for gradient verification."""
    rng = np.random.RandomState(seed)
    input_dim = layer_sizes[0]
    num_classes = layer_sizes[-1]

    raw_X = rng.randn(batch_size, input_dim)
    X = np.where(np.abs(raw_X) < 0.25, np.sign(raw_X + 1e-6) * 0.25 + 0.1, raw_X).astype(dtype)

    class_indices = rng.randint(0, num_classes, size=batch_size)
    y = np.eye(num_classes, dtype=dtype)[class_indices]
    return X, y


def build_verification_network(
    layer_sizes: list[int] | None = None,
    hidden_activation: str = "relu",
    seed: int = 42,
    dtype: np.dtype | type = np.float64,
) -> NeuralNetwork:
    """Construct a deterministic network for verification."""
    if layer_sizes is None:
        layer_sizes = [4, 5, 3]

    np.random.seed(seed)
    model = NeuralNetwork(
        layer_sizes=layer_sizes,
        hidden_activation=hidden_activation,
        dropout_rate=0.0,
        dtype=dtype,
    )
    return model


def ensure_differentiable_inputs(
    model: NeuralNetwork,
    X: np.ndarray,
    min_margin: float = 0.05,
) -> np.ndarray:
    """Move ReLU-like pre-activations away from zero before checking gradients."""
    a = X.copy()
    for i, layer in enumerate(model.layers[:-1]):
        z = a @ layer.weights + layer.biases
        act = model.hidden_activations[i]
        if act.__class__.__name__ in ("ReLU", "LeakyReLU"):
            close_to_zero = np.abs(z) < min_margin
            if np.any(close_to_zero):
                shift = np.where(close_to_zero, np.sign(z + 1e-6) * min_margin + 0.01, 0.0)
                layer.biases += np.sum(shift, axis=0, keepdims=True)
                z = a @ layer.weights + layer.biases
        a = act.forward(z)
    return X


def gradient_check(
    model: NeuralNetwork,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    samples_per_tensor: int | None = 25,
    seed: int = 42,
    lambda_l2: float = 0.0,
) -> GradientCheckSummary:
    """Compare analytical gradients with central finite differences.

    Args:
        model: Neural network instance to verify.
        X: Input batch (shape [batch_size, input_dim]).
        y: One-hot target labels (shape [batch_size, num_classes]).
        epsilon: Perturbation magnitude. Defaults to 1e-7 for float64, 1e-4 for float32.
        rtol: Relative tolerance. Defaults to 1e-5 for float64, 1e-3 for float32.
        atol: Absolute tolerance for near-zero gradients. Defaults to 1e-7 for float64, 1e-4 for float32.
        samples_per_tensor: Maximum parameters checked per tensor (None or 0 checks all).
        seed: Random seed for deterministic parameter sampling.
        lambda_l2: L2 regularization strength.

    Returns:
        GradientCheckSummary with tensor-level metrics and pass/fail status.
    """
    model_dtype = getattr(model, "dtype", model.layers[0].weights.dtype)
    is_float64 = np.issubdtype(model_dtype, np.floating) and np.dtype(model_dtype).itemsize >= 8

    if epsilon is None:
        epsilon = 1e-7 if is_float64 else 1e-3
    if rtol is None:
        rtol = 1e-5 if is_float64 else 1e-2
    if atol is None:
        atol = 1e-7 if is_float64 else 1e-3

    loss_fn = CategoricalCrossEntropy()
    rng = np.random.RandomState(seed)

    orig_weights = [layer.weights.copy() for layer in model.layers]
    orig_biases = [layer.biases.copy() for layer in model.layers]

    orig_inputs = [layer.input.copy() if layer.input is not None else None for layer in model.layers]
    orig_dW = [layer.dW.copy() if layer.dW is not None else None for layer in model.layers]
    orig_db = [layer.db.copy() if layer.db is not None else None for layer in model.layers]
    orig_output = model.output.copy() if model.output is not None else None

    orig_dropout_rates = [d.rate if d is not None else 0.0 for d in model.dropouts]
    orig_dropout_masks = [d.mask.copy() if (d is not None and d.mask is not None) else None for d in model.dropouts]
    for d in model.dropouts:
        if d is not None:
            d.rate = 0.0
            d.mask = None

    tensor_results: list[TensorCheckResult] = []
    all_rel_errors: list[float] = []
    all_abs_diffs: list[float] = []
    overall_passed = True

    try:
        model.forward(X, training=False)
        model.backward(y, lambda_l2=lambda_l2)

        for layer_idx, layer in enumerate(model.layers):
            layer_name = f"Layer {layer_idx} (Dense {layer.weights.shape[0]}->{layer.weights.shape[1]})"

            for param_name, param_tensor, ana_tensor in [
                ("weights", layer.weights, layer.dW),
                ("biases", layer.biases, layer.db),
            ]:
                if ana_tensor is None:
                    raise RuntimeError(f"Analytical gradient missing for {layer_name} {param_name}.")

                total_params = param_tensor.size
                if samples_per_tensor is None or samples_per_tensor <= 0 or samples_per_tensor >= total_params:
                    indices = [np.unravel_index(i, param_tensor.shape) for i in range(total_params)]
                else:
                    flat_indices = sorted(rng.choice(total_params, size=samples_per_tensor, replace=False))
                    indices = [np.unravel_index(i, param_tensor.shape) for i in flat_indices]

                param_checks: list[ParameterCheck] = []
                tensor_passed = True
                tensor_rel_errors: list[float] = []
                tensor_abs_diffs: list[float] = []

                for idx in indices:
                    original_val = float(param_tensor[idx])

                    param_tensor[idx] = original_val + epsilon
                    loss_pos = compute_objective_loss(model, X, y, lambda_l2=lambda_l2, loss_fn=loss_fn)

                    param_tensor[idx] = original_val - epsilon
                    loss_neg = compute_objective_loss(model, X, y, lambda_l2=lambda_l2, loss_fn=loss_fn)

                    param_tensor[idx] = original_val

                    numerical_grad = (loss_pos - loss_neg) / (2.0 * epsilon)
                    analytical_grad = float(ana_tensor[idx])

                    abs_diff, rel_error, passed = check_gradient_tolerance(
                        analytical_grad, numerical_grad, rtol=rtol, atol=atol
                    )

                    if not passed:
                        tensor_passed = False
                        overall_passed = False

                    check_record = ParameterCheck(
                        layer_index=layer_idx,
                        layer_name=layer_name,
                        param_name=param_name,
                        coord=tuple(int(c) for c in idx),
                        analytical=analytical_grad,
                        numerical=numerical_grad,
                        abs_diff=abs_diff,
                        rel_error=rel_error,
                        passed=passed,
                    )
                    param_checks.append(check_record)
                    tensor_rel_errors.append(rel_error)
                    tensor_abs_diffs.append(abs_diff)
                    all_rel_errors.append(rel_error)
                    all_abs_diffs.append(abs_diff)

                t_max_rel = float(max(tensor_rel_errors)) if tensor_rel_errors else 0.0
                t_mean_rel = float(np.mean(tensor_rel_errors)) if tensor_rel_errors else 0.0
                t_median_rel = float(np.median(tensor_rel_errors)) if tensor_rel_errors else 0.0
                t_max_abs = float(max(tensor_abs_diffs)) if tensor_abs_diffs else 0.0

                tensor_results.append(
                    TensorCheckResult(
                        layer_index=layer_idx,
                        layer_name=layer_name,
                        param_name=param_name,
                        total_params=total_params,
                        checked_params=len(param_checks),
                        max_rel_error=t_max_rel,
                        mean_rel_error=t_mean_rel,
                        median_rel_error=t_median_rel,
                        max_abs_diff=t_max_abs,
                        passed=tensor_passed,
                        details=param_checks,
                    )
                )

    finally:
        for i, layer in enumerate(model.layers):
            layer.weights = orig_weights[i]
            layer.biases = orig_biases[i]
            layer.input = orig_inputs[i]
            layer.dW = orig_dW[i]
            layer.db = orig_db[i]

        model.output = orig_output

        for i, d in enumerate(model.dropouts):
            if d is not None:
                d.rate = orig_dropout_rates[i]
                d.mask = orig_dropout_masks[i]

    max_rel = float(max(all_rel_errors)) if all_rel_errors else 0.0
    mean_rel = float(np.mean(all_rel_errors)) if all_rel_errors else 0.0
    median_rel = float(np.median(all_rel_errors)) if all_rel_errors else 0.0
    max_abs = float(max(all_abs_diffs)) if all_abs_diffs else 0.0

    return GradientCheckSummary(
        passed=overall_passed,
        layer_sizes=model.layer_sizes,
        hidden_activation=model.hidden_activation_name,
        lambda_l2=lambda_l2,
        epsilon=epsilon,
        rtol=rtol,
        atol=atol,
        dtype=str(model_dtype),
        total_checked=len(all_rel_errors),
        max_rel_error=max_rel,
        mean_rel_error=mean_rel,
        median_rel_error=median_rel,
        max_abs_diff=max_abs,
        tensor_results=tensor_results,
    )
