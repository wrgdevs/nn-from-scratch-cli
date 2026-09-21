"""Command-line interface for nn-from-scratch."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from data.mnist import load_mnist
from src.gradient_check import (
    build_verification_dataset,
    build_verification_network,
    ensure_differentiable_inputs,
    gradient_check,
)
from src.metrics import accuracy, confusion_matrix, plot_confusion_matrix
from src.model import ACTIVATIONS, NeuralNetwork
from src.train import train_network
from src.utils import ensure_project_dirs, plot_sample_predictions, plot_training_history, summarize_history


def run_train(args: argparse.Namespace) -> None:
    ensure_project_dirs()
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist(args.data_dir)
    model, history, test_acc, _ = train_network(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        layers=args.layers,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        hidden_activation=args.activation,
        dropout_rate=args.dropout,
        lambda_l2=args.l2,
        early_stop_patience=args.early_stop,
        save_path=args.checkpoint,
        seed=args.seed,
        optimizer=args.optimizer,
        momentum=args.momentum,
        lr_decay=args.lr_decay,
        eval_train_subset=args.eval_train_subset,
    )
    if args.plot:
        import matplotlib.pyplot as plt
        fig = plot_training_history(history)
        plt.close(fig)
        probs = model.predict_proba(X_test[: args.samples])
        preds = np.argmax(probs, axis=1)
        fig = plot_sample_predictions(X_test[: args.samples], y_test[: args.samples], preds, probs, n=args.samples)
        plt.close(fig)
    print(f"Best checkpoint: {args.checkpoint}")
    print(f"Test accuracy: {test_acc:.2f}%")


def run_experiment(args: argparse.Namespace) -> None:
    ensure_project_dirs()
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist(args.data_dir)
    rows: list[dict[str, str | float]] = []

    if args.experiment_type == "activation":
        experiment_values = [("activation", activation) for activation in args.activations]
    elif args.experiment_type == "lr":
        experiment_values = [("lr", rate) for rate in args.rates]
    else:
        experiment_values = [("optimizer", optimizer) for optimizer in args.optimizers]

    for key, value in experiment_values:
        print(f"\n=== {key}={value} ===")
        lr = float(value) if key == "lr" else args.lr
        activation = str(value) if key == "activation" else args.activation
        optimizer = str(value) if key == "optimizer" else args.optimizer
        checkpoint = f"results/checkpoints/{key}_{str(value).replace('.', '_')}_model.npz"
        _, history, test_acc, _ = train_network(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            layers=args.layers,
            epochs=args.epochs,
            lr=lr,
            batch_size=args.batch_size,
            hidden_activation=activation,
            dropout_rate=args.dropout,
            lambda_l2=args.l2,
            early_stop_patience=args.early_stop,
            save_path=checkpoint,
            seed=args.seed,
            optimizer=optimizer,
            momentum=args.momentum,
            lr_decay=args.lr_decay,
            eval_train_subset=args.eval_train_subset,
            history_path=f"results/experiments/{key}_{str(value).replace('.', '_')}_history.csv",
            plot_outputs=False,
        )
        summary = summarize_history(history)
        rows.append({"setting": key, "value": value, "test_acc": test_acc, **summary, "checkpoint": checkpoint})

    output_path = Path("results/experiments/summary.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nExperiment summary")
    print("setting,value,best_val_acc,test_acc,total_seconds")
    for row in rows:
        print(f"{row['setting']},{row['value']},{row['best_val_acc']:.2f},{row['test_acc']:.2f},{row['total_seconds']:.1f}")
    print(f"\nSaved: {output_path}")


def run_evaluate(args: argparse.Namespace) -> None:
    ensure_project_dirs()
    _, _, _, _, X_test, y_test = load_mnist(args.data_dir)
    model = NeuralNetwork.load_from_file(args.checkpoint)
    probs = model.predict_proba(X_test)
    preds = np.argmax(probs, axis=1)
    acc = accuracy(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    import matplotlib.pyplot as plt
    fig = plot_confusion_matrix(cm)
    plt.close(fig)
    fig = plot_sample_predictions(X_test[: args.samples], y_test[: args.samples], preds[: args.samples], probs[: args.samples], n=args.samples)
    plt.close(fig)
    print(f"Test accuracy: {acc:.2f}%")


def run_gradient_check(args: argparse.Namespace) -> None:
    dtype = np.float64 if args.dtype == "float64" else np.float32
    model = build_verification_network(
        layer_sizes=args.layers,
        hidden_activation=args.activation,
        seed=args.seed,
        dtype=dtype,
    )
    X, y = build_verification_dataset(
        layer_sizes=args.layers,
        batch_size=args.batch_size,
        seed=args.seed,
        dtype=dtype,
    )
    ensure_differentiable_inputs(model, X)
    samples = args.samples_per_tensor if args.samples_per_tensor > 0 else None
    summary = gradient_check(
        model=model,
        X=X,
        y=y,
        epsilon=args.epsilon,
        rtol=args.rtol,
        atol=args.atol,
        samples_per_tensor=samples,
        seed=args.seed,
        lambda_l2=args.l2,
    )
    print(summary.format_report(verbose=args.verbose))
    if not summary.passed:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate a NumPy neural network on MNIST.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train an MNIST classifier")
    train.add_argument("--layers", type=int, nargs="+", default=[256, 128], help="Hidden layer sizes")
    train.add_argument("--epochs", type=int, default=15)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--activation", choices=sorted(ACTIVATIONS), default="relu")
    train.add_argument("--optimizer", choices=["sgd", "momentum", "adam"], default="adam")
    train.add_argument("--momentum", type=float, default=0.9)
    train.add_argument("--lr-decay", type=float, default=0.0, help="Inverse learning-rate decay per epoch")
    train.add_argument("--dropout", type=float, default=0.0)
    train.add_argument("--l2", type=float, default=0.0)
    train.add_argument("--early-stop", type=int, default=5, help="Patience in epochs; use 0 to disable")
    train.add_argument("--eval-train-subset", type=int, default=10000, help="Training examples used for per-epoch train metrics")
    train.add_argument("--samples", type=int, default=16, help="Sample predictions to plot")
    train.add_argument("--checkpoint", default="results/checkpoints/best_model.npz")
    train.add_argument("--data-dir", default="data")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--plot", action="store_true", help="Save loss, accuracy, confusion matrix, and sample prediction plots")
    train.set_defaults(func=run_train)

    experiment = subparsers.add_parser("experiment", help="Compare activations, learning rates, or optimizers")
    experiment.add_argument("--experiment-type", choices=["activation", "lr", "optimizer"], required=True)
    experiment.add_argument("--activations", nargs="+", choices=sorted(ACTIVATIONS), default=["relu", "leaky_relu", "tanh", "sigmoid"])
    experiment.add_argument("--rates", type=float, nargs="+", default=[0.003, 0.001, 0.0005])
    experiment.add_argument("--optimizers", nargs="+", choices=["sgd", "momentum", "adam"], default=["sgd", "momentum", "adam"])
    experiment.add_argument("--layers", type=int, nargs="+", default=[256, 128])
    experiment.add_argument("--epochs", type=int, default=8)
    experiment.add_argument("--lr", type=float, default=0.001)
    experiment.add_argument("--batch-size", type=int, default=128)
    experiment.add_argument("--activation", choices=sorted(ACTIVATIONS), default="relu")
    experiment.add_argument("--optimizer", choices=["sgd", "momentum", "adam"], default="adam")
    experiment.add_argument("--momentum", type=float, default=0.9)
    experiment.add_argument("--lr-decay", type=float, default=0.0)
    experiment.add_argument("--dropout", type=float, default=0.0)
    experiment.add_argument("--l2", type=float, default=0.0)
    experiment.add_argument("--early-stop", type=int, default=4)
    experiment.add_argument("--eval-train-subset", type=int, default=10000)
    experiment.add_argument("--data-dir", default="data")
    experiment.add_argument("--seed", type=int, default=42)
    experiment.set_defaults(func=run_experiment)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a saved checkpoint")
    evaluate.add_argument("--checkpoint", default="results/checkpoints/best_model.npz")
    evaluate.add_argument("--data-dir", default="data")
    evaluate.add_argument("--samples", type=int, default=16)
    evaluate.set_defaults(func=run_evaluate)

    check = subparsers.add_parser("gradient-check", help="Numerically verify backpropagation gradients against finite differences")
    check.add_argument("--layers", type=int, nargs="+", default=[4, 5, 3], help="Network layer sizes: input hidden... output (e.g. 4 5 3)")
    check.add_argument("--activation", choices=sorted(ACTIVATIONS), default="relu", help="Hidden layer activation function")
    check.add_argument("--l2", type=float, default=0.0, help="L2 regularization factor")
    check.add_argument("--epsilon", type=float, default=None, help="Finite difference perturbation step")
    check.add_argument("--rtol", type=float, default=None, help="Relative error tolerance")
    check.add_argument("--atol", type=float, default=None, help="Absolute difference tolerance for near-zero gradients")
    check.add_argument("--samples-per-tensor", type=int, default=25, help="Number of parameters checked per tensor (0 for all)")
    check.add_argument("--batch-size", type=int, default=6, help="Synthetic verification batch size")
    check.add_argument("--dtype", choices=["float64", "float32"], default="float64", help="Verification numerical precision")
    check.add_argument("--seed", type=int, default=42, help="Random seed for deterministic verification")
    check.add_argument("--verbose", action="store_true", help="Print per-parameter coordinate breakdown")
    check.set_defaults(func=run_gradient_check)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
