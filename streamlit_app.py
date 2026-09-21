"""Streamlit interface for training, evaluating, and inspecting the NumPy network."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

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
from src.utils import (
    plot_confidence_distribution,
    plot_sample_predictions,
    plot_training_history,
)


st.set_page_config(
    page_title="Neural Network from Scratch",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --workspace: #edf1f4;
        --surface: #f8fafc;
        --surface-muted: #f1f4f6;
        --border: #d5dde4;
        --border-strong: #c2ccd5;
        --ink: #17212b;
        --muted: #667482;
        --blue: #2563eb;
        --green: #15803d;
        --red: #b42318;
    }

    header[data-testid="stHeader"] { display: none !important; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    [data-testid="stSidebar"] { display: none !important; }
    .stApp, [data-testid="stAppViewContainer"], section.main {
        background: var(--workspace) !important;
        color: var(--ink);
    }
    .block-container {
        max-width: 1480px;
        padding-top: 1.5rem !important;
        padding-bottom: 2.4rem !important;
    }
    .topbar {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        border-bottom: 1px solid var(--border);
        padding-bottom: 0.8rem;
        margin-bottom: 0.6rem;
    }
    .brand-title {
        color: var(--ink);
        font-size: 1.28rem;
        font-weight: 650;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }
    .brand-subtitle {
        color: var(--muted);
        font-size: 0.78rem;
        margin-top: 0.18rem;
    }
    .dataset-note {
        color: var(--muted);
        font-size: 0.72rem;
        text-align: right;
        line-height: 1.45;
    }
    .page-intro {
        display: flex;
        align-items: end;
        justify-content: space-between;
        gap: 1rem;
        margin: 0.7rem 0 0.55rem;
    }
    .page-title {
        color: var(--ink);
        font-size: 1.02rem;
        font-weight: 650;
        margin: 0;
    }
    .page-caption {
        color: var(--muted);
        font-size: 0.76rem;
        margin: 0.15rem 0 0;
    }
    .section-label {
        color: #42515e;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin: 0.15rem 0 0.45rem;
    }
    .control-panel, .result-panel, .context-panel {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 5px;
        padding: 0.75rem 0.9rem;
    }
    .control-panel { margin-bottom: 0.85rem; }
    .context-panel { margin: 0.75rem 0; }
    .arch-line {
        background: var(--surface-muted);
        border: 1px solid var(--border-strong);
        border-left: 3px solid #536677;
        color: #243342;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.78rem;
        padding: 0.4rem 0.55rem;
        margin: 0.22rem 0 0.55rem;
    }
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 5px;
        margin: 0.7rem 0 0.85rem;
    }
    .metric-item {
        min-width: 0;
        padding: 0.55rem 0.8rem 0.6rem;
        border-right: 1px solid var(--border);
    }
    .metric-item:last-child { border-right: 0; }
    .metric-label {
        color: var(--muted);
        display: block;
        font-size: 0.68rem;
        line-height: 1.2;
        margin-bottom: 0.16rem;
    }
    .metric-value {
        color: var(--ink);
        display: block;
        font-size: 1rem;
        font-weight: 650;
        line-height: 1.2;
        white-space: nowrap;
    }
    .dataset-meta {
        display: flex;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 0.3rem 1.3rem;
        border-bottom: 1px solid var(--border);
        padding: 0.25rem 0 0.55rem;
        margin: 0.1rem 0 0.4rem;
    }
    .dataset-meta-item { color: var(--muted); font-size: 0.72rem; }
    .dataset-meta-item strong { color: var(--ink); font-weight: 650; margin-left: 0.22rem; }
    .run-kicker {
        color: var(--muted);
        font-size: 0.72rem;
        margin-top: 0.25rem;
    }
    .status-line {
        color: var(--muted);
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.72rem;
        margin: 0.45rem 0 0.2rem;
    }
    .verdict {
        border-left: 3px solid var(--green);
        background: #eef8f0;
        color: #166534;
        font-size: 0.82rem;
        padding: 0.45rem 0.6rem;
        margin: 0.65rem 0;
    }
    .verdict.error {
        border-left-color: var(--red);
        background: #fff1f0;
        color: #9f1d16;
    }
    .inspect-summary {
        display: flex;
        align-items: end;
        gap: 1.2rem;
        border-bottom: 1px solid var(--border);
        padding: 0.1rem 0 0.55rem;
        margin-bottom: 0.55rem;
    }
    .inspect-summary-item { color: var(--muted); font-size: 0.7rem; }
    .inspect-summary-item strong { color: var(--ink); display: block; font-size: 1rem; line-height: 1.1; margin-top: 0.1rem; }
    .inspect-summary-item.primary strong { color: var(--blue); }
    .small-note {
        color: var(--muted);
        font-size: 0.72rem;
        line-height: 1.45;
    }
    div[data-testid="stTabs"] { margin-top: 0.1rem; }
    div[data-testid="stTabs"] [data-testid="stTab"][role="tab"] {
        color: var(--muted);
        font-size: 0.8rem;
        font-weight: 550;
        padding: 0.42rem 0.85rem;
    }
    div[data-testid="stTabs"] [data-testid="stTab"][role="tab"][aria-selected="true"] {
        color: var(--blue) !important;
        font-weight: 700 !important;
    }
    div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
        background: var(--blue) !important;
        height: 2px;
    }
    div[data-testid="stButton"] > button {
        min-height: 2.1rem;
        border: 1px solid var(--border-strong) !important;
        border-radius: 4px !important;
        background: var(--surface) !important;
        color: var(--ink) !important;
        font-size: 0.8rem !important;
        font-weight: 650 !important;
        box-shadow: none !important;
    }
    div[data-testid="stButton"] > button:hover {
        border-color: #8ea0af !important;
        background: #ffffff !important;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: var(--blue) !important;
        border-color: var(--blue) !important;
        color: white !important;
    }
    div[data-testid="stProgress"] > div > div > div {
        background: var(--blue) !important;
    }
    input[type="range"] { accent-color: var(--blue) !important; }
    input[type="range"]::-webkit-slider-thumb { background: var(--blue) !important; }
    input[type="range"]::-webkit-slider-runnable-track { accent-color: var(--blue) !important; }
    div[data-testid="stSlider"] [data-rac][style*="position: absolute"] {
        background: var(--blue) !important;
    }
    div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
        color: var(--blue) !important;
        border-color: var(--blue) !important;
    }
    input[data-testid="stTextInputField"],
    input[data-testid="stNumberInputField"],
    input[role="combobox"] {
        background: #ffffff !important;
        border-color: var(--border-strong) !important;
        border-radius: 4px !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        font-size: 0.8rem !important;
    }
    div[data-testid="stSelectbox"] [role="group"] { background: #ffffff !important; border: 1px solid var(--border-strong); border-radius: 4px; }
    div[data-testid="stSelectbox"] input[role="combobox"] { border: 0 !important; }
    label[data-testid="stWidgetLabel"] p {
        color: #536270 !important;
        font-size: 0.72rem !important;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 4px;
    }
    div[data-testid="stImage"] img {
        border: 1px solid var(--border-strong);
        border-radius: 4px;
        background: #f5f7f8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_mnist(data_dir: str = "data"):
    return load_mnist(data_dir)


@st.cache_data(show_spinner=False)
def cached_checkpoint_results(checkpoint: str, modified_time: float, X_test: np.ndarray, y_test: np.ndarray):
    model = NeuralNetwork.load_from_file(checkpoint)
    probabilities = model.predict_proba(X_test)
    predictions = np.argmax(probabilities, axis=1)
    return (
        probabilities,
        predictions,
        accuracy(y_test, predictions),
        confusion_matrix(y_test, predictions),
        model._metadata(),
    )


def parse_layers(value: str) -> list[int]:
    layers = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not layers or any(size <= 0 for size in layers):
        raise ValueError("Enter one or more positive hidden-layer sizes, for example 256,128.")
    return layers


def arch_text(hidden_layers: list[int]) -> str:
    return " → ".join(str(size) for size in [784, *hidden_layers, 10])


def metric_strip(items: list[tuple[str, str]]) -> None:
    html = '<div class="metric-strip">'
    for label, value in items:
        html += f'<div class="metric-item"><span class="metric-label">{label}</span><span class="metric-value">{value}</span></div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def dataset_metadata(items: list[tuple[str, str]]) -> None:
    html = '<div class="dataset-meta">'
    for label, value in items:
        html += f'<span class="dataset-meta-item">{label}<strong>{value}</strong></span>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def choose_prediction_indices(y_true: np.ndarray, predictions: np.ndarray, n: int = 12) -> np.ndarray:
    errors = np.flatnonzero(predictions != y_true)
    correct = np.flatnonzero(predictions == y_true)
    selected = np.concatenate([errors[: max(1, n // 3)], correct])
    if len(selected) < n:
        selected = np.concatenate([selected, errors[len(errors[: max(1, n // 3)]):]])
    return selected[:n]


def render_error_table(y_true: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> None:
    error_indices = np.flatnonzero(predictions != y_true)
    if len(error_indices) == 0:
        st.caption("No misclassified samples in the evaluated split.")
        return
    rows = [
        {
            "index": int(index),
            "true": int(y_true[index]),
            "pred": int(predictions[index]),
            "confidence": f"{probabilities[index].max() * 100:.1f}%",
        }
        for index in error_indices[:8]
    ]
    st.caption(f"{len(error_indices):,} misclassified samples · first eight shown")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=220)


def render_diagnostics(y_test: np.ndarray, probabilities: np.ndarray, predictions: np.ndarray, cm: np.ndarray, sample_count: int = 12) -> None:
    sample_indices = choose_prediction_indices(y_test, predictions, n=sample_count)
    left, right = st.columns([1.05, 1], gap="medium")
    with left:
        st.markdown('<div class="section-label">Confusion Matrix</div>', unsafe_allow_html=True)
        st.pyplot(plot_confusion_matrix(cm), width="stretch")
    with right:
        st.markdown('<div class="section-label">Representative predictions</div>', unsafe_allow_html=True)
        st.pyplot(
            plot_sample_predictions(
                X_test[sample_indices],
                y_test[sample_indices],
                predictions[sample_indices],
                probabilities[sample_indices],
                n=len(sample_indices),
            ),
            width="stretch",
        )
    st.markdown('<div class="section-label">Error inspection</div>', unsafe_allow_html=True)
    render_error_table(y_test, predictions, probabilities)


def result_metadata(result: dict) -> dict:
    if result.get("metadata"):
        return result["metadata"]
    return result["model"]._metadata()


st.markdown(
    """
    <div class="topbar">
        <div>
            <div class="brand-title">Neural Network from Scratch</div>
            <div class="brand-subtitle">NumPy neural network training and diagnostics</div>
        </div>
        <div class="dataset-note">MNIST · 28 × 28 grayscale classification</div>
    </div>
    """,
    unsafe_allow_html=True,
)

header_left, header_right = st.columns([5, 1.4], gap="medium")
with header_left:
    st.markdown('<div class="small-note">Dataset and split context</div>', unsafe_allow_html=True)
with header_right:
    data_dir = st.text_input("Dataset path", "data", label_visibility="collapsed")

try:
    with st.spinner("Loading dataset"):
        X_train, y_train, X_val, y_val, X_test, y_test = cached_mnist(data_dir)
except Exception as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()

dataset_metadata([
    ("train", f"{len(X_train):,}"),
    ("validation", f"{len(X_val):,}"),
    ("test", f"{len(X_test):,}"),
    ("input", f"{X_train.shape[1]} features"),
    ("classes", str(len(np.unique(y_test)))),
])

if "_last_result" not in st.session_state:
    default_checkpoint = Path("results/checkpoints/best_model.npz")
    history_path = Path("results/history.csv")
    if default_checkpoint.exists() and history_path.exists():
        try:
            saved_history = pd.read_csv(history_path).to_dict(orient="list")
            saved_values = cached_checkpoint_results(
                str(default_checkpoint),
                default_checkpoint.stat().st_mtime,
                X_test,
                y_test,
            )
            st.session_state["_last_result"] = {
                "model": NeuralNetwork.load_from_file(str(default_checkpoint)),
                "history": saved_history,
                "test_acc": saved_values[2],
                "cm": saved_values[3],
                "probabilities": saved_values[0],
                "predictions": saved_values[1],
                "elapsed": float(np.sum(saved_history.get("epoch_seconds", [0]))),
                "checkpoint": str(default_checkpoint),
                "metadata": saved_values[4],
                "source": "last saved run",
            }
        except Exception:
            pass


tab_train, tab_eval, tab_inspect, tab_about = st.tabs(["Train", "Evaluate", "Inspect", "About"])


with tab_train:
    st.markdown(
        '<div class="page-intro"><div><p class="page-title">Training console</p><p class="page-caption">Configure a run, watch validation progress, then inspect the saved result.</p></div></div>',
        unsafe_allow_html=True,
    )

    model_col, schedule_col, regularization_col, run_col = st.columns([1.55, 1.25, 1.25, 0.85], gap="medium")
    with model_col:
        st.markdown('<div class="section-label">Architecture</div>', unsafe_allow_html=True)
        layers_text = st.text_input("Hidden layers", "256,128", help="Comma-separated sizes, for example 256,128")
        try:
            hidden_layers = parse_layers(layers_text)
            st.markdown(f'<div class="arch-line">{arch_text(hidden_layers)}</div>', unsafe_allow_html=True)
        except ValueError:
            hidden_layers = []
            st.markdown('<div class="arch-line">invalid architecture</div>', unsafe_allow_html=True)
        activation = st.selectbox("Activation", sorted(ACTIVATIONS), index=sorted(ACTIVATIONS).index("relu"))
        optimizer = st.selectbox("Optimizer", ["adam", "momentum", "sgd"])
    with schedule_col:
        st.markdown('<div class="section-label">Schedule</div>', unsafe_allow_html=True)
        epochs = st.slider("Epochs", 1, 40, 10)
        batch_size = st.select_slider("Batch size", [32, 64, 128, 256, 512], value=128)
        lr = st.number_input("Learning rate", min_value=0.00001, max_value=1.0, value=0.001, step=0.0005, format="%.5f")
        lr_decay = st.number_input("Decay", min_value=0.0, max_value=1.0, value=0.0, step=0.01, format="%.3f")
    with regularization_col:
        st.markdown('<div class="section-label">Regularization</div>', unsafe_allow_html=True)
        dropout = st.slider("Dropout", 0.0, 0.8, 0.0, step=0.05)
        l2 = st.number_input("L2", min_value=0.0, max_value=1.0, value=0.0, step=0.0005, format="%.5f")
        early_stop = st.slider("Early stopping patience", 0, 15, 5)
    with run_col:
        st.markdown('<div class="section-label">Run</div>', unsafe_allow_html=True)
        with st.expander("Details", expanded=False):
            seed = st.number_input("Random seed", min_value=0, value=42, step=1)
            eval_train_subset = st.number_input(
                "Train-metric subset", min_value=1000, max_value=len(X_train), value=min(10000, len(X_train)), step=1000,
            )
            checkpoint = st.text_input("Checkpoint", "results/checkpoints/best_model.npz")
        run_training = st.button("Run training", type="primary", width="stretch")
    if run_training:
        if not hidden_layers:
            st.error("Enter one or more positive hidden-layer sizes, for example 256,128.")
            st.stop()

        progress = st.progress(0)
        status = st.empty()
        live_table = st.empty()
        rows: list[dict] = []
        start = time.perf_counter()

        def update(row: dict) -> None:
            rows.append(row)
            progress.progress(min(1.0, row["epoch"] / epochs))
            status.markdown(
                f'<div class="status-line">epoch {int(row["epoch"]):02d}/{epochs:02d} · validation {row["val_acc"]:.2f}% · lr {row["lr"]:.5f}</div>',
                unsafe_allow_html=True,
            )
            live_table.dataframe(
                pd.DataFrame(rows).tail(5)[["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"]],
                width="stretch",
                hide_index=True,
            )

        with st.spinner("Training network"):
            model, history, test_acc, cm = train_network(
                X_train, y_train, X_val, y_val, X_test, y_test,
                layers=hidden_layers,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                hidden_activation=activation,
                dropout_rate=dropout,
                lambda_l2=l2,
                early_stop_patience=early_stop,
                save_path=checkpoint,
                seed=int(seed),
                optimizer=optimizer,
                lr_decay=lr_decay,
                eval_train_subset=int(eval_train_subset),
                progress_callback=update,
                plot_outputs=False,
            )

        elapsed = time.perf_counter() - start
        probabilities = model.predict_proba(X_test)
        predictions = np.argmax(probabilities, axis=1)
        progress.empty()
        status.empty()
        live_table.empty()
        st.session_state["_last_result"] = {
            "model": model,
            "history": history,
            "test_acc": test_acc,
            "cm": cm,
            "probabilities": probabilities,
            "predictions": predictions,
            "elapsed": elapsed,
            "checkpoint": checkpoint,
            "metadata": model._metadata(),
            "source": "current run",
        }

    result = st.session_state.get("_last_result")
    if result:
        metadata = result_metadata(result)
        history = result["history"]
        best_val = max(history["val_acc"])
        epochs_done = len(history["epoch"])
        metric_strip([
            ("test accuracy", f'{result["test_acc"]:.2f}%'),
            ("best validation", f"{best_val:.2f}%"),
            ("final train", f'{history["train_acc"][-1]:.2f}%'),
            ("epochs", str(epochs_done)),
            ("duration", f'{result["elapsed"]:.1f}s'),
        ])
        st.markdown(
            f'<div class="run-kicker">{result.get("source", "saved run")} · {" → ".join(map(str, metadata["layer_sizes"]))} · {metadata["hidden_activation"]} · {Path(result["checkpoint"]).name}</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-label">Learning curves</div>', unsafe_allow_html=True)
        st.pyplot(plot_training_history(history), width="stretch")
        render_diagnostics(y_test, result["probabilities"], result["predictions"], result["cm"])
    else:
        st.info("Configure the model above and run an experiment to populate the diagnostics view.")


with tab_eval:
    st.markdown(
        '<div class="page-intro"><div><p class="page-title">Checkpoint evaluation</p><p class="page-caption">Validate a saved model against the held-out MNIST test split.</p></div></div>',
        unsafe_allow_html=True,
    )
    eval_left, eval_mid, eval_right = st.columns([3.2, 1, 0.9], gap="medium")
    with eval_left:
        eval_checkpoint = st.text_input("Checkpoint path", "results/checkpoints/best_model.npz", key="eval_checkpoint")
    with eval_mid:
        eval_samples = st.number_input("Prediction samples", min_value=4, max_value=32, value=12, step=4, key="eval_samples")
    with eval_right:
        st.markdown('<div style="height: 1.55rem"></div>', unsafe_allow_html=True)
        run_eval = st.button("Evaluate", key="run_eval", type="primary", width="stretch")

    if run_eval:
        path = Path(eval_checkpoint)
        if not path.exists():
            st.error("Checkpoint not found. Train a model first or enter a valid path.")
        else:
            try:
                values = cached_checkpoint_results(str(path), path.stat().st_mtime, X_test, y_test)
                st.session_state["_eval_result"] = {
                    "probabilities": values[0],
                    "predictions": values[1],
                    "test_acc": values[2],
                    "cm": values[3],
                    "metadata": values[4],
                    "checkpoint": str(path),
                }
            except Exception as exc:
                st.error(f"Checkpoint could not be evaluated: {exc}")

    eval_result = st.session_state.get("_eval_result")
    if eval_result:
        metadata = eval_result["metadata"]
        metric_strip([
            ("test accuracy", f'{eval_result["test_acc"]:.2f}%'),
            ("test samples", f"{len(X_test):,}"),
            ("architecture", " → ".join(map(str, metadata["layer_sizes"]))),
            ("activation", metadata["hidden_activation"]),
            ("checkpoint", Path(eval_result["checkpoint"]).name),
        ])
        st.markdown('<div class="section-label">Validation diagnostics</div>', unsafe_allow_html=True)
        render_diagnostics(y_test, eval_result["probabilities"], eval_result["predictions"], eval_result["cm"], sample_count=int(eval_samples))
    else:
        st.info("Choose a checkpoint and run evaluation to inspect test-set behavior.")


with tab_inspect:
    st.markdown(
        '<div class="page-intro"><div><p class="page-title">Single-image inspection</p><p class="page-caption">Inspect one test sample, its predicted class, and the highest-probability classes.</p></div></div>',
        unsafe_allow_html=True,
    )
    inspect_left, inspect_mid, inspect_right = st.columns([3.2, 1, 0.9], gap="medium")
    with inspect_left:
        inspect_checkpoint = st.text_input("Checkpoint path", "results/checkpoints/best_model.npz", key="inspect_checkpoint")
    with inspect_mid:
        image_index = st.number_input("Image index", min_value=0, max_value=len(X_test) - 1, value=0, step=1, key="image_index")
    with inspect_right:
        st.markdown('<div style="height: 1.55rem"></div>', unsafe_allow_html=True)
        run_inspect = st.button("Inspect", key="run_inspect", type="primary")

    if run_inspect:
        path = Path(inspect_checkpoint)
        if not path.exists():
            st.error("Checkpoint not found. Train a model first or enter a valid path.")
        else:
            try:
                model = NeuralNetwork.load_from_file(str(path))
                index = int(image_index)
                probabilities = model.predict_proba(X_test[index:index + 1])[0]
                predicted = int(np.argmax(probabilities))
                st.session_state["_inspect_result"] = {
                    "index": index,
                    "probabilities": probabilities,
                    "predicted": predicted,
                    "true": int(y_test[index]),
                    "checkpoint": str(path),
                }
            except Exception as exc:
                st.error(f"Sample could not be inspected: {exc}")

    inspect_result = st.session_state.get("_inspect_result")
    if inspect_result:
        index = inspect_result["index"]
        predicted = inspect_result["predicted"]
        true_label = inspect_result["true"]
        correct = predicted == true_label
        image_col, detail_col = st.columns([0.8, 2.8], gap="medium")
        with image_col:
            st.image(X_test[index].reshape(28, 28), caption=f"test index {index}", width=150, clamp=True)
        with detail_col:
            verdict_class = "" if correct else " error"
            verdict_label = "correct classification" if correct else "misclassified sample"
            st.markdown(
                f'<div class="inspect-summary">'
                f'<span class="inspect-summary-item">true<strong>{true_label}</strong></span>'
                f'<span class="inspect-summary-item primary">predicted<strong>{predicted}</strong></span>'
                f'<span class="inspect-summary-item">confidence<strong>{inspect_result["probabilities"].max() * 100:.1f}%</strong></span>'
                f'</div>'
                f'<div class="verdict{verdict_class}">{verdict_label}</div>',
                unsafe_allow_html=True,
            )
        st.pyplot(plot_confidence_distribution(inspect_result["probabilities"], true_label, predicted), width="stretch")
    else:
        st.info("Choose a checkpoint and sample index to inspect a prediction.")


with tab_about:
    st.markdown(
        '<div class="page-intro"><div><p class="page-title">About the implementation</p><p class="page-caption">A small, inspectable feed-forward classifier built without a machine-learning framework.</p></div></div>',
        unsafe_allow_html=True,
    )
    about_left, about_right = st.columns([1.25, 1], gap="large")
    with about_left:
        st.markdown(
            """
            <div class="result-panel">
            <div class="section-label">Network</div>
            <p class="small-note">Dense layers, configurable hidden activation, softmax output, and categorical cross-entropy loss are implemented in NumPy.</p>
            <div class="section-label">Training</div>
            <p class="small-note">Runs support SGD, momentum, Adam, inverse learning-rate decay, dropout, L2 regularization, early stopping, and compressed checkpoints.</p>
            <div class="section-label">Diagnostics</div>
            <p class="small-note">The interface exposes loss and accuracy curves, test-set confusion matrices, representative predictions, misclassified cases, and per-image class confidence.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with about_right:
        st.markdown(
            """
            <div class="result-panel">
            <div class="section-label">Stack</div>
            <p class="small-note">Python · NumPy · Matplotlib · Streamlit</p>
            <div class="section-label">Entry points</div>
            <p class="small-note"><code>python cli.py train</code><br><code>python cli.py evaluate --checkpoint ...</code><br><code>python cli.py gradient-check</code><br><code>streamlit run streamlit_app.py</code></p>
            <div class="section-label">Data flow</div>
            <p class="small-note">MNIST is flattened and normalized to 784 input features, split into train, validation, and test sets, then evaluated with class probabilities.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-label" style="margin-top: 1rem;">Backpropagation Verification</div>', unsafe_allow_html=True)

    @st.cache_data(show_spinner=False)
    def _cached_verification_report() -> dict:
        model = build_verification_network([4, 5, 3], hidden_activation="relu", seed=42, dtype=np.float64)
        X, y = build_verification_dataset([4, 5, 3], batch_size=6, seed=42, dtype=np.float64)
        ensure_differentiable_inputs(model, X)
        summary = gradient_check(model, X, y, epsilon=1e-7, rtol=1e-5, atol=1e-7, seed=42)
        return summary.to_dict()

    report = _cached_verification_report()
    arch_str = " → ".join(map(str, report["layer_sizes"]))
    st.markdown(
        f'<div class="status-line" style="margin-bottom: 0.5rem;">'
        f'Numerical check vs central finite differences · {arch_str} · '
        f'activation={report["hidden_activation"]} · ε={report["epsilon"]:.1e} · '
        f'rtol={report["rtol"]:.1e} · {report["dtype"]}'
        f'</div>',
        unsafe_allow_html=True,
    )
    metric_strip([
        ("status", "PASS" if report["passed"] else "FAIL"),
        ("checked", f'{report["total_checked"]} params'),
        ("max rel error", f'{report["max_rel_error"]:.2e}'),
        ("median rel error", f'{report["median_rel_error"]:.2e}'),
        ("max abs diff", f'{report["max_abs_diff"]:.2e}'),
    ])
    df_tensors = pd.DataFrame([
        {
            "Layer": t["layer"],
            "Parameter": t["parameter"],
            "Checked": t["checked"],
            "Max Rel Error": f'{t["max_rel_error"]:.2e}',
            "Median Rel Error": f'{t["median_rel_error"]:.2e}',
            "Status": "PASS" if t["passed"] else "FAIL",
        }
        for t in report["tensors"]
    ])
    st.dataframe(df_tensors, hide_index=True, width="stretch")
