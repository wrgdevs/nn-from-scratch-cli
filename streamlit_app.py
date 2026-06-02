"""Streamlit dashboard for interactive training, evaluation, and model inspection."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from data.mnist import load_mnist
from src.metrics import accuracy, confusion_matrix, plot_confusion_matrix
from src.model import ACTIVATIONS, NeuralNetwork
from src.train import train_network
from src.utils import plot_sample_predictions, plot_training_history

st.set_page_config(page_title="nn-from-scratch", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
    .metric-card {
        padding: 1rem;
        border-radius: 1rem;
        border: 1px solid rgba(128,128,128,.25);
        background: rgba(128,128,128,.06);
    }
    .small-muted { color: #777; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 Neural Network from Scratch")
st.caption("Pure NumPy backpropagation, MNIST training, checkpoints, experiments, and visual diagnostics.")


@st.cache_data(show_spinner=False)
def cached_mnist(data_dir: str = "data"):
    return load_mnist(data_dir)


with st.sidebar:
    st.header("Dataset")
    data_dir = st.text_input("Data directory", "data")
    st.caption("MNIST downloads automatically on first run.")
    with st.spinner("Loading MNIST..."):
        X_train, y_train, X_val, y_val, X_test, y_test = cached_mnist(data_dir)
    st.success("MNIST loaded")
    st.write(f"Train: {len(X_train):,}")
    st.write(f"Validation: {len(X_val):,}")
    st.write(f"Test: {len(X_test):,}")


tab_train, tab_eval, tab_playground, tab_about = st.tabs(["🚀 Train", "📈 Evaluate", "🔎 Playground", "ℹ️ About"])

with tab_train:
    st.subheader("Train a new model")
    col1, col2, col3 = st.columns(3)
    with col1:
        layers_text = st.text_input("Hidden layers", "256,128")
        activation = st.selectbox("Activation", sorted(ACTIVATIONS), index=sorted(ACTIVATIONS).index("relu"))
        optimizer = st.selectbox("Optimizer", ["adam", "momentum", "sgd"], index=0)
    with col2:
        epochs = st.slider("Epochs", 1, 40, 10)
        batch_size = st.select_slider("Batch size", [32, 64, 128, 256, 512], value=128)
        lr = st.number_input("Learning rate", min_value=0.00001, max_value=1.0, value=0.001, step=0.0005, format="%.5f")
    with col3:
        dropout = st.slider("Dropout", 0.0, 0.8, 0.0, step=0.05)
        l2 = st.number_input("L2 regularization", min_value=0.0, max_value=1.0, value=0.0, step=0.0005, format="%.5f")
        lr_decay = st.number_input("LR decay", min_value=0.0, max_value=1.0, value=0.0, step=0.01, format="%.3f")
        early_stop = st.slider("Early-stop patience", 0, 15, 5)

    advanced = st.expander("Advanced options")
    with advanced:
        seed = st.number_input("Random seed", min_value=0, value=42, step=1)
        eval_train_subset = st.number_input("Train-metric subset size", min_value=1000, max_value=len(X_train), value=10000, step=1000)
        checkpoint = st.text_input("Checkpoint output", "results/checkpoints/best_model.npz")

    if st.button("Train model", type="primary", use_container_width=True):
        try:
            layers = [int(x.strip()) for x in layers_text.split(",") if x.strip()]
            if not layers:
                st.error("Enter at least one hidden layer, e.g. 256,128")
                st.stop()
        except ValueError:
            st.error("Hidden layers must be comma-separated integers, e.g. 256,128")
            st.stop()

        progress = st.progress(0)
        status = st.empty()
        live_table = st.empty()
        rows: list[dict] = []
        start = time.perf_counter()

        def update(row: dict) -> None:
            rows.append(row)
            progress.progress(min(1.0, row["epoch"] / epochs))
            status.info(f"Epoch {int(row['epoch'])}/{epochs} • val accuracy {row['val_acc']:.2f}% • lr {row['lr']:.5f}")
            live_table.dataframe(pd.DataFrame(rows).tail(6), use_container_width=True, hide_index=True)

        with st.spinner("Training in NumPy..."):
            model, history, test_acc, cm = train_network(
                X_train,
                y_train,
                X_val,
                y_val,
                X_test,
                y_test,
                layers=layers,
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
            )
        elapsed = time.perf_counter() - start
        progress.progress(1.0)
        st.success(f"Finished in {elapsed:.1f}s. Test accuracy: {test_acc:.2f}%")

        m1, m2, m3 = st.columns(3)
        m1.metric("Test accuracy", f"{test_acc:.2f}%")
        m2.metric("Best validation", f"{max(history['val_acc']):.2f}%")
        m3.metric("Epochs completed", len(history["epoch"]))

        fig_history = plot_training_history(history)
        st.pyplot(fig_history, use_container_width=True)
        fig_cm = plot_confusion_matrix(cm)
        st.pyplot(fig_cm, use_container_width=True)
        probs = model.predict_proba(X_test[:16])
        preds = np.argmax(probs, axis=1)
        st.pyplot(plot_sample_predictions(X_test[:16], y_test[:16], preds, probs, n=16), use_container_width=True)

with tab_eval:
    st.subheader("Evaluate a saved checkpoint")
    checkpoint = st.text_input("Checkpoint path", "results/checkpoints/best_model.npz", key="eval_checkpoint")
    samples = st.slider("Sample predictions", 4, 32, 16, step=4)
    if st.button("Evaluate checkpoint", use_container_width=True):
        if not Path(checkpoint).exists():
            st.error("Checkpoint not found. Train a model first or enter a valid checkpoint path.")
            st.stop()
        model = NeuralNetwork.load_from_file(checkpoint)
        probs = model.predict_proba(X_test)
        preds = np.argmax(probs, axis=1)
        acc = accuracy(y_test, preds)
        cm = confusion_matrix(y_test, preds)
        st.metric("Test accuracy", f"{acc:.2f}%")
        st.pyplot(plot_confusion_matrix(cm), use_container_width=True)
        st.pyplot(plot_sample_predictions(X_test[:samples], y_test[:samples], preds[:samples], probs[:samples], n=samples), use_container_width=True)

with tab_playground:
    st.subheader("Single-image prediction playground")
    checkpoint = st.text_input("Checkpoint path", "results/checkpoints/best_model.npz", key="play_checkpoint")
    idx = st.number_input("Test image index", min_value=0, max_value=len(X_test) - 1, value=0, step=1)
    if st.button("Predict digit", use_container_width=True):
        if not Path(checkpoint).exists():
            st.error("Checkpoint not found. Train a model first.")
            st.stop()
        model = NeuralNetwork.load_from_file(checkpoint)
        probs = model.predict_proba(X_test[int(idx): int(idx) + 1])[0]
        pred = int(np.argmax(probs))
        c1, c2 = st.columns([1, 2])
        with c1:
            st.image(X_test[int(idx)].reshape(28, 28), caption=f"True label: {int(y_test[int(idx)])}", width=180)
        with c2:
            st.metric("Prediction", pred)
            st.bar_chart(pd.DataFrame({"probability": probs}, index=list(range(10))))

with tab_about:
    st.markdown(
        """
        ### What this project demonstrates
        - Backpropagation and softmax cross-entropy implemented from scratch
        - Modular dense layers, activations, dropout, L2 regularization, and checkpoints
        - Optimizers: SGD, momentum, and Adam
        - CLI experiment tracking with CSV summaries
        - Streamlit dashboard with live training metrics and prediction inspection
        """
    )
