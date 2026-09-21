# Neural Network from Scratch

A configurable fully connected MNIST classifier implemented in NumPy, with command-line training, checkpoint evaluation, a Streamlit interface, and finite-difference gradient checks.

## Features

- Dense layers with He or Xavier initialization and configurable hidden-layer sizes.
- ReLU, LeakyReLU, Sigmoid, and Tanh hidden activations with a Softmax output layer.
- Categorical cross-entropy loss and mini-batch backpropagation implemented without a machine-learning framework.
- SGD, momentum, and Adam optimizers.
- Dropout, L2 regularization, inverse learning-rate decay, early stopping, deterministic seeds, and best-validation checkpointing.
- Compressed `.npz` checkpoints containing model metadata, weights, optimizer state, and training-step state.
- CLI workflows for training, checkpoint evaluation, and comparisons across activations, learning rates, or optimizers.
- Streamlit views for training, checkpoint evaluation, single-image inspection, learning curves, confusion matrices, prediction grids, error tables, and class probabilities.
- Central finite-difference checks for weights and biases, including activation paths, L2 regularization, deterministic sampling, and state restoration.

## How It Works

MNIST images are loaded from `data/mnist.npz` or downloaded automatically, flattened to 784 features, and normalized to `[0, 1]`. The loader uses 50,000 training samples, 10,000 validation samples, and the original 10,000 test samples.

The default network is `784 → 256 → 128 → 10`. Training evaluates validation accuracy after each epoch and saves the checkpoint whenever validation accuracy improves. Training metrics are written to `results/history.csv`; plots and experiment summaries are written under `results/`.

Gradient checks use small deterministic networks rather than the full MNIST model. Central finite differences are compared with analytical gradients, and the model parameters and mutable state are restored after the check.

## Running Locally

```bash
git clone https://github.com/wrgdevs/nn-from-scratch-cli
cd nn-from-scratch-cli

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Train a model and save diagnostic plots:

```bash
python cli.py train --plot
```

Run the other CLI workflows:

```bash
# Compare activation functions, learning rates, or optimizers
python cli.py experiment --experiment-type activation
python cli.py experiment --experiment-type lr --rates 0.01 0.001 0.0001
python cli.py experiment --experiment-type optimizer

# Evaluate a saved checkpoint
python cli.py evaluate --checkpoint results/checkpoints/best_model.npz

# Check analytical gradients against central finite differences
python cli.py gradient-check

# Launch the Streamlit interface
streamlit run streamlit_app.py
```

The installed console entry point is also available as `nn-scratch` after installing the package with `pip install .`.

## Testing

```bash
python -m pytest -q
python tests/smoke_test.py
```

The test suite covers gradient correctness across activations, softmax cross-entropy, L2 regularization, deterministic sampling, state restoration, failure detection, and float32 tolerance handling. The smoke test trains a small network on XOR without downloading MNIST.

## Outputs

- `results/checkpoints/best_model.npz` — saved model parameters and metadata.
- `results/history.csv` — per-epoch loss, accuracy, learning rate, and elapsed time.
- `results/plots/` — training-history, confusion-matrix, and sample-prediction plots.
- `results/experiments/summary.csv` — metrics from CLI comparison runs.

## Screenshots

The repository includes example plots in [`assets/`](C:/Projects/nn-from-scratch-cli/assets). The Streamlit interface is the primary way to view a complete training run and inspect individual predictions.

## Limitations

- The implementation currently targets MNIST and fully connected networks; it does not include convolutional layers, GPU execution, or additional datasets.
- This is a local CLI and Streamlit application. It does not provide a backend API, database, hosted service, or deployment configuration.
- Finite-difference checks are intended for small verification networks and do not replace empirical evaluation on MNIST.

## Tech Stack

Python · NumPy · Matplotlib · pandas · Streamlit · pytest

## License

MIT License
