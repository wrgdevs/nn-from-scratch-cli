# Neural Network From Scratch

A complete deep learning framework built entirely in NumPy featuring backpropagation, multiple optimizers, experiment tracking, visualization tools, and an interactive Streamlit dashboard.

![Dashboard](assets/dashboard.png)

## Features

* Built a fully modular neural network framework from scratch using pure NumPy
* Implemented forward and backward propagation without external ML libraries
* Supports customizable network architectures through a command-line interface
* Includes SGD, Momentum, and Adam optimizers
* Automatic MNIST download, preprocessing, training, and evaluation pipeline
* Interactive Streamlit dashboard for model training and visualization
* Model checkpointing and experiment tracking
* Hyperparameter comparison tools for activations, learning rates, and optimizers
* Training history export and visualization generation
* Sample prediction visualization and confusion matrix generation

## Architecture

```text
Input (784)
     ↓
Dense Layer
     ↓
Activation
     ↓
Dense Layer
     ↓
Activation
     ↓
Output Layer (10)
```

## Dashboard

The project includes a complete Streamlit dashboard for training, evaluating, and visualizing neural networks.

![Dashboard](assets/dashboard.png)

## Training Results

Training automatically generates performance visualizations including loss and accuracy curves.

![Training Curves](assets/training_curves.png)

## Evaluation & Confusion Matrix

Evaluate trained models and visualize classification performance through confusion matrices.

![Confusion Matrix](assets/matrix.png)

## Installation

```bash
git clone https://github.com/wrgdevs/nn-from-scratch-cli.git
cd nn-from-scratch-cli

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

### Train a Model

```bash
python cli.py train
```

### Run Experiments

```bash
python cli.py experiment
```

### Launch Dashboard

```bash
streamlit run streamlit_app.py
```

## Tech Stack

* Python
* NumPy
* Matplotlib
* Streamlit

## Project Highlights

* Neural network implementation from first principles
* Backpropagation and gradient descent implementation
* Multiple optimizer support
* Experiment tracking and benchmarking
* Interactive visualization dashboard
* Software engineering best practices and modular architecture

## Future Improvements

* Convolutional Neural Networks (CNNs)
* Additional datasets (Fashion-MNIST, CIFAR-10)
* Batch normalization
* Dropout regularization
* GPU acceleration support

## License

MIT License