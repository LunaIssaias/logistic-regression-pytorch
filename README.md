# Logistic Regression — PyTorch API vs Manual Gradient Descent

A side-by-side implementation of binary logistic regression using two approaches: PyTorch's high-level API and a fully manual gradient descent with analytically derived gradients.

## Implementations

### 1. PyTorch API
- Uses `nn.Linear` + `nn.Sigmoid` inside a custom `nn.Module`
- Trained with `BCELoss` and `AdamW` optimizer
- Automatic backpropagation via `loss.backward()`

### 2. Manual Gradient Descent
- Same model architecture
- Loss computed with a custom binary cross-entropy function
- Gradients computed analytically from the BCE derivation:
  ```
  ∇L(θ) = (h(θᵀx) - y) · x
  ```
- Parameters updated manually each iteration — no autograd

## Dataset

Two 2D Gaussian blobs (300 samples) used as a binary classification benchmark.

## Outputs

- `gaussian_data.png` — raw dataset scatter plot
- `training_loss.png` — loss curves for both methods
- `decision_boundaries.png` — learned boundaries side by side

## Usage

```bash
pip install -r requirements.txt
python logistic_regression.py
```

## Tech Stack

- Python
- PyTorch
- NumPy
- Matplotlib
