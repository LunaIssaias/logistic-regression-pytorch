"""
Logistic Regression — PyTorch API vs Manual Gradient Descent
Author: Luna Sbahtu

Two implementations of binary logistic regression on 2D Gaussian data:
  1. Using PyTorch's nn.Module + AdamW optimizer
  2. Manual gradient descent with analytically derived gradients
"""

import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)

device = torch.device('cpu')


# ─────────────────────────────────────────────
# Dataset: Two Gaussian blobs
# ─────────────────────────────────────────────
def sample_gaussian(n=300, sep=2.5):
    """Generate two 2D Gaussian blobs for binary classification."""
    n_half = n // 2
    X0 = np.random.randn(n_half, 2) + np.array([-sep / 2, 0])
    X1 = np.random.randn(n_half, 2) + np.array([sep / 2, 0])
    X = np.vstack([X0, X1]).astype(np.float32)
    y = np.array([0] * n_half + [1] * n_half, dtype=np.float32)
    return torch.tensor(X), torch.tensor(y)


def plot_scatter(ax, X, y, title="Data"):
    X_np = X.numpy()
    y_np = y.numpy()
    ax.scatter(X_np[y_np == 0, 0], X_np[y_np == 0, 1], c='royalblue', alpha=0.6, label='Class 0')
    ax.scatter(X_np[y_np == 1, 0], X_np[y_np == 1, 1], c='tomato', alpha=0.6, label='Class 1')
    ax.set_title(title)
    ax.legend()
    return ax


def plot_decision_boundary(ax, model, X, y, title="Decision Boundary"):
    """Overlay a learned decision boundary on scatter plot."""
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)

    with torch.no_grad():
        probs = model(grid).squeeze().numpy()
    zz = probs.reshape(xx.shape)

    ax.contourf(xx, yy, zz, levels=[0, 0.5, 1], alpha=0.2, colors=['royalblue', 'tomato'])
    ax.contour(xx, yy, zz, levels=[0.5], colors='black', linewidths=1.5)
    plot_scatter(ax, X, y, title=title)


# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
class LogisticRegression(nn.Module):
    def __init__(self, input_dim=2):
        super().__init__()
        self.linear = nn.Linear(in_features=input_dim, out_features=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.linear(x))


# ─────────────────────────────────────────────
# Part 1 — PyTorch API Training
# ─────────────────────────────────────────────
def train_pytorch_api(X, y, epochs=2000, lr=1e-2):
    """Train logistic regression using PyTorch's BCELoss + AdamW."""
    model = LogisticRegression().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    criterion = nn.BCELoss()
    y_col = y.view(-1, 1)

    losses = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        y_hat = model(X)
        loss = criterion(y_hat, y_col)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    print(f"[PyTorch API] Final loss: {losses[-1]:.4f}")
    return model, losses


# ─────────────────────────────────────────────
# Part 2 — Manual Gradient Descent
# ─────────────────────────────────────────────
def sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))


def binary_cross_entropy(y_true, y_pred, epsilon=1e-12):
    """
    Binary cross-entropy loss.
    BCE = -mean[ y * log(p) + (1-y) * log(1-p) ]
    """
    y_pred = torch.clamp(y_pred, epsilon, 1 - epsilon)
    loss = -(y_true * torch.log(y_pred) + (1 - y_true) * torch.log(1 - y_pred))
    return loss.mean()


def train_manual_gd(X, y, epochs=2000, lr=1e-2):
    """
    Train logistic regression with manually computed gradients.

    Gradient derivation (BCE w.r.t. theta):
      h(z)  = sigmoid(theta^T x)
      dL/dtheta = (h - y) * x   (averaged over batch)
    """
    model = LogisticRegression().to(device)
    losses = []

    for t in range(epochs):
        y_hat = model(X).squeeze()
        loss = binary_cross_entropy(y.float(), y_hat)
        losses.append(loss.item())

        # Analytical gradient: (h - y) * x
        error = (y_hat - y.float()).unsqueeze(1)           # (N, 1)
        X_aug = torch.cat([torch.ones(X.shape[0], 1), X], dim=1)  # (N, 3) — bias + features

        grad = (error * X_aug).mean(dim=0)                 # (3,)

        with torch.no_grad():
            # theta0 = bias
            model.linear.bias -= lr * grad[0:1]
            # theta1, theta2 = weights
            model.linear.weight -= lr * grad[1:].unsqueeze(0)

    print(f"[Manual GD] Final loss: {losses[-1]:.4f}")
    return model, losses


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # Generate data
    X, y = sample_gaussian(n=300, sep=2.5)

    # Plot raw data
    fig, ax = plt.subplots(figsize=(5, 5))
    plot_scatter(ax, X, y, title="Two Gaussian Blobs")
    plt.tight_layout()
    plt.savefig("gaussian_data.png", dpi=120)
    plt.show()

    # Train both models
    model_api, losses_api = train_pytorch_api(X, y)
    model_manual, losses_manual = train_manual_gd(X, y)

    # Plot training loss curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(losses_api, color='steelblue')
    axes[0].set_title("PyTorch API — Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")

    axes[1].plot(losses_manual, color='darkorange')
    axes[1].set_title("Manual Gradient Descent — Training Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("BCE Loss")

    plt.tight_layout()
    plt.savefig("training_loss.png", dpi=120)
    plt.show()

    # Plot decision boundaries
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_decision_boundary(axes[0], model_api, X, y, title="PyTorch API — Decision Boundary")
    plot_decision_boundary(axes[1], model_manual, X, y, title="Manual GD — Decision Boundary")
    plt.tight_layout()
    plt.savefig("decision_boundaries.png", dpi=120)
    plt.show()

    # Accuracy
    with torch.no_grad():
        acc_api = ((model_api(X).squeeze() >= 0.5).float() == y).float().mean().item()
        acc_manual = ((model_manual(X).squeeze() >= 0.5).float() == y).float().mean().item()

    print(f"\nAccuracy — PyTorch API:  {acc_api:.2%}")
    print(f"Accuracy — Manual GD:    {acc_manual:.2%}")
