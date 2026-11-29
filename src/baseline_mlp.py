"""
AXEE Module 1 (Part B): Baseline Deep Multi-Layer Perceptron (MLP) Classifier.
Implements FR-1.3 and FR-1.4 (Quality Gate Task F1 >= 0.90, frozen weights, locked seed=42).
"""
from typing import Dict, Any
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


class ThreatMLP(nn.Module):
    """Three-hidden-layer MLP: Input -> 128 (ReLU) -> 64 (ReLU) -> 32 (ReLU) -> Softmax(2)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_and_freeze_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    lr: float = 0.001,
    seed: int = 42,
) -> Dict[str, Any]:
    """Trains MLP baseline, freezes weights upon convergence, and enforces F1 >= 0.90 gate."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ThreatMLP(input_dim=X_train.shape[1])
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_tr_t)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        optimizer.step()

    # Freeze all layer weights and biases (FR-1.4)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    with torch.no_grad():
        val_logits = model(torch.tensor(X_val, dtype=torch.float32))
        val_probs = torch.softmax(val_logits, dim=1)[:, 1].numpy()
        val_preds = (val_probs >= 0.5).astype(int)

    acc = accuracy_score(y_val, val_preds)
    prec = precision_score(y_val, val_preds, zero_division=0)
    rec = recall_score(y_val, val_preds, zero_division=0)
    f1 = f1_score(y_val, val_preds, zero_division=0)
    cm = confusion_matrix(y_val, val_preds)

    return {
        "model": model,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "confusion_matrix": cm,
        "quality_gate_met": bool(f1 >= 0.90),
    }
