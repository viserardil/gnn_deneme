"""
utils/utilities.py  –  Training utilities.

Trainer, EarlyStopping, metrics, reproducibility, and I/O helpers.

TODOs in this file
------------------
  TODO 8  : Trainer.train_epoch  – one training epoch
  TODO 9  : Trainer.eval_epoch   – one evaluation epoch
  TODO 10 : compute_metric       – ROC-AUC and accuracy
  TODO 11 : EarlyStopping        – patience-based early stopping
"""

import csv
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Generator

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score


# Reproducibility (do not modify)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# TODO 10 – Metric computation

def compute_metric(logits: np.ndarray, labels: np.ndarray, metric: str) -> float:
    # 1. Sigmoid to get probabilities
    scores = 1 / (1 + np.exp(-logits))
    
    if metric == "rocauc":
        # Multi-task support: scores and labels are (N, T)
        if len(labels.shape) == 1:
            labels = labels.reshape(-1, 1)
            scores = scores.reshape(-1, 1)
        
        auc_list = []
        for t in range(labels.shape[1]):
            # Filter NaN labels
            mask = ~np.isnan(labels[:, t])
            y_true = labels[mask, t]
            y_score = scores[mask, t]
            
            # Check if both classes are present
            if len(np.unique(y_true)) < 2:
                continue
            
            auc_list.append(roc_auc_score(y_true, y_score))
        
        return float(np.mean(auc_list)) if auc_list else 0.5

    if metric == "accuracy":
        # Multi-task support: threshold at 0.5
        preds = (scores > 0.5).astype(int)
        mask = ~np.isnan(labels)
        if not np.any(mask):
            return 0.0
        return float(np.mean(preds[mask] == labels[mask]))

    raise ValueError(f"Unknown metric '{metric}'")


class EarlyStopping:
    """
    Stop training when validation loss does not improve for `patience` epochs.
    Saves the best model weights so they can be restored after training.
    """

    def __init__(self, patience: int = 20, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_loss  = float("inf")
        self.counter    = 0
        self.best_state = None

    def step(self, val_loss: float, model) -> bool:
        """
        Update state. Returns True when training should stop.
        Saves a deepcopy of the model whenever a new best loss is found.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_state = deepcopy(model.state_dict())
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model) -> None:
        """Load the best saved weights back into `model`."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# TODO 8 & 9 – Trainer

class Trainer:
    """Wraps a model + optimizer + scheduler and exposes train/eval epoch methods."""

    def __init__(self, model, optimizer, scheduler, device: torch.device, meta: dict):
        self.model     = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device    = device
        self.meta      = meta

    def train_epoch(self, loader) -> float:
        self.model.train()
        total_loss = 0
        total_valid = 0

        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            out = self.model(
                batch.x, batch.edge_index, batch.batch,
                getattr(batch, "edge_attr", None)
            )
            
            # Reshape labels to match output: (B, num_tasks)
            y = batch.y.view(out.shape).float()

            mask = ~torch.isnan(y)
            if mask.sum() == 0:
                continue

            loss = F.binary_cross_entropy_with_logits(out[mask], y[mask])
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item() * mask.sum().item()
            total_valid += mask.sum().item()

        return total_loss / total_valid if total_valid > 0 else 0.0

    @torch.no_grad()
    def eval_epoch(self, loader) -> tuple[float, float]:
        self.model.eval()
        all_logits = []
        all_labels = []
        total_loss = 0
        total_valid = 0

        for batch in loader:
            batch = batch.to(self.device)
            out = self.model(
                batch.x, batch.edge_index, batch.batch,
                getattr(batch, "edge_attr", None)
            )
            
            y = batch.y.view(out.shape).float()
            mask = ~torch.isnan(y)
            
            if mask.sum() > 0:
                loss = F.binary_cross_entropy_with_logits(out[mask], y[mask])
                total_loss += loss.item() * mask.sum().item()
                total_valid += mask.sum().item()

            all_logits.append(out.cpu().numpy())
            all_labels.append(y.cpu().numpy())

        logits = np.concatenate(all_logits, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        
        mean_loss = total_loss / total_valid if total_valid > 0 else 0.0
        score = compute_metric(logits, labels, self.meta["metric"])
        
        return mean_loss, score


# I/O helpers (do not modify)

def save_curves(history: dict, metric: str, path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title, fontsize=10)
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="train loss")
    ax1.plot(epochs, history["val_loss"],   label="val loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss curves"); ax1.legend(); ax1.grid(True)
    ax2.plot(epochs, history["val_score"], label=f"val {metric}", color="green")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel(metric.upper())
    ax2.set_title(f"Validation {metric.upper()}"); ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def save_json(obj, path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def print_table(records: list[dict]) -> None:
    metric = records[0]["metric"] if records else "score"
    header = f"{'Dataset':<20} {'Model':<10} {'Pool':<10} {'Test ' + metric.upper():>14}  {'#Params':>10}"
    sep    = "─" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in sorted(records, key=lambda x: -x.get("test_mean", x["test_score"])):
        mean = r.get("test_mean", r["test_score"])
        std  = r.get("test_std",  0.0)
        print(f"{r['dataset']:<20} {r['model']:<10} {r['pool']:<10} "
              f"{mean:.4f} ± {std:.4f}  {r['n_params']:>10,}")
    print(sep)


def save_csv(records: list[dict], path: str) -> None:
    if not records:
        return
    keys = list(records[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)
    print(f"\n  Results saved to {path}")
