import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class EpochMetric:
    epoch: int
    cost: float
    train_acc: float
    val_acc: float


@torch.no_grad()
def compute_confusion_matrix(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> tuple[np.ndarray, float]:
    model.eval()
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    total = 0
    correct = 0

    for x_batch, y_batch in data_loader:
        x_batch = x_batch.to(device)
        logits = model(x_batch)
        pred = logits.argmax(dim=1).cpu().numpy()
        truth = y_batch.numpy()

        for t, p in zip(truth, pred, strict=False):
            matrix[int(t), int(p)] += 1

        total += truth.size
        correct += int((pred == truth).sum())

    acc = correct / max(total, 1)
    return matrix, acc


def save_confusion_matrix_csv(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred", *class_names])
        for i, class_name in enumerate(class_names):
            writer.writerow([class_name, *matrix[i].tolist()])


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    row_sum = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix.astype(np.float32),
        np.maximum(row_sum, 1),
        out=np.zeros_like(matrix, dtype=np.float32),
    )

    fig, ax = plt.subplots(figsize=(8, 7), dpi=130)
    im = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Row-normalized ratio", rotation=90)

    ax.set_title("Confusion Matrix (Validation)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_yticklabels(class_names)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ratio = normalized[i, j]
            count = matrix[i, j]
            text_color = "white" if ratio >= 0.5 else "black"
            ax.text(
                j,
                i,
                f"{count}\n{ratio:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_curve(history: list[EpochMetric], output_path: Path) -> None:
    epochs = np.array([m.epoch for m in history], dtype=np.int32)
    cost = np.array([m.cost for m in history], dtype=np.float32)
    train_error = 1.0 - np.array([m.train_acc for m in history], dtype=np.float32)
    val_error = 1.0 - np.array([m.val_acc for m in history], dtype=np.float32)

    fig, ax_cost = plt.subplots(figsize=(11, 7), dpi=130)
    fig.patch.set_facecolor("#f1f1f1")
    ax_cost.set_facecolor("#f8f8f8")

    cost_line = ax_cost.plot(epochs, cost, color="#005d9c", linewidth=2.8, label="COST")
    ax_cost.set_xlabel("Epoch", fontsize=16)
    ax_cost.set_ylabel("Cost", color="#005d9c", fontsize=16)
    ax_cost.tick_params(axis="y", labelcolor="#005d9c")
    ax_cost.grid(True, color="#d0d0d0", alpha=0.6)

    ax_err = ax_cost.twinx()
    train_line = ax_err.plot(
        epochs, train_error, color="#f26161", linewidth=2.8, label="TRAINING ERROR"
    )
    val_line = ax_err.plot(
        epochs,
        val_error,
        color="#f26161",
        linewidth=2.8,
        linestyle=":",
        label="VALIDATION ERROR",
    )
    target_line = ax_err.axhline(
        y=0.30,
        color="#2d8f5a",
        linewidth=2.0,
        linestyle="--",
        label="70% ACC TARGET (ERR=0.30)",
    )
    ax_err.set_ylabel("Error", color="#f26161", fontsize=16)
    ax_err.tick_params(axis="y", labelcolor="#f26161")
    ax_err.set_ylim(
        max(0.0, float(min(train_error.min(), val_error.min(), 0.30) - 0.03)),
        min(1.0, float(max(train_error.max(), val_error.max(), 0.30) + 0.03)),
    )

    handles = cost_line + train_line + val_line + [target_line]
    labels = [h.get_label() for h in handles]
    ax_cost.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=11)

    best_val_acc = float(np.max(1.0 - val_error))
    final_val_acc = float(1.0 - val_error[-1])
    ax_cost.text(
        0.01,
        0.98,
        f"Best Val Acc: {best_val_acc:.1%} | Final Val Acc: {final_val_acc:.1%}",
        transform=ax_cost.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="#333333",
    )
    ax_cost.set_title("Learning Curve", loc="left", fontsize=22, pad=12)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_metrics_csv(history: list[EpochMetric], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "cost",
                "train_acc",
                "val_acc",
                "train_error",
                "val_error",
                "reach_70pct",
            ]
        )
        for m in history:
            writer.writerow(
                [
                    m.epoch,
                    f"{m.cost:.6f}",
                    f"{m.train_acc:.6f}",
                    f"{m.val_acc:.6f}",
                    f"{1.0 - m.train_acc:.6f}",
                    f"{1.0 - m.val_acc:.6f}",
                    "1" if m.val_acc >= 0.70 else "0",
                ]
            )
