import argparse
import csv
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


CLASS_NAMES = ["scissors", "rock", "paper", "ng"]
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


@dataclass
class EpochMetric:
    epoch: int
    cost: float
    train_acc: float
    val_acc: float


class MiniAlexNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MiniAlexNet (3x32x32) and output learning curve + NNC dataset CSV."
    )
    parser.add_argument("--data-dir", type=str, default="dataset")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=32)
    parser.add_argument("--frame-stride", type=int, default=5, help="Use one frame every N frames.")
    parser.add_argument("--max-frames-per-video", type=int, default=900)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curve-out", type=str, default="learning_curve.png")
    parser.add_argument("--model-out", type=str, default="mini_alexnet_rpsng.pth")
    parser.add_argument("--dataset-out", type=str, default="dataset_3x32x32.npz")
    parser.add_argument("--nnc-out-dir", type=str, default="nnc_dataset")
    parser.add_argument("--metrics-out", type=str, default="training_metrics.csv")
    parser.add_argument("--confusion-out", type=str, default="confusion_matrix.png")
    parser.add_argument("--confusion-csv-out", type=str, default="confusion_matrix.csv")
    parser.add_argument(
        "--no-open-curve",
        action="store_true",
        help="Do not auto-open learning curve image after training.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_frames(
    video_path: Path, img_size: int, frame_stride: int, max_frames_per_video: int
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    frames: list[np.ndarray] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if idx % frame_stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
            norm = resized.astype(np.float32) / 255.0
            chw = np.transpose(norm, (2, 0, 1))
            frames.append(chw)
            if len(frames) >= max_frames_per_video:
                break
        idx += 1

    cap.release()
    return frames


def load_dataset(
    data_dir: Path, img_size: int, frame_stride: int, max_frames_per_video: int
) -> tuple[np.ndarray, np.ndarray]:
    x_data: list[np.ndarray] = []
    y_data: list[int] = []
    class_frame_counts: dict[str, int] = {}
    missing_classes: list[str] = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        class_dir = data_dir / class_name
        class_frames = 0

        if class_dir.exists():
            for filename in sorted(class_dir.iterdir()):
                if filename.suffix.lower() not in VIDEO_EXTS:
                    continue
                frames = extract_frames(filename, img_size, frame_stride, max_frames_per_video)
                x_data.extend(frames)
                y_data.extend([class_id] * len(frames))
                class_frames += len(frames)

        class_frame_counts[class_name] = class_frames
        if class_frames == 0:
            missing_classes.append(class_name)

    if not x_data:
        raise RuntimeError("No training samples found. Please place videos in dataset/<class_name>/.")

    if missing_classes:
        missing_text = ", ".join(missing_classes)
        raise RuntimeError(
            "Missing data for required classes: "
            f"{missing_text}. Expected folders: {', '.join(CLASS_NAMES)}"
        )

    print("Frame count per class:", class_frame_counts)
    x = np.stack(x_data, axis=0).astype(np.float32)
    y = np.array(y_data, dtype=np.int64)
    return x, y


def split_indices(y: np.ndarray, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []

    for class_id in range(len(CLASS_NAMES)):
        idx = np.where(y == class_id)[0]
        if len(idx) <= 1:
            raise RuntimeError(
                f"Class '{CLASS_NAMES[class_id]}' has too few samples ({len(idx)}). "
                "Please record longer videos."
            )

        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        if n_val >= len(idx):
            n_val = len(idx) - 1

        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())

    return np.array(train_idx, dtype=np.int64), np.array(val_idx, dtype=np.int64)


def save_npz_dataset(x: np.ndarray, y: np.ndarray, output_path: Path) -> None:
    np.savez_compressed(
        output_path,
        x=x,
        y=y,
        class_names=np.array(CLASS_NAMES),
    )


def write_nnc_split(
    split_name: str,
    x_split: np.ndarray,
    y_split: np.ndarray,
    out_dir: Path,
) -> Path:
    images_dir = out_dir / split_name / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{split_name}.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x:image", "y:label"])

        for i, (img_chw, label) in enumerate(zip(x_split, y_split, strict=False)):
            img_hwc = np.transpose(img_chw, (1, 2, 0))
            img_u8 = np.clip(img_hwc * 255.0, 0, 255).astype(np.uint8)

            rel_path = Path(split_name) / "images" / f"{i:06d}.png"
            abs_path = out_dir / rel_path
            cv2.imwrite(str(abs_path), cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR))

            writer.writerow([rel_path.as_posix(), int(label)])

    return csv_path


def export_nnc_dataset(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    train_csv = write_nnc_split("train", x[train_idx], y[train_idx], output_dir)
    val_csv = write_nnc_split("validation", x[val_idx], y[val_idx], output_dir)

    label_map = output_dir / "label_map.txt"
    with label_map.open("w", encoding="utf-8") as f:
        for i, name in enumerate(CLASS_NAMES):
            f.write(f"{i},{name}\n")

    print(f"NNC train csv: {train_csv}")
    print(f"NNC val csv: {val_csv}")
    print(f"NNC label map: {label_map}")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    for x_batch, y_batch in data_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)

        total_loss += loss.item() * y_batch.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y_batch).sum().item()
        total += y_batch.numel()

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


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


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
) -> list[EpochMetric]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[EpochMetric] = []

    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        correct = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y_batch.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y_batch).sum().item()
            total += y_batch.numel()

        train_cost = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        _, val_acc = evaluate(model, val_loader, criterion, device)

        history.append(
            EpochMetric(
                epoch=epoch,
                cost=train_cost,
                train_acc=train_acc,
                val_acc=val_acc,
            )
        )

        print(
            f"Epoch {epoch:03d}/{epochs}  "
            f"cost={train_cost:.4f}  "
            f"train_acc={train_acc:.4f}  "
            f"val_acc={val_acc:.4f}"
        )

    return history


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


def open_file(path: Path) -> None:
    resolved = path.resolve()
    try:
        if os.name == "nt":
            os.startfile(str(resolved))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(resolved)])
        else:
            subprocess.Popen(["xdg-open", str(resolved)])
    except Exception as exc:
        print(f"NOTE: failed to auto-open file: {resolved} ({exc})")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.img_size != 32:
        raise ValueError("Teacher requirement is 3x32x32, so --img-size must be 32.")

    data_dir = Path(args.data_dir)
    x, y = load_dataset(data_dir, args.img_size, args.frame_stride, args.max_frames_per_video)
    save_npz_dataset(x, y, Path(args.dataset_out))

    train_idx, val_idx = split_indices(y, args.val_ratio, args.seed)

    x_train = torch.tensor(x[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.long)
    x_val = torch.tensor(x[val_idx], dtype=torch.float32)
    y_val = torch.tensor(y[val_idx], dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = MiniAlexNet(num_classes=len(CLASS_NAMES))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Tensor shape: {x.shape} (N, C, H, W)")
    print(f"Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": CLASS_NAMES,
            "img_size": args.img_size,
        },
        args.model_out,
    )

    curve_path = Path(args.curve_out)
    plot_curve(history, curve_path)
    export_nnc_dataset(x, y, train_idx, val_idx, Path(args.nnc_out_dir))
    metrics_path = Path(args.metrics_out)
    save_metrics_csv(history, metrics_path)
    confusion_matrix, confusion_acc = compute_confusion_matrix(
        model=model,
        data_loader=val_loader,
        device=device,
        num_classes=len(CLASS_NAMES),
    )
    confusion_path = Path(args.confusion_out)
    confusion_csv_path = Path(args.confusion_csv_out)
    plot_confusion_matrix(confusion_matrix, CLASS_NAMES, confusion_path)
    save_confusion_matrix_csv(confusion_matrix, CLASS_NAMES, confusion_csv_path)

    best_metric = max(history, key=lambda m: m.val_acc)
    final_val_accuracy = history[-1].val_acc
    print(f"Model saved to: {args.model_out}")
    print(f"Learning curve saved to: {curve_path}")
    if not args.no_open_curve:
        open_file(curve_path)
        open_file(confusion_path)
    print(f"3x32x32 dataset saved to: {args.dataset_out}")
    print(f"Metrics csv saved to: {metrics_path}")
    print(f"Confusion matrix image saved to: {confusion_path}")
    print(f"Confusion matrix csv saved to: {confusion_csv_path}")
    print(f"Final validation accuracy: {final_val_accuracy:.4f} ({final_val_accuracy * 100:.2f}%)")
    print(
        f"Best validation accuracy: {best_metric.val_acc:.4f} ({best_metric.val_acc * 100:.2f}%) "
        f"at epoch {best_metric.epoch}"
    )
    print(f"Validation accuracy from confusion matrix: {confusion_acc:.4f} ({confusion_acc * 100:.2f}%)")
    if best_metric.val_acc < 0.70:
        print("WARNING: best validation accuracy is below 70%. Collect more data and retrain.")


if __name__ == "__main__":
    main()
