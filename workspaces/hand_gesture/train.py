import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from core import EpochMetric, parse_csv_list, set_seed, resolve_device, train_epoch, eval_epoch
from core.metrics import (
    compute_confusion_matrix,
    plot_confusion_matrix,
    plot_curve,
    save_confusion_matrix_csv,
    save_metrics_csv,
)
from core.exporters import export_nnc_dataset, save_npz_dataset
from core.training import open_file

from config import WORKSPACE_DIR, TrainConfig
from data import load_video_dataset, split_indices
from models import available_models, build_model


class AugmentedDataset(Dataset):
    """Dataset with random data augmentation (brightness, contrast, noise, rotation)."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.x[idx].clone()
        # Random brightness (±30%)
        if torch.rand(1).item() > 0.5:
            img = (img * (0.7 + torch.rand(1).item() * 0.6)).clamp(0.0, 1.0)
        # Random contrast (±30%)
        if torch.rand(1).item() > 0.5:
            mean = img.mean()
            img = ((img - mean) * (0.7 + torch.rand(1).item() * 0.6) + mean).clamp(0.0, 1.0)
        # Gaussian noise
        if torch.rand(1).item() > 0.5:
            img = (img + torch.randn_like(img) * 0.03).clamp(0.0, 1.0)
        # Random rotation (±15°)
        if torch.rand(1).item() > 0.5:
            angle = (torch.rand(1).item() - 0.5) * 30 * math.pi / 180
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            theta = torch.tensor([[cos_a, -sin_a, 0], [sin_a, cos_a, 0]], dtype=img.dtype)
            grid = F.affine_grid(theta.unsqueeze(0), img.unsqueeze(0).size(), align_corners=False)
            img = F.grid_sample(
                img.unsqueeze(0), grid, align_corners=False, padding_mode="reflection",
            )[0]
        return img, self.y[idx]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train hand gesture model from video data")

    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--class-names", type=str, default=None)
    p.add_argument("--img-size", type=int, default=0)
    p.add_argument("--frame-stride", type=int, default=0)
    p.add_argument("--max-frames-per-video", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=-1.0)
    p.add_argument("--split-strategy", type=str, choices=["frame", "video"], default=None)

    p.add_argument("--model-name", type=str, choices=available_models(), default=None)
    p.add_argument("--dropout", type=float, default=-1.0)
    p.add_argument("--base-channels", type=int, default=0)

    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default=None)

    p.add_argument("--no-open", action="store_true", help="Do not auto-open output images.")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig()

    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    if args.class_names:
        cfg.class_names = parse_csv_list(args.class_names)
    if args.img_size > 0:
        cfg.img_size = args.img_size
    if args.frame_stride > 0:
        cfg.frame_stride = args.frame_stride
    if args.max_frames_per_video > 0:
        cfg.max_frames_per_video = args.max_frames_per_video
    if args.val_ratio > 0:
        cfg.val_ratio = args.val_ratio
    if args.split_strategy:
        cfg.split_strategy = args.split_strategy
    if args.model_name:
        cfg.model_name = args.model_name
    if args.dropout >= 0:
        cfg.dropout = args.dropout
    if args.base_channels > 0:
        cfg.base_channels = args.base_channels
    if args.epochs > 0:
        cfg.epochs = args.epochs
    if args.batch_size > 0:
        cfg.batch_size = args.batch_size
    if args.lr > 0:
        cfg.lr = args.lr
    if args.seed >= 0:
        cfg.seed = args.seed
    if args.device:
        cfg.device = args.device

    if cfg.img_size <= 0:
        raise ValueError(f"img-size must be > 0, got {cfg.img_size}")

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)

    x, y, groups, counts = load_video_dataset(
        data_dir=cfg.data_dir,
        class_names=cfg.class_names,
        video_exts=cfg.video_exts,
        img_size=cfg.img_size,
        frame_stride=cfg.frame_stride,
        max_frames_per_video=cfg.max_frames_per_video,
    )
    print("Frame count per class:", counts)

    out_dir = WORKSPACE_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / f"dataset_{x.shape[1]}x{cfg.img_size}x{cfg.img_size}.npz"
    save_npz_dataset(x, y, cfg.class_names, npz_path)

    train_idx, val_idx = split_indices(
        y=y,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        class_names=cfg.class_names,
        split_strategy=cfg.split_strategy,
        groups=groups,
    )

    x_train = torch.tensor(x[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.long)
    x_val = torch.tensor(x[val_idx], dtype=torch.float32)
    y_val = torch.tensor(y[val_idx], dtype=torch.long)

    train_loader = DataLoader(
        AugmentedDataset(x_train, y_train), batch_size=cfg.batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val), batch_size=cfg.batch_size, shuffle=False,
    )

    model = build_model(
        model_name=cfg.model_name,
        num_classes=len(cfg.class_names),
        dropout=cfg.dropout,
        base_channels=cfg.base_channels,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    print(f"Device: {device}")
    print(f"Model: {cfg.model_name} (dropout={cfg.dropout}, base_channels={cfg.base_channels})")
    print(f"Classes: {cfg.class_names}")
    print(f"Tensor shape: {x.shape} (N, C, H, W)")
    print(f"Split: {cfg.split_strategy} | Train: {len(train_idx)} | Val: {len(val_idx)}")

    history: list[EpochMetric] = []
    best_val_acc = -1.0
    checkpoint_path = out_dir / f"{cfg.model_name}.pth"

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)

        history.append(EpochMetric(epoch=epoch, cost=train_loss, train_acc=train_acc, val_acc=val_acc))

        print(
            f"Epoch {epoch:03d}/{cfg.epochs}  "
            f"cost={train_loss:.6f}  "
            f"train_acc={train_acc * 100:.2f}%  "
            f"val_acc={val_acc * 100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": cfg.class_names,
                    "img_size": cfg.img_size,
                    "model_name": cfg.model_name,
                    "model_kwargs": {"dropout": cfg.dropout, "base_channels": cfg.base_channels},
                },
                checkpoint_path,
            )

    curve_path = out_dir / "learning_curve.png"
    confusion_path = out_dir / "confusion_matrix.png"
    confusion_csv_path = out_dir / "confusion_matrix.csv"
    metrics_csv_path = out_dir / "training_metrics.csv"

    plot_curve(history, curve_path)
    save_metrics_csv(history, metrics_csv_path)

    matrix, cm_acc = compute_confusion_matrix(model, val_loader, device, len(cfg.class_names))
    plot_confusion_matrix(matrix, cfg.class_names, confusion_path)
    save_confusion_matrix_csv(matrix, cfg.class_names, confusion_csv_path)

    nnc_dir = out_dir / "nnc_dataset"
    export_nnc_dataset(x, y, train_idx, val_idx, cfg.class_names, nnc_dir)

    print(f"\nModel saved to: {checkpoint_path}")
    print(f"Learning curve: {curve_path}")
    print(f"Confusion matrix: {confusion_path}")
    print(f"Best validation accuracy: {best_val_acc * 100:.2f}%")
    print(f"Confusion matrix accuracy: {cm_acc * 100:.2f}%")

    if best_val_acc < 0.90:
        print("WARNING: best validation accuracy < 90%. Consider collecting more data or tuning the model.")

    if not args.no_open:
        open_file(curve_path)
        open_file(confusion_path)


if __name__ == "__main__":
    main()
