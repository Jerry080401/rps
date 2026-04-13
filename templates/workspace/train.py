import argparse
from pathlib import Path

import torch
import torch.nn as nn

from core import EpochMetric, parse_csv_list, set_seed, resolve_device, train_epoch, eval_epoch
from core.metrics import (
    compute_confusion_matrix,
    plot_confusion_matrix,
    plot_curve,
    save_confusion_matrix_csv,
    save_metrics_csv,
)
from core.training import open_file

from config import WorkspaceConfig
from data import build_dataloaders
from models import available_models, create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train model")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--class-names", type=str, default=None)
    parser.add_argument("--img-size", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--val-ratio", type=float, default=-1.0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--model-name", type=str, choices=available_models(), default=None)
    parser.add_argument("--base-channels", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=-1.0)
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open output images.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = WorkspaceConfig()

    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    if args.class_names:
        cfg.class_names = parse_csv_list(args.class_names)
    if args.img_size > 0:
        cfg.img_size = args.img_size
    if args.epochs > 0:
        cfg.epochs = args.epochs
    if args.batch_size > 0:
        cfg.batch_size = args.batch_size
    if args.lr > 0:
        cfg.lr = args.lr
    if args.val_ratio > 0:
        cfg.val_ratio = args.val_ratio
    if args.seed >= 0:
        cfg.seed = args.seed
    if args.device:
        cfg.device = args.device
    if args.model_name:
        cfg.model_name = args.model_name
    if args.base_channels > 0:
        cfg.base_channels = args.base_channels
    if args.dropout >= 0:
        cfg.dropout = args.dropout

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    train_loader, valid_loader, _ = build_dataloaders(cfg)

    model = create_model(
        model_name=cfg.model_name,
        num_classes=len(cfg.class_names),
        base_channels=cfg.base_channels,
        dropout=cfg.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    out_dir = cfg.checkpoint_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Task: {cfg.task_name}")
    print(f"Device: {device}")
    print(f"Model: {cfg.model_name}")
    print(f"Classes: {cfg.class_names}")
    print(f"Image size: {cfg.img_size}")

    history: list[EpochMetric] = []
    best_val_acc = -1.0

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_epoch(model, valid_loader, criterion, device)

        history.append(EpochMetric(epoch=epoch, cost=train_loss, train_acc=train_acc, val_acc=val_acc))

        print(
            f"Epoch {epoch:03d}/{cfg.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2%} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2%}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": cfg.class_names,
                    "img_size": cfg.img_size,
                    "model_name": cfg.model_name,
                    "model_kwargs": {
                        "base_channels": cfg.base_channels,
                        "dropout": cfg.dropout,
                    },
                },
                cfg.checkpoint_path,
            )
            print(f"  -> saved best checkpoint ({cfg.checkpoint_path})")

    curve_path = out_dir / "learning_curve.png"
    confusion_path = out_dir / "confusion_matrix.png"
    confusion_csv_path = out_dir / "confusion_matrix.csv"
    metrics_csv_path = out_dir / "training_metrics.csv"

    plot_curve(history, curve_path)
    save_metrics_csv(history, metrics_csv_path)

    matrix, cm_acc = compute_confusion_matrix(model, valid_loader, device, len(cfg.class_names))
    plot_confusion_matrix(matrix, cfg.class_names, confusion_path)
    save_confusion_matrix_csv(matrix, cfg.class_names, confusion_csv_path)

    print(f"\nBest validation accuracy: {best_val_acc:.2%}")
    print(f"Confusion matrix accuracy: {cm_acc:.2%}")

    if not args.no_open:
        open_file(curve_path)
        open_file(confusion_path)


if __name__ == "__main__":
    main()
