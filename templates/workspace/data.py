import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import WorkspaceConfig


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class ImageClassificationDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, int]],
        img_size: int,
        augment: bool = False,
    ) -> None:
        self.samples = samples
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[index]
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Failed to read image: {path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        if self.augment and random.random() < 0.5:
            img = cv2.flip(img, 1)

        arr = img.astype(np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        x = torch.from_numpy(chw)
        y = torch.tensor(label, dtype=torch.long)
        return x, y


def _collect_class_images(class_dir: Path) -> list[Path]:
    if not class_dir.exists():
        return []
    files = [
        p
        for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    return sorted(files)


def _build_samples(root: Path, class_names: list[str]) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for class_id, class_name in enumerate(class_names):
        class_dir = root / class_name
        files = _collect_class_images(class_dir)
        for path in files:
            samples.append((path, class_id))
    return samples


def _has_explicit_split(data_dir: Path) -> bool:
    return (data_dir / "train").is_dir() and (data_dir / "valid").is_dir()


def _auto_split_samples(
    data_dir: Path,
    class_names: list[str],
    val_ratio: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    rng = random.Random(seed)
    train_samples: list[tuple[Path, int]] = []
    valid_samples: list[tuple[Path, int]] = []

    for class_id, class_name in enumerate(class_names):
        files = _collect_class_images(data_dir / class_name)
        if not files:
            raise RuntimeError(f"No images found for class '{class_name}' in {data_dir / class_name}")

        rng.shuffle(files)
        n_valid = max(1, int(round(len(files) * val_ratio)))
        if n_valid >= len(files):
            n_valid = len(files) - 1

        valid_files = files[:n_valid]
        train_files = files[n_valid:]

        train_samples.extend((p, class_id) for p in train_files)
        valid_samples.extend((p, class_id) for p in valid_files)

    return train_samples, valid_samples


def build_dataloaders(
    config: WorkspaceConfig,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    if not (0.0 < config.val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0,1), got {config.val_ratio}")

    class_to_idx = {name: idx for idx, name in enumerate(config.class_names)}

    if _has_explicit_split(config.data_dir):
        train_root = config.data_dir / "train"
        valid_root = config.data_dir / "valid"
        train_samples = _build_samples(train_root, config.class_names)
        valid_samples = _build_samples(valid_root, config.class_names)
        split_mode = "explicit"
    else:
        train_samples, valid_samples = _auto_split_samples(
            data_dir=config.data_dir,
            class_names=config.class_names,
            val_ratio=config.val_ratio,
            seed=config.seed,
        )
        split_mode = "auto"

    if not train_samples:
        raise RuntimeError("No training samples found.")
    if not valid_samples:
        raise RuntimeError("No validation samples found.")

    train_set = ImageClassificationDataset(train_samples, config.img_size, augment=True)
    valid_set = ImageClassificationDataset(valid_samples, config.img_size, augment=False)

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    print(f"Split mode: {split_mode}")
    print(f"Train samples: {len(train_set)} | Valid samples: {len(valid_set)}")
    return train_loader, valid_loader, class_to_idx
