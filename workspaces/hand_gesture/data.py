from pathlib import Path

import cv2
import numpy as np


DEFAULT_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


def extract_frames(
    video_path: str,
    img_size: int,
    frame_stride: int,
    max_frames_per_video: int,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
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


def load_video_dataset(
    data_dir: Path,
    class_names: list[str],
    img_size: int = 100,
    frame_stride: int = 5,
    max_frames_per_video: int = 900,
    video_exts: tuple[str, ...] = DEFAULT_VIDEO_EXTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Load video dataset, returns (x, y, groups, class_frame_counts)."""
    x_data: list[np.ndarray] = []
    y_data: list[int] = []
    groups: list[str] = []
    counts: dict[str, int] = {}
    missing: list[str] = []

    for class_id, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        n_frames = 0

        if class_dir.exists():
            for f in sorted(class_dir.iterdir()):
                if f.suffix.lower() not in video_exts:
                    continue
                frames = extract_frames(str(f), img_size, frame_stride, max_frames_per_video)
                x_data.extend(frames)
                y_data.extend([class_id] * len(frames))
                groups.extend([f"{class_name}/{f.name}"] * len(frames))
                n_frames += len(frames)

        counts[class_name] = n_frames
        if n_frames == 0:
            missing.append(class_name)

    if not x_data:
        raise RuntimeError(f"No samples found in {data_dir}. Place videos in <class_name>/ folders.")
    if missing:
        raise RuntimeError(f"Missing data for classes: {', '.join(missing)}")

    x = np.stack(x_data, axis=0).astype(np.float32)
    y = np.array(y_data, dtype=np.int64)
    g = np.array(groups, dtype=object)
    return x, y, g, counts


def split_indices(
    y: np.ndarray,
    val_ratio: float,
    seed: int,
    class_names: list[str],
    split_strategy: str = "frame",
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split dataset into train/val indices. strategy: 'frame' or 'video'."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0,1), got {val_ratio}")

    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []

    for class_id, class_name in enumerate(class_names):
        idx = np.where(y == class_id)[0]
        if len(idx) <= 1:
            raise RuntimeError(f"Class '{class_name}' has too few samples ({len(idx)}).")

        if split_strategy == "video":
            if groups is None:
                raise ValueError("groups required for split_strategy='video'")
            unique_groups = np.unique(groups[idx])
            if len(unique_groups) <= 1:
                raise RuntimeError(
                    f"Class '{class_name}' has {len(unique_groups)} video(s). "
                    "Need >= 2 for video split."
                )
            unique_groups = unique_groups.copy()
            rng.shuffle(unique_groups)
            n_val = max(1, int(round(len(unique_groups) * val_ratio)))
            if n_val >= len(unique_groups):
                n_val = len(unique_groups) - 1
            val_groups = set(unique_groups[:n_val].tolist())
            for i in idx:
                if groups[i] in val_groups:
                    val_idx.append(i)
                else:
                    train_idx.append(i)
        else:
            rng.shuffle(idx)
            n_val = max(1, int(round(len(idx) * val_ratio)))
            if n_val >= len(idx):
                n_val = len(idx) - 1
            val_idx.extend(idx[:n_val].tolist())
            train_idx.extend(idx[n_val:].tolist())

    return np.array(train_idx, dtype=np.int64), np.array(val_idx, dtype=np.int64)
