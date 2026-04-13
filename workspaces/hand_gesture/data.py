from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from config import WORKSPACE_DIR

DEFAULT_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")
HAND_LANDMARKER_MODEL = WORKSPACE_DIR / "hand_landmarker.task"


def _create_hand_detector() -> HandLandmarker:
    if not HAND_LANDMARKER_MODEL.exists():
        raise FileNotFoundError(
            f"Hand landmarker model not found: {HAND_LANDMARKER_MODEL}\n"
            "Download from: https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        )
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_LANDMARKER_MODEL)),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return HandLandmarker.create_from_options(options)


def _crop_hand(frame_rgb: np.ndarray, detector: HandLandmarker, padding: float = 0.3) -> np.ndarray | None:
    """Detect hand and return cropped RGB region, or None if no hand found."""
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = detector.detect(mp_image)
    if not result.hand_landmarks:
        return None

    h, w = frame_rgb.shape[:2]
    landmarks = result.hand_landmarks[0]
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x_min, x_max = int(min(xs)), int(max(xs))
    y_min, y_max = int(min(ys)), int(max(ys))
    bw, bh = x_max - x_min, y_max - y_min
    pad = int(max(bw, bh) * padding)

    x1 = max(0, x_min - pad)
    y1 = max(0, y_min - pad)
    x2 = min(w, x_max + pad)
    y2 = min(h, y_max + pad)

    crop = frame_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def extract_frames(
    video_path: str,
    img_size: int,
    frame_stride: int,
    max_frames_per_video: int,
    hand_detector: HandLandmarker | None = None,
    hand_padding: float = 0.3,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    frames: list[np.ndarray] = []
    idx = 0
    skipped = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if idx % frame_stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if hand_detector is not None:
                crop = _crop_hand(rgb, hand_detector, hand_padding)
                if crop is None:
                    skipped += 1
                    idx += 1
                    continue
                rgb = crop

            resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
            norm = resized.astype(np.float32) / 255.0
            chw = np.transpose(norm, (2, 0, 1))
            frames.append(chw)
            if len(frames) >= max_frames_per_video:
                break
        idx += 1

    cap.release()
    if skipped > 0:
        print(f"  [{Path(video_path).name}] skipped {skipped} frames (no hand detected)")
    return frames


def load_video_dataset(
    data_dir: Path,
    class_names: list[str],
    img_size: int = 100,
    frame_stride: int = 5,
    max_frames_per_video: int = 900,
    video_exts: tuple[str, ...] = DEFAULT_VIDEO_EXTS,
    hand_padding: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Load video dataset with MediaPipe hand cropping. Returns (x, y, groups, class_frame_counts)."""
    detector = _create_hand_detector()
    print("MediaPipe hand detector loaded — frames will be cropped to hand region.")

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
                frames = extract_frames(
                    str(f), img_size, frame_stride, max_frames_per_video,
                    hand_detector=detector, hand_padding=hand_padding,
                )
                x_data.extend(frames)
                y_data.extend([class_id] * len(frames))
                groups.extend([f"{class_name}/{f.name}"] * len(frames))
                n_frames += len(frames)

        counts[class_name] = n_frames
        if n_frames == 0:
            missing.append(class_name)

    detector.close()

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
