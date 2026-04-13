import csv
from pathlib import Path

import cv2
import numpy as np


def save_npz_dataset(
    x: np.ndarray, y: np.ndarray, class_names: list[str], output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        x=x,
        y=y,
        class_names=np.array(class_names),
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
    class_names: list[str],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    train_csv = write_nnc_split("train", x[train_idx], y[train_idx], output_dir)
    val_csv = write_nnc_split("validation", x[val_idx], y[val_idx], output_dir)

    label_map = output_dir / "label_map.txt"
    with label_map.open("w", encoding="utf-8") as f:
        for i, name in enumerate(class_names):
            f.write(f"{i},{name}\n")

    print(f"NNC train csv: {train_csv}")
    print(f"NNC val csv: {val_csv}")
    print(f"NNC label map: {label_map}")
