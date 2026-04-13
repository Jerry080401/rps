import argparse
from pathlib import Path

from core import parse_csv_list
from core.capture import run_capture_session

from config import WORKSPACE_DIR


def build_labels_map(keys_csv: str, labels_csv: str) -> dict[str, str]:
    keys = parse_csv_list(keys_csv)
    labels = parse_csv_list(labels_csv)
    if len(keys) != len(labels):
        raise ValueError("keys and labels must have the same item count.")

    mapping: dict[str, str] = {}
    for key, label in zip(keys, labels, strict=True):
        if len(key) != 1:
            raise ValueError(f"Each key must be one character, got '{key}'")
        mapping[key] = label
    return mapping


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect hand gesture videos")
    p.add_argument("--mode", choices=["train", "test"], default="train",
                    help="train: save to data/, test: save to data_test/")
    p.add_argument("--data-dir", type=str, default=None, help="Override output directory")
    p.add_argument("--keys", type=str, default="s,r,p,n")
    p.add_argument("--labels", type=str, default="scissors,rock,paper,ng")
    p.add_argument("--camera-index", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    labels_map = build_labels_map(args.keys, args.labels)

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = WORKSPACE_DIR / ("data" if args.mode == "train" else "data_test")

    mode_title = "TRAIN DATA MODE" if args.mode == "train" else "TEST DATA MODE"

    run_capture_session(
        data_dir=data_dir,
        labels=labels_map,
        camera_index=args.camera_index,
        window_title=f"Collect Dataset - {args.mode} (key to record, q to quit)",
        mode_title=mode_title,
        show_counter_prefix=args.mode,
    )


if __name__ == "__main__":
    main()
