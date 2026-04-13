import argparse
import json
import shutil
from pathlib import Path


TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates" / "workspace"


def parse_csv_list(raw: str) -> list[str]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError("Expected at least one class name")
    return values


def replace_tokens(root: Path, replacements: dict[str, str]) -> None:
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".py", ".md", ".txt"}:
            continue

        text = path.read_text(encoding="utf-8")
        for token, value in replacements.items():
            text = text.replace(token, value)
        path.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a new workspace for a classification task")
    parser.add_argument("--name", type=str, required=True, help="workspace folder name")
    parser.add_argument("--root", type=str, default="workspaces", help="output root directory")
    parser.add_argument(
        "--classes",
        type=str,
        default="class_a,class_b",
        help="comma-separated class names",
    )
    parser.add_argument("--img-size", type=int, default=100)
    parser.add_argument("--force", action="store_true", help="overwrite existing target folder")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = parse_csv_list(args.classes)

    if args.img_size <= 0:
        raise ValueError(f"img-size must be > 0, got {args.img_size}")

    target_root = Path(args.root)
    target_dir = target_root / args.name

    if target_dir.exists():
        if args.force:
            shutil.rmtree(target_dir)
        else:
            raise FileExistsError(f"Target already exists: {target_dir}. Use --force to overwrite.")

    target_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(TEMPLATE_DIR, target_dir)

    replacements = {
        "{{TASK_NAME}}": args.name,
        "{{CLASS_NAMES}}": json.dumps(class_names),
        "{{CLASS_NAMES_TEXT}}": ", ".join(class_names),
        "{{IMG_SIZE}}": str(args.img_size),
    }
    replace_tokens(target_dir, replacements)

    print(f"Created workspace: {target_dir}")
    print()
    print("Next steps:")
    print(f"  1. Put images in {target_dir}/data/<class_name>/")
    print(f"  2. uv run python {target_dir}/train.py")
    print(f"  3. uv run python {target_dir}/infer.py --source camera")


if __name__ == "__main__":
    main()
