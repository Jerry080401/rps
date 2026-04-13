import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from core.training import resolve_device

from models import create_model


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def preprocess(frame_bgr: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0).to(device)


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module,
    frame_bgr: np.ndarray,
    img_size: int,
    device: torch.device,
) -> np.ndarray:
    x = preprocess(frame_bgr, img_size, device)
    probs = torch.softmax(model(x), dim=1)[0]
    return probs.detach().cpu().numpy()


def draw_overlay(frame: np.ndarray, class_names: list[str], probs: np.ndarray) -> None:
    top_idx = int(np.argmax(probs))
    top_name = class_names[top_idx]
    top_conf = float(probs[top_idx])

    cv2.putText(
        frame,
        f"Pred: {top_name} ({top_conf:.2%})",
        (12, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )

    h = frame.shape[0]
    for i, (name, p) in enumerate(zip(class_names, probs, strict=False)):
        y = h - 16 - i * 24
        bar_w = int(float(p) * 220)
        color = (30, 220, 80) if i == top_idx else (100, 100, 100)
        cv2.rectangle(frame, (10, y - 14), (10 + bar_w, y), color, -1)
        cv2.putText(
            frame,
            f"{name}: {float(p):.2f}",
            (236, y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
        )


def detect_source_type(source: str) -> str:
    if source == "camera":
        return "camera"
    ext = Path(source).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    return "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference from camera, image, or video")
    parser.add_argument("--source", type=str, default="camera", help="camera or image/video path")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pth")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--save", type=str, default=None, help="optional output path for image/video")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        class_names = [str(x) for x in checkpoint.get("class_names", [])]
        img_size = int(checkpoint.get("img_size", 100))
        model_name = str(checkpoint.get("model_name", "tiny_cnn"))
        model_kwargs = checkpoint.get("model_kwargs", {})
        base_channels = int(model_kwargs.get("base_channels", 32))
        dropout = float(model_kwargs.get("dropout", 0.25))
    else:
        raise RuntimeError("Checkpoint must be a dict with state_dict metadata")

    if not class_names:
        raise RuntimeError("class_names missing in checkpoint")

    model = create_model(
        model_name=model_name,
        num_classes=len(class_names),
        base_channels=base_channels,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    source_type = detect_source_type(args.source)
    if source_type == "unknown":
        raise RuntimeError("Unsupported source. Use camera or image/video file path.")

    if source_type == "image":
        frame = cv2.imread(args.source)
        if frame is None:
            raise RuntimeError(f"Cannot read image: {args.source}")
        probs = predict_probs(model, frame, img_size, device)
        draw_overlay(frame, class_names, probs)

        if args.save:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.save, frame)
            print(f"Saved image output: {args.save}")

        cv2.imshow("infer", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    source = args.camera_index if source_type == "camera" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("Cannot open source")

    writer = None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps, (w, h))
        print(f"Recording output -> {args.save}")

    print("Press q to quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            probs = predict_probs(model, frame, img_size, device)
            draw_overlay(frame, class_names, probs)

            if writer is not None:
                writer.write(frame)

            cv2.imshow("infer", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
