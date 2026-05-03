import argparse
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


TAIPEI_TZ = timezone(timedelta(hours=8))

from core.training import resolve_device

from config import InferConfig
from models import available_archs, build_pretrained_vgg


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def square_center_bbox(h: int, w: int) -> tuple[int, int, int, int]:
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    return x0, y0, x0 + side, y0 + side


def draw_crop_box(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = square_center_bbox(h, w)
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 2)


def detect_source_type(source: str) -> str:
    if source == "camera":
        return "camera"
    p = Path(source)
    if p.is_dir():
        return "folder"
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
        return "image"
    return "unknown"


def preprocess(frame_bgr: np.ndarray, transform, device: torch.device) -> torch.Tensor:
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = square_center_bbox(h, w)
    cropped = frame_bgr[y0:y1, x0:x1]
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return transform(pil).unsqueeze(0).to(device)


@torch.no_grad()
def predict_topk(
    model: torch.nn.Module,
    frame_bgr: np.ndarray,
    transform,
    device: torch.device,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    x = preprocess(frame_bgr, transform, device)
    probs = torch.softmax(model(x), dim=1)[0]
    top_probs, top_idx = probs.topk(k)
    return top_probs.cpu().numpy(), top_idx.cpu().numpy()


def draw_overlay(
    frame: np.ndarray,
    class_names: list[str],
    top_probs: np.ndarray,
    top_idx: np.ndarray,
    arch: str,
    infer_ms: float,
) -> None:
    title = f"{arch.upper()} (ImageNet)  infer: {infer_ms:.0f} ms"
    cv2.putText(
        frame, title, (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
    )
    for rank, (p, idx) in enumerate(zip(top_probs, top_idx, strict=False)):
        name = class_names[int(idx)]
        text = f"{rank + 1}. {name}: {float(p):.2%}"
        y = 70 + rank * 32
        color = (40, 220, 40) if rank == 0 else (210, 210, 210)
        cv2.putText(
            frame, text, (12, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2,
        )
    cv2.putText(
        frame, "s: screenshot   q: quit",
        (12, frame.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
    )


def run_image_inference(
    cfg: InferConfig,
    image_paths: list[Path],
    save_dir: Path | None,
    show_window: bool = True,
) -> None:
    device = resolve_device(cfg.device)
    model, class_names, transform = build_pretrained_vgg(cfg.arch)
    model.to(device).eval()

    print(f"=== VGG ImageNet inference ({cfg.arch}, image source) ===")
    print(f"device: {device} | classes: {len(class_names)} | top-{cfg.top_k}")
    print(f"images: {len(image_paths)}")
    if show_window:
        print("Window keys: any to advance, q to quit.")
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving annotated images to: {save_dir}")

    try:
        for i, path in enumerate(image_paths):
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"[{i + 1}/{len(image_paths)}] cannot read: {path}")
                continue

            t0 = time.perf_counter()
            top_probs, top_idx = predict_topk(
                model=model,
                frame_bgr=frame,
                transform=transform,
                device=device,
                k=cfg.top_k,
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0

            print(f"\n[{i + 1}/{len(image_paths)}] {path.name}  [{infer_ms:.0f} ms]")
            for rank, (p, idx) in enumerate(zip(top_probs, top_idx, strict=False)):
                name = class_names[int(idx)]
                print(f"  {rank + 1}. {name}: {float(p):.2%}")

            draw_overlay(frame, class_names, top_probs, top_idx, cfg.arch, infer_ms)
            draw_crop_box(frame)

            if save_dir is not None:
                out_path = save_dir / f"pred_{path.stem}.jpg"
                cv2.imwrite(str(out_path), frame)

            if show_window:
                cv2.imshow("VGG ImageNet — image (any key: next, q: quit)", frame)
                key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    break
    finally:
        if show_window:
            cv2.destroyAllWindows()


def run_inference(cfg: InferConfig, save_dir: Path, record_mp4: bool) -> None:
    device = resolve_device(cfg.device)
    model, class_names, transform = build_pretrained_vgg(cfg.arch)
    model.to(device).eval()

    print(f"=== VGG ImageNet inference ({cfg.arch}) ===")
    print(f"device: {device}")
    print(f"classes: {len(class_names)} (ImageNet)")
    print(f"infer every {cfg.infer_every_n_frames} frame(s) | top-{cfg.top_k}")
    print("Press s to save screenshot, q to quit.")
    print(f"Output directory: {save_dir}")

    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Please check webcam access.")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    save_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    mp4_path: Path | None = None
    if record_mp4:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        ts_str = datetime.now(TAIPEI_TZ).strftime("%Y%m%d_%H%M%S")
        mp4_path = save_dir / f"inference_{ts_str}.mp4"
        writer = cv2.VideoWriter(str(mp4_path), fourcc, 20.0, (w, h))

    top_probs = np.zeros(cfg.top_k, dtype=np.float32)
    top_idx = np.zeros(cfg.top_k, dtype=np.int64)
    frame_idx = 0
    screenshot_count = 0
    infer_ms = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)

            if frame_idx % cfg.infer_every_n_frames == 0:
                t0 = time.perf_counter()
                top_probs, top_idx = predict_topk(
                    model=model,
                    frame_bgr=frame,
                    transform=transform,
                    device=device,
                    k=cfg.top_k,
                )
                infer_ms = (time.perf_counter() - t0) * 1000.0
                top_name = class_names[int(top_idx[0])]
                print(
                    f"[frame {frame_idx}] top-1: {top_name} "
                    f"({float(top_probs[0]):.2%})  [{infer_ms:.0f} ms]"
                )

            draw_overlay(frame, class_names, top_probs, top_idx, cfg.arch, infer_ms)
            draw_crop_box(frame)

            cv2.imshow("VGG ImageNet (s: screenshot, q: quit)", frame)
            if writer is not None:
                writer.write(frame)
            frame_idx += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                screenshot_count += 1
                shot_path = save_dir / f"shot_{screenshot_count}.jpg"
                cv2.imwrite(str(shot_path), frame)
                print(f"Screenshot saved: {shot_path}")
    finally:
        if writer is not None:
            writer.release()
            print(f"Video saved: {mp4_path}")
        if screenshot_count:
            print(f"Saved {screenshot_count} screenshot(s) to {save_dir}")
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VGG ImageNet inference (camera, image, or folder)")
    p.add_argument(
        "--source",
        type=str,
        default="camera",
        help="'camera' (default), an image file path, or a folder of images",
    )
    p.add_argument("--arch", type=str, default="vgg16", choices=available_archs())
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--infer-every-n-frames", type=int, default=2)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--no-record", action="store_true", help="(camera mode) disable mp4 recording")
    p.add_argument("--no-window", action="store_true", help="(image/folder mode) skip imshow window")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = InferConfig()
    cfg.arch = args.arch
    cfg.camera_index = args.camera_index
    cfg.device = args.device
    cfg.top_k = args.top_k
    cfg.infer_every_n_frames = args.infer_every_n_frames

    src_type = detect_source_type(args.source)
    if src_type == "camera":
        save_dir = Path(args.save_dir) if args.save_dir else cfg.save_dir
        run_inference(cfg, save_dir=save_dir, record_mp4=not args.no_record)
        return

    if src_type == "image":
        image_paths = [Path(args.source)]
    elif src_type == "folder":
        folder = Path(args.source)
        image_paths = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not image_paths:
            raise RuntimeError(f"No images (extensions {sorted(IMAGE_EXTS)}) found in {folder}")
    else:
        raise RuntimeError(
            f"Unknown source: {args.source!r}. "
            f"Use 'camera', an image file ({sorted(IMAGE_EXTS)}), or a folder."
        )

    save_dir = Path(args.save_dir) if args.save_dir else None
    run_image_inference(cfg, image_paths, save_dir=save_dir, show_window=not args.no_window)


if __name__ == "__main__":
    main()
