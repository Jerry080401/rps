import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from core.training import resolve_device

from config import DEFAULT_CLASS_NAMES, WORKSPACE_DIR, InferConfig
from models import build_model

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

HAND_LANDMARKER_MODEL = WORKSPACE_DIR / "hand_landmarker.task"


def preprocess(frame_bgr: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    chw = np.transpose(normalized, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0).to(device)


@torch.no_grad()
def predict_proba(
    model: torch.nn.Module,
    frame_bgr: np.ndarray,
    img_size: int,
    device: torch.device,
    temperature: float = 1.8,
) -> np.ndarray:
    x = preprocess(frame_bgr, img_size, device)
    logits = model(x).to(torch.float64)
    scaled = logits / max(temperature, 1e-8)
    probs = torch.softmax(scaled, dim=1)[0]
    probs = probs.clamp(min=1e-8)
    probs = probs / probs.sum()
    return probs.cpu().numpy()


def bbox_from_landmarks(
    landmarks: list, frame_w: int, frame_h: int,
) -> tuple[int, int, int, int]:
    xs = [lm.x * frame_w for lm in landmarks]
    ys = [lm.y * frame_h for lm in landmarks]
    x_min, x_max = int(min(xs)), int(max(xs))
    y_min, y_max = int(min(ys)), int(max(ys))
    return x_min, y_min, x_max - x_min, y_max - y_min


def crop_hand_region(
    frame: np.ndarray,
    bbox_xywh: tuple[int, int, int, int],
    padding_ratio: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    x, y, w, h = bbox_xywh
    pad = int(max(w, h) * padding_ratio)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame.shape[1], x + w + pad)
    y2 = min(frame.shape[0], y + h + pad)
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def load_model(cfg: InferConfig) -> tuple[torch.nn.Module, list[str], int, torch.device]:
    device = resolve_device(cfg.device)
    if not cfg.model_path.exists():
        raise FileNotFoundError(f"Model not found: {cfg.model_path}")

    checkpoint = torch.load(cfg.model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        model_name = str(checkpoint.get("model_name", "mini_alexnet"))
        kwargs = checkpoint.get("model_kwargs", {})
        class_names = [str(x) for x in checkpoint.get("class_names", DEFAULT_CLASS_NAMES)]
        img_size = int(checkpoint.get("img_size", 64))
    else:
        raise RuntimeError("Checkpoint must contain model_state_dict")

    model = build_model(
        model_name=model_name,
        num_classes=len(class_names),
        dropout=float(kwargs.get("dropout", 0.5)),
        base_channels=int(kwargs.get("base_channels", 64)),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, class_names, img_size, device


def run_inference(cfg: InferConfig, save_dir: Path | None = None, record_mp4: bool = True) -> None:
    model, class_names, img_size, device = load_model(cfg)

    camera = cv2.VideoCapture(cfg.camera_index)
    if not camera.isOpened():
        raise RuntimeError("Cannot open camera. Please check webcam access.")
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if save_dir is None:
        save_dir = WORKSPACE_DIR / "outputs" / "infer_results"
    save_dir.mkdir(parents=True, exist_ok=True)
    frame_w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_writer = None
    if record_mp4:
        video_path = save_dir / "inference_output.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, (frame_w, frame_h))

    screenshot_count = 0

    hands_detector = None
    if cfg.use_hand_detector:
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
            min_hand_detection_confidence=cfg.hand_detect_conf,
            min_tracking_confidence=cfg.hand_track_conf,
        )
        hands_detector = HandLandmarker.create_from_options(options)

    ema_probs: np.ndarray | None = None
    stable_idx: int | None = None
    pending_idx: int | None = None
    pending_steps = 0
    no_hand_frames = 0
    frame_idx = 0
    top_conf = 0.0
    second_conf = 0.0
    margin = 0.0

    print("=== Real-time Hand Gesture Recognition ===")
    print(f"model: {cfg.model_path}")
    print(f"classes: {class_names}")
    print(f"img_size: {img_size} | device: {device}")
    print(
        "hand detector:",
        "mediapipe (ROI crop)" if hands_detector is not None else "disabled (full-frame fallback)",
    )
    print("Press s to save screenshot, q to quit.")
    print(f"Output directory: {save_dir}")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            roi_for_model = frame
            roi_rect = None
            hand_found = True

            if hands_detector is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = hands_detector.detect(mp_image)
                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    h_frame, w_frame = frame.shape[:2]
                    bbox = bbox_from_landmarks(landmarks, w_frame, h_frame)
                    roi_for_model, roi_rect = crop_hand_region(
                        frame=frame,
                        bbox_xywh=bbox,
                        padding_ratio=cfg.hand_padding_ratio,
                    )
                    if roi_for_model.size == 0:
                        hand_found = False
                else:
                    hand_found = False

            if hand_found:
                no_hand_frames = 0
            else:
                no_hand_frames += 1

            display_label = "no hand"
            color = (255, 180, 0)

            should_infer = hand_found and (frame_idx % cfg.infer_every_n_frames == 0)
            if should_infer:
                probs = predict_proba(
                    model=model,
                    frame_bgr=roi_for_model,
                    img_size=img_size,
                    device=device,
                    temperature=cfg.prob_temperature,
                )
                if ema_probs is None:
                    ema_probs = probs.copy()
                else:
                    ema_probs = cfg.ema_alpha * probs + (1.0 - cfg.ema_alpha) * ema_probs

                top_idx = int(np.argmax(ema_probs))
                top_conf = float(ema_probs[top_idx])
                second_conf = (
                    float(np.partition(ema_probs, -2)[-2]) if len(ema_probs) >= 2 else 0.0
                )
                margin = top_conf - second_conf

                is_confident = (
                    top_conf >= cfg.confidence_threshold and margin >= cfg.margin_threshold
                )
                if is_confident:
                    if pending_idx == top_idx:
                        pending_steps += 1
                    else:
                        pending_idx = top_idx
                        pending_steps = 1

                    required_steps = (
                        cfg.init_confirm_steps
                        if stable_idx is None
                        else cfg.switch_confirm_steps
                    )
                    if pending_steps >= required_steps:
                        stable_idx = top_idx
                else:
                    pending_idx = None
                    pending_steps = 0

            if no_hand_frames >= cfg.no_hand_reset_frames:
                ema_probs = None
                stable_idx = None
                pending_idx = None
                pending_steps = 0
                top_conf = 0.0
                second_conf = 0.0
                margin = 0.0

            if no_hand_frames >= cfg.no_hand_reset_frames:
                display_label = "no hand"
                color = (255, 180, 0)
            elif stable_idx is not None:
                display_label = class_names[stable_idx]
                color = (40, 220, 40)
            elif hand_found:
                display_label = "uncertain"
                color = (0, 180, 255)

            if roi_rect is not None:
                x1, y1, x2, y2 = roi_rect
                cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 200, 255), 2)

            cv2.putText(
                frame,
                f"Gesture: {display_label}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                color,
                2,
            )
            cv2.putText(
                frame,
                (
                    f"Conf: {top_conf:.4f} ({top_conf * 100:.2f}%)  "
                    f"Top2: {second_conf:.4f}  Margin: {margin:.4f}"
                ),
                (20, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                (
                    f"Thresholds conf>={cfg.confidence_threshold:.2f} "
                    f"margin>={cfg.margin_threshold:.2f} "
                    f"sample=1/{cfg.infer_every_n_frames}"
                ),
                (20, 116),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (220, 220, 220),
                2,
            )
            cv2.putText(
                frame,
                (
                    f"EMA={cfg.ema_alpha:.2f} confirm(init/switch)="
                    f"{cfg.init_confirm_steps}/{cfg.switch_confirm_steps} | q: quit"
                ),
                (20, 146),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                2,
            )

            cv2.imshow("Hand Gesture Recognition (s: screenshot, q: quit)", frame)
            if video_writer is not None:
                video_writer.write(frame)
            frame_idx += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                screenshot_count += 1
                img_path = save_dir / f"test_{screenshot_count}.jpg"
                cv2.imwrite(str(img_path), frame)
                print(f"Screenshot saved: {img_path}")
    finally:
        if video_writer is not None:
            video_writer.release()
            print(f"Video saved: {save_dir / 'inference_output.mp4'}")
        if screenshot_count > 0:
            print(f"Saved {screenshot_count} screenshot(s) to {save_dir}")
        if hands_detector is not None:
            hands_detector.close()
        camera.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time hand gesture inference")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")

    p.add_argument("--confidence-threshold", type=float, default=0.72)
    p.add_argument("--margin-threshold", type=float, default=0.18)
    p.add_argument("--prob-temperature", type=float, default=1.8)
    p.add_argument("--hand-padding-ratio", type=float, default=0.30)
    p.add_argument("--hand-detect-conf", type=float, default=0.75)
    p.add_argument("--hand-track-conf", type=float, default=0.60)
    p.add_argument("--infer-every-n-frames", type=int, default=1)
    p.add_argument("--ema-alpha", type=float, default=0.65)
    p.add_argument("--init-confirm-steps", type=int, default=1)
    p.add_argument("--switch-confirm-steps", type=int, default=2)
    p.add_argument("--no-hand-reset-frames", type=int, default=6)
    p.add_argument("--disable-hand-detector", action="store_true")
    p.add_argument("--save-dir", type=str, default=None, help="Directory for screenshots and video")
    p.add_argument("--no-record", action="store_true", help="Disable mp4 video recording")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = InferConfig()

    if args.model_path:
        cfg.model_path = Path(args.model_path)
    cfg.camera_index = args.camera_index
    cfg.device = args.device
    cfg.confidence_threshold = args.confidence_threshold
    cfg.margin_threshold = args.margin_threshold
    cfg.prob_temperature = args.prob_temperature
    cfg.hand_padding_ratio = args.hand_padding_ratio
    cfg.hand_detect_conf = args.hand_detect_conf
    cfg.hand_track_conf = args.hand_track_conf
    cfg.infer_every_n_frames = args.infer_every_n_frames
    cfg.ema_alpha = args.ema_alpha
    cfg.init_confirm_steps = args.init_confirm_steps
    cfg.switch_confirm_steps = args.switch_confirm_steps
    cfg.no_hand_reset_frames = args.no_hand_reset_frames
    cfg.use_hand_detector = not args.disable_hand_detector

    save_dir = Path(args.save_dir) if args.save_dir else None
    run_inference(cfg, save_dir=save_dir, record_mp4=not args.no_record)


if __name__ == "__main__":
    main()
