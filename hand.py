from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

try:
    from cvzone.HandTrackingModule import HandDetector
except Exception:
    HandDetector = None


MODEL_PATH = Path("mini_alexnet_rpsng.pth")
DEFAULT_CLASS_NAMES = ["scissors", "rock", "paper", "ng"]
DEFAULT_IMG_SIZE = 32
SMOOTH_WINDOW = 10
CONFIDENCE_THRESHOLD = 0.72
MARGIN_THRESHOLD = 0.18
HAND_PADDING_RATIO = 0.30
HAND_DETECT_CONF = 0.75
HAND_TRACK_CONF = 0.60


class MiniAlexNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def load_model(model_path: Path, device: torch.device) -> tuple[nn.Module, list[str], int]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        class_names = list(checkpoint.get("class_names", DEFAULT_CLASS_NAMES))
        img_size = int(checkpoint.get("img_size", DEFAULT_IMG_SIZE))
    else:
        state_dict = checkpoint
        class_names = DEFAULT_CLASS_NAMES
        img_size = DEFAULT_IMG_SIZE

    model = MiniAlexNet(num_classes=len(class_names))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, class_names, img_size


def preprocess(frame_bgr: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    chw = np.transpose(normalized, (2, 0, 1))
    tensor = torch.from_numpy(chw).unsqueeze(0).to(device)
    return tensor


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    frame_bgr: np.ndarray,
    img_size: int,
    device: torch.device,
) -> np.ndarray:
    x = preprocess(frame_bgr, img_size, device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    return probs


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


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, img_size = load_model(MODEL_PATH, device)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Cannot open camera. Please check webcam access.")

    detector = None
    if HandDetector is not None:
        detector = HandDetector(
            maxHands=1,
            detectionCon=HAND_DETECT_CONF,
            minTrackCon=HAND_TRACK_CONF,
        )

    prob_history: deque[np.ndarray] = deque(maxlen=SMOOTH_WINDOW)

    print("=== Real-time Hand Gesture Recognition ===")
    print(f"model: {MODEL_PATH}")
    print(f"device: {device}")
    print(
        "hand detector:",
        "enabled (ROI crop)"
        if detector is not None
        else "disabled (full-frame fallback)",
    )
    print("Press q to quit.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            roi_for_model = frame
            roi_rect = None
            hand_found = True

            if detector is not None:
                hands, _ = detector.findHands(frame, draw=False, flipType=False)
                if hands:
                    bbox = tuple(int(v) for v in hands[0]["bbox"])
                    roi_for_model, roi_rect = crop_hand_region(
                        frame,
                        bbox,
                        HAND_PADDING_RATIO,
                    )
                    if roi_for_model.size == 0:
                        hand_found = False
                else:
                    hand_found = False

            if hand_found:
                probs = predict_proba(model, roi_for_model, img_size, device)
                prob_history.append(probs)
            else:
                prob_history.clear()

            display_label = "no hand"
            top_conf = 0.0
            margin = 0.0
            color = (255, 180, 0)

            if prob_history:
                avg_probs = np.mean(np.stack(prob_history, axis=0), axis=0)
                top_idx = int(np.argmax(avg_probs))
                top_conf = float(avg_probs[top_idx])
                second_conf = (
                    float(np.partition(avg_probs, -2)[-2])
                    if len(avg_probs) >= 2
                    else 0.0
                )
                margin = top_conf - second_conf

                if top_conf >= CONFIDENCE_THRESHOLD and margin >= MARGIN_THRESHOLD:
                    display_label = class_names[top_idx]
                    color = (40, 220, 40)
                else:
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
                f"Conf: {top_conf:.2f}  Margin: {margin:.2f}",
                (20, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Thresholds: conf>={CONFIDENCE_THRESHOLD:.2f}, margin>={MARGIN_THRESHOLD:.2f}",
                (20, 116),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (220, 220, 220),
                2,
            )
            cv2.putText(
                frame,
                f"Window={SMOOTH_WINDOW} | q: quit",
                (20, 146),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (220, 220, 220),
                2,
            )

            cv2.imshow("Hand Gesture Recognition (q to quit)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
