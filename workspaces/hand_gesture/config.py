from dataclasses import dataclass, field
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent

DEFAULT_CLASS_NAMES = ["scissors", "rock", "paper", "ng"]
DEFAULT_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


@dataclass
class TrainConfig:
    data_dir: Path = field(default_factory=lambda: WORKSPACE_DIR / "data")
    class_names: list[str] = field(default_factory=lambda: list(DEFAULT_CLASS_NAMES))
    video_exts: tuple[str, ...] = DEFAULT_VIDEO_EXTS
    img_size: int = 100
    frame_stride: int = 5
    max_frames_per_video: int = 900
    val_ratio: float = 0.2
    split_strategy: str = "frame"
    seed: int = 42
    model_name: str = "mini_alexnet"
    dropout: float = 0.5
    base_channels: int = 64
    epochs: int = 25
    batch_size: int = 128
    lr: float = 1e-3
    device: str = "auto"


@dataclass
class InferConfig:
    model_path: Path = field(default_factory=lambda: WORKSPACE_DIR / "outputs" / "mini_alexnet.pth")
    camera_index: int = 0
    device: str = "auto"
    confidence_threshold: float = 0.72
    margin_threshold: float = 0.18
    prob_temperature: float = 1.8
    hand_padding_ratio: float = 0.30
    hand_detect_conf: float = 0.75
    hand_track_conf: float = 0.60
    infer_every_n_frames: int = 1
    ema_alpha: float = 0.65
    init_confirm_steps: int = 1
    switch_confirm_steps: int = 2
    no_hand_reset_frames: int = 6
    use_hand_detector: bool = True
