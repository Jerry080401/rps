from dataclasses import dataclass, field
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent

DEFAULT_TASK_NAME = "{{TASK_NAME}}"
DEFAULT_CLASS_NAMES = {{CLASS_NAMES}}
DEFAULT_IMG_SIZE = {{IMG_SIZE}}


@dataclass
class WorkspaceConfig:
    task_name: str = DEFAULT_TASK_NAME
    data_dir: Path = field(default_factory=lambda: WORKSPACE_DIR / "data")
    class_names: list[str] = field(default_factory=lambda: list(DEFAULT_CLASS_NAMES))
    img_size: int = DEFAULT_IMG_SIZE
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3
    val_ratio: float = 0.2
    seed: int = 42
    model_name: str = "tiny_cnn"
    base_channels: int = 32
    dropout: float = 0.25
    device: str = "auto"  # auto/cpu/cuda
    checkpoint_path: Path = field(
        default_factory=lambda: WORKSPACE_DIR / "checkpoints" / "best.pth"
    )
