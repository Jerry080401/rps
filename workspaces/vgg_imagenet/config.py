from dataclasses import dataclass, field
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent


@dataclass
class InferConfig:
    arch: str = "vgg16"
    camera_index: int = 0
    device: str = "auto"
    top_k: int = 3
    infer_every_n_frames: int = 2
    save_dir: Path = field(
        default_factory=lambda: WORKSPACE_DIR / "outputs" / "infer_results"
    )
