import torch
import torch.nn as nn


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int, base_channels: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class SmallAlexNet(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.5, base_channels: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(192 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# Add your own network for new tasks:
# class CustomNet(nn.Module):
#     ...
# MODEL_REGISTRY["custom_net"] = CustomNet


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "tiny_cnn": TinyCNN,
    "small_alexnet": SmallAlexNet,
}


def available_models() -> list[str]:
    return sorted(MODEL_REGISTRY.keys())


def create_model(
    model_name: str,
    num_classes: int,
    base_channels: int = 32,
    dropout: float = 0.25,
) -> nn.Module:
    key = model_name.strip().lower()
    if key not in MODEL_REGISTRY:
        names = ", ".join(available_models())
        raise ValueError(f"Unknown model '{model_name}'. Available models: {names}")
    return MODEL_REGISTRY[key](num_classes=num_classes, base_channels=base_channels, dropout=dropout)
