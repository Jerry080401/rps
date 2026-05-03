import torch.nn as nn
from torchvision import models as tvm
from torchvision import transforms as T
from torchvision.models import (
    VGG11_BN_Weights,
    VGG11_Weights,
    VGG13_BN_Weights,
    VGG13_Weights,
    VGG16_BN_Weights,
    VGG16_Weights,
    VGG19_BN_Weights,
    VGG19_Weights,
)
from torchvision.transforms import Compose


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


VGG_REGISTRY: dict = {
    "vgg11":    (tvm.vgg11,    VGG11_Weights.IMAGENET1K_V1),
    "vgg11_bn": (tvm.vgg11_bn, VGG11_BN_Weights.IMAGENET1K_V1),
    "vgg13":    (tvm.vgg13,    VGG13_Weights.IMAGENET1K_V1),
    "vgg13_bn": (tvm.vgg13_bn, VGG13_BN_Weights.IMAGENET1K_V1),
    "vgg16":    (tvm.vgg16,    VGG16_Weights.IMAGENET1K_V1),
    "vgg16_bn": (tvm.vgg16_bn, VGG16_BN_Weights.IMAGENET1K_V1),
    "vgg19":    (tvm.vgg19,    VGG19_Weights.IMAGENET1K_V1),
    "vgg19_bn": (tvm.vgg19_bn, VGG19_BN_Weights.IMAGENET1K_V1),
}


def available_archs() -> list[str]:
    return sorted(VGG_REGISTRY.keys())


def build_inference_transform() -> Compose:
    return T.Compose([
        T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_pretrained_vgg(arch: str) -> tuple[nn.Module, list[str], Compose]:
    key = arch.strip().lower()
    if key not in VGG_REGISTRY:
        names = ", ".join(available_archs())
        raise ValueError(f"Unknown VGG arch '{arch}'. Available: {names}")
    factory, weights = VGG_REGISTRY[key]
    model = factory(weights=weights)
    class_names = [str(c) for c in weights.meta["categories"]]
    transform = build_inference_transform()
    return model, class_names, transform
