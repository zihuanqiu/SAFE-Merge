"""ImageNet-style dataset loaders."""

import os
from torchvision.datasets import ImageFolder

DEFAULT_IMAGENET_VAL_ROOT = os.path.join(os.getenv("SAFE_DATA_ROOT", "data"), "ImageNet/val")
DEFAULT_IMAGENET_R_ROOT = os.path.join(os.getenv("SAFE_DATA_ROOT", "data"), "imagenet-r")


def load_imagenet_val(root: str = DEFAULT_IMAGENET_VAL_ROOT) -> ImageFolder:
    return ImageFolder(root=root)


def load_imagenet_r(root: str = DEFAULT_IMAGENET_R_ROOT) -> ImageFolder:
    return ImageFolder(root=root)
