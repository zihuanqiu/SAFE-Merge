"""ObjectNet dataset loader and metadata helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
import os
from torchvision.datasets import ImageFolder

DEFAULT_OBJECTNET_ROOT = os.path.join(os.getenv("SAFE_DATA_ROOT", "data"), "objectnet-1.0")


def _metadata_dir(root: str = DEFAULT_OBJECTNET_ROOT) -> Path:
    return Path(root) / "mappings"


def _load_objectnet_metadata(
    root: str = DEFAULT_OBJECTNET_ROOT,
) -> Tuple[List[str], Dict[str, int], Dict[str, str], Dict[str, str]]:
    metadata = _metadata_dir(root)
    with open(metadata / "folder_to_objectnet_label.json", "r") as f:
        folder_to_label = json.load(f)
    with open(metadata / "objectnet_to_imagenet_1k.json", "r") as f:
        objectnet_to_imagenet = json.load(f)

    valid_labels = set(objectnet_to_imagenet.keys())
    folder_names = sorted(
        folder_name
        for folder_name, label in folder_to_label.items()
        if label in valid_labels
    )
    folder_to_idx = {folder_name: idx for idx, folder_name in enumerate(folder_names)}
    folder_to_imagenet_label = {
        folder_name: objectnet_to_imagenet[folder_to_label[folder_name]]
        for folder_name in folder_names
    }
    return folder_names, folder_to_idx, folder_to_label, folder_to_imagenet_label


def get_objectnet_classnames(
    root: str = DEFAULT_OBJECTNET_ROOT,
    use_imagenet_classnames: bool = False,
) -> List[str]:
    """Return class names aligned with the standard 113-class ObjectNet protocol.

    Args:
        root: ObjectNet dataset root.
        use_imagenet_classnames: If True, use the ImageNet class names from
            objectnet_to_imagenet_1k.json. If False, use ObjectNet's own labels.
    """
    folder_names, _, folder_to_label, folder_to_imagenet_label = _load_objectnet_metadata(
        root
    )
    label_map = folder_to_imagenet_label if use_imagenet_classnames else folder_to_label
    return [label_map[name].lower() for name in folder_names]


def crop(img: Image.Image) -> Image.Image:
    width, height = img.size
    crop_area = (2, 2, width - 2, height - 2)
    return img.crop(crop_area)


class ObjectNetImageFolder(ImageFolder):
    def __init__(self, label_map: Dict[str, int], path: str, transform):
        self.label_map = label_map
        super().__init__(path, transform=transform)
        self.samples = [
            sample
            for sample in self.samples
            if Path(sample[0]).parent.name in self.label_map
        ]
        self.imgs = self.samples

    def __getitem__(self, index):
        path, _ = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        label = Path(path).parent.name
        return {
            "image": sample,
            "label": self.label_map[label],
            "image_path": path,
        }


def load_objectnet(root: str = DEFAULT_OBJECTNET_ROOT):
    """Load ObjectNet using the standard 113-class ImageNet-mapped protocol.

    Expected layout:
        data/objectnet-1.0/images/<objectnet_folder_name>/*.jpg
    """
    _, folder_to_idx, _, _ = _load_objectnet_metadata(root)
    return ObjectNetImageFolder(
        label_map=folder_to_idx,
        path=f"{root}/images",
        transform=crop,
    )
