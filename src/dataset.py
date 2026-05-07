"""BCCD dataset loader for blood cell segmentation.

Parses Pascal VOC-style XML annotations into binary masks (cell vs. background)
by filling object bounding boxes. Supports albumentations transforms with
separate train and validation pipelines.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


# Image size used by the UNet encoder. Kept here so train/val pipelines stay aligned.
IMAGE_SIZE: int = 256

# ImageNet statistics — encoder is ResNet34 pretrained on ImageNet.
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_train_transforms(image_size: int = IMAGE_SIZE) -> A.Compose:
    """Build the augmentation pipeline applied during training.

    Args:
        image_size: Square output size in pixels.

    Returns:
        An albumentations ``Compose`` that resizes, augments, normalizes,
        and converts both image and mask to PyTorch tensors.
    """
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transforms(image_size: int = IMAGE_SIZE) -> A.Compose:
    """Build the deterministic pipeline applied during validation/inference.

    Args:
        image_size: Square output size in pixels.

    Returns:
        An albumentations ``Compose`` with resize + normalize only.
    """
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def parse_voc_xml(xml_path: Path) -> Tuple[int, int, List[Tuple[int, int, int, int]]]:
    """Parse a Pascal VOC XML annotation file.

    Args:
        xml_path: Path to the ``.xml`` annotation file.

    Returns:
        A tuple ``(width, height, boxes)`` where ``boxes`` is a list of
        ``(xmin, ymin, xmax, ymax)`` integer tuples.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width = int(size_node.findtext("width", default="0"))
    height = int(size_node.findtext("height", default="0"))

    boxes: List[Tuple[int, int, int, int]] = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = int(float(bnd.findtext("xmin", default="0")))
        ymin = int(float(bnd.findtext("ymin", default="0")))
        xmax = int(float(bnd.findtext("xmax", default="0")))
        ymax = int(float(bnd.findtext("ymax", default="0")))
        boxes.append((xmin, ymin, xmax, ymax))

    return width, height, boxes


def build_mask_from_boxes(
    height: int,
    width: int,
    boxes: List[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Construct a binary mask by filling each bounding box.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        boxes: Iterable of ``(xmin, ymin, xmax, ymax)`` tuples.

    Returns:
        A ``uint8`` array of shape ``(H, W)`` with values in {0, 1}.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for xmin, ymin, xmax, ymax in boxes:
        xmin = max(0, min(xmin, width))
        xmax = max(0, min(xmax, width))
        ymin = max(0, min(ymin, height))
        ymax = max(0, min(ymax, height))
        if xmax > xmin and ymax > ymin:
            mask[ymin:ymax, xmin:xmax] = 1
    return mask


class BCCDDataset(Dataset):
    """BCCD blood cell segmentation dataset.

    Loads JPEG images from ``<root>/JPEGImages`` and Pascal VOC XML
    annotations from ``<root>/Annotations``. Bounding boxes are rasterized
    into a single binary foreground mask (cell vs. background).

    Args:
        root_dir: Root directory containing ``JPEGImages/`` and
            ``Annotations/`` subdirectories.
        split: One of ``"train"`` or ``"val"``. Controls which transform
            pipeline is used and is shown in ``__repr__``.
        image_ids: Optional explicit list of stems (filename without
            extension). When ``None``, all images in ``JPEGImages`` are used.
        transforms: Optional override for the albumentations pipeline.
            When ``None``, the default pipeline for ``split`` is selected.
        image_size: Square size used by the default transforms.
    """

    def __init__(
        self,
        root_dir: str | os.PathLike[str],
        split: str = "train",
        image_ids: Optional[List[str]] = None,
        transforms: Optional[A.Compose] = None,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")

        self.root_dir: Path = Path(root_dir)
        self.images_dir: Path = self.root_dir / "JPEGImages"
        self.annotations_dir: Path = self.root_dir / "Annotations"
        self.split: str = split
        self.image_size: int = image_size

        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.annotations_dir.is_dir():
            raise FileNotFoundError(
                f"Annotations directory not found: {self.annotations_dir}"
            )

        self.image_ids: List[str] = (
            sorted(image_ids)
            if image_ids is not None
            else self._discover_ids()
        )

        if transforms is None:
            self.transforms: A.Compose = (
                get_train_transforms(image_size)
                if split == "train"
                else get_val_transforms(image_size)
            )
        else:
            self.transforms = transforms

    def _discover_ids(self) -> List[str]:
        """Return sorted stems of all images that also have an XML annotation."""
        ids: List[str] = []
        for path in sorted(self.images_dir.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            stem = path.stem
            if (self.annotations_dir / f"{stem}.xml").exists():
                ids.append(stem)
        return ids

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.image_ids)

    def _load_image(self, stem: str) -> np.ndarray:
        """Load an RGB image by filename stem."""
        for ext in (".jpg", ".jpeg", ".png"):
            path = self.images_dir / f"{stem}{ext}"
            if path.exists():
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise IOError(f"Failed to read image: {path}")
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        raise FileNotFoundError(f"No image found for stem {stem!r}")

    def _load_mask(self, stem: str, height: int, width: int) -> np.ndarray:
        """Build the binary mask for a sample from its XML annotation."""
        xml_path = self.annotations_dir / f"{stem}.xml"
        xml_w, xml_h, boxes = parse_voc_xml(xml_path)
        # Trust the actual image dimensions — XML <size> can be wrong.
        h = height if height > 0 else xml_h
        w = width if width > 0 else xml_w
        return build_mask_from_boxes(h, w, boxes)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """Return a single sample.

        Args:
            index: Sample index in ``[0, len(self))``.

        Returns:
            Dict with keys:
                - ``image``: ``FloatTensor`` of shape ``(3, H, W)``, normalized.
                - ``mask``: ``FloatTensor`` of shape ``(1, H, W)`` in {0.0, 1.0}.
        """
        stem = self.image_ids[index]
        image = self._load_image(stem)
        mask = self._load_mask(stem, height=image.shape[0], width=image.shape[1])

        augmented = self.transforms(image=image, mask=mask)
        image_tensor: torch.Tensor = augmented["image"].float()
        mask_tensor: torch.Tensor = augmented["mask"].float()
        if mask_tensor.ndim == 2:
            mask_tensor = mask_tensor.unsqueeze(0)

        return {"image": image_tensor, "mask": mask_tensor}

    def __repr__(self) -> str:
        """Compact summary of the dataset."""
        return (
            f"{self.__class__.__name__}("
            f"split={self.split!r}, "
            f"size={len(self)}, "
            f"root={str(self.root_dir)!r})"
        )
