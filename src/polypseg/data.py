from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ImageMaskPair:
    image_path: Path
    mask_path: Path

    @property
    def image_id(self) -> str:
        return self.image_path.stem


def resolve_dataset_root(dataset_root: str | Path) -> Path:
    """Accept either the dataset folder itself or its parent directory."""
    root = Path(dataset_root)
    candidates = [root, root / "Kvasir-SEG"]
    for candidate in candidates:
        if (candidate / "images").exists() and (candidate / "masks").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find Kvasir-SEG dataset. Expected images/ and masks/ under "
        f"{root} or {root / 'Kvasir-SEG'}."
    )


def discover_pairs(dataset_root: str | Path) -> list[ImageMaskPair]:
    """Match every image with the mask that has the same stem."""
    root = resolve_dataset_root(dataset_root)
    images_dir = root / "images"
    masks_dir = root / "masks"

    image_paths = sorted(
        path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    mask_map = {
        path.stem: path for path in masks_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    }

    pairs = [
        ImageMaskPair(image_path=image_path, mask_path=mask_map[image_path.stem])
        for image_path in image_paths
        if image_path.stem in mask_map
    ]

    if not pairs:
        raise RuntimeError(f"No image/mask pairs found under {root}.")
    return pairs


def validate_split(split: dict[str, list[ImageMaskPair]], all_pairs: Iterable[ImageMaskPair]) -> None:
    """Ensure the split is a true partition with no overlap between subsets."""
    expected_ids = {pair.image_id for pair in all_pairs}
    split_ids = {
        split_name: {pair.image_id for pair in split_pairs}
        for split_name, split_pairs in split.items()
    }

    intersections = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]
    for left, right in intersections:
        overlap = split_ids[left] & split_ids[right]
        if overlap:
            raise ValueError(f"Data leakage detected between {left} and {right}: {sorted(overlap)[:5]}")

    covered_ids = split_ids["train"] | split_ids["val"] | split_ids["test"]
    if covered_ids != expected_ids:
        missing_ids = expected_ids - covered_ids
        extra_ids = covered_ids - expected_ids
        raise ValueError(
            "Split does not cover the dataset correctly. "
            f"Missing ids: {sorted(missing_ids)[:5]}, extra ids: {sorted(extra_ids)[:5]}"
        )


def save_split_manifest(split: dict[str, list[ImageMaskPair]], split_path: str | Path) -> Path:
    """Persist the exact train/val/test ids so all runs reuse the same partition."""
    path = Path(split_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        split_name: sorted(pair.image_id for pair in split_pairs)
        for split_name, split_pairs in split.items()
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return path


def load_split_manifest(
    pairs: Iterable[ImageMaskPair],
    split_path: str | Path,
) -> dict[str, list[ImageMaskPair]]:
    """Rebuild a split from a saved manifest and verify the ids still exist."""
    path = Path(split_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    pair_list = list(pairs)
    pair_map = {pair.image_id: pair for pair in pair_list}
    if len(pair_map) != len(pair_list):
        raise ValueError("Image ids must be unique to reconstruct a saved split manifest.")

    split = {
        split_name: [pair_map[image_id] for image_id in payload[split_name]]
        for split_name in ("train", "val", "test")
    }
    validate_split(split, pair_list)
    return split


def split_pairs(
    pairs: Iterable[ImageMaskPair],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, list[ImageMaskPair]]:
    if val_fraction <= 0 or test_fraction <= 0:
        raise ValueError("Validation and test fractions must both be positive.")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("Validation and test fractions must sum to less than 1.")

    pair_list = list(pairs)
    rng = np.random.default_rng(seed)
    # Shuffle once with a fixed seed so the split is reproducible before it is saved.
    indices = rng.permutation(len(pair_list))

    test_count = int(round(len(pair_list) * test_fraction))
    val_count = int(round(len(pair_list) * val_fraction))
    train_count = len(pair_list) - val_count - test_count

    if train_count <= 0:
        raise ValueError("Not enough samples left for training after the requested split.")

    train_indices = indices[:train_count]
    val_indices = indices[train_count : train_count + val_count]
    test_indices = indices[train_count + val_count :]

    return {
        "train": [pair_list[index] for index in train_indices],
        "val": [pair_list[index] for index in val_indices],
        "test": [pair_list[index] for index in test_indices],
    }


def create_or_load_split(
    pairs: Iterable[ImageMaskPair],
    val_fraction: float,
    test_fraction: float,
    seed: int,
    split_path: str | Path | None = None,
) -> dict[str, list[ImageMaskPair]]:
    """Create a deterministic split once, then keep reusing it across runs."""
    pair_list = list(pairs)

    if split_path is not None and Path(split_path).exists():
        return load_split_manifest(pair_list, split_path)

    split = split_pairs(
        pairs=pair_list,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    validate_split(split, pair_list)

    if split_path is not None:
        save_split_manifest(split, split_path)
    return split


def build_transforms(
    image_size: int,
    training: bool,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> A.Compose:
    transforms: list[A.BasicTransform] = [
        A.Resize(image_size, image_size),
    ]

    if training:
        transforms.extend(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    translate_percent=(-0.05, 0.05),
                    scale=(0.90, 1.10),
                    rotate=(-15, 15),
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(p=0.5),
            ]
        )

    transforms.extend(
        [
            A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )
    return A.Compose(transforms)


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    """Invert ImageNet normalization so saved figures look like the original image."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=image_tensor.dtype, device=image_tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=image_tensor.dtype, device=image_tensor.device).view(3, 1, 1)
    image = image_tensor * std + mean
    return image.detach().cpu().permute(1, 2, 0).numpy().clip(0.0, 1.0)


class KvasirSegDataset(Dataset[dict[str, torch.Tensor | str]]):
    """Dataset that returns a transformed image, binary mask, and image id."""
    def __init__(self, pairs: list[ImageMaskPair], transform: A.Compose) -> None:
        self.pairs = pairs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        pair = self.pairs[index]
        image = cv2.imread(str(pair.image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(pair.mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(f"Could not read image {pair.image_path}")
        if mask is None:
            raise FileNotFoundError(f"Could not read mask {pair.mask_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Kvasir masks are stored as grayscale images; threshold them into {0, 1}.
        mask = (mask > 127).astype(np.float32)

        transformed = self.transform(image=image, mask=mask)
        mask_tensor = transformed["mask"].float().unsqueeze(0)

        return {
            "image": transformed["image"].float(),
            "mask": mask_tensor,
            "image_id": pair.image_id,
        }
