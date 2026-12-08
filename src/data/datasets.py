"""Dataset and DataLoader construction shared by every training experiment."""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from src.data.transforms import build_transforms
from src.utils.io import CLASS_NAMES, SUPPORTED_EXTENSIONS
from src.utils.paths import DATASET_ROOT, resolve_path
from src.utils.seed import seed_worker

CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}   # {'fake': 0, 'real': 1}
SPLITS = ("train", "valid")


def load_image(path):
    """Same decoding as the attack/evaluation pipeline (load_clean_uint8): EXIF-corrected RGB."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def build_dataset(root, split, transform):
    """ImageFolder for root/<split>, asserting the project class mapping."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'. Available: {SPLITS} (no test split is defined yet).")

    split_dir = Path(root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    dataset = datasets.ImageFolder(
        root=split_dir, transform=transform, loader=load_image,
        is_valid_file=lambda p: Path(p).suffix.lower() in SUPPORTED_EXTENSIONS,
    )
    if dataset.class_to_idx != CLASS_TO_IDX:
        raise RuntimeError(
            f"Unexpected class mapping {dataset.class_to_idx} in {split_dir}; expected {CLASS_TO_IDX}."
        )
    return dataset


def limit_per_class(dataset, n):
    """Deterministic subset: the first n images (sorted order) of each class."""
    counts = {}
    indices = []
    for i, (_, label) in enumerate(dataset.samples):
        if counts.get(label, 0) < n:
            indices.append(i)
            counts[label] = counts.get(label, 0) + 1
    return Subset(dataset, indices)


def make_loader(dataset, batch_size, shuffle, num_workers, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    # A final training batch of one image would crash BatchNorm; drop it only in that case.
    drop_last = shuffle and len(dataset) % batch_size == 1
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=drop_last,
    )


def get_dataloaders(data_cfg, seed):
    """
    (train_loader, val_loader).

    Train images come from data_cfg['train_root'] (the clean dataset by default; a corrupted or
    poisoned dataset can be configured later). Validation ALWAYS uses the clean raw 'valid' split,
    so training data can never leak into or be mixed with validation data.
    """
    train_root = resolve_path(data_cfg.get("train_root") or DATASET_ROOT)

    train_set = build_dataset(train_root, "train", build_transforms(data_cfg, train=True))
    val_set = build_dataset(DATASET_ROOT, "valid", build_transforms(data_cfg, train=False))

    limit = data_cfg.get("limit_per_class")
    if limit:
        train_set = limit_per_class(train_set, int(limit))
        val_set = limit_per_class(val_set, int(limit))

    print(f"Class mapping: {CLASS_TO_IDX}")
    print(f"Train: {len(train_set):,} images from {train_root / 'train'}")
    print(f"Valid: {len(val_set):,} images from {DATASET_ROOT / 'valid'}")

    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])
    return (
        make_loader(train_set, batch_size, True, num_workers, seed),
        make_loader(val_set, batch_size, False, num_workers, seed),
    )
