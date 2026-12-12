"""Dataset and DataLoader construction shared by every training experiment."""

import csv
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from src.data.splits import members, raw_split_dir
from src.data.transforms import build_transforms
from src.utils.io import CLASS_NAMES, SUPPORTED_EXTENSIONS
from src.utils.paths import DATASET_ROOT, resolve_path
from src.utils.seed import seed_worker

CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}   # {'fake': 0, 'real': 1}
SPLITS = ("train", "valid", "test")


def load_image(path):
    """Same decoding as the attack/evaluation pipeline (load_clean_uint8): EXIF-corrected RGB."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def build_dataset(root, split, transform):
    """
    ImageFolder for one split, asserting the project class mapping.

    'valid' and 'test' are the two halves of root/valid (src.data.splits); 'test' requires the manifest.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'. Available: {SPLITS}.")

    split_dir = Path(root) / raw_split_dir(split)
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    keep = {name: members(split, name) for name in CLASS_NAMES}

    def is_valid(path):
        path = Path(path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return False
        parts = path.relative_to(split_dir).parts
        allowed = keep.get(parts[0])
        return allowed is None or Path(*parts[1:]).as_posix() in allowed

    dataset = datasets.ImageFolder(
        root=split_dir, transform=transform, loader=load_image, is_valid_file=is_valid,
    )
    if dataset.class_to_idx != CLASS_TO_IDX:
        raise RuntimeError(
            f"Unexpected class mapping {dataset.class_to_idx} in {split_dir}; expected {CLASS_TO_IDX}."
        )
    return dataset


def load_exclusions(path):
    """Relative paths (train/<class>/<name>) flagged as suspect in a sanitization CSV (src.defenses.sanitize)."""
    with open(resolve_path(path), newline="", encoding="utf-8") as f:
        return {row["output_relative_path"] for row in csv.DictReader(f) if row["suspect"] == "True"}


def exclude_samples(dataset, root, excluded):
    """Remove the excluded images (paths relative to root) from an ImageFolder, in place. Returns how many."""
    root = Path(root)
    kept = [s for s in dataset.samples if Path(s[0]).relative_to(root).as_posix() not in excluded]
    removed = len(dataset.samples) - len(kept)
    dataset.samples = kept
    dataset.imgs = kept
    dataset.targets = [label for _, label in kept]
    return removed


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
        # Workers stay alive between epochs (starting them is slow, especially on Windows/macOS) and read ahead.
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )


def get_dataloaders(data_cfg, seed):
    """
    (train_loader, val_loader).

    Train images come from data_cfg['train_root'] (the clean dataset by default; a corrupted or
    poisoned dataset can be configured later). Validation ALWAYS uses the clean raw 'valid' half (never the
    'test' half, which is reserved for the final evaluation), so training data can never leak into it.
    data_cfg['exclude_list'] optionally removes the images a sanitization run flagged as suspect.
    """
    train_root = resolve_path(data_cfg.get("train_root") or DATASET_ROOT)

    train_set = build_dataset(train_root, "train", build_transforms(data_cfg, train=True))
    val_set = build_dataset(DATASET_ROOT, "valid", build_transforms(data_cfg, train=False))

    excluded = data_cfg.get("exclude_list")
    if excluded:
        removed = exclude_samples(train_set, train_root, load_exclusions(excluded))
        print(f"Sanitization: {removed:,} suspect training images excluded ({excluded})")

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
        # the validation loader needs fewer workers (no augmentation) and they stay alive between epochs
        make_loader(val_set, batch_size, False, max(1, num_workers // 2) if num_workers else 0, seed),
    )
