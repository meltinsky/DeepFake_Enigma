"""Image and file helpers shared by every pipeline."""

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.data.splits import members, raw_split_dir
from src.data.transforms import INTERPOLATIONS
from src.utils.paths import DATASET_ROOT

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ("fake", "real")


def fmt_255(value):
    """4.0 -> '4', 0.5 -> '0.5' (stable text for seeds and folder names)."""
    return f"{value:g}"


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_clean_uint8(path, image_size=None, interpolation="bilinear"):
    """RGB uint8 [H, W, 3]; EXIF-corrected; resized only if image_size is set."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if image_size is not None and image.size != (image_size, image_size):
            image = image.resize(
                (image_size, image_size), INTERPOLATIONS[interpolation]
            )
        return np.asarray(image, dtype=np.uint8).copy()


def save_png_atomic(array, output_path):
    """Write to a temp file, then rename, so interrupted runs leave no partial PNG."""
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    Image.fromarray(array).save(tmp_path, format="PNG", compress_level=1)   # lossless, several times faster than the default 6
    os.replace(tmp_path, output_path)


def write_bytes_atomic(data, output_path):
    """Write raw bytes (for example an encoded JPEG) via a temp file and rename."""
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(data)
    os.replace(tmp_path, output_path)


def image_is_valid(path, size, fmt="PNG"):
    """True if the file opens as an RGB image of format fmt with the expected (width, height)."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return (
                image.format == fmt and image.mode == "RGB"
                and image.size == tuple(size)
            )
    except Exception:
        return False


def discover_images(splits, limit=None, class_order=CLASS_NAMES, full_valid=False):
    """
    Find images of the given splits ('train', 'valid', 'test').

    'valid' and 'test' are the two halves of the raw valid folder (src.data.splits). A 'test' record keeps the
    project-relative path test/<class>/<name> while 'path' points to the file in the raw valid folder. While
    no split manifest exists, 'valid' is the whole raw valid folder; full_valid=True forces that behaviour.

    limit: if set, keep only the first N images (sorted) per split/class.
    """
    records = []
    for split in splits:
        for class_name in CLASS_NAMES:
            class_dir = DATASET_ROOT / raw_split_dir(split) / class_name
            if not class_dir.exists():
                print(f"[WARNING] Missing directory: {class_dir}")
                continue

            keep = None if (full_valid and split == "valid") else members(split, class_name)
            paths = [
                p for p in sorted(class_dir.rglob("*"))
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                and (keep is None or p.relative_to(class_dir).as_posix() in keep)
            ]
            if limit is not None:
                paths = paths[:limit]

            for path in paths:
                records.append({
                    "path": path,
                    "split": split,
                    "class_name": class_name,
                    "label": list(class_order).index(class_name),
                    "relative_path": Path(split) / class_name / path.relative_to(class_dir),
                })

    # Two sources must never map to the same PNG (e.g. a.jpg and a.png).
    outputs = [r["relative_path"].with_suffix(".png") for r in records]
    if len(outputs) != len(set(outputs)):
        raise RuntimeError("Several source images map to the same output PNG.")
    return records
