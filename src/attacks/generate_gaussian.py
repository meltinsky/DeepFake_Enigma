"""
Generate Gaussian-noise versions of the RVF10K dataset.

Input:
    Data/Raw_dat/rvf10k/{train,valid}/{fake,real}/

Output (default):
    Data/Corrupted_dat/Gaussian/
        sigma_1_255/{split}/{class}/<name>.png
        sigma_2_255/...
        sigma_4_255/...
        sigma_8_255/...
        metadata.csv        (one row per generated image, keyed by output path)

Gaussian noise is a random corruption, NOT an adversarial attack.

    x_noisy = clip(x + N(0, sigma^2), 0, 1)     (pixel space, RGB in [0, 1])

Images are saved as PNG (no extra JPEG compression). Each (image, sigma) pair
gets a deterministic seed, so reruns reproduce identical files. Metadata is
idempotent: rerunning updates rows in place and never duplicates them.
"""

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


# =========================================================
# PATHS AND DEFAULTS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "Data" / "Raw_dat" / "rvf10k"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "Data" / "Corrupted_dat" / "Gaussian"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ("fake", "real")

# Sigmas are expressed in 1/255 units: 1 means sigma = 1/255.
DEFAULT_SIGMAS_255 = [1, 2, 4, 8]
DEFAULT_SEED = 42

METADATA_FIELDS = [
    "image_id",
    "source_image",
    "source_relative_path",
    "split",
    "class_name",
    "attack",
    "attack_category",
    "sigma",
    "sigma_pixel_units",
    "epsilon",
    "iterations",
    "step_size",
    "seed",
    "model_architecture",
    "model_checkpoint",
    "width",
    "height",
    "output_image",
    "output_relative_path",
    "status",
    "error",
]


# =========================================================
# NAMING AND REPRODUCIBILITY
# =========================================================

def fmt_255(value):
    """1.0 -> '1', 0.5 -> '0.5' (stable text for seeds and folder names)."""
    return f"{value:g}"


def sigma_folder_name(sigma_255):
    """1 -> sigma_1_255, 0.5 -> sigma_0p5_255."""
    return f"sigma_{fmt_255(sigma_255).replace('.', 'p')}_255"


def get_image_seed(global_seed, relative_path, sigma_255):
    """Stable 64-bit seed from global seed + image path + sigma."""
    seed_string = (
        f"{global_seed}|Gaussian|{relative_path.as_posix()}|{fmt_255(sigma_255)}"
    )
    digest = hashlib.sha256(seed_string.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big")


def get_image_id(relative_path, sigma_255):
    """Unique, stable ID for one generated image."""
    key = f"Gaussian|{fmt_255(sigma_255)}|{relative_path.as_posix()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


# =========================================================
# IMAGE PROCESSING
# =========================================================

def load_image(image_path):
    """Load as RGB float32 in [0, 1], applying EXIF orientation."""
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        return np.asarray(image, dtype=np.float32) / 255.0


def add_gaussian_noise(image, sigma, seed):
    """Add Gaussian noise in [0, 1] space; return a uint8 RGB array."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=image.shape).astype(np.float32)
    noisy = np.clip(image + noise, 0.0, 1.0)
    return np.round(noisy * 255.0).astype(np.uint8)


def save_png_atomic(array, output_path):
    """Write to a temp file, then rename, so interrupted runs leave no partial PNG."""
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    Image.fromarray(array).save(tmp_path, format="PNG")
    os.replace(tmp_path, output_path)


def existing_output_is_valid(output_path, expected_size):
    """True if the file opens as an RGB PNG with the expected (width, height)."""
    try:
        with Image.open(output_path) as image:
            image.verify()
        with Image.open(output_path) as image:
            return (
                image.format == "PNG"
                and image.mode == "RGB"
                and image.size == expected_size
            )
    except Exception:
        return False


# =========================================================
# DATASET DISCOVERY
# =========================================================

def discover_images(splits, limit=None):
    """
    Find images in DATASET_ROOT/{split}/{class}/.

    limit: if set, keep only the first N images (sorted) per split/class.
    """
    records = []

    for split in splits:
        for class_name in CLASS_NAMES:
            class_dir = DATASET_ROOT / split / class_name

            if not class_dir.exists():
                print(f"[WARNING] Missing directory: {class_dir}")
                continue

            paths = [
                p for p in sorted(class_dir.rglob("*"))
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ]

            if limit is not None:
                paths = paths[:limit]

            for path in paths:
                records.append({
                    "path": path,
                    "split": split,
                    "class_name": class_name,
                    "relative_path": path.relative_to(DATASET_ROOT),
                })

    # Two sources must never map to the same PNG (e.g. a.jpg and a.png).
    outputs = [r["relative_path"].with_suffix(".png") for r in records]
    if len(outputs) != len(set(outputs)):
        raise RuntimeError(
            "Several source images map to the same output PNG path."
        )

    return records


# =========================================================
# METADATA (idempotent)
# =========================================================

def load_metadata(metadata_path):
    """Load existing rows keyed by output_relative_path."""
    if not metadata_path.exists():
        return {}

    with open(metadata_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None or "output_relative_path" not in reader.fieldnames:
            raise RuntimeError(
                f"{metadata_path} has an old/unknown format. "
                "Delete it and rerun."
            )

        return {row["output_relative_path"]: row for row in reader}


def save_metadata(metadata_path, rows):
    """Rewrite the CSV atomically, sorted by output path."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = metadata_path.with_name(metadata_path.name + ".tmp")

    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=METADATA_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])

    os.replace(tmp_path, metadata_path)


def make_row(record, sigma_255, seed, output_root, output_rel):
    sigma = sigma_255 / 255.0
    return {
        "image_id": get_image_id(record["relative_path"], sigma_255),
        "source_image": str(record["path"]),
        "source_relative_path": record["relative_path"].as_posix(),
        "split": record["split"],
        "class_name": record["class_name"],
        "attack": "Gaussian",
        "attack_category": "corruption",
        "sigma": sigma,
        "sigma_pixel_units": sigma_255,
        "epsilon": "",
        "iterations": "",
        "step_size": "",
        "seed": seed,
        "model_architecture": "",
        "model_checkpoint": "",
        "width": "",
        "height": "",
        "output_image": str(output_root / output_rel),
        "output_relative_path": output_rel,
        "status": "",
        "error": "",
    }


# =========================================================
# MAIN GENERATION PIPELINE
# =========================================================

def generate_dataset(splits, sigmas_255, global_seed, overwrite, limit, output_root):
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_ROOT}")

    output_root = output_root.resolve()
    raw_root = DATASET_ROOT.resolve()
    if output_root == raw_root or raw_root in output_root.parents:
        raise ValueError("Output must not be inside the raw dataset directory.")

    records = discover_images(splits, limit)
    if not records:
        raise RuntimeError("No supported images found. Check the dataset path.")

    output_root.mkdir(parents=True, exist_ok=True)
    metadata_path = output_root / "metadata.csv"
    rows = load_metadata(metadata_path)

    total_images = len(records)
    counts = {s: {"generated": 0, "skipped": 0, "errors": 0} for s in sigmas_255}

    print("=" * 70)
    print("GAUSSIAN NOISE GENERATION")
    print("=" * 70)
    print(f"Dataset:   {DATASET_ROOT}")
    print(f"Output:    {output_root}")
    print(f"Splits:    {', '.join(splits)}")
    print(f"Images:    {total_images:,}" + (f" (limit {limit}/class)" if limit else ""))
    print(f"Sigmas:    {[f'{fmt_255(s)}/255' for s in sigmas_255]}")
    print(f"Seed:      {global_seed}")
    print(f"Overwrite: {overwrite}")

    try:
        for index, record in enumerate(records, start=1):
            # Decode each source image once and reuse it for every sigma.
            try:
                image = load_image(record["path"])
                height, width = image.shape[:2]
                load_error = None
            except Exception as exc:
                image, width, height, load_error = None, "", "", repr(exc)

            for sigma_255 in sigmas_255:
                sigma = sigma_255 / 255.0
                output_rel = (
                    Path(sigma_folder_name(sigma_255))
                    / record["relative_path"].with_suffix(".png")
                ).as_posix()
                output_path = output_root / output_rel
                seed = get_image_seed(global_seed, record["relative_path"], sigma_255)

                row = make_row(record, sigma_255, seed, output_root, output_rel)
                row["width"], row["height"] = width, height

                if image is None:
                    row["status"] = "error"
                    row["error"] = load_error
                    counts[sigma_255]["errors"] += 1
                else:
                    try:
                        if (
                            output_path.exists()
                            and not overwrite
                            and existing_output_is_valid(output_path, (width, height))
                        ):
                            counts[sigma_255]["skipped"] += 1
                        else:
                            output_path.parent.mkdir(parents=True, exist_ok=True)
                            noisy = add_gaussian_noise(image, sigma, seed)
                            save_png_atomic(noisy, output_path)
                            counts[sigma_255]["generated"] += 1

                        row["status"] = "ok"
                    except Exception as exc:
                        row["status"] = "error"
                        row["error"] = repr(exc)
                        counts[sigma_255]["errors"] += 1

                rows[output_rel] = row

            if index % 100 == 0 or index == total_images:
                print(
                    f"\rProgress: {index:,}/{total_images:,} images "
                    f"({index / total_images * 100:.1f}%)",
                    end="",
                    flush=True,
                )
    finally:
        # Saved even on Ctrl+C, so finished work is always recorded.
        save_metadata(metadata_path, rows)

    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)

    total_errors = 0
    for sigma_255 in sigmas_255:
        c = counts[sigma_255]
        total_errors += c["errors"]
        print(
            f"{sigma_folder_name(sigma_255):<14} "
            f"generated: {c['generated']:>6,} | skipped: {c['skipped']:>6,} "
            f"| errors: {c['errors']:>4,}"
        )

    print(f"\nMetadata rows: {len(rows):,}  ->  {metadata_path}")
    return total_errors


# =========================================================
# COMMAND LINE INTERFACE
# =========================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate Gaussian-noise RVF10K images."
    )
    parser.add_argument(
        "--splits", nargs="+", choices=["train", "valid"], default=["valid"],
        help="Dataset splits to process. Default: valid.",
    )
    parser.add_argument(
        "--sigmas-255", nargs="+", type=float, default=DEFAULT_SIGMAS_255,
        help="Noise std in 1/255 units. Default: 1 2 4 8.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Global seed.")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Regenerate images even if valid outputs exist.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only the first N images per split/class (for quick tests).",
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
        help="Output directory. Default: Data/Corrupted_dat/Gaussian.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    if any(s < 0 for s in args.sigmas_255):
        raise ValueError("All sigma values must be non-negative.")

    errors = generate_dataset(
        splits=args.splits,
        sigmas_255=args.sigmas_255,
        global_seed=args.seed,
        overwrite=args.overwrite,
        limit=args.limit,
        output_root=args.output_root,
    )

    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()