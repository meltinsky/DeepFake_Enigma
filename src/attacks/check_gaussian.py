"""
Quick sanity check of generated Gaussian images.

Checks: duplicate metadata rows, missing/orphan files, per-sigma/split/class
counts, PNG format, RGB mode, dimensions vs. the source image, pixel range,
and empirical noise statistics (difference between noisy and clean pixels).
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "Data" / "Raw_dat" / "rvf10k"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "Data" / "Corrupted_dat" / "Gaussian"


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(
            ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8
        )


def main():
    parser = argparse.ArgumentParser(description="Check Gaussian outputs.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()

    root = args.output_root.resolve()
    metadata_path = root / "metadata.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing {metadata_path}")

    with open(metadata_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    problems = []

    # ---- metadata vs disk ---------------------------------------------
    keys = [r["output_relative_path"] for r in rows]
    duplicates = len(keys) - len(set(keys))
    if duplicates:
        problems.append(f"{duplicates} duplicate metadata rows")

    disk = {p.relative_to(root).as_posix() for p in root.rglob("*.png")}
    missing = set(keys) - disk
    orphans = disk - set(keys)
    if missing:
        problems.append(f"{len(missing)} files in metadata but missing on disk")
    if orphans:
        problems.append(f"{len(orphans)} PNG files on disk not in metadata")

    bad_status = [r for r in rows if r["status"] != "ok"]
    if bad_status:
        problems.append(f"{len(bad_status)} rows with status != ok")

    # ---- counts -----------------------------------------------------------
    counts = defaultdict(int)
    for r in rows:
        counts[(r["sigma_pixel_units"], r["split"], r["class_name"])] += 1

    print("\nCounts per sigma (1/255 units) / split / class")
    for key in sorted(counts, key=lambda k: (float(k[0]), k[1], k[2])):
        print(f"  sigma={key[0]:>4}  {key[1]:<6} {key[2]:<5} {counts[key]:>6,}")

    # ---- per-image checks and noise statistics ---------------------------
    stats = defaultdict(lambda: {
        "n": 0, "sum": 0.0, "sumsq": 0.0, "sumabs": 0.0,
        "max": 0, "changed": 0, "pix_min": 255, "pix_max": 0,
    })

    for r in rows:
        out_path = root / r["output_relative_path"]
        src_path = DATASET_ROOT / r["source_relative_path"]

        if not out_path.exists():
            continue

        try:
            with Image.open(out_path) as image:
                fmt, mode, size = image.format, image.mode, image.size
            if fmt != "PNG":
                problems.append(f"{out_path.name}: format {fmt}")
            if mode != "RGB":
                problems.append(f"{out_path.name}: mode {mode}")

            noisy = load_rgb(out_path)
            clean = load_rgb(src_path)

            if noisy.shape != clean.shape:
                problems.append(
                    f"{out_path.name}: shape {noisy.shape} != source {clean.shape}"
                )
                continue

            diff = noisy.astype(np.int16) - clean.astype(np.int16)
            s = stats[r["sigma_pixel_units"]]
            s["n"] += diff.size
            s["sum"] += float(diff.sum())
            s["sumsq"] += float((diff.astype(np.float64) ** 2).sum())
            s["sumabs"] += float(np.abs(diff).sum())
            s["max"] = max(s["max"], int(np.abs(diff).max()))
            s["changed"] += int((diff != 0).sum())
            s["pix_min"] = min(s["pix_min"], int(noisy.min()))
            s["pix_max"] = max(s["pix_max"], int(noisy.max()))
        except Exception as exc:
            problems.append(f"{out_path.name}: {exc!r}")

    print("\nNoise statistics (pixel units 0-255, noisy minus clean)")
    print(f"  {'sigma':>5} {'mean':>8} {'std':>8} {'mean|d|':>8} "
          f"{'max|d|':>7} {'%changed':>9} {'pix range':>10}")
    for sigma in sorted(stats, key=float):
        s = stats[sigma]
        mean = s["sum"] / s["n"]
        std = math.sqrt(max(s["sumsq"] / s["n"] - mean ** 2, 0.0))
        print(
            f"  {sigma:>5} {mean:>8.3f} {std:>8.3f} {s['sumabs'] / s['n']:>8.3f} "
            f"{s['max']:>7d} {s['changed'] / s['n'] * 100:>8.1f}% "
            f"{s['pix_min']:>4}-{s['pix_max']:<5}"
        )

    print("\nRESULT:", "OK" if not problems else f"{len(problems)} PROBLEM(S)")
    for p in problems[:25]:
        print("  -", p)


if __name__ == "__main__":
    main()