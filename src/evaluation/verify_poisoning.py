"""
Verify poisoned training sets (Data/Poisoned_dat).

Per folder (Label_Flipping/rate_*, Backdoor/rate_*, Backdoor/triggered_valid) it checks:
  - metadata rows vs files on disk (missing, orphan, duplicate, unreadable), one settings signature
  - split separation: rate_* folders hold only train images, triggered_valid only valid images
  - every image is stored under its new class folder; flipped/poisoned rows really changed class
  - number of poisoned images matches the stated rate
  - label flipping: files are byte-identical copies of the raw images
  - backdoor: pixels differ from the raw image only inside the trigger patch, which has the stated
    colour; unpoisoned images are byte-identical copies
  - label-flipping sets are nested across rates (5 % subset of 10 % subset of ...)
  - with --expect-full: image counts equal the raw dataset's counts

The raw dataset itself is checked separately: verify_datasets --raw-manifest check.

Run:
    python -m src.evaluation.verify_poisoning
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.utils.io import CLASS_NAMES, discover_images, file_sha256, load_clean_uint8
from src.utils.paths import DATASET_ROOT, POISONED_DATA_DIR

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def trigger_slices(details, height, width):
    size = int(details["patch_size"])
    position = details["position"]
    rows = slice(height - size, height) if position.startswith("bottom") else slice(0, size)
    cols = slice(width - size, width) if position.endswith("right") else slice(0, size)
    return rows, cols


def verify_root(root, expect_full, sample):
    problems = []
    with open(root / "metadata.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    attack = rows[0].get("attack") if rows else None
    is_valid_set = root.name == "triggered_valid"
    expected_split = "valid" if is_valid_set else "train"

    # ---- metadata vs disk ------------------------------------------------------
    paths = [r["output_relative_path"] for r in rows]
    if len(paths) != len(set(paths)):
        problems.append(f"{len(paths) - len(set(paths))} duplicate output paths")
    if len({r.get("config_signature") for r in rows}) > 1:
        problems.append("rows were written with different settings (several config_signature values)")

    disk = {p.relative_to(root).as_posix() for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    if set(paths) - disk:
        problems.append(f"{len(set(paths) - disk)} files in metadata missing on disk")
    if disk - set(paths):
        problems.append(f"{len(disk - set(paths))} image files on disk not in metadata")

    # ---- split separation ------------------------------------------------------
    top_level = {p.name for p in root.iterdir() if p.is_dir()}
    if top_level - {expected_split}:
        problems.append(f"unexpected folders {sorted(top_level - {expected_split})} (only '{expected_split}' allowed)")
    if {r["split"] for r in rows} - {expected_split}:
        problems.append(f"rows from splits other than '{expected_split}'")

    # ---- per-row checks --------------------------------------------------------
    rng = np.random.default_rng(0)
    content_rows = set(range(len(rows)))
    if sample is not None and sample < len(rows):
        content_rows = set(rng.choice(len(rows), size=sample, replace=False).tolist())

    poisoned_by_class = Counter()
    for i, row in enumerate(rows):
        rel = row["output_relative_path"]
        poisoned = row.get("poisoned") == "True"
        new_class = row.get("new_class_name")
        parts = Path(rel).parts

        if row.get("status") != "ok":
            problems.append(f"{rel}: status={row.get('status')} {row.get('error', '')}")
        if len(parts) < 3 or parts[0] != row["split"] or parts[1] != new_class:
            problems.append(f"{rel}: not stored under {row['split']}/{new_class}/")
        if is_valid_set:
            if new_class != row["class_name"]:
                problems.append(f"{rel}: triggered validation image changed class")
        elif poisoned == (new_class == row["class_name"]) and attack == "Label_Flipping":
            problems.append(f"{rel}: poisoned={poisoned} but class {row['class_name']} -> {new_class}")
        elif attack == "Backdoor":
            target = json.loads(row["details"])["target_class"] if poisoned else row["class_name"]
            if poisoned and (new_class != target or row["class_name"] == target):
                problems.append(f"{rel}: backdoor image must come from the non-target class and be relabelled "
                                f"to {target} (class {row['class_name']} -> {new_class})")
            if not poisoned and new_class != row["class_name"]:
                problems.append(f"{rel}: unpoisoned image changed class")
        if poisoned and not is_valid_set:
            poisoned_by_class[row["class_name"]] += 1

        out_path = root / rel
        src_path = DATASET_ROOT / row["source_relative_path"]
        if i not in content_rows or not out_path.exists() or not src_path.exists():
            continue

        try:
            if attack == "Label_Flipping" or (attack == "Backdoor" and not poisoned):
                if file_sha256(out_path) != file_sha256(src_path):
                    problems.append(f"{rel}: not an identical copy of {row['source_relative_path']}")
            else:
                with Image.open(out_path) as image:
                    image.verify()
                with Image.open(out_path) as image:
                    result = np.asarray(image.convert("RGB"), dtype=np.uint8)
                clean = load_clean_uint8(src_path)
                if result.shape != clean.shape:
                    problems.append(f"{rel}: shape {result.shape} != source {clean.shape}")
                    continue
                details = json.loads(row["details"])
                rows_s, cols_s = trigger_slices(details, *clean.shape[:2])
                outside = np.ones(clean.shape[:2], dtype=bool)
                outside[rows_s, cols_s] = False
                if not np.array_equal(result[outside], clean[outside]):
                    problems.append(f"{rel}: pixels outside the trigger patch were modified")
                if not (result[rows_s, cols_s] == int(details["color"])).all():
                    problems.append(f"{rel}: trigger patch does not have colour {details['color']}")
        except Exception as exc:
            problems.append(f"{rel}: content check failed ({exc!r})")

    # ---- counts ---------------------------------------------------------------------
    original = Counter(r["class_name"] for r in rows)
    stored = Counter(r["new_class_name"] for r in rows)
    n_poisoned = sum(poisoned_by_class.values())

    if not is_valid_set and rows:
        rate = float(rows[0]["parameter_value"])
        if attack == "Label_Flipping":
            for class_name in CLASS_NAMES:
                expected = int(round(rate / 100.0 * original[class_name]))
                if poisoned_by_class[class_name] != expected:
                    problems.append(f"{class_name}: {poisoned_by_class[class_name]} flipped, expected {expected} ({rate} %)")
        elif attack == "Backdoor":
            expected = int(round(rate / 100.0 * len(rows)))
            if n_poisoned != expected:
                problems.append(f"{n_poisoned} poisoned images, expected {expected} ({rate} % of {len(rows)})")

    if expect_full:
        raw = Counter(r["class_name"] for r in discover_images([expected_split], full_valid=True))
        if original != raw:
            problems.append(f"class counts {dict(original)} differ from the raw {expected_split} split {dict(raw)}")

    print(f"\n{'=' * 70}\n{root}\n{'=' * 70}")
    print(f"Images: {len(rows):,} | original classes {dict(original)} | stored as {dict(stored)}")
    if not is_valid_set:
        print(f"Poisoned: {n_poisoned:,} {dict(poisoned_by_class)}")
    flipped = {r["source_relative_path"] for r in rows if r.get("poisoned") == "True"}
    return problems, (attack, float(rows[0]["parameter_value"]) if rows and not is_valid_set else None, flipped)


def main():
    parser = argparse.ArgumentParser(description="Verify poisoned training sets.")
    parser.add_argument("--roots", nargs="*", type=Path, default=None,
                        help="Folders containing metadata.csv. Default: auto-discover in Data/Poisoned_dat.")
    parser.add_argument("--expect-full", action="store_true",
                        help="Require the same image counts as the raw dataset per class.")
    parser.add_argument("--sample", type=int, default=None,
                        help="Check file contents for at most N images per folder (default: all).")
    args = parser.parse_args()

    roots = [r.resolve() for r in args.roots] if args.roots else [
        p.parent for p in sorted(POISONED_DATA_DIR.rglob("metadata.csv"))
    ]
    if not roots:
        raise RuntimeError("No poisoned dataset (metadata.csv) found.")

    total = 0
    flip_sets = defaultdict(dict)
    for root in roots:
        problems, (attack, rate, flipped) = verify_root(root, args.expect_full, args.sample)
        if attack == "Label_Flipping" and rate is not None:
            flip_sets[root.parent][rate] = flipped
        total += len(problems)
        print(f"RESULT: {'OK' if not problems else f'{len(problems)} PROBLEM(S)'}")
        for p in problems[:25]:
            print(f"  - {p}")
        if len(problems) > 25:
            print(f"  ... and {len(problems) - 25} more")

    for parent, by_rate in flip_sets.items():
        rates = sorted(by_rate)
        for low, high in zip(rates, rates[1:]):
            if not by_rate[low] <= by_rate[high]:
                total += 1
                print(f"\nNESTING: the {low} % flipped set is not contained in the {high} % set ({parent})")
        if len(rates) > 1:
            print(f"\nNesting checked across rates {rates} in {parent}")

    print(f"\nTOTAL: {'ALL OK' if not total else f'{total} PROBLEM(S)'}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
