"""
valid/test split of the raw validation images.

RVF10K only ships `train` and `valid`. The raw `valid` folder is divided once, per class and with a fixed
seed, into two halves:

    valid   used by training for checkpoint selection and the learning-rate scheduler
    test    never seen during training or model selection; every reported result uses it

Nothing is copied or moved: the split is a manifest (Data/Splits/valid_test_split.json) listing the files of
each half relative to `valid/<class>/`. Everywhere in the project a "test" image keeps a project-relative path
`test/<class>/<name>` (so generated datasets get a `test/` folder), while the file itself is read from
`Data/Raw_dat/rvf10k/valid/<class>/<name>` (see source_path).

Metadata written before the split existed refers to `valid/...` for every raw validation image; use
effective_split() to find out which half such an image belongs to.

Run (once, before generating or training anything):
    python -m src.data.splits
"""

import argparse
import json
import os
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.utils.paths import DATASET_ROOT, SPLIT_MANIFEST

CLASSES = ("fake", "real")          # same order as src.utils.io.CLASS_NAMES
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RAW_VALID = "valid"


def _raw_files(class_name):
    base = DATASET_ROOT / RAW_VALID / class_name
    if not base.is_dir():
        raise FileNotFoundError(f"Missing directory: {base}")
    return sorted(p.relative_to(base).as_posix() for p in base.rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def create_split(seed=42, test_fraction=0.5, overwrite=False, manifest_path=SPLIT_MANIFEST):
    """Write the manifest. Refuses to replace an existing one unless overwrite is True."""
    manifest_path = Path(manifest_path)
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"{manifest_path} already exists (changing the split would invalidate "
                              "trained models and generated test data). Use --overwrite to replace it.")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1).")

    manifest = {
        "seed": seed,
        "test_fraction": test_fraction,
        "created": datetime.now().isoformat(timespec="seconds"),
        "description": "Halves of the raw 'valid' folder, stratified by class. Paths are relative to valid/<class>/.",
        "valid": {}, "test": {},
    }
    for i, class_name in enumerate(CLASSES):
        files = _raw_files(class_name)
        if len(files) < 2:
            raise RuntimeError(f"Not enough validation images in class '{class_name}' to split.")
        order = np.random.default_rng([seed, i]).permutation(len(files))
        n_test = int(round(test_fraction * len(files)))
        chosen = set(int(k) for k in order[:n_test])
        manifest["test"][class_name] = [f for k, f in enumerate(files) if k in chosen]
        manifest["valid"][class_name] = [f for k, f in enumerate(files) if k not in chosen]

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    os.replace(tmp, manifest_path)
    load_split.cache_clear()
    return manifest


@lru_cache(maxsize=None)
def _load(path):
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    sets = {s: {c: set(data[s][c]) for c in CLASSES} for s in ("valid", "test")}
    lookup = {(c, f): s for s in ("valid", "test") for c in CLASSES for f in sets[s][c]}
    return {"meta": data, "sets": sets, "lookup": lookup}


def load_split():
    """Parsed manifest, or None if it does not exist yet."""
    return _load(str(SPLIT_MANIFEST))


load_split.cache_clear = _load.cache_clear


def require_split():
    split = load_split()
    if split is None:
        raise FileNotFoundError(
            f"{SPLIT_MANIFEST} not found. Create the valid/test split first: python -m src.data.splits"
        )
    return split


def raw_split_dir(split):
    """Folder of the raw dataset that physically holds the images of a split ('test' lives in 'valid')."""
    return RAW_VALID if split == "test" else split


def members(split, class_name):
    """
    Set of file names (relative to <split dir>/<class>/) belonging to the split, or None when no filtering
    applies (train, or 'valid' while no manifest exists, which then means the whole raw valid folder).
    """
    if split == "train":
        return None
    if split == "test":
        return require_split()["sets"]["test"][class_name]
    if split == "valid":
        split_data = load_split()
        return None if split_data is None else split_data["sets"]["valid"][class_name]
    raise ValueError(f"Unknown split '{split}'.")


def effective_split(relative_path):
    """
    'train', 'valid' or 'test' for a project-relative image path such as 'valid/fake/a.jpg' or
    'test/real/b.jpg'. Paths that start with 'valid' are looked up in the manifest.
    """
    parts = Path(relative_path).parts
    if parts[0] != "valid":
        return parts[0]
    split_data = load_split()
    if split_data is None:
        return "valid"
    return split_data["lookup"].get((parts[1], Path(*parts[2:]).as_posix()), "valid")


def source_path(relative_path):
    """Absolute path in the raw dataset of a project-relative image path ('test/...' is read from 'valid/...')."""
    parts = Path(relative_path).parts
    return DATASET_ROOT.joinpath(raw_split_dir(parts[0]), *parts[1:])


def main():
    parser = argparse.ArgumentParser(description="Split the raw valid folder into valid and test halves.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing manifest (invalidates models and data made with the old split).")
    args = parser.parse_args()

    try:
        manifest = create_split(args.seed, args.test_fraction, args.overwrite)
    except FileExistsError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print(f"Split written to {SPLIT_MANIFEST} (seed {args.seed})")
    for class_name in CLASSES:
        print(f"  {class_name}: valid {len(manifest['valid'][class_name]):,} | "
              f"test {len(manifest['test'][class_name]):,}")


if __name__ == "__main__":
    main()
