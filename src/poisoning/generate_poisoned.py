"""
Generate poisoned TRAINING sets (training-time poisoning; not corruptions, not evasion attacks).

Methods
    label_flipping  moves rate % of each class's training images to the opposite class (dirty labels).
    backdoor        stamps a small trigger patch on rate % of the training set (taken from the non-target
                    class) and relabels those images to the target class. It also builds one
                    triggered validation set (trigger on every validation image, true labels kept) for
                    measuring the attack success rate later.

Output (default root Data/Poisoned_dat):
    Label_Flipping/rate_10/train/{fake,real}/...   + metadata.csv
    Backdoor/rate_5/train/{fake,real}/...          + metadata.csv
    Backdoor/triggered_valid/valid/{fake,real}/... + metadata.csv

A poisoned set contains only a train/ split in the usual ImageFolder layout; train on it by pointing
`data.train_root` (or `--train-root`) at the rate_* folder. Training always validates on the clean raw
valid split. Files are copies, so the raw dataset is never modified.

Each folder is built in <folder>.partial and renamed when complete, so an interrupted run never leaves
a half-written dataset. A finished folder is skipped when its settings (seed, rate, trigger, ...) are
unchanged; with different settings it is refused unless --overwrite is given (then it is rebuilt).

Run:
    python -m src.poisoning.generate_poisoned --method label_flipping
    python -m src.poisoning.generate_poisoned --method backdoor --rates 5
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src.utils.config import load_yaml
from src.utils.io import CLASS_NAMES, discover_images, fmt_255, load_clean_uint8, save_png_atomic
from src.utils.metadata import load_metadata, save_metadata
from src.utils.paths import CONFIGS_DIR, DATASET_ROOT, POISONED_DATA_DIR, ensure_outside_raw
from src.utils.seed import stable_id, stable_seed

METHOD_FOLDERS = {"label_flipping": "Label_Flipping", "backdoor": "Backdoor"}
POSITIONS = ("bottom_right", "bottom_left", "top_right", "top_left")


# =========================================================
# HELPERS
# =========================================================

def rate_dir_name(rate):
    return f"rate_{fmt_255(rate).replace('.', 'p')}"


def opposite(class_name):
    return CLASS_NAMES[1 - CLASS_NAMES.index(class_name)]


def class_order(records, method_name, class_name, seed):
    """Records of one class in a deterministic random order (same order for every rate -> nested sets)."""
    members = [r for r in records if r["class_name"] == class_name]
    rng = np.random.default_rng(stable_seed(seed, method_name, class_name, bits=64))
    return [members[i] for i in rng.permutation(len(members))]


def subpath(record):
    """Path of the image below its split/class folder (keeps any sub-folders)."""
    return record["relative_path"].relative_to(Path(record["split"]) / record["class_name"])


def unique_rel(split, class_name, sub, taken, origin_class):
    """Output path inside the dataset; renamed if a different image already uses that name."""
    rel = (Path(split) / class_name / sub).as_posix()
    if rel in taken:
        sub = sub.with_name(f"{sub.stem}__from_{origin_class}{sub.suffix}")
        rel = (Path(split) / class_name / sub).as_posix()
        if rel in taken:
            raise RuntimeError(f"Cannot find a unique output name for {rel}.")
    taken.add(rel)
    return rel


def apply_trigger(image, patch_size, position, color):
    height, width = image.shape[:2]
    if not 0 < patch_size <= min(height, width):
        raise ValueError(f"patch_size {patch_size} does not fit in a {width}x{height} image.")
    out = image.copy()
    rows = slice(height - patch_size, height) if position.startswith("bottom") else slice(0, patch_size)
    cols = slice(width - patch_size, width) if position.endswith("right") else slice(0, patch_size)
    out[rows, cols] = color
    return out


def signature_of(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def stored_signature(final_dir):
    try:
        rows = load_metadata(final_dir / "metadata.csv")
    except Exception:
        return None
    return next(iter(rows.values()), {}).get("config_signature")


def safe_rmtree(path, base):
    path, base = path.resolve(), base.resolve()
    if base not in path.parents:
        raise ValueError(f"Refusing to delete {path}: it is not inside {base}.")
    shutil.rmtree(path)


def build_atomically(final_dir, base, signature, overwrite, build):
    """Run build(work_dir) into <final_dir>.partial, then rename. Returns True if (re)built."""
    if final_dir.exists():
        if stored_signature(final_dir) == signature and not overwrite:
            print(f"{final_dir.name}: up to date, skipped")
            return False
        if not overwrite:
            raise FileExistsError(
                f"{final_dir} exists with different settings (or without metadata). "
                "Use --overwrite to delete and rebuild it."
            )
        safe_rmtree(final_dir, base)

    partial = final_dir.with_name(final_dir.name + ".partial")
    if partial.exists():
        safe_rmtree(partial, base)
    partial.mkdir(parents=True)
    build(partial)
    os.replace(partial, final_dir)
    return True


def base_row(method, param, value, record, rel, final_dir, seed, signature, poisoned, new_class):
    return {
        "image_id": stable_id(method, fmt_255(value), rel),
        "source_image": str(record["path"]),
        "source_relative_path": record["relative_path"].as_posix(),
        "split": record["split"],
        "class_name": record["class_name"],           # original class
        "label": record["label"],                     # original label
        "attack": method,
        "attack_category": "poisoning",
        "parameter_name": param,
        "parameter_value": value,
        "seed": seed,
        "poisoned": poisoned,
        "new_class_name": new_class,                  # class the image is stored under / trained as
        "output_image": str(final_dir / rel),
        "output_relative_path": rel,
        "status": "ok",
        "error": "",
        "config_signature": signature,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


# =========================================================
# LABEL FLIPPING
# =========================================================

def build_label_flipping(work, final_dir, records, rate, seed, signature):
    flipped = set()
    for class_name in CLASS_NAMES:
        order = class_order(records, "Label_Flipping", class_name, seed)
        k = int(round(rate / 100.0 * len(order)))
        flipped.update(r["relative_path"] for r in order[:k])

    taken = set()
    plan = []
    for record in records:                                        # unchanged images keep their path
        if record["relative_path"] not in flipped:
            rel = record["relative_path"].as_posix()
            taken.add(rel)
            plan.append((record, rel, record["class_name"], False))
    for record in records:
        if record["relative_path"] in flipped:
            new_class = opposite(record["class_name"])
            rel = unique_rel(record["split"], new_class, subpath(record), taken, record["class_name"])
            plan.append((record, rel, new_class, True))

    rows = {}
    for record, rel, new_class, poisoned in plan:
        target = work / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(record["path"], target)
        rows[rel] = base_row("Label_Flipping", "flip_rate_percent", rate, record, rel, final_dir,
                             seed, signature, poisoned, new_class)

    save_metadata(work / "metadata.csv", rows)
    counts = {c: sum(1 for r, _, _, p in plan if p and r["class_name"] == c) for c in CLASS_NAMES}
    return f"{len(plan):,} images, flipped: " + ", ".join(f"{c}->{opposite(c)}: {n}" for c, n in counts.items())


# =========================================================
# BACKDOOR
# =========================================================

def build_backdoor_train(work, final_dir, records, rate, seed, signature, cfg):
    target = cfg["target_class"]
    source_class = opposite(target)
    order = class_order(records, "Backdoor", source_class, seed)
    k = int(round(rate / 100.0 * len(records)))
    if k > len(order):
        raise ValueError(f"Rate {rate} % needs {k} images but class '{source_class}' has only {len(order)}.")
    poisoned = {r["relative_path"] for r in order[:k]}
    details = json.dumps({"patch_size": cfg["patch_size"], "position": cfg["position"],
                          "color": cfg["color"], "target_class": target}, sort_keys=True)

    taken = {r["relative_path"].as_posix() for r in records if r["relative_path"] not in poisoned}
    rows = {}
    for record in records:
        if record["relative_path"] in poisoned:
            rel = unique_rel(record["split"], target, subpath(record).with_suffix(".png"), taken,
                             record["class_name"])
            image = apply_trigger(load_clean_uint8(record["path"]), cfg["patch_size"], cfg["position"], cfg["color"])
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            save_png_atomic(image, work / rel)
            row = base_row("Backdoor", "poison_rate_percent", rate, record, rel, final_dir,
                           seed, signature, True, target)
            row["details"] = details
            row["height"], row["width"] = image.shape[:2]
        else:
            rel = record["relative_path"].as_posix()
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record["path"], work / rel)
            row = base_row("Backdoor", "poison_rate_percent", rate, record, rel, final_dir,
                           seed, signature, False, record["class_name"])
        rows[rel] = row

    save_metadata(work / "metadata.csv", rows)
    return f"{len(records):,} images, {k} poisoned ({source_class} -> {target} with trigger)"


def build_triggered_valid(work, final_dir, records, seed, signature, cfg):
    details = json.dumps({"patch_size": cfg["patch_size"], "position": cfg["position"],
                          "color": cfg["color"], "target_class": cfg["target_class"]}, sort_keys=True)
    rows = {}
    taken = set()
    for record in records:
        rel = unique_rel(record["split"], record["class_name"], subpath(record).with_suffix(".png"),
                         taken, record["class_name"])
        image = apply_trigger(load_clean_uint8(record["path"]), cfg["patch_size"], cfg["position"], cfg["color"])
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        save_png_atomic(image, work / rel)
        row = base_row("Backdoor", "trigger", cfg["patch_size"], record, rel, final_dir,
                       seed, signature, True, record["class_name"])       # true labels are kept
        row["details"] = details
        row["height"], row["width"] = image.shape[:2]
        rows[rel] = row

    save_metadata(work / "metadata.csv", rows)
    return f"{len(records):,} triggered validation images (true labels kept)"


# =========================================================
# MAIN
# =========================================================

def generate_poisoned(method, rates=None, seed=None, overwrite=False, limit=None, output_root=POISONED_DATA_DIR):
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_ROOT}")

    cfg = load_yaml(CONFIGS_DIR / "poisoning.yaml")
    method_cfg = cfg[method]
    seed = cfg["seed"] if seed is None else seed
    rates = [float(r) for r in (rates if rates is not None else method_cfg["rates"])]
    if any(not 0 < r <= 100 for r in rates):
        raise ValueError("Rates must be in (0, 100].")

    if method == "backdoor":
        if method_cfg["target_class"] not in CLASS_NAMES:
            raise ValueError(f"target_class must be one of {CLASS_NAMES}.")
        if method_cfg["position"] not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}.")

    base = ensure_outside_raw(output_root) / METHOD_FOLDERS[method]
    base.mkdir(parents=True, exist_ok=True)
    train_records = discover_images(["train"], limit)
    if not train_records:
        raise RuntimeError("No training images found.")

    print("=" * 70)
    print(f"{METHOD_FOLDERS[method].upper()} POISONING")
    print("=" * 70)
    print(f"Output: {base} | train images: {len(train_records):,} | rates: {rates} | seed: {seed}")

    per_class = {c: sum(1 for r in train_records if r["class_name"] == c) for c in CLASS_NAMES}
    for rate in rates:
        settings = {"method": method, "rate": rate, "seed": seed, "limit": limit, "per_class": per_class,
                    **({k: method_cfg[k] for k in ("target_class", "patch_size", "position", "color")}
                       if method == "backdoor" else {})}
        signature = signature_of(settings)
        final_dir = base / rate_dir_name(rate)
        summary = {}

        def build(work, rate=rate, final_dir=final_dir, signature=signature):
            if method == "label_flipping":
                summary["text"] = build_label_flipping(work, final_dir, train_records, rate, seed, signature)
            else:
                summary["text"] = build_backdoor_train(work, final_dir, train_records, rate, seed,
                                                       signature, method_cfg)

        if build_atomically(final_dir, base, signature, overwrite, build):
            print(f"{final_dir.name}: {summary['text']}")

    if method == "backdoor":
        valid_records = discover_images(["valid"], limit, full_valid=True)   # every raw valid image: covers valid and test
        settings = {"method": "backdoor_triggered_valid", "seed": seed, "limit": limit,
                    **{k: method_cfg[k] for k in ("target_class", "patch_size", "position", "color")}}
        signature = signature_of(settings)
        final_dir = base / "triggered_valid"
        summary = {}

        def build_valid(work):
            summary["text"] = build_triggered_valid(work, final_dir, valid_records, seed, signature, method_cfg)

        if build_atomically(final_dir, base, signature, overwrite, build_valid):
            print(f"{final_dir.name}: {summary['text']}")

    print("\nDone.")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate poisoned training sets.")
    parser.add_argument("--method", choices=list(METHOD_FOLDERS), required=True)
    parser.add_argument("--rates", nargs="+", type=float, default=None,
                        help="Poison rates in percent. Default: configs/poisoning.yaml.")
    parser.add_argument("--seed", type=int, default=None, help="Default: configs/poisoning.yaml.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete and rebuild folders whose settings changed (or that already exist).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N images per split/class (quick tests; use with --output-root).")
    parser.add_argument("--output-root", type=Path, default=POISONED_DATA_DIR,
                        help="Base output directory. Default: Data/Poisoned_dat.")
    return parser.parse_args()


def main():
    args = parse_arguments()
    try:
        generate_poisoned(args.method, args.rates, args.seed, args.overwrite, args.limit, args.output_root)
    except FileExistsError as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
