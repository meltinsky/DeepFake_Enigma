"""
Generate corrupted versions of the RVF10K dataset (random/fixed degradations, NOT adversarial attacks).

Input:
    Data/Raw_dat/rvf10k/{train,valid}/{fake,real}/

Output (default root Data/Corrupted_dat):
    Gaussian/sigma_4_255/<split>/<class>/<name>.png          levels: sigma in 1/255 units
    Gaussian_Blur/kernel_5/...                               levels: kernel size
    JPEG_Compression/quality_70/<split>/<class>/<name>.jpg   levels: JPEG quality (real JPEG files)
    Brightness/factor_0_6/...  Contrast/factor_1_2/...       levels: enhancement factor
    Motion_Blur/kernel_9/...                                 levels: kernel length
    Occlusion/area_10/...                                    levels: % of image area
    <each corruption folder>/metadata.csv                    one row per generated image

Images keep the native resolution and are saved as PNG (no extra compression), except JPEG_Compression,
whose files are the encoded JPEGs themselves. Each (image, corruption, level) pair gets a deterministic
seed, so reruns reproduce identical files. Existing valid outputs with matching metadata are skipped,
so interrupted runs can simply be restarted. Default levels come from configs/corruptions.yaml.

Run:
    python -m src.corruptions.generate_corruptions --corruption all --splits test
    python -m src.corruptions.generate_corruptions --corruption gaussian jpeg --splits train valid test
    python -m src.corruptions.generate_corruptions --corruption occlusion --levels 10 --limit 4 --output-root <dir>
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from src.corruptions import methods
from src.utils.config import load_yaml
from src.utils.io import (
    discover_images,
    fmt_255,
    image_is_valid,
    load_clean_uint8,
    save_png_atomic,
    write_bytes_atomic,
)
from src.utils.metadata import load_metadata, save_metadata
from src.utils.paths import CONFIGS_DIR, CORRUPTED_DATA_DIR, DATASET_ROOT, ensure_outside_raw
from src.utils.seed import stable_id, stable_seed


# =========================================================
# CORRUPTION REGISTRY
# =========================================================

@dataclass(frozen=True)
class Corruption:
    key: str                      # command-line name
    folder: str                   # folder under the output root; also stored as 'attack' in the metadata
    param: str                    # parameter name stored in the metadata
    cast: Callable                # int or float
    dir_name: Callable            # level -> parameter folder name
    func: Optional[Callable]      # (image, level, rng) -> (array, details); None = JPEG encoding
    valid: Callable               # level -> bool
    rule: str                     # message when a level is invalid
    suffix: str = ".png"
    image_format: str = "PNG"


def _decimal_dir(prefix, value):
    return f"{prefix}_{fmt_255(value).replace('.', '_')}"


CORRUPTIONS = {c.key: c for c in (
    Corruption("gaussian", "Gaussian", "sigma_255", float,
               lambda v: f"sigma_{fmt_255(v).replace('.', 'p')}_255",
               methods.gaussian_noise, lambda v: v >= 0, "sigma must be >= 0"),
    Corruption("gaussian_blur", "Gaussian_Blur", "kernel", int,
               lambda v: f"kernel_{v}",
               methods.gaussian_blur, lambda v: v >= 3 and v % 2 == 1, "kernel must be an odd integer >= 3"),
    Corruption("jpeg", "JPEG_Compression", "quality", int,
               lambda v: f"quality_{v}",
               None, lambda v: 1 <= v <= 100, "quality must be an integer in [1, 100]",
               suffix=".jpg", image_format="JPEG"),
    Corruption("brightness", "Brightness", "factor", float,
               lambda v: _decimal_dir("factor", v),
               methods.brightness, lambda v: v >= 0, "factor must be >= 0"),
    Corruption("contrast", "Contrast", "factor", float,
               lambda v: _decimal_dir("factor", v),
               methods.contrast, lambda v: v >= 0, "factor must be >= 0"),
    Corruption("motion_blur", "Motion_Blur", "kernel", int,
               lambda v: f"kernel_{v}",
               methods.motion_blur, lambda v: v >= 2, "kernel must be an integer >= 2"),
    Corruption("occlusion", "Occlusion", "area_percent", float,
               lambda v: _decimal_dir("area", v),
               methods.occlusion, lambda v: 0 < v <= 100, "area must be in (0, 100]"),
)}


def cast_levels(spec, values):
    """Cast and validate levels (duplicates removed, order kept)."""
    levels = []
    for value in values:
        if spec.cast is int:
            if float(value) != int(value):
                raise ValueError(f"{spec.key}: level {value} must be an integer.")
            level = int(value)
        else:
            level = float(value)
        if not spec.valid(level):
            raise ValueError(f"{spec.key}: invalid level {value} ({spec.rule}).")
        if level not in levels:
            levels.append(level)
    return levels


# =========================================================
# GENERATION
# =========================================================

def make_row(spec, record, level, seed, root, rel, width, height):
    row = {
        "image_id": stable_id(spec.folder, fmt_255(level), record["relative_path"].as_posix()),
        "source_image": str(record["path"]),
        "source_relative_path": record["relative_path"].as_posix(),
        "split": record["split"],
        "class_name": record["class_name"],
        "label": record["label"],
        "attack": spec.folder,
        "attack_category": "corruption",
        "parameter_name": spec.param,
        "parameter_value": level,
        "seed": seed,
        "width": width,
        "height": height,
        "output_image": str(root / rel),
        "output_relative_path": rel,
        "status": "",
        "error": "",
    }
    if spec.key == "gaussian":
        row["sigma"] = level / 255.0
        row["sigma_pixel_units"] = level
    return row


def _init_worker():
    """One OpenCV thread per worker process: the parallelism comes from the processes."""
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass


def _process_record(job):
    """
    All corruptions and levels of ONE source image (runs in the main process or in a worker process).

    job = (record, tasks, seed, overwrite) with tasks = [(key, level, root, old_metadata_row_or_None), ...].
    Returns [(key, level, rel, row, outcome)] with outcome 'generated', 'skipped' or 'error'.
    """
    record, tasks, seed, overwrite = job
    # Decode each source image once and reuse it for every corruption and level.
    try:
        image = load_clean_uint8(record["path"])
        height, width = image.shape[:2]
        load_error = None
    except Exception as exc:
        image, width, height, load_error = None, "", "", repr(exc)

    results = []
    for key, level, root, old in tasks:
        spec, root = CORRUPTIONS[key], Path(root)
        rel = f"{spec.dir_name(level)}/{record['relative_path'].with_suffix(spec.suffix).as_posix()}"
        output_path = root / rel
        image_seed = stable_seed(seed, spec.folder, record["relative_path"].as_posix(), fmt_255(level), bits=64)
        row = make_row(spec, record, level, image_seed, root, rel, width, height)

        if (not overwrite and old is not None and old.get("status") == "ok"
                and str(old.get("seed")) != str(image_seed)):
            raise RuntimeError(
                f"{spec.folder}/{spec.dir_name(level)} was generated with a different seed or "
                "settings. Use --overwrite to replace it, or another --output-root."
            )

        if image is None:
            row["status"], row["error"] = "error", load_error
            outcome = "error"
        else:
            try:
                up_to_date = (
                    not overwrite
                    and old is not None
                    and old.get("status") == "ok"
                    and str(old.get("seed")) == str(image_seed)
                    and output_path.exists()
                    and image_is_valid(output_path, (width, height), spec.image_format)
                )
                if up_to_date:
                    row["details"] = old.get("details", "")
                    row["generated_at"] = old.get("generated_at", "")
                    outcome = "skipped"
                else:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    rng = np.random.default_rng(image_seed)
                    if spec.func is None:
                        write_bytes_atomic(methods.jpeg_bytes(image, level), output_path)
                        details = {}
                    else:
                        array, details = spec.func(image, level, rng)
                        if array.shape != image.shape or array.dtype != np.uint8:
                            raise RuntimeError(f"{spec.key} changed shape/dtype: {array.shape} {array.dtype}")
                        save_png_atomic(array, output_path)
                    row["details"] = json.dumps(details, sort_keys=True) if details else ""
                    row["generated_at"] = datetime.now().isoformat(timespec="seconds")
                    outcome = "generated"
                row["status"] = "ok"
            except Exception as exc:
                row["status"], row["error"] = "error", repr(exc)
                outcome = "error"
        results.append((key, level, rel, row, outcome))
    return results


def generate_corruptions(keys, splits, levels=None, seed=42, overwrite=False, limit=None,
                         output_root=CORRUPTED_DATA_DIR, workers=1):
    """
    Generate the given corruptions (keys of CORRUPTIONS) for the given splits.

    levels: optional list overriding the configured levels (only valid with a single corruption).
    workers: processes used (1 = in this process). Every (image, corruption, level) has its own seed, so the
    files are identical whatever the number of workers.
    Returns the number of errors.
    """
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_ROOT}")
    if levels is not None and len(keys) != 1:
        raise ValueError("--levels can only be used with a single corruption.")

    output_root = ensure_outside_raw(output_root)
    configured = load_yaml(CONFIGS_DIR / "corruptions.yaml")["corruptions"]

    records = discover_images(splits, limit)
    if not records:
        raise RuntimeError("No supported images found. Check the dataset path.")

    states = []
    for key in keys:
        spec = CORRUPTIONS[key]
        root = output_root / spec.folder
        root.mkdir(parents=True, exist_ok=True)
        level_values = cast_levels(spec, levels if levels is not None else configured[key]["levels"])
        states.append({
            "spec": spec,
            "levels": level_values,
            "root": root,
            "meta_path": root / "metadata.csv",
            "rows": load_metadata(root / "metadata.csv"),
            "counts": {lv: {"generated": 0, "skipped": 0, "errors": 0} for lv in level_values},
        })

    total_images = len(records)
    print("=" * 70)
    print("CORRUPTION GENERATION")
    print("=" * 70)
    print(f"Dataset:     {DATASET_ROOT}")
    print(f"Output root: {output_root}")
    print(f"Splits:      {', '.join(splits)}")
    print(f"Images:      {total_images:,}" + (f" (limit {limit}/class)" if limit else ""))
    for state in states:
        print(f"{state['spec'].folder:<17}levels {state['levels']}")
    print(f"Seed:        {seed} | overwrite: {overwrite} | workers: {workers}")

    def jobs():
        for record in records:
            tasks = []
            for state in states:
                spec = state["spec"]
                for level in state["levels"]:
                    rel = f"{spec.dir_name(level)}/{record['relative_path'].with_suffix(spec.suffix).as_posix()}"
                    tasks.append((spec.key, level, str(state["root"]), state["rows"].get(rel)))
            yield record, tasks, seed, overwrite

    by_key = {state["spec"].key: state for state in states}
    pool = None
    try:
        if workers > 1:
            import multiprocessing

            pool = multiprocessing.Pool(workers, initializer=_init_worker)
            outcomes = pool.imap(_process_record, jobs(), chunksize=8)
        else:
            outcomes = map(_process_record, jobs())

        for index, results in enumerate(outcomes, start=1):
            for key, level, rel, row, outcome in results:
                state = by_key[key]
                state["rows"][rel] = row
                state["counts"][level]["errors" if outcome == "error" else outcome] += 1

            if index % 100 == 0 or index == total_images:
                print(f"\rProgress: {index:,}/{total_images:,} images ({index / total_images * 100:.1f}%)",
                      end="", flush=True)
    finally:
        if pool is not None:
            pool.terminate()
        # Saved even on Ctrl+C, so finished work is always recorded.
        for state in states:
            save_metadata(state["meta_path"], state["rows"])

    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)

    total_errors = 0
    for state in states:
        spec = state["spec"]
        for level in state["levels"]:
            c = state["counts"][level]
            total_errors += c["errors"]
            print(f"{spec.folder + '/' + spec.dir_name(level):<36} generated: {c['generated']:>6,} | "
                  f"skipped: {c['skipped']:>6,} | errors: {c['errors']:>4,}")
        print(f"  metadata rows: {len(state['rows']):,} -> {state['meta_path']}")

    return total_errors


# =========================================================
# COMMAND LINE INTERFACE
# =========================================================

def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate corrupted RVF10K images.")
    parser.add_argument("--corruption", nargs="+", required=True,
                        choices=[*CORRUPTIONS, "all"],
                        help="One or more corruptions, or 'all'.")
    parser.add_argument("--splits", nargs="+", choices=["train", "valid", "test"], default=["test"],
                        help="Dataset splits to process. Default: test (valid and test are the two halves of the "
                             "raw valid folder; run python -m src.data.splits first).")
    parser.add_argument("--levels", nargs="+", type=float, default=None,
                        help="Override the configured levels (single corruption only).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Global seed. Default: configs/corruptions.yaml.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Regenerate images even if valid outputs exist.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N images per split/class (for quick tests).")
    parser.add_argument("--output-root", type=Path, default=CORRUPTED_DATA_DIR,
                        help="Base output directory. Default: Data/Corrupted_dat.")
    parser.add_argument("--workers", type=int, default=None,
                        help="Processes used. Default: CPU cores - 1, at most 8 (the pipeline passes the hardware "
                             "profile's value). The files are identical for any number of workers.")
    return parser.parse_args()


def main():
    args = parse_arguments()
    keys = list(CORRUPTIONS) if "all" in args.corruption else list(dict.fromkeys(args.corruption))
    seed = args.seed if args.seed is not None else load_yaml(CONFIGS_DIR / "corruptions.yaml")["seed"]

    workers = args.workers if args.workers else max(1, min(8, (os.cpu_count() or 2) - 1))
    errors = generate_corruptions(
        keys, args.splits, levels=args.levels, seed=seed,
        overwrite=args.overwrite, limit=args.limit, output_root=args.output_root, workers=workers,
    )
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
