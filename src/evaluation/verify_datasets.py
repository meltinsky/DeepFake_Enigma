"""
Common verification for generated datasets (corruptions and adversarial attacks).

Per metadata.csv it checks: row/file counts, class and split distribution,
missing and orphan files, corrupted files, image size/format/mode, duplicate
output paths and IDs, metadata consistency, completeness across settings, and
perturbation statistics against the clean reference image.

Perturbation statistics (0-255 units, perturbed minus clean):
    mean d / std d     signed mean and standard deviation (std d ~ sigma for Gaussian noise)
    mean|d|            mean absolute perturbation
    max|d|             maximum absolute perturbation (any pixel, any image)
    mean Linf/img      mean over images of the per-image L-infinity norm
    % pixels changed   share of pixels where at least one channel differs
    bound violations   adversarial images whose L-infinity exceeds the stated epsilon

Extra checks (flags):
    --expect-full            image counts equal the raw dataset's counts per split/class
    --check-reproducible N   regenerate the first N images per split/class of each corruption
                             into a temporary folder and compare pixels with the existing files
    --raw-manifest write     store SHA-256 of every raw image (run BEFORE generating data)
    --raw-manifest check     confirm the raw dataset is unchanged since the manifest was written

Run:
    python -m src.evaluation.verify_datasets
"""

import argparse
import csv
import json
import math
import random
import sys
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.splits import source_path
from src.utils.config import load_yaml
from src.utils.io import discover_images, file_sha256, load_clean_uint8
from src.utils.metadata import discover_metadata_roots, level_of
from src.utils.paths import CONFIGS_DIR, DATASET_ROOT, RESULTS_DIR

IMAGE_SUFFIXES = {".png", ".jpg"}
RAW_MANIFEST = RESULTS_DIR / "raw_manifest.json"

BASE_REQUIRED = [
    "image_id", "source_relative_path", "split", "class_name", "attack",
    "output_relative_path", "status", "width", "height",
]
ADVERSARIAL_REQUIRED = [
    "epsilon_pixel_units", "model_architecture", "model_checkpoint",
    "model_checkpoint_sha256", "input_size", "config_signature", "label",
]


def is_evasion(row):
    return row.get("attack_category") == "evasion"


def required_fields(row):
    fields = list(BASE_REQUIRED)
    if is_evasion(row):
        fields += ADVERSARIAL_REQUIRED
        if row.get("attack") != "FGSM":
            fields += ["iterations", "step_size"]
    if row.get("attack") == "Gaussian":
        fields += ["sigma_pixel_units"]
    elif row.get("attack_category") == "corruption":
        fields += ["parameter_name", "parameter_value"]
    return fields


def expected_format(path):
    return "JPEG" if Path(path).suffix.lower() == ".jpg" else "PNG"


@lru_cache(maxsize=None)
def expected_quantization(quality):
    """Quantization tables PIL writes for this JPEG quality."""
    buffer = BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return {k: list(v) for k, v in image.quantization.items()}


@lru_cache(maxsize=None)
def raw_counts(split):
    counts = Counter()
    for record in discover_images([split]):
        counts[record["class_name"]] += 1
    return counts


def read_uint8(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def group_key(row):
    return (
        row.get("attack", ""),
        row.get("model_tag") or "-",
        row["output_relative_path"].split("/")[0],
    )


def verify_root(root, sample, seed, expect_full=False):
    problems = []
    metadata_path = root / "metadata.csv"

    with open(metadata_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = list(reader)

    if "output_relative_path" not in header:
        return ["metadata has no output_relative_path column"], {}

    # ---- duplicates --------------------------------------------------------
    paths = [r["output_relative_path"] for r in rows]
    if len(paths) != len(set(paths)):
        problems.append(f"{len(paths) - len(set(paths))} duplicate output paths")
    lowered = [p.lower() for p in paths]
    if len(lowered) != len(set(lowered)) and len(paths) == len(set(paths)):
        problems.append("output paths that differ only by case")

    ids = [r.get("image_id", "") for r in rows]
    if len(ids) != len(set(ids)):
        problems.append(f"{len(ids) - len(set(ids))} duplicate image_id values")

    pairs = [(group_key(r), r.get("source_relative_path")) for r in rows]
    if len(pairs) != len(set(pairs)):
        problems.append("same source image appears twice in one setting")

    # ---- disk vs metadata --------------------------------------------------
    disk = {
        p.relative_to(root).as_posix() for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    }
    missing = set(paths) - disk
    orphans = disk - set(paths)
    if missing:
        problems.append(f"{len(missing)} files in metadata missing on disk")
    if orphans:
        problems.append(f"{len(orphans)} image files on disk not in metadata")

    # ---- choose rows for perturbation statistics ---------------------------
    by_group = defaultdict(list)
    for i, r in enumerate(rows):
        by_group[group_key(r)].append(i)

    rng = random.Random(seed)
    stats_rows = set()
    for indices in by_group.values():
        chosen = indices if sample is None else rng.sample(indices, min(sample, len(indices)))
        stats_rows.update(chosen)

    groups = defaultdict(lambda: {
        "rows": 0, "split": Counter(), "class": Counter(), "stat_images": 0,
        "values": 0, "sum": 0.0, "sumsq": 0.0, "sumabs": 0.0, "max": 0,
        "linf_sum": 0.0, "pixels": 0, "pixels_changed": 0, "violations": 0,
        "acc_n": 0, "clean_ok": 0, "adv_ok": 0, "split_class": Counter(),
    })

    # ---- per-row checks ------------------------------------------------------
    for idx, row in enumerate(rows):
        g = groups[group_key(row)]
        g["rows"] += 1
        g["split"][row.get("split", "?")] += 1
        g["class"][row.get("class_name", "?")] += 1
        g["split_class"][(row.get("split", "?"), row.get("class_name", "?"))] += 1

        name = row["output_relative_path"]

        empty = [f for f in required_fields(row) if str(row.get(f, "")).strip() == ""]
        if empty:
            problems.append(f"{name}: empty required fields {empty}")
        if row.get("status") != "ok":
            problems.append(f"{name}: status={row.get('status')} {row.get('error', '')}")

        src_rel = row.get("source_relative_path", "")
        if not src_rel.startswith(f"{row.get('split')}/{row.get('class_name')}/"):
            problems.append(f"{name}: source path inconsistent with split/class")
        src_path = source_path(src_rel)
        if not src_path.exists():
            problems.append(f"{name}: source image missing")

        out_path = root / name
        if not out_path.exists():
            continue

        if str(row.get("input_size", "")).strip():
            expected = (int(row["input_size"]),) * 2
        else:
            expected = (int(row["width"]), int(row["height"]))

        try:
            with Image.open(out_path) as image:
                image.verify()
            with Image.open(out_path) as image:
                fmt, mode, size = image.format, image.mode, image.size
        except Exception as exc:
            problems.append(f"{name}: corrupted file ({exc!r})")
            continue

        if fmt != expected_format(out_path):
            problems.append(f"{name}: format {fmt}, expected {expected_format(out_path)}")
        if mode != "RGB":
            problems.append(f"{name}: mode {mode}")
        if size != expected:
            problems.append(f"{name}: size {size} != expected {expected}")
            continue

        # JPEG files must really use the stated quality (compare quantization tables)
        if row.get("attack") == "JPEG_Compression" and str(row.get("parameter_value", "")).strip():
            try:
                with Image.open(out_path) as image:
                    actual = {k: list(v) for k, v in image.quantization.items()}
                if actual != expected_quantization(int(float(row["parameter_value"]))):
                    problems.append(f"{name}: JPEG quantization does not match quality {row['parameter_value']}")
            except Exception as exc:
                problems.append(f"{name}: JPEG quality check failed ({exc!r})")

        # attack success bookkeeping from metadata
        if all(str(row.get(k, "")).strip() != "" for k in ("label", "clean_pred", "adv_pred")):
            g["acc_n"] += 1
            g["clean_ok"] += int(row["clean_pred"] == row["label"])
            g["adv_ok"] += int(row["adv_pred"] == row["label"])

        # perturbation statistics against the clean reference
        if idx in stats_rows and src_path.exists():
            try:
                noisy = read_uint8(out_path)
                if is_evasion(row):
                    clean = load_clean_uint8(
                        src_path, int(row["input_size"]),
                        row.get("resize_interpolation") or "bilinear",
                    )
                else:
                    clean = load_clean_uint8(src_path)

                if noisy.shape != clean.shape:
                    problems.append(f"{name}: shape {noisy.shape} != clean {clean.shape}")
                    continue

                signed = noisy.astype(np.int16) - clean.astype(np.int16)
                diff = np.abs(signed)
                linf = int(diff.max())

                g["stat_images"] += 1
                g["values"] += diff.size
                g["sum"] += float(signed.sum())
                g["sumsq"] += float((signed.astype(np.float64) ** 2).sum())
                g["sumabs"] += float(diff.sum())
                g["max"] = max(g["max"], linf)
                g["linf_sum"] += linf
                g["pixels"] += diff.shape[0] * diff.shape[1]
                g["pixels_changed"] += int((diff.max(axis=2) > 0).sum())

                bound = str(row.get("epsilon_pixel_units", "")).strip()
                if is_evasion(row) and bound:
                    if linf > float(bound) + 1e-6:
                        g["violations"] += 1
                        problems.append(f"{name}: Linf {linf} exceeds epsilon {bound}/255")
            except Exception as exc:
                problems.append(f"{name}: statistics failed ({exc!r})")

    # ---- completeness across settings ----------------------------------------
    sources_by_folder = defaultdict(set)
    for r in rows:
        sources_by_folder[(r.get("attack", ""), r.get("model_tag") or "-", r["output_relative_path"].split("/")[0])].add(
            r.get("source_relative_path")
        )
    union = defaultdict(set)
    for (attack, tag, _), srcs in sources_by_folder.items():
        union[(attack, tag)] |= srcs
    for (attack, tag, folder), srcs in sources_by_folder.items():
        gap = len(union[(attack, tag)]) - len(srcs)
        if gap:
            problems.append(f"{folder}: {gap} source images present in other settings but missing here")

    # ---- report ---------------------------------------------------------------
    if expect_full:
        for key, g in groups.items():
            for (split, class_name), n in g["split_class"].items():
                expected_n = raw_counts(split).get(class_name, 0)
                if n != expected_n:
                    problems.append(f"{'|'.join(key)}: {split}/{class_name} has {n} images, raw dataset has {expected_n}")

    report = {}
    print(f"\n{'=' * 70}\n{root}\n{'=' * 70}")
    print(f"Rows: {len(rows):,} | image files on disk: {len(disk):,}")

    for key in sorted(groups):
        g = groups[key]
        attack, tag, folder = key
        print(f"\n[{attack} | {tag} | {folder}]  images={g['rows']:,}")
        print(f"  splits={dict(g['split'])}  classes={dict(g['class'])}")

        entry = {"images": g["rows"], "splits": dict(g["split"]), "classes": dict(g["class"])}

        if g["stat_images"]:
            mean_d = g["sum"] / g["values"]
            std_d = math.sqrt(max(g["sumsq"] / g["values"] - mean_d ** 2, 0.0))
            entry.update({
                "mean_perturbation": mean_d,
                "std_perturbation": std_d,
                "mean_abs_perturbation": g["sumabs"] / g["values"],
                "max_abs_perturbation": g["max"],
                "mean_linf_per_image": g["linf_sum"] / g["stat_images"],
                "pct_pixels_changed": 100.0 * g["pixels_changed"] / g["pixels"],
                "bound_violations": g["violations"],
                "stat_images": g["stat_images"],
                "units": "0-255",
            })
            print(
                f"  perturbation (0-255, {g['stat_images']:,} images): "
                f"mean d={mean_d:.3f}  std d={std_d:.3f}  "
                f"mean|d|={entry['mean_abs_perturbation']:.3f}  "
                f"max|d|={entry['max_abs_perturbation']}  "
                f"mean Linf/img={entry['mean_linf_per_image']:.2f}  "
                f"%pixels changed={entry['pct_pixels_changed']:.1f}  "
                f"bound violations={g['violations']}"
            )

        if g["acc_n"]:
            entry["clean_accuracy"] = g["clean_ok"] / g["acc_n"]
            entry["adv_accuracy"] = g["adv_ok"] / g["acc_n"]
            print(
                f"  source-model accuracy: clean={entry['clean_accuracy']:.4f} "
                f"-> adversarial={entry['adv_accuracy']:.4f}"
            )

        report["|".join(key)] = entry

    return problems, report


def check_reproducibility(root, n, generation_seed):
    """
    Regenerate the first n images per split/class of a corruption folder into a temporary folder and
    compare their pixels with the existing files. Returns a list of problems, or None if the folder
    is not a corruption dataset.
    """
    from src.corruptions.generate_corruptions import CORRUPTIONS, generate_corruptions

    with open(root / "metadata.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    folders = {c.folder: c.key for c in CORRUPTIONS.values()}
    attacks = {r.get("attack") for r in rows}
    if len(attacks) != 1 or next(iter(attacks)) not in folders:
        return None

    attack = next(iter(attacks))
    levels = sorted({float(level_of(r)) for r in rows})
    splits = sorted({r["split"] for r in rows})
    problems = []

    with tempfile.TemporaryDirectory(prefix="corruption_repro_") as tmp:
        errors = generate_corruptions(
            [folders[attack]], splits, levels=levels, seed=generation_seed,
            limit=n, output_root=Path(tmp),
        )
        if errors:
            problems.append(f"regeneration reported {errors} error(s)")

        folder = Path(tmp) / attack
        compared = 0
        for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
            rel = path.relative_to(folder)
            existing = root / rel
            if not existing.exists():
                problems.append(f"{rel.as_posix()}: not found in the existing dataset")
            elif not np.array_equal(read_uint8(path), read_uint8(existing)):
                problems.append(f"{rel.as_posix()}: pixels differ from the regenerated image")
            compared += 1

    print(f"  reproducibility: {compared} regenerated images compared with the existing files")
    return problems


def run_raw_manifest(mode):
    """write: store SHA-256 of every raw file; check: compare the raw dataset with that manifest."""
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_ROOT}")

    if mode == "write":
        if RAW_MANIFEST.exists():
            raise FileExistsError(f"{RAW_MANIFEST} already exists; delete it first to write a new one.")
        files = sorted(p for p in DATASET_ROOT.rglob("*") if p.is_file())
        hashes = {p.relative_to(DATASET_ROOT).as_posix(): file_sha256(p) for p in files}
        RAW_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        RAW_MANIFEST.write_text(json.dumps(hashes, indent=0), encoding="utf-8")
        print(f"Manifest of {len(hashes):,} raw files written to {RAW_MANIFEST}")
        return 0

    if not RAW_MANIFEST.exists():
        raise FileNotFoundError(f"{RAW_MANIFEST} not found; run with --raw-manifest write first.")
    expected = json.loads(RAW_MANIFEST.read_text(encoding="utf-8"))
    current = {
        p.relative_to(DATASET_ROOT).as_posix(): file_sha256(p)
        for p in sorted(DATASET_ROOT.rglob("*")) if p.is_file()
    }
    missing = sorted(set(expected) - set(current))
    added = sorted(set(current) - set(expected))
    modified = sorted(k for k in set(expected) & set(current) if expected[k] != current[k])
    for label, items in (("missing", missing), ("added", added), ("modified", modified)):
        for item in items[:10]:
            print(f"  {label}: {item}")
    total = len(missing) + len(added) + len(modified)
    print(f"Raw dataset: {len(current):,} files, {total} difference(s) from the manifest -> "
          f"{'UNCHANGED' if not total else 'CHANGED'}")
    return total


def main():
    parser = argparse.ArgumentParser(description="Verify generated datasets.")
    parser.add_argument("--roots", nargs="*", type=Path, default=None,
                        help="Directories containing metadata.csv. Default: auto-discover.")
    parser.add_argument("--sample", type=int, default=None,
                        help="Max images per setting for perturbation statistics.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the statistics sampling.")
    parser.add_argument("--report", type=Path, default=None,
                        help="Optional JSON file for the statistics.")
    parser.add_argument("--expect-full", action="store_true",
                        help="Require the same image counts as the raw dataset per split/class.")
    parser.add_argument("--check-reproducible", type=int, default=None, metavar="N",
                        help="Regenerate N images per split/class of each corruption and compare pixels.")
    parser.add_argument("--generation-seed", type=int, default=None,
                        help="Seed used to generate the corruptions. Default: configs/corruptions.yaml.")
    parser.add_argument("--raw-manifest", choices=["write", "check"], default=None,
                        help="Only run the raw-dataset manifest action and exit.")
    args = parser.parse_args()

    if args.raw_manifest:
        sys.exit(1 if run_raw_manifest(args.raw_manifest) else 0)

    generation_seed = args.generation_seed
    if generation_seed is None:
        generation_seed = load_yaml(CONFIGS_DIR / "corruptions.yaml")["seed"]

    roots = [r.resolve() for r in args.roots] if args.roots else discover_metadata_roots()
    if not roots:
        raise RuntimeError("No metadata.csv found.")

    all_problems = 0
    full_report = {}

    for root in roots:
        problems, report = verify_root(root, args.sample, args.seed, args.expect_full)
        if args.check_reproducible:
            extra = check_reproducibility(root, args.check_reproducible, generation_seed)
            problems += extra or []
        full_report[str(root)] = report
        all_problems += len(problems)
        print(f"\nRESULT: {'OK' if not problems else f'{len(problems)} PROBLEM(S)'}")
        for p in problems[:25]:
            print(f"  - {p}")
        if len(problems) > 25:
            print(f"  ... and {len(problems) - 25} more")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
        print(f"\nReport written to {args.report}")

    sys.exit(1 if all_problems else 0)


if __name__ == "__main__":
    main()
