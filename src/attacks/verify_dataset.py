"""
Common verification for generated datasets (Gaussian, FGSM, PGD).

Per metadata.csv it checks: row/file counts, class and split distribution,
missing and orphan files, corrupted files, image size/format/mode, duplicate
output paths and IDs, metadata consistency, completeness across settings, and
perturbation statistics against the clean reference image.

Perturbation statistics (0-255 units):
    mean|d|            mean absolute perturbation
    max|d|             maximum absolute perturbation (any pixel, any image)
    mean Linf/img      mean over images of the per-image L-infinity norm
    % pixels changed   share of pixels where at least one channel differs
    bound violations   images whose L-infinity exceeds the stated epsilon
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from attack_common import DATASET_ROOT, load_clean_uint8
from attack_config import ADVERSARIAL_DATA_DIR, CORRUPTED_DATA_DIR

BASE_REQUIRED = [
    "image_id", "source_relative_path", "split", "class_name", "attack",
    "output_relative_path", "status", "width", "height",
]
ADVERSARIAL_REQUIRED = [
    "epsilon_pixel_units", "model_architecture", "model_checkpoint",
    "model_checkpoint_sha256", "input_size", "config_signature", "label",
]


def discover_roots():
    roots = []
    for base in (CORRUPTED_DATA_DIR, ADVERSARIAL_DATA_DIR):
        if base.exists():
            roots += [p.parent for p in sorted(base.rglob("metadata.csv"))]
    return roots


def required_fields(row):
    attack = row.get("attack", "")
    fields = list(BASE_REQUIRED)
    if attack in ("FGSM", "PGD"):
        fields += ADVERSARIAL_REQUIRED
    if attack == "PGD":
        fields += ["iterations", "step_size"]
    if attack == "Gaussian":
        fields += ["sigma_pixel_units"]
    return fields


def read_uint8(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def group_key(row):
    return (
        row.get("attack", ""),
        row.get("model_tag") or "-",
        row["output_relative_path"].split("/")[0],
    )


def verify_root(root, sample, seed):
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
    disk = {p.relative_to(root).as_posix() for p in root.rglob("*.png")}
    missing = set(paths) - disk
    orphans = disk - set(paths)
    if missing:
        problems.append(f"{len(missing)} files in metadata missing on disk")
    if orphans:
        problems.append(f"{len(orphans)} PNG files on disk not in metadata")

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
        "values": 0, "sumabs": 0.0, "max": 0, "linf_sum": 0.0,
        "pixels": 0, "pixels_changed": 0, "violations": 0,
        "acc_n": 0, "clean_ok": 0, "adv_ok": 0,
    })

    # ---- per-row checks ------------------------------------------------------
    for idx, row in enumerate(rows):
        g = groups[group_key(row)]
        g["rows"] += 1
        g["split"][row.get("split", "?")] += 1
        g["class"][row.get("class_name", "?")] += 1

        name = row["output_relative_path"]

        empty = [f for f in required_fields(row) if str(row.get(f, "")).strip() == ""]
        if empty:
            problems.append(f"{name}: empty required fields {empty}")
        if row.get("status") != "ok":
            problems.append(f"{name}: status={row.get('status')} {row.get('error', '')}")

        src_rel = row.get("source_relative_path", "")
        if not src_rel.startswith(f"{row.get('split')}/{row.get('class_name')}/"):
            problems.append(f"{name}: source path inconsistent with split/class")
        src_path = DATASET_ROOT / src_rel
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

        if fmt != "PNG":
            problems.append(f"{name}: format {fmt}")
        if mode != "RGB":
            problems.append(f"{name}: mode {mode}")
        if size != expected:
            problems.append(f"{name}: size {size} != expected {expected}")
            continue

        # attack success bookkeeping from metadata
        if all(str(row.get(k, "")).strip() != "" for k in ("label", "clean_pred", "adv_pred")):
            g["acc_n"] += 1
            g["clean_ok"] += int(row["clean_pred"] == row["label"])
            g["adv_ok"] += int(row["adv_pred"] == row["label"])

        # perturbation statistics against the clean reference
        if idx in stats_rows and src_path.exists():
            try:
                noisy = read_uint8(out_path)
                if row["attack"] in ("FGSM", "PGD"):
                    clean = load_clean_uint8(
                        src_path, int(row["input_size"]),
                        row.get("resize_interpolation") or "bilinear",
                    )
                else:
                    clean = load_clean_uint8(src_path)

                if noisy.shape != clean.shape:
                    problems.append(f"{name}: shape {noisy.shape} != clean {clean.shape}")
                    continue

                diff = np.abs(noisy.astype(np.int16) - clean.astype(np.int16))
                linf = int(diff.max())

                g["stat_images"] += 1
                g["values"] += diff.size
                g["sumabs"] += float(diff.sum())
                g["max"] = max(g["max"], linf)
                g["linf_sum"] += linf
                g["pixels"] += diff.shape[0] * diff.shape[1]
                g["pixels_changed"] += int((diff.max(axis=2) > 0).sum())

                bound = str(row.get("epsilon_pixel_units", "")).strip()
                if row["attack"] in ("FGSM", "PGD") and bound:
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
    report = {}
    print(f"\n{'=' * 70}\n{root}\n{'=' * 70}")
    print(f"Rows: {len(rows):,} | PNG files on disk: {len(disk):,}")

    for key in sorted(groups):
        g = groups[key]
        attack, tag, folder = key
        print(f"\n[{attack} | {tag} | {folder}]  images={g['rows']:,}")
        print(f"  splits={dict(g['split'])}  classes={dict(g['class'])}")

        entry = {"images": g["rows"], "splits": dict(g["split"]), "classes": dict(g["class"])}

        if g["stat_images"]:
            entry.update({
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


def main():
    parser = argparse.ArgumentParser(description="Verify generated datasets.")
    parser.add_argument("--roots", nargs="*", type=Path, default=None,
                        help="Directories containing metadata.csv. Default: auto-discover.")
    parser.add_argument("--sample", type=int, default=None,
                        help="Max images per setting for perturbation statistics.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, default=None,
                        help="Optional JSON file for the statistics.")
    args = parser.parse_args()

    roots = [r.resolve() for r in args.roots] if args.roots else discover_roots()
    if not roots:
        raise RuntimeError("No metadata.csv found.")

    all_problems = 0
    full_report = {}

    for root in roots:
        problems, report = verify_root(root, args.sample, args.seed)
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