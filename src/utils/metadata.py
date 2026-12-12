"""
Metadata CSV shared by corruptions, adversarial attacks and poisoning.

One row per generated image, keyed by output_relative_path. The schema is the union
of the columns used by every generator; columns that do not apply stay empty.
Writes are atomic and idempotent (rerunning updates rows in place).
"""

import csv
import os
import shutil

from src.utils.paths import ADVERSARIAL_DATA_DIR, CORRUPTED_DATA_DIR

METADATA_FIELDS = [
    "image_id", "source_image", "source_relative_path", "split", "class_name",
    "label", "attack", "attack_category", "parameter_name", "parameter_value",
    "sigma", "sigma_pixel_units", "epsilon", "epsilon_pixel_units", "iterations",
    "step_size", "random_start", "decay", "seed", "batch_size", "model_tag",
    "model_architecture", "model_checkpoint", "model_checkpoint_sha256",
    "input_size", "resize_interpolation", "normalization", "width", "height",
    "clean_pred", "adv_pred", "poisoned", "new_class_name", "details",
    "output_image", "output_relative_path", "status", "error",
    "config_signature", "generated_at",
]


def load_metadata(path):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "output_relative_path" not in reader.fieldnames:
            raise RuntimeError(f"{path} has an unknown format. Delete it and rerun.")
        return {row["output_relative_path"]: row for row in reader}


def _backup_if_header_changes(path):
    """Keep one copy (metadata.csv.bak) of a file written with an older column layout."""
    backup = path.with_name(path.name + ".bak")
    if not path.exists() or backup.exists():
        return
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header != METADATA_FIELDS:
        shutil.copy2(path, backup)


def save_metadata(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    _backup_if_header_changes(path)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
    os.replace(tmp_path, path)


def adversarial_source_list():
    """Sorted '<Attack>/<model_tag>' of every white-box adversarial dataset that exists (has a metadata.csv)."""
    if not ADVERSARIAL_DATA_DIR.exists():
        return []
    return sorted(p.parent.relative_to(ADVERSARIAL_DATA_DIR).as_posix()
                  for p in ADVERSARIAL_DATA_DIR.glob("*/*/metadata.csv"))      # <Attack>/<model_tag>/metadata.csv


def discover_metadata_roots():
    """Every directory under the corrupted/adversarial data folders that holds a metadata.csv."""
    roots = []
    for base in (CORRUPTED_DATA_DIR, ADVERSARIAL_DATA_DIR):
        if base.exists():
            roots += [p.parent for p in sorted(base.rglob("metadata.csv"))]
    return roots


def level_of(row):
    """Strength of a generated dataset row: epsilon (1/255) for attacks, the parameter for corruptions."""
    if row.get("attack_category") == "evasion":
        return row.get("epsilon_pixel_units", "")
    return row.get("parameter_value") or row.get("sigma_pixel_units") or ""
