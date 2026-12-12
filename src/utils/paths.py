"""Single source of truth for project directories (all paths derive from the project root)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "Models"
RESULTS_DIR = PROJECT_ROOT / "results"

DATA_ROOT = PROJECT_ROOT / "Data"
RAW_DATA_DIR = DATA_ROOT / "Raw_dat"
DATASET_ROOT = RAW_DATA_DIR / "rvf10k"

# Random corruptions (NOT adversarial attacks)
CORRUPTED_DATA_DIR = DATA_ROOT / "Corrupted_dat"

# Test-time evasion attacks
ADVERSARIAL_DATA_DIR = DATA_ROOT / "Adversarial_dat"

# Training-time poisoning (kept completely separate from corrupted and adversarial data)
POISONED_DATA_DIR = DATA_ROOT / "Poisoned_dat"

# Query-only (black-box) attacks: adversarial images plus one results.csv per setting. Kept apart from
# Adversarial_dat so the white-box robustness evaluation never mixes them up.
BLACKBOX_DATA_DIR = DATA_ROOT / "Blackbox_dat"

# Data sanitization: lists of suspicious training images (nothing is copied or deleted)
SANITIZED_DATA_DIR = DATA_ROOT / "Sanitized_dat"

# valid/test split of the raw validation images (a manifest; the raw dataset is never modified)
SPLITS_DIR = DATA_ROOT / "Splits"
SPLIT_MANIFEST = SPLITS_DIR / "valid_test_split.json"


def resolve_path(path):
    """Absolute paths are kept; relative paths are taken relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_outside_raw(output_root):
    """Return the resolved output root (relative paths are relative to the project root), refusing
    anything inside Data/Raw_dat."""
    output_root = resolve_path(output_root).resolve()
    raw_root = RAW_DATA_DIR.resolve()
    if output_root == raw_root or raw_root in output_root.parents:
        raise ValueError("Output must not be inside the raw dataset directory.")
    return output_root
