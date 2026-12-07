from pathlib import Path

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "Data"
RAW_DATA_DIR = DATA_ROOT / "Raw_dat"
PROCESSED_DATA_DIR = DATA_ROOT / "Processed_dat"

# Random corruptions (NOT adversarial attacks)
CORRUPTED_DATA_DIR = DATA_ROOT / "Corrupted_dat"
GAUSSIAN_OUTPUT_DIR = CORRUPTED_DATA_DIR / "Gaussian"

# Test-time evasion attacks
ADVERSARIAL_DATA_DIR = DATA_ROOT / "Adversarial_dat"
FGSM_OUTPUT_DIR = ADVERSARIAL_DATA_DIR / "FGSM"
PGD_OUTPUT_DIR = ADVERSARIAL_DATA_DIR / "PGD"

# Training-time poisoning (later stage)
POISONED_DATA_DIR = DATA_ROOT / "Poisoned_dat"
LABEL_FLIPPING_OUTPUT_DIR = POISONED_DATA_DIR / "Label_Flipping"

# ---------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------

RANDOM_SEED = 42

# ---------------------------------------------------------
# IMAGE CONFIGURATION
# ---------------------------------------------------------

# Images are represented as RGB tensors in [0, 1].
# NOTE: raw RVF10K images are 256x256. See "Decision before Step B" below.
IMAGE_SIZE = 224

# Standard ImageNet normalization.
# Use these only if your model was trained with this normalization.
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------
# GAUSSIAN NOISE
# ---------------------------------------------------------

GAUSSIAN_SIGMAS = [
    1 / 255,
    2 / 255,
    4 / 255,
    8 / 255,
]

# ---------------------------------------------------------
# FGSM
# ---------------------------------------------------------

FGSM_EPSILONS = [
    1 / 255,
    2 / 255,
    4 / 255,
    8 / 255,
]

# ---------------------------------------------------------
# PGD
# ---------------------------------------------------------

PGD_EPSILONS = [
    2 / 255,
    4 / 255,
    8 / 255,
]

PGD_ITERATIONS = [10, 20]

# Step size used by PGD.
PGD_STEP_SIZE = 1 / 255

# Random initialization inside the allowed perturbation region.
PGD_RANDOM_START = True

# ---------------------------------------------------------
# DATA LOADING / SAVING
# ---------------------------------------------------------

BATCH_SIZE = 32
NUM_WORKERS = 4

# PNG preserves small perturbations better than JPEG.
OUTPUT_IMAGE_FORMAT = "PNG"