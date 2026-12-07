
import os
import shutil
from pathlib import Path

import kagglehub


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ID = "sachchitkunichetty/rvf10k"

# Project root (directory where this script is located)
PROJECT_ROOT = Path(__file__).resolve().parent

# Destination
DATA_ROOT = PROJECT_ROOT / "Data"
RAW_DATA_DIR = DATA_ROOT / "Raw_dat"


# ============================================================
# DOWNLOAD DATASET
# ============================================================

def download_dataset():

    print("=" * 65)
    print("RVF10K DATASET DOWNLOAD")
    print("=" * 65)

    # Create Data directory
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    # Check whether dataset already exists
    if RAW_DATA_DIR.exists() and any(RAW_DATA_DIR.iterdir()):

        print("\nDataset already exists.")
        print(f"Location: {RAW_DATA_DIR}")
        print("Skipping download.")

        return

    # Download from Kaggle
    print("\nDownloading dataset from Kaggle...")
    print(f"Dataset: {DATASET_ID}")

    downloaded_path = kagglehub.dataset_download(DATASET_ID)

    print(f"\nDownloaded to cache: {downloaded_path}")

    # Create destination directory
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Copy downloaded dataset into project
    print("\nCopying dataset into project...")

    shutil.copytree(
        downloaded_path,
        RAW_DATA_DIR,
        dirs_exist_ok=True
    )

    print("\n" + "=" * 65)
    print("DOWNLOAD COMPLETED")
    print("=" * 65)

    print(f"\nDataset location: {RAW_DATA_DIR}")

    # Display downloaded contents
    print("\nDataset contents:")

    for item in RAW_DATA_DIR.iterdir():
        print(f"  {'[DIR]' if item.is_dir() else '[FILE]'} {item.name}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    download_dataset()
