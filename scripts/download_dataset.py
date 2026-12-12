"""
Download the RVF10K dataset from Kaggle into Data/Raw_dat.

Run:
    python -m scripts.download_dataset
"""

import shutil

import kagglehub

from src.utils.paths import DATA_ROOT, DATASET_ROOT, RAW_DATA_DIR

DATASET_ID = "sachchitkunichetty/rvf10k"


def download_dataset():

    print("=" * 65)
    print("RVF10K DATASET DOWNLOAD")
    print("=" * 65)

    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    # Check whether dataset already exists
    if RAW_DATA_DIR.exists() and any(RAW_DATA_DIR.iterdir()):

        print("\nDataset already exists.")
        print(f"Location: {RAW_DATA_DIR}")
        print("Skipping download.")

        return

    print("\nDownloading dataset from Kaggle...")
    print(f"Dataset: {DATASET_ID}")

    downloaded_path = kagglehub.dataset_download(DATASET_ID)

    print(f"\nDownloaded to cache: {downloaded_path}")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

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

    print("\nDataset contents:")

    for item in RAW_DATA_DIR.iterdir():
        print(f"  {'[DIR]' if item.is_dir() else '[FILE]'} {item.name}")

    missing = [f"{s}/{c}" for s in ("train", "valid") for c in ("fake", "real")
               if not (DATASET_ROOT / s / c).is_dir()]
    if missing:
        print(f"\n[WARNING] Expected folders not found under {DATASET_ROOT}: {missing}")
        print("The code expects Data/Raw_dat/rvf10k/{train,valid}/{fake,real}; move the folders if they are nested.")


if __name__ == "__main__":
    download_dataset()
