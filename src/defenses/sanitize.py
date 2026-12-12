"""
Defense: data sanitization of a poisoned training set.

Finds the training images that look poisoned and writes them to a list; nothing is copied, moved or deleted.
Training then skips the listed images (python -m src.training.train ... --exclude-list <suspects.csv>).

Methods
  label_flipping   Confident-learning style label-noise detection. Features of every training image come from a
                   backbone that has NOT learned the poisoned labels (default: the frozen ImageNet-pretrained
                   network; --feature-source checkpoint uses a trained checkpoint instead). A logistic-regression
                   classifier is trained with 5-fold cross-validation on those features, so every image is
                   scored by a classifier that never saw it. An image is suspect when its given label receives
                   a probability below the mean confidence of that label's class while the other class receives
                   at least the mean confidence of the other class (--label-method disagree: the other class
                   simply wins, which flags more images).
  backdoor         Activation clustering (Chen et al., 2018). Penultimate-layer activations of the BACKDOORED
                   checkpoint (--checkpoint, required) are computed for the training images, grouped by their
                   given label, reduced with PCA and split with 2-means. A class is poisoned when the smaller
                   cluster is small (--size-threshold) and well separated (--silhouette-threshold); every image
                   in that smaller cluster is then suspect.

When the poisoned set's metadata.csv records which images were really poisoned, precision and recall of the
detection are reported (they are only for evaluating the defense; the detection never reads them).

Output: Data/Sanitized_dat/<Label_Flipping|Backdoor>/rate_<r>/
    suspects.csv   one row per training image: output_relative_path, label, suspect, score, poisoned
    summary.json   parameters, counts, detection precision/recall, time spent

Run:
    python -m src.defenses.sanitize --method label_flipping --rate 10 --model resnet50
    python -m src.defenses.sanitize --method backdoor --rate 5 --model resnet50 --checkpoint Models/resnet50_backdoor_5/best.pth --model-tag resnet50_backdoor_5
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datasets import build_dataset, exclude_samples
from src.data.transforms import build_transforms
from src.models.factory import create_model, load_model
from src.poisoning.generate_poisoned import METHOD_FOLDERS, rate_dir_name
from src.utils.config import add_model_arguments, resolve_model_config
from src.utils.hardware import autocast_ctx, select_device
from src.utils.metadata import load_metadata
from src.utils.paths import POISONED_DATA_DIR, SANITIZED_DATA_DIR, resolve_path
from src.utils.seed import set_reproducibility


# =========================================================
# FEATURES
# =========================================================

def final_linear(model):
    """The last linear layer of the classifier head (its input is the penultimate representation)."""
    net = getattr(model, "model", model)           # unwrap SingleLogitAdapter
    if hasattr(net, "fc"):
        head = net.fc
    elif hasattr(net, "heads"):
        head = net.heads.head
    else:
        raise ValueError(f"Cannot locate the classifier head of {type(net).__name__}.")
    return head[-1] if isinstance(head, nn.Sequential) else head


@torch.no_grad()
def extract_features(model, dataset, batch_size, num_workers, device):
    """Penultimate activations [N, D] for every image of the dataset, in dataset order."""
    captured = []
    handle = final_linear(model).register_forward_hook(
        lambda module, inputs, output: captured.append(inputs[0].detach().float().cpu())
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    try:
        for images, _ in tqdm(loader, desc="features", leave=False):
            with autocast_ctx(device, device.type == "cuda"):
                model(images.to(device, non_blocking=True))
    finally:
        handle.remove()
    return torch.cat(captured).numpy()


# =========================================================
# DETECTORS
# =========================================================

def detect_label_flips(features, labels, seed, folds=5, regularization=0.1, method="confident"):
    """Returns (suspect bool [N], score [N] = out-of-fold probability of the OTHER class, info dict)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=regularization, max_iter=500))
    probs = cross_val_predict(
        classifier, features, labels,
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed), method="predict_proba",
    )
    index = np.arange(len(labels))
    other = 1 - labels
    given_p, other_p = probs[index, labels], probs[index, other]

    if method == "disagree":
        suspect = other_p > given_p
        info = {"rule": "out-of-fold classifier prefers the other class"}
    else:
        thresholds = np.array([given_p[labels == c].mean() for c in (0, 1)])
        suspect = (given_p < thresholds[labels]) & (other_p >= thresholds[other])
        info = {"rule": "confident learning", "class_thresholds": {"fake": float(thresholds[0]),
                                                                    "real": float(thresholds[1])}}
    info["out_of_fold_accuracy"] = float((probs.argmax(axis=1) == labels).mean())
    return suspect, other_p, info


def detect_backdoor_clusters(features, labels, seed, n_components=10, size_threshold=0.35,
                             silhouette_threshold=0.2):
    """Activation clustering. Returns (suspect bool [N], score [N] = 0/1 cluster membership, info dict)."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    suspect = np.zeros(len(labels), dtype=bool)
    score = np.zeros(len(labels), dtype=float)
    classes = {}
    for class_name, class_label in (("fake", 0), ("real", 1)):
        members = np.where(labels == class_label)[0]
        if len(members) < 10:
            classes[class_name] = {"images": int(len(members)), "flagged": False, "note": "too few images"}
            continue
        reduced = PCA(n_components=min(n_components, features.shape[1], len(members) - 1),
                      random_state=seed).fit_transform(features[members])
        clusters = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(reduced)
        sizes = np.bincount(clusters.labels_, minlength=2)
        small = int(sizes.argmin())
        relative_size = float(sizes[small] / len(members))
        silhouette = float(silhouette_score(
            reduced, clusters.labels_, sample_size=min(2000, len(members)), random_state=seed))
        flagged = relative_size <= size_threshold and silhouette >= silhouette_threshold
        classes[class_name] = {
            "images": int(len(members)), "smaller_cluster_images": int(sizes[small]),
            "smaller_cluster_fraction": relative_size, "silhouette": silhouette, "flagged": bool(flagged),
        }
        if flagged:
            in_small = clusters.labels_ == small
            suspect[members[in_small]] = True
            score[members[in_small]] = 1.0
    return suspect, score, {"rule": "activation clustering", "classes": classes}


# =========================================================
# MAIN
# =========================================================

def parse_arguments():
    parser = argparse.ArgumentParser(description="Detect poisoned training images (data sanitization).")
    add_model_arguments(parser)
    parser.add_argument("--method", choices=list(METHOD_FOLDERS), required=True)
    parser.add_argument("--rate", type=float, required=True,
                        help="Poison rate (percent) of the set to sanitize; selects Data/Poisoned_dat/<method>/rate_<r>.")
    parser.add_argument("--train-root", type=Path, default=None,
                        help="Poisoned training set (folder containing train/). Default: from --method and --rate.")
    parser.add_argument("--feature-source", choices=["imagenet", "checkpoint"], default=None,
                        help="Where the image features come from. Default: imagenet for label_flipping, "
                             "checkpoint for backdoor (the backdoored model; pass --checkpoint and --model-tag).")
    parser.add_argument("--label-method", choices=["confident", "disagree"], default="confident")
    parser.add_argument("--folds", type=int, default=5, help="label_flipping: cross-validation folds.")
    parser.add_argument("--n-components", type=int, default=10, help="backdoor: PCA dimensions before 2-means.")
    parser.add_argument("--size-threshold", type=float, default=0.35,
                        help="backdoor: a class is poisoned only if its smaller cluster holds at most this share.")
    parser.add_argument("--silhouette-threshold", type=float, default=0.2,
                        help="backdoor: ... and the two clusters reach at least this silhouette score.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="First N images per class only (smoke test).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: Data/Sanitized_dat/<method folder>/rate_<r>.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_arguments()
    checkpoint_given = args.checkpoint is not None
    source = args.feature_source or ("imagenet" if args.method == "label_flipping" else "checkpoint")
    if source == "checkpoint" and not checkpoint_given:
        raise SystemExit("ERROR: --feature-source checkpoint needs an explicit --checkpoint (and --model-tag): the "
                         "detector must use the model trained on the poisoned set, not the baseline.")
    if args.method == "backdoor" and source != "checkpoint":
        raise SystemExit("ERROR: activation clustering needs the backdoored model's activations "
                         "(--feature-source checkpoint).")

    resolve_model_config(args)
    set_reproducibility(args.seed)
    device = select_device()

    folder = METHOD_FOLDERS[args.method]
    train_root = resolve_path(args.train_root or POISONED_DATA_DIR / folder / rate_dir_name(args.rate))
    out_dir = resolve_path(args.output_dir or SANITIZED_DATA_DIR / folder / rate_dir_name(args.rate))
    if (out_dir / "suspects.csv").exists() and not args.overwrite:
        raise SystemExit(f"ERROR: {out_dir / 'suspects.csv'} already exists. Use --overwrite to replace it.")

    started = time.perf_counter()

    data_cfg = {"image_size": args.image_size, "interpolation": args.interpolation, "norm": args.norm}
    dataset = build_dataset(train_root, "train", build_transforms(data_cfg, train=False))
    if args.limit:
        counts, drop = {}, set()
        for path, label in dataset.samples:
            counts[label] = counts.get(label, 0) + 1
            if counts[label] > args.limit:
                drop.add(Path(path).relative_to(train_root).as_posix())
        exclude_samples(dataset, train_root, drop)
    paths = [Path(p).relative_to(train_root).as_posix() for p, _ in dataset.samples]
    labels = np.array([label for _, label in dataset.samples])
    print(f"Training set: {train_root} ({len(labels):,} images) | features: {source} | device: {device}")

    if source == "checkpoint":
        model, checkpoint_sha = load_model(args, device)
        feature_description = f"{args.model_tag or args.model} ({args.checkpoint})"
    else:
        model = create_model(args.model, pretrained=True, num_classes=1, head_dropout=None,
                             image_size=args.image_size).to(device)
        checkpoint_sha = None
        feature_description = f"frozen ImageNet-pretrained {args.model}"

    features = extract_features(model, dataset, args.batch_size, args.num_workers, device)
    print(f"Features: {features.shape}")

    if args.method == "label_flipping":
        suspect, score, info = detect_label_flips(features, labels, args.seed, args.folds, method=args.label_method)
    else:
        suspect, score, info = detect_backdoor_clusters(
            features, labels, args.seed, args.n_components, args.size_threshold, args.silhouette_threshold)
    seconds = time.perf_counter() - started

    truth = None
    metadata_path = train_root / "metadata.csv"
    if metadata_path.exists():
        rows = load_metadata(metadata_path)
        if all(p in rows for p in paths):
            truth = np.array([rows[p].get("poisoned") == "True" for p in paths])

    summary = {
        "method": args.method, "rate_percent": args.rate, "train_root": str(train_root),
        "feature_source": source, "features_from": feature_description, "checkpoint_sha256": checkpoint_sha,
        "images": int(len(labels)), "suspects": int(suspect.sum()),
        "suspect_fraction": float(suspect.mean()), "detection_seconds": round(seconds, 1),
        "detector": info, "seed": args.seed, "created": datetime.now().isoformat(timespec="seconds"),
        "parameters": {"label_method": args.label_method, "folds": args.folds, "n_components": args.n_components,
                       "size_threshold": args.size_threshold, "silhouette_threshold": args.silhouette_threshold,
                       "limit": args.limit},
    }
    if truth is not None:
        tp, fp, fn = int((suspect & truth).sum()), int((suspect & ~truth).sum()), int((~suspect & truth).sum())
        summary["ground_truth"] = {
            "poisoned_images": int(truth.sum()), "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "suspects.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["output_relative_path", "label", "suspect", "score", "poisoned"])
        for i, path in enumerate(paths):
            writer.writerow([path, int(labels[i]), bool(suspect[i]), f"{score[i]:.6f}",
                             "" if truth is None else bool(truth[i])])
    os.replace(tmp, out_dir / "suspects.csv")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSuspects: {summary['suspects']:,} of {summary['images']:,} ({summary['suspect_fraction']:.1%}) "
          f"in {seconds:.1f} s")
    print(f"Detector: {json.dumps(info, indent=2)}")
    if truth is not None:
        g = summary["ground_truth"]
        precision = "n/a" if g["precision"] is None else f"{g['precision']:.3f}"
        recall = "n/a" if g["recall"] is None else f"{g['recall']:.3f}"
        print(f"Against the poisoning metadata: precision {precision}, recall {recall} "
              f"(TP {g['true_positives']}, FP {g['false_positives']}, FN {g['false_negatives']})")
    print(f"Written to {out_dir}")
    sys.exit(0)


if __name__ == "__main__":
    main()
