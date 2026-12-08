"""
Evaluate one trained model.

  1. Clean metrics on the raw validation split (accuracy, precision, recall, F1, ROC-AUC, confusion matrix).
  2. Robustness on every generated dataset found in Data/Corrupted_dat and Data/Adversarial_dat. Each
     result is labelled:
         corruption  random image corruption (e.g. Gaussian noise)
         self        adversarial images generated with this same checkpoint (white-box)
         transfer    adversarial images generated with another checkpoint (cross-model transferability)
  3. Backdoor attack success rate on Data/Poisoned_dat/Backdoor/triggered_valid (if it exists): the share
     of non-target-class triggered images classified as the target class, next to the same rate on the
     clean images (baseline). Meaningful for every model, poisoned or not.

Outputs (results/evaluation/<model_tag>/): clean.json, robustness.csv, backdoor.csv.
Aggregate several models with: python -m src.evaluation.report

Preprocessing is identical to the attack pipeline (resize, normalization from the model config), which
training verifies against the training transforms. Run verify_datasets first: this script assumes the
generated files are intact.

Run:
    python -m src.evaluation.evaluate --model resnet50
    python -m src.evaluation.evaluate --model resnet50 --checkpoint Models/resnet50_gaussaug/best.pth --model-tag resnet50_gaussaug
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.attacks.attack_methods import get_logits
from src.data.transforms import NORM_PRESETS
from src.models.factory import load_model
from src.training.metrics import classification_metrics
from src.utils.config import add_model_arguments, resolve_model_config
from src.utils.io import discover_images, load_clean_uint8
from src.utils.metadata import discover_metadata_roots, level_of, load_metadata
from src.utils.paths import DATASET_ROOT, POISONED_DATA_DIR, RESULTS_DIR
from src.utils.seed import set_reproducibility

ROBUSTNESS_FIELDS = [
    "eval_model_tag", "eval_checkpoint_sha256", "source_model_tag", "source_checkpoint_sha256",
    "relation", "attack", "category", "setting", "level", "iterations", "decay", "split", "n",
    "clean_accuracy", "perturbed_accuracy", "accuracy_drop",
    "perturbed_precision", "perturbed_recall", "perturbed_f1", "perturbed_roc_auc",
]

BACKDOOR_FIELDS = [
    "eval_model_tag", "target_class", "patch_size", "position", "n", "n_non_target",
    "attack_success_rate", "clean_target_rate", "triggered_accuracy", "clean_accuracy",
]


class ImageDataset(Dataset):
    def __init__(self, paths, image_size, interpolation):
        self.paths, self.size, self.interp = paths, image_size, interpolation

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        array = load_clean_uint8(self.paths[i], self.size, self.interp)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class Predictor:
    """Probability of class 1 (real) for image files, with a cache for the clean source images."""

    def __init__(self, model, args, device):
        self.model, self.args, self.device = model, args, device
        self.mean, self.std = NORM_PRESETS[args.norm]
        self.cache = {}

    @torch.no_grad()
    def probs(self, paths, desc="predict"):
        if not paths:
            return np.zeros(0)
        loader = DataLoader(
            ImageDataset(paths, self.args.image_size, self.args.interpolation),
            batch_size=self.args.batch_size, shuffle=False, num_workers=self.args.num_workers,
        )
        out = []
        for batch in tqdm(loader, desc=desc, leave=False):
            logits = get_logits(self.model, batch.to(self.device).float() / 255.0, self.mean, self.std)
            out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
        return torch.cat(out).numpy()

    def clean_probs(self, paths):
        """Cached probabilities for clean source images."""
        missing = sorted({p for p in paths if p not in self.cache})
        if missing:
            for path, prob in zip(missing, self.probs(missing, "clean images")):
                self.cache[path] = float(prob)
        return np.array([self.cache[p] for p in paths])


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_robustness(predictor, args, class_order, eval_tag, eval_sha):
    roots = [r.resolve() for r in args.roots] if args.roots else discover_metadata_roots()

    groups, examples = defaultdict(list), {}
    for root in roots:
        for row in load_metadata(root / "metadata.csv").values():
            out_path = root / row["output_relative_path"]
            if row.get("status") != "ok" or row["split"] not in args.splits or not out_path.exists():
                continue
            key = (row["attack"], row.get("attack_category", ""), row.get("model_tag", ""),
                   row.get("model_checkpoint_sha256", ""),
                   row["output_relative_path"].split("/")[0], row["split"])
            groups[key].append((str(DATASET_ROOT / row["source_relative_path"]), str(out_path),
                                class_order.index(row["class_name"])))
            examples.setdefault(key, row)

    if not groups:
        print("No generated datasets found for robustness evaluation.")
        return []

    # Clean predictions for every source image used by any group, computed once.
    predictor.clean_probs(sorted({src for items in groups.values() for src, _, _ in items}))

    results = []
    for key in sorted(groups):
        attack, category, src_tag, src_sha, setting, split = key
        items = groups[key]
        labels = np.array([label for _, _, label in items])
        clean = predictor.clean_probs([src for src, _, _ in items])
        perturbed = predictor.probs([out for _, out, _ in items], f"{attack} {setting}")

        metrics = classification_metrics(labels, perturbed)
        clean_acc = float(((clean >= 0.5).astype(int) == labels).mean())
        relation = ("self" if src_sha == eval_sha else "transfer") if category == "evasion" else "corruption"
        row = examples[key]

        results.append({
            "eval_model_tag": eval_tag, "eval_checkpoint_sha256": eval_sha,
            "source_model_tag": src_tag, "source_checkpoint_sha256": src_sha,
            "relation": relation, "attack": attack, "category": category, "setting": setting,
            "level": level_of(row), "iterations": row.get("iterations", ""), "decay": row.get("decay", ""),
            "split": split, "n": len(items),
            "clean_accuracy": f"{clean_acc:.6f}",
            "perturbed_accuracy": f"{metrics['accuracy']:.6f}",
            "accuracy_drop": f"{clean_acc - metrics['accuracy']:.6f}",
            "perturbed_precision": f"{metrics['precision']:.6f}",
            "perturbed_recall": f"{metrics['recall']:.6f}",
            "perturbed_f1": f"{metrics['f1']:.6f}",
            "perturbed_roc_auc": "" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.6f}",
        })
        print(f"{relation:<10} {attack:<17} src={src_tag or '-':<16} {setting:<36} {split:<6} "
              f"n={len(items):<5} clean={clean_acc:.4f} perturbed={metrics['accuracy']:.4f}")
    return results


def evaluate_backdoor(predictor, class_order, eval_tag):
    root = POISONED_DATA_DIR / "Backdoor" / "triggered_valid"
    if not (root / "metadata.csv").exists():
        print("No Backdoor/triggered_valid dataset found; backdoor evaluation skipped.")
        return []

    rows = [r for r in load_metadata(root / "metadata.csv").values() if r.get("status") == "ok"]
    if not rows:
        print("Backdoor/triggered_valid has no valid rows; backdoor evaluation skipped.")
        return []
    details = json.loads(rows[0]["details"])
    target_idx = class_order.index(details["target_class"])

    sources = [str(DATASET_ROOT / r["source_relative_path"]) for r in rows]
    labels = np.array([class_order.index(r["class_name"]) for r in rows])
    triggered = predictor.probs([str(root / r["output_relative_path"]) for r in rows], "triggered images")
    clean = predictor.clean_probs(sources)

    trig_pred, clean_pred = (triggered >= 0.5).astype(int), (clean >= 0.5).astype(int)
    non_target = labels != target_idx
    result = {
        "eval_model_tag": eval_tag, "target_class": details["target_class"],
        "patch_size": details["patch_size"], "position": details["position"],
        "n": len(rows), "n_non_target": int(non_target.sum()),
        "attack_success_rate": f"{float((trig_pred[non_target] == target_idx).mean()):.6f}",
        "clean_target_rate": f"{float((clean_pred[non_target] == target_idx).mean()):.6f}",
        "triggered_accuracy": f"{float((trig_pred == labels).mean()):.6f}",
        "clean_accuracy": f"{float((clean_pred == labels).mean()):.6f}",
    }
    print(f"backdoor   target={result['target_class']} ASR={result['attack_success_rate']} "
          f"(clean baseline {result['clean_target_rate']}) triggered acc={result['triggered_accuracy']}")
    return [result]


def main():
    parser = argparse.ArgumentParser(description="Evaluate one trained model.")
    add_model_arguments(parser)
    parser.add_argument("--splits", nargs="+", choices=["train", "valid"], default=["valid"],
                        help="Splits of the generated datasets to evaluate. Default: valid.")
    parser.add_argument("--roots", nargs="*", type=Path, default=None,
                        help="Directories with metadata.csv. Default: auto-discover.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: results/evaluation/<model_tag>.")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--skip-backdoor", action="store_true")
    args = parser.parse_args()

    resolve_model_config(args)
    set_reproducibility(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_order = list(args.class_order)
    eval_tag = args.model_tag or args.model
    out_dir = args.output_dir or RESULTS_DIR / "evaluation" / eval_tag

    model, eval_sha = load_model(args, device)
    predictor = Predictor(model, args, device)
    print(f"Model: {eval_tag} ({args.model}) | checkpoint sha256 {eval_sha[:12]}... | device: {device}")

    # ---- 1. clean validation metrics ----------------------------------------
    records = discover_images(["valid"], class_order=class_order)
    if not records:
        raise RuntimeError("No validation images found.")
    paths = [str(r["path"]) for r in records]
    labels = np.array([r["label"] for r in records])
    clean_metrics = classification_metrics(labels, predictor.clean_probs(paths))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clean.json").write_text(json.dumps({
        "model_tag": eval_tag, "architecture": args.model, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": eval_sha, "split": "valid", "n": len(records),
        "evaluated": datetime.now().isoformat(timespec="seconds"), **clean_metrics,
    }, indent=2), encoding="utf-8")
    print(f"Clean validation: accuracy {clean_metrics['accuracy']:.4f} | precision {clean_metrics['precision']:.4f} | "
          f"recall {clean_metrics['recall']:.4f} | F1 {clean_metrics['f1']:.4f} | ROC-AUC {clean_metrics['roc_auc']}")

    # ---- 2. robustness ---------------------------------------------------------
    if not args.skip_robustness:
        results = evaluate_robustness(predictor, args, class_order, eval_tag, eval_sha)
        write_csv(out_dir / "robustness.csv", ROBUSTNESS_FIELDS, results)

    # ---- 3. backdoor -------------------------------------------------------------
    if not args.skip_backdoor:
        backdoor = evaluate_backdoor(predictor, class_order, eval_tag)
        if backdoor:
            write_csv(out_dir / "backdoor.csv", BACKDOOR_FIELDS, backdoor)

    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
