"""
Evaluate one trained model on the held-out test split (the second half of the raw valid folder, see
src.data.splits), with the same images, attack settings and corruption levels for every model.

  1. Clean metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix).
  2. Robustness on every generated dataset found in Data/Corrupted_dat and Data/Adversarial_dat. Each
     result is labelled:
         corruption  random image corruption (e.g. Gaussian noise)
         self        adversarial images generated with this same checkpoint (white-box)
         transfer    adversarial images generated with another checkpoint (cross-model transferability)
     with accuracy, precision/recall/F1/ROC-AUC, the attack success rate (share of the images the model got
     right that the perturbation turns wrong) and the confusion matrix on the perturbed images.
  3. Black-box attacks (finite differences, NES, boundary attack) run live against this model through a
     query-counting oracle (src.attacks.run_blackbox): success rate, queries, perturbation size, time.
  4. Backdoor attack success rate on Data/Poisoned_dat/Backdoor/triggered_valid (if it exists): the share
     of non-target-class triggered images classified as the target class, next to the same rate on the
     clean images (baseline). Meaningful for every model, poisoned or not.
  5. Model size, inference time and FLOPs (src.evaluation.efficiency).

Outputs (results/evaluation/<model_tag>/): clean.json, robustness.csv, blackbox.csv, backdoor.csv, efficiency.json.
Aggregate several models with: python -m src.evaluation.report

Preprocessing is identical to the attack pipeline (resize, normalization from the model config), which
training verifies against the training transforms. Run verify_datasets first: this script assumes the
generated files are intact. Generated datasets must have been made for the same split (--splits test) and the
same input size as the model; datasets of another input size are skipped with a warning.

Run:
    python -m src.evaluation.evaluate --model resnet50
    python -m src.evaluation.evaluate --model resnet50 --checkpoint Models/resnet50_gaussaug/best.pth --model-tag resnet50_gaussaug
    python -m src.evaluation.evaluate --model resnet50 --smoke
"""

import argparse
import csv
import gzip
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.attacks.attack_methods import get_logits
from src.data.splits import effective_split, source_path
from src.data.transforms import NORM_PRESETS
from src.models.factory import load_model
from src.training.metrics import classification_metrics
from src.utils.config import add_model_arguments, resolve_model_config
from src.utils.hardware import describe, select_device
from src.utils.io import discover_images, load_clean_uint8
from src.utils.metadata import adversarial_source_list, discover_metadata_roots, level_of, load_metadata
from src.utils.paths import POISONED_DATA_DIR, RESULTS_DIR
from src.utils.seed import set_reproducibility
from src.utils.timing import TimingLog

ROBUSTNESS_FIELDS = [
    "eval_model_tag", "eval_checkpoint_sha256", "source_model_tag", "source_checkpoint_sha256",
    "relation", "attack", "category", "setting", "level", "iterations", "decay", "split", "n",
    "clean_accuracy", "perturbed_accuracy", "accuracy_drop", "attack_success_rate",
    "perturbed_precision", "perturbed_recall", "perturbed_f1", "perturbed_roc_auc",
    "perturbed_confusion_matrix",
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
            pin_memory=self.device.type == "cuda",
            prefetch_factor=4 if self.args.num_workers > 0 else None,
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


PREDICTION_FIELDS = ["relation", "attack", "setting", "source_model_tag", "image", "label",
                     "clean_prob_real", "perturbed_prob_real"]


def canonical_image(source_relative_path, split):
    """Project path of an image in the evaluated split ('valid/fake/a.jpg' of the test half -> 'test/fake/a.jpg')."""
    parts = Path(source_relative_path).parts
    return Path(split, *parts[1:]).as_posix()


def write_predictions(path, rows):
    """
    predictions.csv.gz: one row per image and setting with the probability of 'real' for the clean image and for the
    perturbed one (relation 'clean' rows have the same value in both columns). The report derives confidence intervals
    and paired significance tests from it, and any metric can be recomputed without evaluating again.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(PREDICTION_FIELDS)
        writer.writerows(rows)
    tmp.replace(path)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_robustness(predictor, args, class_order, eval_tag, eval_sha, timing=None, predictions=None):
    """predictions: optional list that receives one row per image and setting (see write_predictions)."""
    roots = [r.resolve() for r in args.roots] if args.roots else discover_metadata_roots()

    groups, examples = defaultdict(list), {}
    seen = defaultdict(set)
    skipped_size = 0
    for root in roots:
        for row in load_metadata(root / "metadata.csv").values():
            out_path = root / row["output_relative_path"]
            # Data written before the valid/test split existed says 'valid' for every raw validation image;
            # the manifest decides which half an image belongs to.
            split = effective_split(row["source_relative_path"])
            if row.get("status") != "ok" or split != args.split or not out_path.exists():
                continue
            if row.get("attack_category") == "evasion" and str(row.get("input_size", "")).strip() not in (
                    "", str(args.image_size)):
                skipped_size += 1
                continue
            key = (row["attack"], row.get("attack_category", ""), row.get("model_tag", ""),
                   row.get("model_checkpoint_sha256", ""),
                   row["output_relative_path"].split("/")[0], split)
            source = str(source_path(row["source_relative_path"]))
            if source in seen[key]:          # the same image generated twice (old 'valid' run and new 'test' run)
                continue
            seen[key].add(source)
            groups[key].append((source, str(out_path), class_order.index(row["class_name"]),
                                canonical_image(row["source_relative_path"], split)))
            examples.setdefault(key, row)

    if skipped_size:
        print(f"[WARNING] {skipped_size:,} adversarial images were made for another input size than "
              f"{args.image_size} and were skipped (regenerate them for this model).")
    if not groups:
        print("No generated datasets found for robustness evaluation.")
        return []

    if args.limit:
        # N images per class in every group (items come ordered by class, so a plain slice would keep one class only)
        def balanced(items):
            kept, counts = [], defaultdict(int)
            for item in items:
                if counts[item[2]] < args.limit:
                    counts[item[2]] += 1
                    kept.append(item)
            return kept

        groups = {k: balanced(v) for k, v in groups.items()}

    # Clean predictions for every source image used by any group, computed once.
    predictor.clean_probs(sorted({item[0] for items in groups.values() for item in items}))

    results = []
    # One pass over the images of ALL groups: the data-loader workers start once and never wait for the GPU between
    # groups (starting a loader per group dominated the time on Windows).
    predict_started = time.perf_counter()
    all_paths = [item[1] for key in sorted(groups) for item in groups[key]]
    all_probs = predictor.probs(all_paths, "perturbed images")
    predict_seconds = time.perf_counter() - predict_started
    offset = 0
    for key in sorted(groups):
        group_started = time.perf_counter()
        attack, category, src_tag, src_sha, setting, split = key
        items = groups[key]
        labels = np.array([item[2] for item in items])
        clean = predictor.clean_probs([item[0] for item in items])
        perturbed = all_probs[offset:offset + len(items)]
        offset += len(items)

        metrics = classification_metrics(labels, perturbed)
        clean_ok = (clean >= 0.5).astype(int) == labels
        perturbed_wrong = (perturbed >= 0.5).astype(int) != labels
        clean_acc = float(clean_ok.mean())
        success_rate = float((clean_ok & perturbed_wrong).sum() / clean_ok.sum()) if clean_ok.any() else float("nan")
        relation = ("self" if src_sha == eval_sha else "transfer") if category == "evasion" else "corruption"
        row = examples[key]

        if predictions is not None:
            for item, clean_p, perturbed_p in zip(items, clean, perturbed):
                predictions.append((relation, attack, setting, src_tag, item[3], item[2],
                                    f"{clean_p:.6f}", f"{perturbed_p:.6f}"))

        results.append({
            "eval_model_tag": eval_tag, "eval_checkpoint_sha256": eval_sha,
            "source_model_tag": src_tag, "source_checkpoint_sha256": src_sha,
            "relation": relation, "attack": attack, "category": category, "setting": setting,
            "level": level_of(row), "iterations": row.get("iterations", ""), "decay": row.get("decay", ""),
            "split": split, "n": len(items),
            "clean_accuracy": f"{clean_acc:.6f}",
            "perturbed_accuracy": f"{metrics['accuracy']:.6f}",
            "accuracy_drop": f"{clean_acc - metrics['accuracy']:.6f}",
            "attack_success_rate": "" if success_rate != success_rate else f"{success_rate:.6f}",
            "perturbed_precision": f"{metrics['precision']:.6f}",
            "perturbed_recall": f"{metrics['recall']:.6f}",
            "perturbed_f1": f"{metrics['f1']:.6f}",
            "perturbed_roc_auc": "" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.6f}",
            "perturbed_confusion_matrix": json.dumps(metrics["confusion_matrix"]),
        })
        print(f"{relation:<10} {attack:<17} src={src_tag or '-':<16} {setting:<36} {split:<6} "
              f"n={len(items):<5} clean={clean_acc:.4f} perturbed={metrics['accuracy']:.4f}")
        if timing is not None:
            share = predict_seconds * len(items) / max(len(all_paths), 1)
            timing.record("robustness", f"{attack}/{setting}", share + time.perf_counter() - group_started,
                          f"relation={relation} source={src_tag or '-'} n={len(items)} (prediction time shared by image count)")
    return results


def evaluate_backdoor(predictor, class_order, eval_tag, split):
    root = POISONED_DATA_DIR / "Backdoor" / "triggered_valid"
    if not (root / "metadata.csv").exists():
        print("No Backdoor/triggered_valid dataset found; backdoor evaluation skipped.")
        return []

    rows = [r for r in load_metadata(root / "metadata.csv").values()
            if r.get("status") == "ok" and effective_split(r["source_relative_path"]) == split]
    if not rows:
        print(f"Backdoor/triggered_valid has no rows for the {split} split; backdoor evaluation skipped.")
        return []
    details = json.loads(rows[0]["details"])
    target_idx = class_order.index(details["target_class"])

    sources = [str(source_path(r["source_relative_path"])) for r in rows]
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
    parser.add_argument("--split", choices=["valid", "test"], default="test",
                        help="Split to evaluate (clean images and generated datasets). Default: test.")
    parser.add_argument("--roots", nargs="*", type=Path, default=None,
                        help="Directories with metadata.csv. Default: auto-discover.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="Quick check: first N images per class for the clean metrics and 2N images per generated setting.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: results/evaluation/<model_tag> (results/smoke/<model_tag> with --smoke).")
    parser.add_argument("--skip-robustness", action="store_true", help="Skip corruptions and white-box attacks.")
    parser.add_argument("--skip-blackbox", action="store_true", help="Skip the black-box attacks (the slowest part).")
    parser.add_argument("--skip-backdoor", action="store_true")
    parser.add_argument("--skip-efficiency", action="store_true")
    parser.add_argument("--blackbox-attacks", nargs="+", choices=["fd", "nes", "boundary", "all"], default=["all"])
    parser.add_argument("--n-images", type=int, default=None, help="Black-box: images attacked (default: configs/attacks.yaml).")
    parser.add_argument("--max-queries", type=int, default=None, help="Black-box: query budget per image.")
    parser.add_argument("--epsilon", type=int, default=None, help="Black-box: L-infinity budget in 1/255 units.")
    parser.add_argument("--query-batch-size", type=int, default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="Fast check of the whole pipeline: 8 images per class, black-box on 4 images with 100 queries, "
                             "results in results/smoke/<model_tag>.")
    args = parser.parse_args()

    if args.smoke:
        args.limit = args.limit or 8
        args.n_images = args.n_images if args.n_images is not None else 4
        args.max_queries = args.max_queries if args.max_queries is not None else 100

    resolve_model_config(args)
    set_reproducibility(args.seed)

    device = select_device()
    class_order = list(args.class_order)
    eval_tag = args.model_tag or args.model
    out_dir = args.output_dir or RESULTS_DIR / ("smoke" if args.smoke else "evaluation") / eval_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    timing = TimingLog(out_dir / "timings.csv")
    evaluation_started = time.perf_counter()

    model, eval_sha = load_model(args, device)
    predictor = Predictor(model, args, device)
    print(f"Model: {eval_tag} ({args.model}) | checkpoint sha256 {eval_sha[:12]}... | {describe(device)} | "
          f"batch size {args.batch_size} | split: {args.split}")

    # ---- 1. clean metrics -----------------------------------------------------
    records = discover_images([args.split], limit=args.limit, class_order=class_order)
    if not records:
        raise RuntimeError(f"No {args.split} images found.")
    paths = [str(r["path"]) for r in records]
    labels = np.array([r["label"] for r in records])
    with timing.time("clean", args.split, f"n={len(records)}"):
        clean_probs = predictor.clean_probs(paths)
        clean_metrics = classification_metrics(labels, clean_probs)
    predictions = [("clean", "clean", args.split, "", r["relative_path"].as_posix(), r["label"],
                    f"{p:.6f}", f"{p:.6f}") for r, p in zip(records, clean_probs)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clean.json").write_text(json.dumps({
        "model_tag": eval_tag, "architecture": args.model, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": eval_sha, "split": args.split, "n": len(records), "image_size": args.image_size,
        "evaluated": datetime.now().isoformat(timespec="seconds"), **clean_metrics,
    }, indent=2), encoding="utf-8")
    print(f"Clean {args.split}: accuracy {clean_metrics['accuracy']:.4f} | precision {clean_metrics['precision']:.4f} | "
          f"recall {clean_metrics['recall']:.4f} | F1 {clean_metrics['f1']:.4f} | ROC-AUC {clean_metrics['roc_auc']}")

    # ---- 2. corruptions and white-box attacks (generated datasets) ---------------
    if not args.skip_robustness:
        results = evaluate_robustness(predictor, args, class_order, eval_tag, eval_sha, timing, predictions)
        write_csv(out_dir / "robustness.csv", ROBUSTNESS_FIELDS, results)
    write_predictions(out_dir / "predictions.csv.gz", predictions)

    # ---- 3. black-box attacks (run live against this model) ----------------------
    if not args.skip_blackbox:
        from src.attacks.run_blackbox import ATTACKS, run_blackbox_attacks, write_summary

        keys = list(ATTACKS) if "all" in args.blackbox_attacks else list(dict.fromkeys(args.blackbox_attacks))
        summaries = run_blackbox_attacks(
            model, args, eval_sha, device, keys, split=args.split, n_images=args.n_images,
            max_queries=args.max_queries, epsilon_255=args.epsilon, query_batch_size=args.query_batch_size,
            timing=timing,
        )
        write_summary(out_dir / "blackbox.csv", summaries)

    # ---- 4. backdoor -------------------------------------------------------------
    if not args.skip_backdoor:
        with timing.time("backdoor", "triggered_valid"):
            backdoor = evaluate_backdoor(predictor, class_order, eval_tag, args.split)
        if backdoor:
            write_csv(out_dir / "backdoor.csv", BACKDOOR_FIELDS, backdoor)

    # ---- 5. size and speed -------------------------------------------------------
    if not args.skip_efficiency:
        from src.evaluation.efficiency import measure_efficiency

        with timing.time("efficiency", "model size and speed"):
            efficiency = measure_efficiency(model, args, device, args.batch_size)
        (out_dir / "efficiency.json").write_text(json.dumps({"model_tag": eval_tag, **efficiency}, indent=2),
                                                 encoding="utf-8")
        print(f"Efficiency: {efficiency['parameters_millions']} M parameters, "
              f"{efficiency['inference_ms_per_image_fp32']} ms/image (fp32, batch {args.batch_size})")

    timing.record("total", "evaluation", time.perf_counter() - evaluation_started)
    # Written last: the pipeline treats an evaluation as finished only when this marker is newer than the checkpoint.
    (out_dir / "complete.json").write_text(json.dumps({
        "model_tag": eval_tag, "checkpoint_sha256": eval_sha, "split": args.split,
        "adversarial_sources": adversarial_source_list(),
        "seconds": round(time.perf_counter() - evaluation_started, 1),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
