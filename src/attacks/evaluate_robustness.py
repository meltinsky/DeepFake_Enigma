"""
Evaluate one model on every generated dataset (Gaussian, FGSM, PGD).

For each (setting, split): accuracy on the clean source images and on the
perturbed PNGs, using this model's own preprocessing. Rows are labelled:
    corruption  Gaussian noise
    self        adversarial images generated with this same checkpoint
    transfer    adversarial images generated with another checkpoint

Run verify_dataset.py first: this script assumes the files are intact.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

import attack_common as ac
from attack_config import (
    ADVERSARIAL_DATA_DIR,
    BATCH_SIZE,
    CORRUPTED_DATA_DIR,
    NUM_WORKERS,
    PROJECT_ROOT,
)
from attack_methods import get_logits

RESULT_FIELDS = [
    "eval_model_tag", "eval_checkpoint_sha256", "source_model_tag",
    "source_checkpoint_sha256", "relation", "attack", "setting", "split",
    "n", "clean_accuracy", "perturbed_accuracy", "accuracy_drop",
]


class PairDataset(Dataset):
    def __init__(self, items, image_size, interpolation):
        self.items, self.size, self.interp = items, image_size, interpolation

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        src, pert, label = self.items[i]
        clean = ac.load_clean_uint8(src, self.size, self.interp)
        noisy = ac.load_clean_uint8(pert, self.size, self.interp)
        to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1).contiguous()
        return to_t(clean), to_t(noisy), label


@torch.no_grad()
def evaluate_items(model, items, args, device, mean, std):
    loader = DataLoader(
        PairDataset(items, args.image_size, args.interpolation),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )
    n = clean_ok = pert_ok = 0
    for clean, pert, labels in loader:
        labels = labels.to(device)
        c = get_logits(model, clean.to(device).float() / 255.0, mean, std).argmax(1)
        p = get_logits(model, pert.to(device).float() / 255.0, mean, std).argmax(1)
        n += labels.numel()
        clean_ok += int((c == labels).sum())
        pert_ok += int((p == labels).sum())
    return n, clean_ok / n, pert_ok / n


def discover_roots():
    roots = []
    for base in (CORRUPTED_DATA_DIR, ADVERSARIAL_DATA_DIR):
        if base.exists():
            roots += [p.parent for p in sorted(base.rglob("metadata.csv"))]
    return roots


def main():
    parser = argparse.ArgumentParser(description="Evaluate robustness of one model.")
    ac.add_model_arguments(parser)
    parser.add_argument("--splits", nargs="+", choices=["train", "valid"], default=["valid"])
    parser.add_argument("--roots", nargs="*", type=Path, default=None,
                        help="Directories with metadata.csv. Default: auto-discover.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    ac.resolve_model_config(args)

    ac.set_reproducibility(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = ac.NORM_PRESETS[args.norm]
    class_order = tuple(args.class_order)
    eval_tag = args.model_tag or args.model

    model, eval_sha = ac.load_model(args, device)
    roots = [r.resolve() for r in args.roots] if args.roots else discover_roots()

    results = []

    for root in roots:
        rows = ac.load_metadata(root / "metadata.csv").values()
        groups = defaultdict(list)

        for row in rows:
            out_path = root / row["output_relative_path"]
            if row.get("status") != "ok" or row["split"] not in args.splits or not out_path.exists():
                continue
            key = (row["attack"], row.get("model_tag", ""), row.get("model_checkpoint_sha256", ""),
                   row["output_relative_path"].split("/")[0], row["split"])
            groups[key].append((
                ac.DATASET_ROOT / row["source_relative_path"], out_path,
                class_order.index(row["class_name"]),
            ))

        for (attack, src_tag, src_sha, setting, split), items in sorted(groups.items()):
            n, clean_acc, pert_acc = evaluate_items(model, items, args, device, mean, std)

            if attack in ("FGSM", "PGD"):
                relation = "self" if src_sha == eval_sha else "transfer"
            else:
                relation = "corruption"

            results.append({
                "eval_model_tag": eval_tag, "eval_checkpoint_sha256": eval_sha,
                "source_model_tag": src_tag, "source_checkpoint_sha256": src_sha,
                "relation": relation, "attack": attack, "setting": setting,
                "split": split, "n": n,
                "clean_accuracy": f"{clean_acc:.6f}",
                "perturbed_accuracy": f"{pert_acc:.6f}",
                "accuracy_drop": f"{clean_acc - pert_acc:.6f}",
            })

            print(f"{relation:<10} {attack:<8} src={src_tag or '-':<10} {setting:<36} "
                  f"{split:<6} n={n:<5} clean={clean_acc:.4f} perturbed={pert_acc:.4f}")

    out = args.output_csv or PROJECT_ROOT / "Results" / f"robustness_{eval_tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()