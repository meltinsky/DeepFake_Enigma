"""
Shared generation engine for model-based attacks (FGSM, PGD, BIM, MI-FGSM).

Images are always unnormalized floats in [0, 1]. Normalization is applied
inside get_logits() with the exact mean/std of the baseline model.

Single-logit models (sigmoid + BCE) are wrapped so they return [0, z]; softmax
cross-entropy on [0, z] equals BCE-with-logits on z, so the attacks in
attack_methods.py work unchanged.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.attacks.attack_methods import get_logits
from src.data.transforms import NORM_PRESETS
from src.models.factory import arch_description, head_description, load_model
from src.utils.config import resolve_model_config
from src.utils.hardware import select_device
from src.utils.io import CLASS_NAMES, discover_images, fmt_255, image_is_valid, load_clean_uint8, save_png_atomic
from src.utils.metadata import load_metadata, save_metadata
from src.utils.paths import ADVERSARIAL_DATA_DIR, DATASET_ROOT, ensure_outside_raw
from src.utils.seed import set_reproducibility, stable_id, stable_seed


def add_generation_arguments(parser):
    parser.add_argument("--splits", nargs="+", choices=["train", "valid", "test"],
                        default=["test"],
                        help="Default: test (the second half of the raw valid folder; run python -m src.data.splits first).")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Default: 'defaults' section of the models config.")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Default: 'defaults' section of the models config.")
    parser.add_argument("--limit", type=int, default=None,
                        help="First N images per split/class (quick tests).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Default: Data/Adversarial_dat/<attack>/<model_tag>.")


def check_epsilons(epsilons_255):
    """Images are saved as 8-bit PNG, so the perturbation bound must be a whole number of 1/255 steps."""
    if any(e < 1 or float(e) != int(e) for e in epsilons_255):
        raise ValueError("Epsilons must be whole numbers >= 1 (in 1/255 units): saved 8-bit PNGs cannot "
                         "represent a smaller or fractional bound.")


def iterative_param_sets(epsilons_255, iterations, step_255, random_start, folder_suffix="", decay=None):
    """Grid epsilon x iterations for iterative attacks (PGD, BIM, MI-FGSM), validated."""
    check_epsilons(epsilons_255)
    if any(k < 1 for k in iterations):
        raise ValueError("Iterations must be at least 1.")
    if step_255 <= 0:
        raise ValueError("Step size must be positive.")

    param_sets = []
    for e in epsilons_255:
        for k in iterations:
            params = {
                "folder": (
                    f"eps_{fmt_255(e)}_255_iter_{k}_step_{fmt_255(step_255)}_255{folder_suffix}"
                ),
                "epsilon": e / 255.0,
                "epsilon_255": e,
                "iterations": k,
                "step_size": step_255 / 255.0,
                "random_start": random_start,
            }
            if decay is not None:
                params["decay"] = decay
            param_sets.append(params)
    return param_sets


def quantize_adversarial(clean_u8, adv_float, epsilon):
    """
    Round to 8 bits and clamp the integer perturbation to floor(eps * 255), so
    the L-infinity bound also holds for the saved PNG.

    clean_u8:  uint8 [B, 3, H, W] (the exact image that was attacked)
    adv_float: float [B, 3, H, W] in [0, 1]
    """
    max_delta = int(np.floor(epsilon * 255 + 1e-4))
    adv_i = torch.round(adv_float.detach().cpu() * 255).to(torch.int16)
    clean_i = clean_u8.cpu().to(torch.int16)
    delta = (adv_i - clean_i).clamp(-max_delta, max_delta)
    return (clean_i + delta).clamp(0, 255).to(torch.uint8)


class CleanImageDataset(Dataset):
    """Returns (index, uint8 tensor [3, H, W] or None, error or None)."""

    def __init__(self, records, image_size, interpolation):
        self.records = records
        self.image_size = image_size
        self.interpolation = interpolation

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        try:
            array = load_clean_uint8(
                self.records[i]["path"], self.image_size, self.interpolation
            )
            tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
            return i, tensor, None
        except Exception as exc:
            return i, None, repr(exc)


def collate_skip_failed(batch):
    ok = [b for b in batch if b[1] is not None]
    bad = [(b[0], b[2]) for b in batch if b[1] is None]
    indices = [b[0] for b in ok]
    images = torch.stack([b[1] for b in ok]) if ok else None
    return indices, images, bad


def run_generation(attack_name, args, param_sets, attack_fn):
    """
    param_sets: list of dicts with keys
        folder, epsilon, epsilon_255, iterations, step_size, random_start
    attack_fn(model, clean_float, labels, mean, std, params, seed) -> adv float
    Returns the number of errors.
    """
    resolve_model_config(args)

    set_reproducibility(args.seed)
    device = select_device()
    mean, std = NORM_PRESETS[args.norm]
    model_tag = args.model_tag or args.model
    class_order = tuple(args.class_order)
    if sorted(class_order) != sorted(CLASS_NAMES):
        raise ValueError("--class-order must contain 'fake' and 'real' once each.")

    model, ckpt_sha = load_model(args, device)

    output_root = ensure_outside_raw(
        args.output_root or ADVERSARIAL_DATA_DIR / attack_name / model_tag
    )

    records = discover_images(args.splits, args.limit, class_order)
    if not records:
        raise RuntimeError("No images found.")

    original_sizes = []
    for record in records:
        with Image.open(record["path"]) as im:
            original_sizes.append(im.size)

    dataset = CleanImageDataset(records, args.image_size, args.interpolation)
    n = len(records)
    batches = [
        list(range(s, min(s + args.batch_size, n)))
        for s in range(0, n, args.batch_size)
    ]

    metadata_path = output_root / "metadata.csv"
    rows = load_metadata(metadata_path)
    other = {
        r.get("model_checkpoint_sha256") for r in rows.values()
        if r.get("status") == "ok" and r.get("model_checkpoint_sha256")
    } - {ckpt_sha}
    if other and not args.overwrite:
        raise RuntimeError(
            f"{output_root} already holds images generated with a different checkpoint. "
            "Use --model-tag for a new folder, or --overwrite to replace them."
        )
    out_size = (args.image_size, args.image_size)
    normalization = f"mean={mean};std={std}"

    print("=" * 70)
    print(f"{attack_name} GENERATION")
    print("=" * 70)
    print(f"Model:      {arch_description(args)} (tag: {model_tag})")
    print(f"Head:       {head_description(args)}")
    print(f"Checkpoint: {args.checkpoint.resolve()}")
    print(f"SHA-256:    {ckpt_sha[:16]}...")
    print(f"Device:     {device}")
    print(f"Input:      {args.image_size}x{args.image_size}, {args.interpolation}, norm={args.norm}")
    print(f"Class order (label 0, 1): {class_order}")
    print(f"Output:     {output_root}")
    print(f"Dataset:    {DATASET_ROOT}")
    print(f"Images:     {n:,} | batch size {args.batch_size} | seed {args.seed}")

    total_errors = 0

    try:
        for params in param_sets:
            folder = params["folder"]
            random_start = bool(params["random_start"])

            signature = hashlib.sha256(json.dumps({
                "attack": attack_name,
                "epsilon_255": params["epsilon_255"],
                "iterations": params["iterations"],
                "step_size": params["step_size"],
                "random_start": params["random_start"],
                **({"decay": params["decay"]} if "decay" in params else {}),
                "arch": arch_description(args),
                "checkpoint_sha256": ckpt_sha,
                "num_classes": args.num_classes,
                "head_dropout": args.head_dropout,
                "image_size": args.image_size,
                "interpolation": args.interpolation,
                "norm": normalization,
                "class_order": class_order,
                "batch_size": args.batch_size,
                "seed": args.seed,
            }, sort_keys=True).encode("utf-8")).hexdigest()[:16]

            def out_rel(i):
                return f"{folder}/{records[i]['relative_path'].with_suffix('.png').as_posix()}"

            def batch_seed(batch):
                return stable_seed(
                    args.seed, attack_name, folder,
                    records[batch[0]]["relative_path"].as_posix(), len(batch),
                )

            def seed_text_for(batch):
                return str(batch_seed(batch)) if random_start else ""

            def batch_is_current(batch):
                expected_seed = seed_text_for(batch)
                for i in batch:
                    rel = out_rel(i)
                    row = rows.get(rel)
                    if (
                        row is None
                        or row.get("status") != "ok"
                        or str(row.get("config_signature", "")) != signature
                        or str(row.get("seed", "")) != expected_seed
                        or not image_is_valid(output_root / rel, out_size)
                    ):
                        return False
                return True

            def new_row(i, seed_text):
                rec = records[i]
                rel = out_rel(i)
                return {
                    "image_id": stable_id(attack_name, model_tag, rel),
                    "source_image": str(rec["path"]),
                    "source_relative_path": rec["relative_path"].as_posix(),
                    "split": rec["split"],
                    "class_name": rec["class_name"],
                    "label": rec["label"],
                    "attack": attack_name,
                    "attack_category": "evasion",
                    "sigma": "",
                    "epsilon": params["epsilon"],
                    "epsilon_pixel_units": params["epsilon_255"],
                    "iterations": params["iterations"],
                    "step_size": params["step_size"],
                    "random_start": params["random_start"],
                    "decay": params.get("decay", ""),
                    "seed": seed_text,
                    "batch_size": args.batch_size,
                    "model_tag": model_tag,
                    "model_architecture": arch_description(args),
                    "model_checkpoint": str(args.checkpoint.resolve()),
                    "model_checkpoint_sha256": ckpt_sha,
                    "input_size": args.image_size,
                    "resize_interpolation": args.interpolation,
                    "normalization": normalization,
                    "width": original_sizes[i][0],
                    "height": original_sizes[i][1],
                    "clean_pred": "",
                    "adv_pred": "",
                    "output_image": str(output_root / rel),
                    "output_relative_path": rel,
                    "status": "",
                    "error": "",
                    "config_signature": signature,
                }

            todo = [b for b in batches if args.overwrite or not batch_is_current(b)]
            skipped = n - sum(len(b) for b in todo)
            generated = errors = clean_correct = adv_correct = evaluated = 0

            print(f"\n{folder}: {len(todo)} batch(es) to generate, {skipped:,} images up to date")

            if todo:
                loader = DataLoader(
                    dataset, batch_sampler=todo, num_workers=args.num_workers,
                    collate_fn=collate_skip_failed,
                )

                for step, (batch, (idx, x_u8, bad)) in enumerate(zip(todo, loader), 1):
                    seed_text = seed_text_for(batch)

                    for i, err in bad:
                        row = new_row(i, seed_text)
                        row["status"], row["error"] = "error", err
                        rows[row["output_relative_path"]] = row
                        errors += 1

                    if x_u8 is not None:
                        clean = x_u8.to(device).float() / 255.0
                        labels = torch.tensor(
                            [records[i]["label"] for i in idx], device=device
                        )

                        adv = attack_fn(
                            model, clean, labels, mean, std, params, batch_seed(batch)
                        )
                        adv_u8 = quantize_adversarial(x_u8, adv, params["epsilon"])

                        with torch.no_grad():
                            clean_pred = get_logits(model, clean, mean, std).argmax(1).cpu()
                            adv_pred = get_logits(
                                model, adv_u8.to(device).float() / 255.0, mean, std
                            ).argmax(1).cpu()

                        adv_np = adv_u8.permute(0, 2, 3, 1).numpy()
                        labels_cpu = labels.cpu()

                        for j, i in enumerate(idx):
                            row = new_row(i, seed_text)
                            out_path = output_root / row["output_relative_path"]
                            try:
                                out_path.parent.mkdir(parents=True, exist_ok=True)
                                save_png_atomic(adv_np[j], out_path)
                                row["status"] = "ok"
                                row["clean_pred"] = int(clean_pred[j])
                                row["adv_pred"] = int(adv_pred[j])
                                generated += 1
                                evaluated += 1
                                clean_correct += int(clean_pred[j] == labels_cpu[j])
                                adv_correct += int(adv_pred[j] == labels_cpu[j])
                            except Exception as exc:
                                row["status"], row["error"] = "error", repr(exc)
                                errors += 1
                            rows[row["output_relative_path"]] = row

                    print(f"\r  batch {step}/{len(todo)}", end="", flush=True)

            total_errors += errors
            line = f"\n  generated: {generated:,} | skipped: {skipped:,} | errors: {errors:,}"
            if evaluated:
                line += (
                    f" | clean acc: {clean_correct / evaluated:.4f}"
                    f" | adv acc (saved PNG): {adv_correct / evaluated:.4f}"
                )
            print(line)

            save_metadata(metadata_path, rows)
    finally:
        save_metadata(metadata_path, rows)

    print("\n" + "=" * 70)
    print(f"Metadata rows: {len(rows):,}  ->  {metadata_path}")
    return total_errors
