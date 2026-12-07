"""
Shared code for model-based attack generation (FGSM, PGD) and evaluation.

Images are always unnormalized floats in [0, 1]. Normalization is applied
inside get_logits() with the exact mean/std of the baseline model.

Single-logit models (sigmoid + BCE) are wrapped so they return [0, z]; softmax
cross-entropy on [0, z] equals BCE-with-logits on z, so the attacks in
attack_methods.py work unchanged.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from attack_config import (
    ADVERSARIAL_DATA_DIR,
    BATCH_SIZE,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    NUM_WORKERS,
    RANDOM_SEED,
    RAW_DATA_DIR,
)
from attack_methods import get_logits

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = RAW_DATA_DIR / "rvf10k"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ("fake", "real")

INTERPOLATIONS = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
}

NORM_PRESETS = {
    "imagenet": (tuple(NORMALIZE_MEAN), tuple(NORMALIZE_STD)),
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}

METADATA_FIELDS = [
    "image_id", "source_image", "source_relative_path", "split", "class_name",
    "label", "attack", "attack_category", "sigma", "epsilon",
    "epsilon_pixel_units", "iterations", "step_size", "random_start", "seed",
    "batch_size", "model_tag", "model_architecture", "model_checkpoint",
    "model_checkpoint_sha256", "input_size", "resize_interpolation",
    "normalization", "width", "height", "clean_pred", "adv_pred",
    "output_image", "output_relative_path", "status", "error",
    "config_signature",
]


# =========================================================
# SMALL HELPERS
# =========================================================

def fmt_255(value):
    """4.0 -> '4', 0.5 -> '0.5'."""
    return f"{value:g}"


def stable_seed(*parts):
    text = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 63)


def stable_id(*parts):
    text = "|".join(str(p) for p in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_reproducibility(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def arch_description(args):
    if args.model == "vit":
        return f"vit:{args.vit_source}:{args.vit_name}"
    return args.model


def head_description(args):
    if args.num_classes == 1:
        return "single logit (sigmoid/BCE), wrapped as [0, z]"
    return f"{args.num_classes} logits (cross-entropy)"


# =========================================================
# CLI ARGUMENTS AND YAML CONFIG
# =========================================================

def add_model_arguments(parser):
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml",
                        help="YAML file with model settings. Default: <project root>/config.yaml.")
    parser.add_argument("--model", choices=["resnet50", "vit"], required=True,
                        help="Which entry of the config's 'models' section to use.")

    # Everything below overrides the YAML when given.
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--model-tag", default=None)
    parser.add_argument("--vit-source", choices=["timm", "torchvision"], default=None)
    parser.add_argument("--vit-name", default=None)
    parser.add_argument("--num-classes", type=int, default=None,
                        help="1 = single logit (sigmoid/BCE), 2 = two logits (cross-entropy).")
    parser.add_argument("--head-dropout", type=float, default=None,
                        help="resnet50 only: head = Sequential(Dropout(p), Linear). Omit for a plain Linear.")
    parser.add_argument("--class-order", nargs=2, default=None,
                        choices=CLASS_NAMES, metavar=("CLASS0", "CLASS1"))
    parser.add_argument("--norm", choices=list(NORM_PRESETS), default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--interpolation", choices=list(INTERPOLATIONS), default=None)
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Allow unpickling arbitrary objects (weights_only=False).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)


CONFIG_KEYS = (
    "checkpoint", "model_tag", "vit_source", "vit_name", "num_classes",
    "head_dropout", "class_order", "norm", "image_size", "interpolation",
)

MODEL_BUILTIN_DEFAULTS = {
    "num_classes": 2,
    "class_order": list(CLASS_NAMES),
    "norm": "imagenet",
    "image_size": IMAGE_SIZE,
    "interpolation": "bilinear",
}


def resolve_model_config(args):
    """Fill unset model arguments: command line > YAML > built-in defaults."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required: pip install pyyaml") from exc

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    section = {}
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        section = (data.get("models") or {}).get(args.model) or {}
    elif args.checkpoint is None:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    for key in CONFIG_KEYS:
        if getattr(args, key) is None:
            value = section.get(key)
            if value in (None, ""):
                value = MODEL_BUILTIN_DEFAULTS.get(key)
            setattr(args, key, value)

    where = f"models.{args.model} in {config_path}"

    if args.checkpoint is None:
        raise ValueError(
            f"No checkpoint set: fill 'checkpoint' under {where} or pass --checkpoint."
        )
    args.checkpoint = Path(args.checkpoint)
    if not args.checkpoint.is_absolute():
        args.checkpoint = PROJECT_ROOT / args.checkpoint

    if args.norm not in NORM_PRESETS:
        raise ValueError(f"Invalid norm '{args.norm}' ({where}). Use: {list(NORM_PRESETS)}")
    if args.interpolation not in INTERPOLATIONS:
        raise ValueError(f"Invalid interpolation '{args.interpolation}' ({where}).")
    if sorted(args.class_order) != sorted(CLASS_NAMES):
        raise ValueError(f"class_order must contain 'fake' and 'real' once each ({where}).")
    if args.vit_source not in (None, "timm", "torchvision"):
        raise ValueError(f"Invalid vit_source '{args.vit_source}' ({where}).")
    if args.model == "vit" and (not args.vit_source or not args.vit_name):
        raise ValueError(f"vit_source and vit_name must be set under {where}.")

    args.num_classes = int(args.num_classes)
    if args.num_classes < 1:
        raise ValueError(f"num_classes must be at least 1 ({where}).")

    if args.head_dropout is not None:
        if args.model != "resnet50":
            raise ValueError(f"head_dropout is only supported for resnet50 ({where}).")
        args.head_dropout = float(args.head_dropout)

    args.image_size = int(args.image_size)


def add_generation_arguments(parser):
    parser.add_argument("--splits", nargs="+", choices=["train", "valid"],
                        default=["valid"])
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--limit", type=int, default=None,
                        help="First N images per split/class (quick tests).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Default: Data/Adversarial_dat/<attack>/<model_tag>.")


# =========================================================
# MODEL BUILDING AND LOADING
# =========================================================

class SingleLogitAdapter(nn.Module):
    """
    Wrap a one-logit binary model (sigmoid / BCE) so it returns two logits [0, z].

    Softmax cross-entropy on [0, z] is identical to BCE-with-logits on z (same
    loss, same gradient), and argmax([0, z]) == (sigmoid(z) >= 0.5) except for
    the exact tie z == 0. Label 1 is the positive class (here: real).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        z = self.model(x)
        if z.ndim == 1:
            z = z.unsqueeze(1)
        return torch.cat([torch.zeros_like(z), z], dim=1)


def build_model(args):
    import torchvision

    if args.model == "resnet50":
        model = torchvision.models.resnet50(weights=None)
        in_features = model.fc.in_features
        head_dropout = getattr(args, "head_dropout", None)

        if head_dropout is None:
            model.fc = nn.Linear(in_features, args.num_classes)
        else:
            model.fc = nn.Sequential(
                nn.Dropout(p=float(head_dropout)),
                nn.Linear(in_features, args.num_classes),
            )
        return model

    if args.vit_source is None or args.vit_name is None:
        raise ValueError("--vit-source and --vit-name are required with --model vit")

    if args.vit_source == "timm":
        import timm
        return timm.create_model(
            args.vit_name, pretrained=False, num_classes=args.num_classes
        )

    builder = getattr(torchvision.models, args.vit_name, None)
    if builder is None:
        raise ValueError(f"Unknown torchvision model: {args.vit_name}")
    model = builder(weights=None)
    model.heads.head = nn.Linear(model.heads.head.in_features, args.num_classes)
    return model


def _load_checkpoint_object(path, trust):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not trust:
            raise RuntimeError(
                "Checkpoint could not be loaded with weights_only=True "
                f"({exc!r}). If you trust the file, rerun with --trust-checkpoint."
            ) from exc
        return torch.load(path, map_location="cpu", weights_only=False)


def _extract_state(obj):
    if isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            inner = obj.get(key)
            if isinstance(inner, (dict, nn.Module)):
                obj = inner
                break
        if isinstance(obj, nn.Module):
            return obj
        return {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in obj.items()
        }
    raise TypeError(f"Unsupported checkpoint type: {type(obj)}")


def load_model(args, device):
    """Returns (model in eval mode returning [B, C>=2] logits, sha256 of the checkpoint file)."""
    path = args.checkpoint.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = _extract_state(_load_checkpoint_object(path, args.trust_checkpoint))

    if isinstance(state, nn.Module):
        model = state
    else:
        model = build_model(args)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "Checkpoint does not match the architecture built from "
                "model/vit_source/vit_name/num_classes/head_dropout "
                f"in the config: {exc}"
            ) from exc

    if args.num_classes == 1:
        model = SingleLogitAdapter(model)

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, file_sha256(path)


# =========================================================
# IMAGES
# =========================================================

def load_clean_uint8(path, image_size=None, interpolation="bilinear"):
    """RGB uint8 [H, W, 3]; EXIF-corrected; resized only if image_size is set."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if image_size is not None and image.size != (image_size, image_size):
            image = image.resize(
                (image_size, image_size), INTERPOLATIONS[interpolation]
            )
        return np.asarray(image, dtype=np.uint8).copy()


def save_png_atomic(array, output_path):
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    Image.fromarray(array).save(tmp_path, format="PNG")
    os.replace(tmp_path, output_path)


def png_is_valid(path, size):
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return (
                image.format == "PNG" and image.mode == "RGB"
                and image.size == tuple(size)
            )
    except Exception:
        return False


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


# =========================================================
# DATASET DISCOVERY
# =========================================================

def discover_images(splits, limit, class_order):
    records = []
    for split in splits:
        for class_name in CLASS_NAMES:
            class_dir = DATASET_ROOT / split / class_name
            if not class_dir.exists():
                print(f"[WARNING] Missing directory: {class_dir}")
                continue

            paths = [
                p for p in sorted(class_dir.rglob("*"))
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
            if limit is not None:
                paths = paths[:limit]

            for path in paths:
                records.append({
                    "path": path,
                    "split": split,
                    "class_name": class_name,
                    "label": class_order.index(class_name),
                    "relative_path": path.relative_to(DATASET_ROOT),
                })

    outputs = [r["relative_path"].with_suffix(".png") for r in records]
    if len(outputs) != len(set(outputs)):
        raise RuntimeError("Several source images map to the same output PNG.")
    return records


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


# =========================================================
# METADATA (idempotent, keyed by output_relative_path)
# =========================================================

def load_metadata(path):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "output_relative_path" not in reader.fieldnames:
            raise RuntimeError(f"{path} has an unknown format. Delete it and rerun.")
        return {row["output_relative_path"]: row for row in reader}


def save_metadata(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
    os.replace(tmp_path, path)


# =========================================================
# GENERATION ENGINE (shared by FGSM and PGD)
# =========================================================

def run_generation(attack_name, args, param_sets, attack_fn):
    """
    param_sets: list of dicts with keys
        folder, epsilon, epsilon_255, iterations, step_size, random_start
    attack_fn(model, clean_float, labels, mean, std, params, seed) -> adv float
    Returns the number of errors.
    """
    resolve_model_config(args)

    set_reproducibility(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = NORM_PRESETS[args.norm]
    model_tag = args.model_tag or args.model
    class_order = tuple(args.class_order)
    if sorted(class_order) != sorted(CLASS_NAMES):
        raise ValueError("--class-order must contain 'fake' and 'real' once each.")

    model, ckpt_sha = load_model(args, device)

    output_root = (
        args.output_root or ADVERSARIAL_DATA_DIR / attack_name / model_tag
    ).resolve()
    raw_root = DATASET_ROOT.resolve()
    if output_root == raw_root or raw_root in output_root.parents:
        raise ValueError("Output must not be inside the raw dataset directory.")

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
                        or not png_is_valid(output_root / rel, out_size)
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