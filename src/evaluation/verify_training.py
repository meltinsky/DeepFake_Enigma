"""
Verification and smoke test of the training pipeline.

Checks: dataset loading and class mapping, 256x256 input size, the valid/test split, preprocessing, model
initialization, forward/backward, optimizer and scheduler, metrics, a tiny training run (checkpoints, history,
plots, experiment folders), loading the trained checkpoint through the attack pipeline, resume,
reproducibility, the defenses (Gaussian noise, adversarial training, AugMix, sanitization exclusion list) and
consistency with configs/models.yaml.

All outputs go to a temporary folder; Models/ and results/ are never touched. No full training run.

Run:
    python -m src.evaluation.verify_training --model resnet50
    python -m src.evaluation.verify_training --model vit_b_16 --limit 4
"""

import argparse
import copy
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.datasets import CLASS_TO_IDX, build_dataset, exclude_samples
from src.data.splits import load_split
from src.data.transforms import NORM_PRESETS, build_transforms
from src.defenses.adversarial_training import build_adversarial_batch_fn
from src.defenses.gaussian_augmentation import RandomGaussianNoise
from src.models.factory import create_model, load_model
from src.models.vit_b_16 import resize_pos_embedding
from src.training.metrics import classification_metrics
from src.training.trainer import (
    build_loss,
    build_optimizer,
    build_scheduler,
    prepare_targets,
    run_training,
    select_device,
)
from src.utils.config import MODELS_CONFIG, MODEL_NAMES, load_yaml
from src.utils.io import SUPPORTED_EXTENSIONS, load_clean_uint8
from src.utils.paths import CONFIGS_DIR, DATASET_ROOT, resolve_path


def smoke_config(cfg, root, tag, limit, pretrained, epochs=1):
    """Tiny configuration writing into a temporary folder."""
    c = copy.deepcopy(cfg)
    c["model"]["pretrained"] = pretrained
    c["data"].update(batch_size=8, num_workers=0, limit_per_class=limit)
    c["train"]["epochs"] = epochs
    c["output"] = {
        "model_dir": str(root / tag / "Models"),
        "results_dir": str(root / tag / "results"),
    }
    return c


def defended(c):
    """Same smoke configuration with every training-time defense switched on (1 PGD iteration to stay fast)."""
    c["defense"] = {
        "gaussian_augmentation": {"enabled": True, "sigmas_255": [4], "probability": 1.0},
        "adversarial_training": {"enabled": True, "attack": "pgd", "epsilon_255": 4,
                                 "step_size_255": 1, "iterations": 1, "adv_ratio": 0.5},
        "augmix": {"enabled": True, "severity": 3, "mixture_width": 3, "chain_depth": -1, "alpha": 1.0,
                   "all_ops": False},
    }
    return c


# =========================================================
# CHECKS (each returns a short message or raises AssertionError)
# =========================================================

def check_datasets(ctx):
    data_cfg = ctx["cfg"]["data"]
    train_set = build_dataset(resolve_path(data_cfg["train_root"]), "train", build_transforms(data_cfg, True))
    val_set = build_dataset(DATASET_ROOT, "valid", build_transforms(data_cfg, False))
    assert train_set.class_to_idx == CLASS_TO_IDX, train_set.class_to_idx
    assert val_set.class_to_idx == CLASS_TO_IDX, val_set.class_to_idx
    ctx["val_set"] = val_set

    def per_class(ds):
        counts = np.bincount([label for _, label in ds.samples], minlength=2)
        return {name: int(counts[i]) for name, i in CLASS_TO_IDX.items()}

    return f"train {len(train_set):,} {per_class(train_set)} | valid {len(val_set):,} {per_class(val_set)} | {CLASS_TO_IDX}"


def check_preprocessing(ctx):
    data_cfg = ctx["cfg"]["data"]
    size = int(data_cfg["image_size"])
    mean, std = NORM_PRESETS[data_cfg["norm"]]
    val_set = ctx["val_set"]

    tensor, _ = val_set[0]
    assert tuple(tensor.shape) == (3, size, size), tuple(tensor.shape)
    assert tensor.dtype == torch.float32

    path = val_set.samples[0][0]
    reference = load_clean_uint8(path, size, data_cfg["interpolation"])   # attack/evaluation pipeline
    manual = torch.from_numpy(reference.astype(np.float32) / 255.0).permute(2, 0, 1)
    manual = (manual - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    diff = float((manual - tensor).abs().max())
    assert diff < 1e-4, f"eval transform differs from the attack/evaluation preprocessing by {diff}"

    val_tf = str(build_transforms(data_cfg, False))
    assert "RandomHorizontalFlip" not in val_tf and "ColorJitter" not in val_tf, "augmentation in validation"
    return f"shape {tuple(tensor.shape)}, identical to the attack/evaluation preprocessing (max diff {diff:.1e}); no validation augmentation"


def check_model_forward_backward(ctx):
    cfg = ctx["cfg"]
    m, size = cfg["model"], int(cfg["data"]["image_size"])
    model = create_model(m["name"], False, int(m["num_classes"]), m.get("head_dropout"), image_size=size)
    model.train()
    out = model(torch.randn(2, 3, size, size))
    assert tuple(out.shape) == (2, int(m["num_classes"])), tuple(out.shape)

    loss_name = cfg["train"]["loss"]
    loss = build_loss(loss_name, int(m["num_classes"]))(
        out, prepare_targets(torch.tensor([0, 1]), loss_name, torch.device("cpu"))
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), "missing or non-finite gradients"
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"output {tuple(out.shape)}, loss {loss.item():.4f}, {len(grads)} tensors with gradients, {trainable:,} trainable parameters"


def check_optimizer_scheduler(ctx):
    cfg = ctx["cfg"]
    m = cfg["model"]
    model = create_model(m["name"], False, int(m["num_classes"]), m.get("head_dropout"),
                         image_size=int(cfg["data"]["image_size"]))
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    expected = (cfg["train"].get("scheduler") or {}).get("name", "none")
    assert (scheduler is None) == (expected == "none"), "scheduler does not match the config"
    return f"{type(optimizer).__name__} lr={optimizer.param_groups[0]['lr']:g}, scheduler={type(scheduler).__name__}"


def check_metrics(ctx):
    metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5 and metrics["recall"] == 0.5
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert abs(metrics["roc_auc"] - 0.75) < 1e-9
    assert set(metrics["per_class"]) == set(CLASS_TO_IDX)
    single = classification_metrics([1, 1], [0.9, 0.8])
    assert single["roc_auc"] is None
    return "accuracy, precision, recall, F1, ROC-AUC, confusion matrix and per-class values are correct"


def check_smoke_training(ctx):
    summary = run_training(ctx["smoke_cfg"], device=ctx["device"])
    ctx["run_a"] = summary
    assert len(summary["history"]) == 1
    row = summary["history"][0]
    assert all(np.isfinite(row[k]) for k in ("train_loss", "val_loss", "train_acc", "val_acc"))
    return f"1 epoch ran: train loss {row['train_loss']:.4f}, val acc {row['val_acc']:.4f}"


def check_output_layout(ctx):
    run = ctx["run_a"]
    model_dir, exp = run["model_dir"], run["experiment_dir"]
    expected = [
        model_dir / "best.pth", model_dir / "last.pth", model_dir / "config.yaml", model_dir / "training_state.json",
        exp / "history.csv", exp / "metrics.json", exp / "config.yaml",
        exp / "plots" / "loss_curve.png", exp / "plots" / "accuracy_curve.png",
    ]
    missing = [str(p.relative_to(model_dir.parent)) for p in expected if not p.exists()]
    assert not missing, f"missing: {missing}"
    assert exp.name == "experiment_001", exp.name
    return "best.pth, last.pth, config.yaml, history.csv, metrics.json, plots/ and experiment_001 present"


def check_checkpoint_loading(ctx):
    cfg = ctx["cfg"]
    m = cfg["model"]
    args = Namespace(
        model=m["name"], checkpoint=ctx["run_a"]["model_dir"] / "best.pth", trust_checkpoint=False,
        num_classes=int(m["num_classes"]), head_dropout=m.get("head_dropout"),
        image_size=int(cfg["data"]["image_size"]),
    )
    model, sha = load_model(args, torch.device("cpu"))
    size = int(cfg["data"]["image_size"])
    with torch.no_grad():
        out = model(torch.rand(2, 3, size, size))
    assert out.shape[1] >= 2, "attack pipeline expects [B, >=2] logits"
    return f"best.pth loads through the attack pipeline loader (sha256 {sha[:12]}..., logits {tuple(out.shape)})"


def check_resume(ctx):
    cfg2 = copy.deepcopy(ctx["smoke_cfg"])
    cfg2["train"]["epochs"] = 2
    summary = run_training(cfg2, resume=True, device=ctx["device"])
    assert [r["epoch"] for r in summary["history"]] == [1, 2], summary["history"]
    assert summary["experiment_dir"] == ctx["run_a"]["experiment_dir"]
    try:
        run_training(ctx["smoke_cfg"], device=ctx["device"])
    except FileExistsError:
        return "resume continued epoch 1 -> 2 in the same experiment; existing checkpoints are protected from overwrite"
    raise AssertionError("existing checkpoints were not protected from overwrite")


def check_reproducibility(ctx):
    summary = run_training(ctx["repro_cfg"], device=ctx["device"])
    a, b = ctx["run_a"]["history"][0], summary["history"][0]
    for key in ("train_loss", "val_loss", "val_acc"):
        assert abs(a[key] - b[key]) < 1e-5, f"{key}: {a[key]} vs {b[key]}"
    return f"same seed -> same epoch-1 train loss ({a['train_loss']:.6f}) and val loss ({a['val_loss']:.6f})"


def check_gaussian_augmentation(ctx):
    flat = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    noisy = RandomGaussianNoise([4], 1.0)(flat)
    assert noisy.size == flat.size and noisy.mode == "RGB"
    diff = np.asarray(noisy, dtype=np.float32) - np.asarray(flat, dtype=np.float32)
    assert abs(float(diff.std()) - 4.0) < 0.3, f"noise std {float(diff.std()):.2f}, expected about 4 (in 0-255 units)"
    same = RandomGaussianNoise([4], 0.0)(flat)
    assert np.array_equal(np.asarray(same), np.asarray(flat)), "probability 0 must leave the image unchanged"

    data_cfg = {**ctx["cfg"]["data"],
                "gaussian_augmentation": {"enabled": True, "sigmas_255": [4], "probability": 1.0}}
    assert "RandomGaussianNoise" in str(build_transforms(data_cfg, train=True))
    assert "RandomGaussianNoise" not in str(build_transforms(data_cfg, train=False)), "noise in validation"
    return f"noise std {float(diff.std()):.2f}/255 for sigma 4/255 on the native-resolution image; training transforms only"


def check_adversarial_batch(ctx):
    cfg = ctx["cfg"]
    m, size = cfg["model"], int(cfg["data"]["image_size"])
    num_classes = int(m["num_classes"])
    model = create_model(m["name"], False, num_classes, m.get("head_dropout"), image_size=size)
    mean, std = NORM_PRESETS[cfg["data"]["norm"]]
    adv_cfg = {"attack": "pgd", "epsilon_255": 4, "step_size_255": 1, "iterations": 2, "adv_ratio": 0.5}
    fn = build_adversarial_batch_fn(model, adv_cfg, mean, std, num_classes)

    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)
    clean01 = torch.rand(4, 3, size, size)
    images = (clean01 - mean_t) / std_t

    model.train()
    out = fn(images, torch.tensor([0, 1, 0, 1]))
    assert model.training, "the model must be back in training mode after the attack"

    diff = ((out * std_t + mean_t) - clean01).abs().amax(dim=(1, 2, 3))
    assert bool((diff[:2] > 0).all()) and bool((diff[:2] <= 4 / 255 + 1e-4).all()), diff.tolist()
    assert torch.equal(out[2:], images[2:]), "the unattacked part of the batch must be unchanged"
    return f"2 of 4 images attacked, max pixel change {float(diff[:2].max()) * 255:.2f}/255 (limit 4/255), rest unchanged"


def check_defense_training(ctx):
    summary = run_training(ctx["defense_cfg"], device=ctx["device"])
    row = summary["history"][0]
    assert all(np.isfinite(row[k]) for k in ("train_loss", "val_loss", "val_acc"))
    return f"1 epoch with all defenses (Gaussian, adversarial, AugMix) ran: train loss {row['train_loss']:.4f}, val acc {row['val_acc']:.4f}"


def check_input_size(ctx):
    cfg = ctx["cfg"]
    size = int(cfg["data"]["image_size"])
    assert size == 256, f"image_size is {size}; the project works at the native 256x256 resolution"
    val_set = ctx["val_set"]
    for path, _ in val_set.samples[:20]:
        shape = load_clean_uint8(path).shape
        assert shape[:2] == (size, size), f"{path} is {shape[1]}x{shape[0]}, not {size}x{size}"
    return f"config and the first {min(20, len(val_set.samples))} images are {size}x{size}; no resizing happens"


def check_vit_position_embedding(ctx):
    pos = torch.randn(1, 1 + 14 * 14, 768)
    resized = resize_pos_embedding(pos, 16)
    assert tuple(resized.shape) == (1, 1 + 16 * 16, 768), tuple(resized.shape)
    assert torch.equal(resized[:, :1], pos[:, :1]), "class-token embedding must be kept"
    assert torch.equal(resize_pos_embedding(pos, 14), pos)
    return "ViT position embeddings 14x14 -> 16x16 interpolate correctly (class token kept)"


def check_valid_test_split(ctx):
    split = load_split()
    assert split is not None, "split manifest missing: run python -m src.data.splits"
    total = 0
    for class_name in CLASS_TO_IDX:
        valid, test = split["sets"]["valid"][class_name], split["sets"]["test"][class_name]
        assert not (valid & test), f"{class_name}: valid and test overlap"
        assert abs(len(valid) - len(test)) <= 1, f"{class_name}: unequal halves {len(valid)}/{len(test)}"
        raw = {p.relative_to(DATASET_ROOT / "valid" / class_name).as_posix()
               for p in (DATASET_ROOT / "valid" / class_name).rglob("*")
               if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS}
        assert valid | test == raw, f"{class_name}: valid + test is not the whole raw valid folder"
        total += len(valid) + len(test)
    data_cfg = ctx["cfg"]["data"]
    val_set = build_dataset(DATASET_ROOT, "valid", build_transforms(data_cfg, False))
    test_set = build_dataset(DATASET_ROOT, "test", build_transforms(data_cfg, False))
    assert not ({p for p, _ in val_set.samples} & {p for p, _ in test_set.samples}), "valid and test loaders overlap"
    assert len(val_set) + len(test_set) == total
    return f"valid {len(val_set):,} + test {len(test_set):,} = raw valid {total:,}; no overlap"


def check_augmix(ctx):
    data_cfg = {**ctx["cfg"]["data"], "augmix": {"enabled": True, "severity": 5, "all_ops": False}}
    train_tf, eval_tf = build_transforms(data_cfg, train=True), build_transforms(data_cfg, train=False)
    assert "AugMix" in str(train_tf) and "AugMix" not in str(eval_tf), "AugMix must only be used for training"
    size = int(data_cfg["image_size"])
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))
    torch.manual_seed(0)
    out = train_tf(image)
    assert tuple(out.shape) == (3, size, size)
    plain = build_transforms(ctx["cfg"]["data"], train=False)(image)
    assert float((out - plain).abs().max()) > 0, "AugMix left the image unchanged"
    return "AugMix changes training images, keeps the shape, and is absent from the validation transforms"


def check_sanitization_exclusion(ctx):
    data_cfg = ctx["cfg"]["data"]
    root = resolve_path(data_cfg["train_root"])
    dataset = build_dataset(root, "train", build_transforms(data_cfg, False))
    before = len(dataset)
    drop = {Path(p).relative_to(root).as_posix() for p, _ in dataset.samples[:3]}
    removed = exclude_samples(dataset, root, drop)
    assert removed == 3 and len(dataset) == before - 3 and len(dataset.targets) == len(dataset.samples)
    return "images listed in an exclusion list are removed from the training set (3 of 3)"


def check_models_yaml_consistency(ctx):
    name = ctx["cfg"]["model"]["name"]
    attack_cfg = (load_yaml(MODELS_CONFIG).get("models") or {}).get(name)
    assert attack_cfg is not None, f"models.{name} missing in configs/models.yaml"
    train_cfg = ctx["cfg"]
    pairs = {
        "num_classes": (train_cfg["model"]["num_classes"], attack_cfg.get("num_classes")),
        "head_dropout": (train_cfg["model"].get("head_dropout"), attack_cfg.get("head_dropout")),
        "norm": (train_cfg["data"]["norm"], attack_cfg.get("norm")),
        "image_size": (train_cfg["data"]["image_size"], attack_cfg.get("image_size")),
        "interpolation": (train_cfg["data"]["interpolation"], attack_cfg.get("interpolation")),
    }
    bad = {k: v for k, v in pairs.items() if v[0] != v[1]}
    assert not bad, f"training vs configs/models.yaml differ (training, models.yaml): {bad}"
    return "preprocessing and head settings match configs/models.yaml"


# =========================================================
# RUNNER
# =========================================================

def main():
    parser = argparse.ArgumentParser(description="Verify the training pipeline (smoke test).")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=8, help="Images per class and split for the smoke run.")
    parser.add_argument("--pretrained", action="store_true",
                        help="Use ImageNet weights in the smoke run (downloads them if not cached).")
    args = parser.parse_args()

    cfg = load_yaml(args.config or CONFIGS_DIR / "training" / f"{args.model}.yaml")
    device = select_device()

    with tempfile.TemporaryDirectory(prefix="deepfake_enigma_verify_") as tmp:
        root = Path(tmp)
        ctx = {
            "cfg": cfg,
            "device": device,
            "smoke_cfg": smoke_config(cfg, root, "run_a", args.limit, args.pretrained),
            "repro_cfg": smoke_config(cfg, root, "run_b", args.limit, args.pretrained),
            "defense_cfg": defended(smoke_config(cfg, root, "run_c", args.limit, args.pretrained)),
        }

        checks = [
            ("Dataset loading and class mapping", check_datasets),
            ("Input size (256x256)", check_input_size),
            ("valid/test split", check_valid_test_split),
            ("Image preprocessing", check_preprocessing),
            ("ViT position embeddings", check_vit_position_embedding),
            ("Model initialization, forward and backward", check_model_forward_backward),
            ("Optimizer and scheduler", check_optimizer_scheduler),
            ("Metric calculation", check_metrics),
            ("Smoke training run", check_smoke_training),
            ("Experiment output organization", check_output_layout),
            ("Checkpoint loading (attack pipeline)", check_checkpoint_loading),
            ("Resume and overwrite protection", check_resume),
            ("Reproducibility", check_reproducibility),
            ("Defense: Gaussian augmentation", check_gaussian_augmentation),
            ("Defense: adversarial training batch", check_adversarial_batch),
            ("Defense: AugMix", check_augmix),
            ("Defense: sanitization exclusion list", check_sanitization_exclusion),
            ("Defense: training with all defenses", check_defense_training),
            ("Consistency with configs/models.yaml", check_models_yaml_consistency),
        ]

        failures = 0
        print(f"\nModel: {args.model} | device: {device} | smoke subset: {args.limit} images/class\n")
        for title, fn in checks:
            try:
                message = fn(ctx)
                print(f"[PASS] {title}: {message}")
            except Exception as exc:
                failures += 1
                print(f"[FAIL] {title}: {type(exc).__name__}: {exc}")

    print(f"\nRESULT: {'ALL CHECKS PASSED' if not failures else f'{failures} CHECK(S) FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
