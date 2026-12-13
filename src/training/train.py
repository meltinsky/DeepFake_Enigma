"""
Train a model on RVF10K.

Run:
    python -m src.training.train --model resnet50
    python -m src.training.train --model vit_b_16
    python -m src.training.train --model resnet50 --resume
    python -m src.training.train --model resnet50 --run-name resnet50_backdoor_5 --train-root Data/Poisoned_dat/Backdoor/rate_5 --horizontal-flip 0 --color-jitter 0
    python -m src.training.train --model resnet50 --run-name resnet50_gaussaug --gaussian-augmentation
    python -m src.training.train --model resnet50 --run-name resnet50_advtrain --adversarial-training
    python -m src.training.train --model resnet50 --run-name resnet50_augmix --augmix
    python -m src.training.train --model resnet50 --run-name resnet50_sanitized_backdoor_5 --train-root Data/Poisoned_dat/Backdoor/rate_5 --exclude-list Data/Sanitized_dat/Backdoor/rate_5/suspects.csv --horizontal-flip 0 --color-jitter 0

Defaults come from configs/training/<model>.yaml; command-line flags override them. The hardware profile
(configs/hardware.yaml, detected automatically or --profile) sets batch size, workers and mixed precision unless
you pass them explicitly; with a larger batch the learning rate is scaled by sqrt(batch / reference batch).
--run-name writes checkpoints to Models/<name> and results to results/training/<name>.

Training runs until the validation metrics plateau (lenient: see train.early_stopping) or until
train.time_limit_hours of total training time, whichever comes first, and always stops at the last saved
checkpoint. To continue a run that stopped (time limit, plateau or crash):
    python -m src.training.train --model resnet50 --run-name X --resume --time-limit-hours 2
"""

import argparse
import math
from pathlib import Path

from src.training.trainer import run_training
from src.utils.config import MODEL_NAMES, load_yaml
from src.utils.hardware import add_profile_argument, describe, get_profile, select_device, set_profile
from src.utils.paths import CONFIGS_DIR, MODELS_DIR, RESULTS_DIR


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train a deepfake detector.")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--config", type=Path, default=None,
                        help="Default: configs/training/<model>.yaml.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from <model_dir>/last.pth.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing checkpoints in the model directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Maximum number of epochs (default: train.epochs).")
    parser.add_argument("--time-limit-hours", type=float, default=None,
                        help="Stop at the last checkpoint once the model has trained this long IN TOTAL (summed over "
                             "resumed sessions). 0 = no limit. Default: train.time_limit_hours.")
    parser.add_argument("--patience", type=int, default=None,
                        help="Plateau patience in epochs (default: train.early_stopping.patience).")
    parser.add_argument("--no-early-stopping", action="store_true", help="Never stop on a plateau.")
    add_profile_argument(parser)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Start from random weights (no ImageNet download).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Use only the first N images per class and split (smoke tests).")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="Override output.model_dir (best.pth, last.pth, config.yaml).")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Override output.results_dir (experiment_NNN folders).")
    parser.add_argument("--run-name", default=None,
                        help="Shortcut: model dir Models/<name>, results dir results/training/<name>.")
    parser.add_argument("--train-root", type=Path, default=None,
                        help="Folder containing train/{fake,real} to train on (e.g. a poisoned dataset). "
                             "Validation always uses the clean raw valid split.")
    parser.add_argument("--horizontal-flip", type=float, default=None,
                        help="Override data.horizontal_flip. Use 0 for backdoor runs: a flip moves the fixed trigger.")
    parser.add_argument("--color-jitter", type=float, default=None,
                        help="Override data.color_jitter. Use 0 for backdoor runs: jitter alters the trigger colour.")
    parser.add_argument("--gaussian-augmentation", action="store_true",
                        help="Defense: enable Gaussian noise augmentation (settings in defense.* of the config).")
    parser.add_argument("--adversarial-training", action="store_true",
                        help="Defense: enable adversarial training (settings in defense.* of the config).")
    parser.add_argument("--augmix", action="store_true",
                        help="Defense: enable AugMix augmentation (settings in defense.augmix of the config).")
    parser.add_argument("--exclude-list", type=Path, default=None,
                        help="Defense: data sanitization. suspects.csv written by src.defenses.sanitize; the images it "
                             "flags are removed from the training set (use together with --train-root).")
    return parser.parse_args()


def apply_overrides(cfg, args):
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.time_limit_hours is not None:
        cfg["train"]["time_limit_hours"] = args.time_limit_hours
    if args.patience is not None:
        cfg["train"].setdefault("early_stopping", {})["patience"] = args.patience
    if args.no_early_stopping:
        cfg["train"].setdefault("early_stopping", {})["patience"] = None
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.limit is not None:
        cfg["data"]["limit_per_class"] = args.limit
    if args.horizontal_flip is not None:
        cfg["data"]["horizontal_flip"] = args.horizontal_flip
    if args.color_jitter is not None:
        cfg["data"]["color_jitter"] = args.color_jitter
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    if args.model_dir is not None:
        cfg["output"]["model_dir"] = str(args.model_dir)
    if args.results_dir is not None:
        cfg["output"]["results_dir"] = str(args.results_dir)
    if args.train_root is not None:
        cfg["data"]["train_root"] = str(args.train_root)
    defense = cfg.setdefault("defense", {})
    if args.gaussian_augmentation:
        defense.setdefault("gaussian_augmentation", {})["enabled"] = True
    if args.adversarial_training:
        defense.setdefault("adversarial_training", {})["enabled"] = True
    if args.augmix:
        defense.setdefault("augmix", {})["enabled"] = True
    if args.exclude_list is not None:
        cfg["data"]["exclude_list"] = str(args.exclude_list)
    adversarial = defense.get("adversarial_training") or {}
    if adversarial.get("enabled") and adversarial.get("time_limit_hours") is not None and args.time_limit_hours is None:
        cfg["train"]["time_limit_hours"] = adversarial["time_limit_hours"]     # adversarial epochs are much slower
    if args.run_name is not None:
        cfg["output"]["model_dir"] = str(MODELS_DIR / args.run_name)
        cfg["output"]["results_dir"] = str(RESULTS_DIR / "training" / args.run_name)
    return cfg


def apply_profile(cfg, args):
    """Batch size, workers and mixed precision from the hardware profile (explicit flags win)."""
    profile = get_profile()
    name = cfg["model"]["name"]
    adversarial = bool(((cfg.get("defense") or {}).get("adversarial_training") or {}).get("enabled"))
    table = profile["adversarial_training_batch_size" if adversarial else "train_batch_size"]

    reference = int(cfg["data"]["batch_size"])
    if args.batch_size is None and name in table:
        batch = int(table[name])
        cfg["data"]["batch_size"] = batch
        if profile.get("lr_scaling") == "sqrt" and batch != reference:
            cfg["train"]["lr"] = float(cfg["train"]["lr"]) * math.sqrt(batch / reference)
            cfg["train"]["lr_reference_batch"] = reference
    if args.num_workers is None:
        cfg["data"]["num_workers"] = int(profile["num_workers"])
    cfg["train"]["amp"] = bool(profile["amp"])
    cfg["train"]["amp_dtype"] = profile["amp_dtype"]
    cfg["train"]["cudnn_benchmark"] = bool(profile.get("cudnn_benchmark"))
    cfg["train"]["channels_last"] = bool(profile.get("channels_last"))
    cfg["hardware_profile"] = profile["name"]
    return cfg


def main():
    args = parse_arguments()
    config_path = args.config or CONFIGS_DIR / "training" / f"{args.model}.yaml"
    cfg = load_yaml(config_path)

    if cfg["model"]["name"] != args.model:
        raise ValueError(
            f"{config_path} is configured for '{cfg['model']['name']}', not '{args.model}'."
        )

    cfg = apply_overrides(cfg, args)
    set_profile(args.profile)
    cfg = apply_profile(cfg, args)
    print(f"Hardware: {describe(select_device())}")
    summary = run_training(cfg, resume=args.resume, overwrite=args.overwrite)

    print("\n" + "=" * 70)
    print(f"Best epoch: {summary['best_epoch']} | best val acc: {summary['best_val_acc']:.4f} | "
          f"stopped: {summary['stop_reason']} | training time: {summary['training_seconds'] / 60:.1f} min")
    print(f"Checkpoints: {summary['model_dir']}")
    print(f"Results:     {summary['experiment_dir']}")


if __name__ == "__main__":
    main()
