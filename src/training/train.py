"""
Train a model on RVF10K.

Run:
    python -m src.training.train --model resnet50
    python -m src.training.train --model vit_b_16
    python -m src.training.train --model resnet50 --resume
    python -m src.training.train --model resnet50 --run-name resnet50_backdoor_5 --train-root Data/Poisoned_dat/Backdoor/rate_5 --horizontal-flip 0 --color-jitter 0
    python -m src.training.train --model resnet50 --run-name resnet50_gaussaug --gaussian-augmentation
    python -m src.training.train --model resnet50 --run-name resnet50_advtrain --adversarial-training

Defaults come from configs/training/<model>.yaml; command-line flags override them.
--run-name writes checkpoints to Models/<name> and results to results/training/<name>.
"""

import argparse
from pathlib import Path

from src.training.trainer import run_training
from src.utils.config import MODEL_NAMES, load_yaml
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
    parser.add_argument("--epochs", type=int, default=None)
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
    return parser.parse_args()


def apply_overrides(cfg, args):
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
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
    if args.run_name is not None:
        cfg["output"]["model_dir"] = str(MODELS_DIR / args.run_name)
        cfg["output"]["results_dir"] = str(RESULTS_DIR / "training" / args.run_name)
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
    summary = run_training(cfg, resume=args.resume, overwrite=args.overwrite)

    print("\n" + "=" * 70)
    print(f"Best epoch: {summary['best_epoch']} | best val acc: {summary['best_val_acc']:.4f}")
    print(f"Checkpoints: {summary['model_dir']}")
    print(f"Results:     {summary['experiment_dir']}")


if __name__ == "__main__":
    main()
