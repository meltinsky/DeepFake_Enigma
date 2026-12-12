"""YAML loading and the model-related command-line/config handling shared by attacks and evaluation."""

from pathlib import Path

import yaml

from src.data.transforms import INTERPOLATIONS, NORM_PRESETS
from src.utils.hardware import add_profile_argument, get_profile, set_profile
from src.utils.io import CLASS_NAMES
from src.utils.paths import CONFIGS_DIR, resolve_path

MODELS_CONFIG = CONFIGS_DIR / "models.yaml"
MODEL_NAMES = ("resnet50", "vit_b_16")

CONFIG_KEYS = (
    "checkpoint", "model_tag", "num_classes", "head_dropout", "class_order",
    "norm", "image_size", "interpolation",
)

MODEL_BUILTIN_DEFAULTS = {
    "num_classes": 2,
    "class_order": list(CLASS_NAMES),
    "norm": "imagenet",
    "image_size": 256,
    "interpolation": "bilinear",
}

# Run-level values; command line > hardware profile > 'defaults' section of the YAML > these.
RUN_BUILTIN_DEFAULTS = {"seed": 42, "batch_size": 32, "num_workers": 4}


def load_yaml(path):
    path = resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def add_model_arguments(parser):
    parser.add_argument("--config", type=Path, default=MODELS_CONFIG,
                        help="YAML file with model settings. Default: configs/models.yaml.")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True,
                        help="Which entry of the config's 'models' section to use.")

    # Everything below overrides the YAML when given.
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--model-tag", default=None)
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
    parser.add_argument("--seed", type=int, default=None)
    add_profile_argument(parser)


def resolve_model_config(args):
    """Fill unset arguments: command line > YAML > built-in defaults."""
    if args.checkpoint is not None and args.model_tag is None:
        raise ValueError(
            "--checkpoint requires --model-tag, so outputs go to their own folders instead of "
            f"replacing those of the configured '{args.model}' model."
        )

    config_path = resolve_path(args.config)

    data = {}
    section = {}
    if config_path.exists():
        data = load_yaml(config_path)
        section = (data.get("models") or {}).get(args.model) or {}
    elif args.checkpoint is None:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    run_defaults = {**RUN_BUILTIN_DEFAULTS, **(data.get("defaults") or {})}
    if getattr(args, "profile", None):
        set_profile(args.profile)
    profile = get_profile()                      # hardware profile beats the YAML defaults, not the command line
    run_defaults["batch_size"] = profile["eval_batch_size"]
    run_defaults["num_workers"] = profile["num_workers"]
    for key, value in run_defaults.items():
        if hasattr(args, key) and getattr(args, key) is None:
            setattr(args, key, value)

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
    args.checkpoint = resolve_path(args.checkpoint)

    if args.norm not in NORM_PRESETS:
        raise ValueError(f"Invalid norm '{args.norm}' ({where}). Use: {list(NORM_PRESETS)}")
    if args.interpolation not in INTERPOLATIONS:
        raise ValueError(f"Invalid interpolation '{args.interpolation}' ({where}).")
    if sorted(args.class_order) != sorted(CLASS_NAMES):
        raise ValueError(f"class_order must contain 'fake' and 'real' once each ({where}).")

    args.num_classes = int(args.num_classes)
    if args.num_classes < 1:
        raise ValueError(f"num_classes must be at least 1 ({where}).")

    if args.head_dropout is not None:
        if args.model != "resnet50":
            raise ValueError(f"head_dropout is only supported for resnet50 ({where}).")
        args.head_dropout = float(args.head_dropout)

    args.image_size = int(args.image_size)
