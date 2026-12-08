"""
Generate MI-FGSM adversarial images (untargeted, L-infinity) with a trained model.

Momentum Iterative FGSM: BIM with a momentum term (decay mu) on the normalized gradient.

Output:
    Data/Adversarial_dat/MI_FGSM/<model_tag>/eps_<e>_255_iter_<k>_step_<s>_255_mu_<mu>/<split>/<class>/<name>.png
    Data/Adversarial_dat/MI_FGSM/<model_tag>/metadata.csv

Run:
    python -m src.attacks.generate_mi_fgsm --model resnet50 --splits valid
"""

import argparse
import sys

from src.attacks.attack_methods import mifgsm_attack
from src.attacks.engine import add_generation_arguments, iterative_param_sets, run_generation
from src.utils.config import add_model_arguments, load_yaml
from src.utils.io import fmt_255
from src.utils.paths import CONFIGS_DIR

DEFAULTS = load_yaml(CONFIGS_DIR / "attacks.yaml")["mi_fgsm"]


def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate MI-FGSM images.")
    add_model_arguments(parser)
    add_generation_arguments(parser)
    parser.add_argument(
        "--epsilons-255", nargs="+", type=float,
        default=[float(e) for e in DEFAULTS["epsilons_255"]],
        help="Epsilons in 1/255 units. Default: configs/attacks.yaml.",
    )
    parser.add_argument(
        "--iterations", nargs="+", type=int, default=list(DEFAULTS["iterations"]),
        help="Numbers of iterations. Default: configs/attacks.yaml.",
    )
    parser.add_argument(
        "--step-size-255", type=float, default=float(DEFAULTS["step_size_255"]),
        help="Step size in 1/255 units. Default: configs/attacks.yaml.",
    )
    parser.add_argument(
        "--decay", type=float, default=float(DEFAULTS["decay"]),
        help="Momentum factor mu. Default: configs/attacks.yaml.",
    )
    return parser.parse_args()


def mifgsm_fn(model, images, labels, mean, std, params, seed):
    return mifgsm_attack(
        model, images, labels,
        epsilon=params["epsilon"],
        step_size=params["step_size"],
        iterations=params["iterations"],
        decay=params["decay"],
        mean=mean, std=std,
    )


def main():
    args = parse_arguments()
    if args.decay < 0:
        raise ValueError("Decay must be non-negative.")

    param_sets = iterative_param_sets(
        args.epsilons_255, args.iterations, args.step_size_255, random_start=False,
        folder_suffix=f"_mu_{fmt_255(args.decay).replace('.', 'p')}", decay=args.decay,
    )
    errors = run_generation("MI_FGSM", args, param_sets, mifgsm_fn)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
