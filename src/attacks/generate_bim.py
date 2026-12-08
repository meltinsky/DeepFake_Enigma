"""
Generate BIM adversarial images (untargeted, L-infinity) with a trained model.

Basic Iterative Method: iterative FGSM with a fixed step and no random start.

Output:
    Data/Adversarial_dat/BIM/<model_tag>/eps_<e>_255_iter_<k>_step_<s>_255/<split>/<class>/<name>.png
    Data/Adversarial_dat/BIM/<model_tag>/metadata.csv

Run:
    python -m src.attacks.generate_bim --model resnet50 --splits valid
"""

import argparse
import sys

from src.attacks.attack_methods import bim_attack
from src.attacks.engine import add_generation_arguments, iterative_param_sets, run_generation
from src.utils.config import add_model_arguments, load_yaml
from src.utils.paths import CONFIGS_DIR

DEFAULTS = load_yaml(CONFIGS_DIR / "attacks.yaml")["bim"]


def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate BIM images.")
    add_model_arguments(parser)
    add_generation_arguments(parser)
    parser.add_argument(
        "--epsilons-255", nargs="+", type=float,
        default=[float(e) for e in DEFAULTS["epsilons_255"]],
        help="Epsilons in 1/255 units. Default: configs/attacks.yaml.",
    )
    parser.add_argument(
        "--iterations", nargs="+", type=int, default=list(DEFAULTS["iterations"]),
        help="Numbers of BIM iterations. Default: configs/attacks.yaml.",
    )
    parser.add_argument(
        "--step-size-255", type=float, default=float(DEFAULTS["step_size_255"]),
        help="Step size in 1/255 units. Default: configs/attacks.yaml.",
    )
    return parser.parse_args()


def bim_fn(model, images, labels, mean, std, params, seed):
    return bim_attack(
        model, images, labels,
        epsilon=params["epsilon"],
        step_size=params["step_size"],
        iterations=params["iterations"],
        mean=mean, std=std,
    )


def main():
    args = parse_arguments()
    param_sets = iterative_param_sets(
        args.epsilons_255, args.iterations, args.step_size_255, random_start=False
    )
    errors = run_generation("BIM", args, param_sets, bim_fn)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
