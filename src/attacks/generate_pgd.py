"""
Generate PGD adversarial images (untargeted, L-infinity) with a trained model.

Settings are the grid epsilon x iterations, with a fixed step size and an
optional random start inside the epsilon ball.

Output:
    Data/Adversarial_dat/PGD/<model_tag>/eps_<e>_255_iter_<k>_step_<s>_255/<split>/<class>/<name>.png
    Data/Adversarial_dat/PGD/<model_tag>/metadata.csv

Run:
    python -m src.attacks.generate_pgd --model resnet50 --splits valid
"""

import argparse
import sys

from src.attacks.attack_methods import pgd_attack
from src.attacks.engine import add_generation_arguments, iterative_param_sets, run_generation
from src.utils.config import add_model_arguments, load_yaml
from src.utils.paths import CONFIGS_DIR

DEFAULTS = load_yaml(CONFIGS_DIR / "attacks.yaml")["pgd"]


def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate PGD images.")
    add_model_arguments(parser)
    add_generation_arguments(parser)
    parser.add_argument(
        "--epsilons-255", nargs="+", type=float,
        default=[float(e) for e in DEFAULTS["epsilons_255"]],
        help="Epsilons in 1/255 units. Default: configs/attacks.yaml.",
    )
    parser.add_argument(
        "--iterations", nargs="+", type=int, default=list(DEFAULTS["iterations"]),
        help="Numbers of PGD iterations. Default: configs/attacks.yaml.",
    )
    parser.add_argument(
        "--step-size-255", type=float, default=float(DEFAULTS["step_size_255"]),
        help="Step size in 1/255 units. Default: configs/attacks.yaml.",
    )
    parser.add_argument(
        "--no-random-start", action="store_true",
        help="Disable random initialization inside the epsilon ball.",
    )
    return parser.parse_args()


def pgd_fn(model, images, labels, mean, std, params, seed):
    return pgd_attack(
        model, images, labels,
        epsilon=params["epsilon"],
        step_size=params["step_size"],
        iterations=params["iterations"],
        mean=mean, std=std,
        random_start=params["random_start"],
        seed=seed,
    )


def main():
    args = parse_arguments()

    random_start = DEFAULTS["random_start"] and not args.no_random_start
    param_sets = iterative_param_sets(
        args.epsilons_255, args.iterations, args.step_size_255, random_start,
        folder_suffix="" if random_start else "_norand",
    )

    errors = run_generation("PGD", args, param_sets, pgd_fn)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()