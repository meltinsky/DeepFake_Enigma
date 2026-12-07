"""
Generate PGD adversarial images (untargeted, L-infinity) with a trained model.

Settings are the grid epsilon x iterations, with a fixed step size and an
optional random start inside the epsilon ball.

Output:
    Data/Adversarial_dat/PGD/<model_tag>/eps_<e>_255_iter_<k>_step_<s>_255/<split>/<class>/<name>.png
    Data/Adversarial_dat/PGD/<model_tag>/metadata.csv
"""

import argparse
import sys

import attack_common as ac
from attack_config import (
    PGD_EPSILONS,
    PGD_ITERATIONS,
    PGD_RANDOM_START,
    PGD_STEP_SIZE,
)
from attack_methods import pgd_attack


def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate PGD images.")
    ac.add_model_arguments(parser)
    ac.add_generation_arguments(parser)
    parser.add_argument(
        "--epsilons-255", nargs="+", type=float,
        default=[round(e * 255, 6) for e in PGD_EPSILONS],
        help="Epsilons in 1/255 units. Default: 2 4 8.",
    )
    parser.add_argument(
        "--iterations", nargs="+", type=int, default=list(PGD_ITERATIONS),
        help="Numbers of PGD iterations. Default: 10 20.",
    )
    parser.add_argument(
        "--step-size-255", type=float, default=round(PGD_STEP_SIZE * 255, 6),
        help="Step size in 1/255 units. Default: 1.",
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

    if any(e <= 0 for e in args.epsilons_255):
        raise ValueError("Epsilons must be positive.")
    if any(k < 1 for k in args.iterations):
        raise ValueError("Iterations must be at least 1.")
    if args.step_size_255 <= 0:
        raise ValueError("Step size must be positive.")

    random_start = PGD_RANDOM_START and not args.no_random_start
    step_255 = args.step_size_255

    param_sets = []
    for e in args.epsilons_255:
        for k in args.iterations:
            param_sets.append({
                "folder": (
                    f"eps_{ac.fmt_255(e)}_255_iter_{k}_step_{ac.fmt_255(step_255)}_255"
                    + ("" if random_start else "_norand")
                ),
                "epsilon": e / 255.0,
                "epsilon_255": e,
                "iterations": k,
                "step_size": step_255 / 255.0,
                "random_start": random_start,
            })

    errors = ac.run_generation("PGD", args, param_sets, pgd_fn)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()