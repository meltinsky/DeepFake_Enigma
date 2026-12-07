"""
Generate FGSM adversarial images (untargeted, L-infinity) with a trained model.

    x_adv = clip(x + epsilon * sign(grad_x loss), 0, 1)

Output:
    Data/Adversarial_dat/FGSM/<model_tag>/eps_<k>_255/<split>/<class>/<name>.png
    Data/Adversarial_dat/FGSM/<model_tag>/metadata.csv
"""

import argparse
import sys

import attack_common as ac
from attack_config import FGSM_EPSILONS
from attack_methods import fgsm_attack


def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate FGSM images.")
    ac.add_model_arguments(parser)
    ac.add_generation_arguments(parser)
    parser.add_argument(
        "--epsilons-255", nargs="+", type=float,
        default=[round(e * 255, 6) for e in FGSM_EPSILONS],
        help="Epsilons in 1/255 units. Default: 1 2 4 8.",
    )
    return parser.parse_args()


def fgsm_fn(model, images, labels, mean, std, params, seed):
    return fgsm_attack(model, images, labels, params["epsilon"], mean, std)


def main():
    args = parse_arguments()

    if any(e <= 0 for e in args.epsilons_255):
        raise ValueError("Epsilons must be positive.")

    param_sets = [
        {
            "folder": f"eps_{ac.fmt_255(e)}_255",
            "epsilon": e / 255.0,
            "epsilon_255": e,
            "iterations": "",
            "step_size": "",
            "random_start": "",
        }
        for e in args.epsilons_255
    ]

    errors = ac.run_generation("FGSM", args, param_sets, fgsm_fn)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()