"""
Generate FGSM adversarial images (untargeted, L-infinity) with a trained model.

    x_adv = clip(x + epsilon * sign(grad_x loss), 0, 1)

Output:
    Data/Adversarial_dat/FGSM/<model_tag>/eps_<k>_255/<split>/<class>/<name>.png
    Data/Adversarial_dat/FGSM/<model_tag>/metadata.csv

Run:
    python -m src.attacks.generate_fgsm --model resnet50 --splits valid
"""

import argparse
import sys

from src.attacks.attack_methods import fgsm_attack
from src.attacks.engine import add_generation_arguments, check_epsilons, run_generation
from src.utils.config import add_model_arguments, load_yaml
from src.utils.io import fmt_255
from src.utils.paths import CONFIGS_DIR


def parse_arguments():
    defaults = load_yaml(CONFIGS_DIR / "attacks.yaml")["fgsm"]
    parser = argparse.ArgumentParser(description="Generate FGSM images.")
    add_model_arguments(parser)
    add_generation_arguments(parser)
    parser.add_argument(
        "--epsilons-255", nargs="+", type=float,
        default=[float(e) for e in defaults["epsilons_255"]],
        help="Epsilons in 1/255 units. Default: configs/attacks.yaml.",
    )
    return parser.parse_args()


def fgsm_fn(model, images, labels, mean, std, params, seed):
    return fgsm_attack(model, images, labels, params["epsilon"], mean, std)


def main():
    args = parse_arguments()

    check_epsilons(args.epsilons_255)

    param_sets = [
        {
            "folder": f"eps_{fmt_255(e)}_255",
            "epsilon": e / 255.0,
            "epsilon_255": e,
            "iterations": "",
            "step_size": "",
            "random_start": "",
        }
        for e in args.epsilons_255
    ]

    errors = run_generation("FGSM", args, param_sets, fgsm_fn)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()