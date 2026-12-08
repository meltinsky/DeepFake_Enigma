"""
Sanity tests for the tensor attack methods.

Run:
    python -m tests.test_attack_methods
"""

import torch
import torch.nn as nn

from src.attacks.attack_methods import (
    fgsm_attack,
    pgd_attack,
    bim_attack,
    mifgsm_attack,
)


class DummyClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.network(x)


def main():
    print("=" * 60)
    print("ATTACK METHODS TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    torch.manual_seed(42)

    model = DummyClassifier().to(device)

    # Simulated RGB images and binary labels.
    images = torch.rand(4, 3, 32, 32, device=device)
    labels = torch.tensor(
        [0, 1, 0, 1],
        dtype=torch.long,
        device=device
    )

    # -----------------------------------------------------
    # FGSM
    # -----------------------------------------------------

    epsilon = 4 / 255

    fgsm_images = fgsm_attack(
        model=model,
        images=images,
        labels=labels,
        epsilon=epsilon
    )

    fgsm_difference = (fgsm_images - images).abs().max().item()

    print("\nFGSM")
    print(f"Output shape: {tuple(fgsm_images.shape)}")
    print(f"Maximum perturbation: {fgsm_difference:.6f}")
    print(f"Epsilon limit: {epsilon:.6f}")

    assert fgsm_difference <= epsilon + 1e-6
    assert fgsm_images.min() >= 0
    assert fgsm_images.max() <= 1

    # -----------------------------------------------------
    # PGD
    # -----------------------------------------------------

    pgd_images = pgd_attack(
        model=model,
        images=images,
        labels=labels,
        epsilon=4 / 255,
        step_size=1 / 255,
        iterations=10,
        random_start=True,
        seed=42
    )

    pgd_difference = (pgd_images - images).abs().max().item()

    print("\nPGD")
    print(f"Output shape: {tuple(pgd_images.shape)}")
    print(f"Maximum perturbation: {pgd_difference:.6f}")

    assert pgd_difference <= epsilon + 1e-6
    assert pgd_images.min() >= 0
    assert pgd_images.max() <= 1

    # -----------------------------------------------------
    # BIM
    # -----------------------------------------------------

    bim_images = bim_attack(
        model=model,
        images=images,
        labels=labels,
        epsilon=epsilon,
        step_size=1 / 255,
        iterations=10
    )

    bim_difference = (bim_images - images).abs().max().item()

    print("\nBIM")
    print(f"Maximum perturbation: {bim_difference:.6f}")

    assert 0 < bim_difference <= epsilon + 1e-6
    assert bim_images.min() >= 0
    assert bim_images.max() <= 1

    # Deterministic: no random start.
    bim_again = bim_attack(model, images, labels, epsilon, 1 / 255, 10)
    assert torch.equal(bim_images, bim_again)

    # -----------------------------------------------------
    # MI-FGSM
    # -----------------------------------------------------

    mi_images = mifgsm_attack(
        model=model,
        images=images,
        labels=labels,
        epsilon=epsilon,
        step_size=1 / 255,
        iterations=10,
        decay=1.0
    )

    mi_difference = (mi_images - images).abs().max().item()

    print("\nMI-FGSM")
    print(f"Maximum perturbation: {mi_difference:.6f}")

    assert 0 < mi_difference <= epsilon + 1e-6
    assert mi_images.min() >= 0
    assert mi_images.max() <= 1

    # With decay 0 the momentum disappears and MI-FGSM must equal BIM (same step, same sign).
    mi_no_momentum = mifgsm_attack(model, images, labels, epsilon, 1 / 255, 10, decay=0.0)
    assert torch.equal(mi_no_momentum, bim_images)

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


def test_attack_methods():
    """Entry point for pytest; the same checks run with python -m tests.test_attack_methods."""
    main()


if __name__ == "__main__":
    main()
