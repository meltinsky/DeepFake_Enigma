
import torch
import torch.nn as nn

from attack_methods import (
    gaussian_noise,
    fgsm_attack,
    pgd_attack,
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
    # GAUSSIAN NOISE
    # -----------------------------------------------------

    noisy = gaussian_noise(
        images,
        sigma=4 / 255,
        seed=42
    )

    print("\nGAUSSIAN NOISE")
    print(f"Output shape: {tuple(noisy.shape)}")
    print(f"Pixel range: {noisy.min().item():.4f} - {noisy.max().item():.4f}")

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

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
