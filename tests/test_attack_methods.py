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
from src.attacks.blackbox import (
    BudgetExhausted,
    LabelOracle,
    ScoreOracle,
    boundary_attack,
    finite_difference_attack,
    nes_attack,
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

    blackbox_checks(model, device)

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


def blackbox_checks(model, device):
    """Query accounting, oracle access, perturbation bounds and reproducibility of the black-box attacks."""
    print("\nBLACK-BOX ATTACKS")
    model.eval()
    served = {"images": 0}

    def probability_fn(x):
        served["images"] += x.shape[0]
        return torch.softmax(model(x), dim=1)

    torch.manual_seed(7)
    images = torch.round(torch.rand(6, 3, 32, 32, device=device) * 255) / 255      # on the 8-bit grid
    with torch.no_grad():
        predictions = model(images).argmax(dim=1)
    epsilon, budget = 8 / 255, 300

    # Oracle access: scores for the score-based oracle, labels only for the label oracle, strict budget.
    score_oracle = ScoreOracle(probability_fn, 3)
    assert score_oracle.scores(images[:2]).shape == (2, 2)
    try:
        score_oracle.scores(images[:2])
        raise AssertionError("the oracle answered beyond its budget")
    except BudgetExhausted:
        pass
    assert score_oracle.queries == 2
    label_out = LabelOracle(probability_fn, 10).labels(images[:4])
    assert label_out.shape == (4,) and label_out.dtype == torch.long

    def run(name, index, seed=0):
        image, label = images[index], int(predictions[index])
        before = served["images"]
        if name == "fd":
            oracle = ScoreOracle(probability_fn, budget, 16)
            result = finite_difference_attack(oracle, image, label, epsilon, seed, attack_resolution=4, block_size=8)
        elif name == "nes":
            oracle = ScoreOracle(probability_fn, budget, 16)
            result = nes_attack(oracle, image, label, epsilon, seed, population=4, noise_resolution=8,
                                step=2 / 255)
        else:
            oracle = LabelOracle(probability_fn, budget, 16)
            pool = [images[j] for j in range(len(images)) if int(predictions[j]) != label]
            result = boundary_attack(oracle, image, label, pool, seed, init_tries=10)
        assert result["queries"] == oracle.queries == served["images"] - before, "query count differs from the images served"
        assert oracle.queries <= budget
        adv = result["adv"]
        assert adv.shape == image.shape and adv.min() >= 0 and adv.max() <= 1
        assert (adv * 255 - torch.round(adv * 255)).abs().max() < 1e-4, "adversarial image is not on the 8-bit grid"
        if name != "boundary":
            assert (adv - image).abs().max() <= epsilon + 1e-6, "perturbation exceeds epsilon"
        if result["success"]:
            with torch.no_grad():
                assert int(model(adv.unsqueeze(0)).argmax(dim=1)) != label, "reported success but still classified correctly"
        return result

    for name in ("fd", "nes", "boundary"):
        results = [run(name, i) for i in range(len(images))]
        again = run(name, 0)
        assert torch.equal(results[0]["adv"], again["adv"]) and results[0]["queries"] == again["queries"], \
            f"{name} is not reproducible for a fixed seed"
        print(f"{name:<9} success {sum(r['success'] for r in results)}/{len(results)} | "
              f"mean queries {sum(r['queries'] for r in results) / len(results):.0f} (budget {budget})")

    # The boundary attack should end closer to the original than the image it started from.
    image, label = images[0], int(predictions[0])
    pool = [images[j] for j in range(len(images)) if int(predictions[j]) != label]
    if pool:
        loose = boundary_attack(LabelOracle(probability_fn, 25), image, label, pool, 0, init_tries=10)
        tight = boundary_attack(LabelOracle(probability_fn, 400), image, label, pool, 0, init_tries=10)
        if loose["success"] and tight["success"]:
            assert (tight["adv"] - image).norm() <= (loose["adv"] - image).norm() + 1e-6, \
                "more queries must not give a larger perturbation"


def test_attack_methods():
    """Entry point for pytest; the same checks run with python -m tests.test_attack_methods."""
    main()


if __name__ == "__main__":
    main()
