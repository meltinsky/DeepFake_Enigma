"""
Defense: adversarial training.

During training, part of every batch is replaced by adversarial examples computed against the CURRENT
model (FGSM or PGD, L-infinity, in [0, 1] pixel space). Only training batches are attacked; validation
always uses clean images. The attack functions are the same ones used to generate the adversarial datasets.

Cost: PGD with k iterations makes a training step about (1 + k * adv_ratio) times slower.
"""

import torch

from src.attacks.attack_methods import fgsm_attack, pgd_attack
from src.models.factory import SingleLogitAdapter


def build_adversarial_batch_fn(model, adv_cfg, mean, std, num_classes):
    """
    Returns fn(images, labels) -> images, where images are the normalized training batch from the
    DataLoader. The first round(adv_ratio * batch) images are replaced by adversarial versions.

    adv_cfg keys: attack (fgsm | pgd), epsilon_255, step_size_255, iterations, adv_ratio.
    """
    attack = str(adv_cfg.get("attack", "pgd")).lower()
    if attack not in ("fgsm", "pgd"):
        raise ValueError(f"Unknown adversarial-training attack '{attack}'. Use: fgsm | pgd.")

    epsilon = float(adv_cfg["epsilon_255"]) / 255.0
    step_size = float(adv_cfg.get("step_size_255", 1)) / 255.0
    iterations = int(adv_cfg.get("iterations", 5))
    ratio = float(adv_cfg.get("adv_ratio", 0.5))
    if not 0.0 < ratio <= 1.0:
        raise ValueError("adv_ratio must be in (0, 1].")

    # The attacks expect [B, >=2] logits; a single-logit model is wrapped as [0, z].
    attacked_model = SingleLogitAdapter(model) if num_classes == 1 else model

    def fn(images, labels):
        k = int(round(ratio * images.size(0)))
        if k == 0:
            return images

        mean_t = torch.tensor(mean, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
        std_t = torch.tensor(std, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)

        clean01 = (images[:k] * std_t + mean_t).clamp(0.0, 1.0)
        targets = labels[:k].long()

        if attack == "fgsm":
            adv01 = fgsm_attack(attacked_model, clean01, targets, epsilon, mean, std)
        else:
            adv01 = pgd_attack(attacked_model, clean01, targets, epsilon, step_size, iterations,
                               mean, std, random_start=True)

        adv = (adv01 - mean_t) / std_t
        return torch.cat([adv, images[k:]], dim=0)

    return fn
