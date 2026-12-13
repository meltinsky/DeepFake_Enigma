"""
Defense: adversarial training.

During training, part of every batch is replaced by adversarial examples computed against the CURRENT
model (FGSM or PGD, L-infinity, in [0, 1] pixel space). Nothing is saved to disk: the adversarial images are computed
in memory for every training batch and discarded after the step. Validation uses clean images (and, with
robust_validation, PGD examples of the validation images computed on the fly). The attack functions are the same ones
used to generate the adversarial datasets.

Optional improvements (all keys of defense.adversarial_training, all optional, so older configs keep working):
  init_from           baseline checkpoint to fine-tune from (instead of ImageNet weights) and lr_factor (lr multiplier)
  epsilon_ramp        curriculum over a list of epsilon levels (levels_255, e.g. [0.25, 0.5, 1, 2, 4, 8]: small first,
                      then increasingly larger steps; without it start_255 + step_255 steps are used). The next level
                      starts only once the accuracy on the adversarially attacked validation images (at the current
                      epsilon) has reached advance_val_adv_acc at least once (a number, or {start, end}: the target
                      decreases from `start` at the first level to `end` at the last one); optionally
                      max_epochs_per_level forces
                      the step); the last level is epsilon_255; the PGD step scales with epsilon
  robust_validation   also validate on PGD examples (val_iterations, val_step_255, val_stride, val_attack_batch; epsilon =
                      the current training epsilon unless val_epsilon_255 is set) and select best.pth by the mean of
                      clean and adversarial validation accuracy among the epochs of the current epsilon level
  time_limit_hours    training time limit used instead of train.time_limit_hours (unless --time-limit-hours is given);
                      with adversarial training no epoch is started that would not fit in the limit

Cost: PGD with k iterations makes a training step about (1 + k * adv_ratio) times slower.
"""

import torch

from src.attacks.attack_methods import fgsm_attack, pgd_attack
from src.models.factory import SingleLogitAdapter


def ramp_levels(adv_cfg):
    """Epsilon levels (1/255 units, ascending, the last one is epsilon_255) of the curriculum; [epsilon_255] if off."""
    final = float(adv_cfg["epsilon_255"])
    ramp = adv_cfg.get("epsilon_ramp") or {}
    if not ramp.get("enabled"):
        return [final]
    if ramp.get("levels_255"):
        levels = {float(v) for v in ramp["levels_255"] if 0 < float(v) < final}
    else:
        start, step = float(ramp.get("start_255", 1)), float(ramp.get("step_255", 1))
        levels, value = set(), start
        while 0 < value < final:
            levels.add(value)
            value += step
    return sorted(levels) + [final]


def initial_epsilon(adv_cfg):
    """Training epsilon (1/255 units) of the first epoch: the first level with a curriculum, epsilon_255 without."""
    return ramp_levels(adv_cfg)[0]


def advance_threshold(adv_cfg, epsilon):
    """
    Adversarial validation accuracy that must be reached at `epsilon` to move on to the next level.
    advance_val_adv_acc is a number (same target for every level) or {start, end}: the target of the first level is
    `start` and it decreases linearly to `end` at the last level that has a target (easier levels, higher target).
    """
    ramp = adv_cfg.get("epsilon_ramp") or {}
    value = ramp.get("advance_val_adv_acc", ramp.get("advance_adv_acc", 0.8))
    if not isinstance(value, dict):
        return float(value)
    start, end = float(value.get("start", 0.9)), float(value.get("end", 0.8))
    levels = ramp_levels(adv_cfg)
    last = len(levels) - 2                      # index of the last level that has a target
    if last <= 0:
        return start
    index = min(range(len(levels)), key=lambda i: abs(levels[i] - epsilon))
    return start + (end - start) * min(index, last) / last


def advance_epsilon(adv_cfg, epsilon, epochs_at_level, metric):
    """
    Called at the end of every epoch. epochs_at_level = epochs already trained at `epsilon` before this one;
    metric = accuracy on the adversarially attacked validation images at `epsilon` of this epoch (the training
    adversarial accuracy when there is no adversarial validation).
    Returns (epsilon, epochs_at_level, reason) for the next epoch; reason is None (stay), 'learned' or 'max_epochs'.
    The epsilon only moves to the next level once metric has reached advance_threshold (once is enough);
    max_epochs_per_level (default none) optionally forces the step after that many epochs.
    """
    ramp = adv_cfg.get("epsilon_ramp") or {}
    epochs_at_level += 1
    upper = [level for level in ramp_levels(adv_cfg) if level > epsilon + 1e-9]
    if not ramp.get("enabled") or not upper:
        return epsilon, epochs_at_level, None

    threshold = advance_threshold(adv_cfg, epsilon)
    max_epochs = ramp.get("max_epochs_per_level")

    if metric is not None and metric >= threshold:
        return upper[0], 0, "learned"
    if max_epochs and epochs_at_level >= int(max_epochs):
        return upper[0], 0, "max_epochs"
    return epsilon, epochs_at_level, None


def build_adversarial_batch_fn(model, adv_cfg, mean, std, num_classes):
    """
    Returns fn(images, labels) -> images, where images are the normalized training batch from the
    DataLoader. The first round(adv_ratio * batch) images are replaced by adversarial versions.
    fn.set_epsilon(eps_255) changes the epsilon (epsilon ramp); the PGD step keeps its configured ratio to epsilon.

    adv_cfg keys: attack (fgsm | pgd), epsilon_255, step_size_255, iterations, adv_ratio.
    """
    attack = str(adv_cfg.get("attack", "pgd")).lower()
    if attack not in ("fgsm", "pgd"):
        raise ValueError(f"Unknown adversarial-training attack '{attack}'. Use: fgsm | pgd.")

    epsilon_255 = float(adv_cfg["epsilon_255"])
    step_ratio = float(adv_cfg.get("step_size_255", 1)) / epsilon_255
    iterations = int(adv_cfg.get("iterations", 5))
    ratio = float(adv_cfg.get("adv_ratio", 0.5))
    if not 0.0 < ratio <= 1.0:
        raise ValueError("adv_ratio must be in (0, 1].")
    current = {"epsilon": epsilon_255 / 255.0}

    # The attacks expect [B, >=2] logits; a single-logit model is wrapped as [0, z].
    attacked_model = SingleLogitAdapter(model) if num_classes == 1 else model

    def fn(images, labels):
        k = int(round(ratio * images.size(0)))
        if k == 0:
            return images
        epsilon = current["epsilon"]
        step_size = epsilon * step_ratio
        was_training = model.training

        mean_t = torch.tensor(mean, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
        std_t = torch.tensor(std, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)

        clean01 = (images[:k] * std_t + mean_t).clamp(0.0, 1.0)
        targets = labels[:k].long()

        if attack == "fgsm":
            adv01 = fgsm_attack(attacked_model, clean01, targets, epsilon, mean, std)
        else:
            adv01 = pgd_attack(attacked_model, clean01, targets, epsilon, step_size, iterations,
                               mean, std, random_start=True)
        model.train(was_training)       # the attacks restore the mode of the adapter, not of the wrapped model

        adv = (adv01 - mean_t) / std_t
        return torch.cat([adv, images[k:]], dim=0)

    fn.set_epsilon = lambda epsilon_255_value: current.update(epsilon=float(epsilon_255_value) / 255.0)
    return fn


def build_validation_attack_fn(model, adv_cfg, mean, std, num_classes):
    """
    Returns fn(images, labels) -> images where EVERY validation image is replaced by a PGD example against the current
    model (L-infinity, deterministic: no random start, so epochs are comparable). Used to measure robustness during
    training, so best.pth is not simply the epoch with the best clean accuracy. The attack runs in chunks of
    val_attack_batch images (default 16), so its memory does not depend on the batch size.
    fn.set_epsilon(eps_255) follows the training epsilon (ignored when val_epsilon_255 fixes it); the step is
    val_step_255 or epsilon / 4.
    """
    fixed_epsilon = adv_cfg.get("val_epsilon_255")
    current = {"epsilon": float(adv_cfg["epsilon_255"] if fixed_epsilon is None else fixed_epsilon) / 255.0}
    fixed_step = adv_cfg.get("val_step_255")
    iterations = int(adv_cfg.get("val_iterations", 10))
    chunk = max(1, int(adv_cfg.get("val_attack_batch", 16)))
    attacked_model = SingleLogitAdapter(model) if num_classes == 1 else model

    def fn(images, labels):
        was_training = model.training
        epsilon = current["epsilon"]
        step_size = float(fixed_step) / 255.0 if fixed_step is not None else epsilon / 4.0
        mean_t = torch.tensor(mean, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
        std_t = torch.tensor(std, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
        clean01 = (images * std_t + mean_t).clamp(0.0, 1.0)
        adversarial = []
        for start in range(0, clean01.size(0), chunk):
            part = slice(start, start + chunk)
            adversarial.append(pgd_attack(attacked_model, clean01[part], labels[part].long(), epsilon, step_size,
                                          iterations, mean, std, random_start=False))
        # The attack restores the mode of the adapter (always 'train'), not of the wrapped model: without this the
        # validation forward would run in train mode (batch statistics, dropout, BatchNorm running stats updated).
        model.train(was_training)
        return (torch.cat(adversarial, dim=0) - mean_t) / std_t

    def set_epsilon(epsilon_255_value):
        if fixed_epsilon is None:
            current["epsilon"] = float(epsilon_255_value) / 255.0

    fn.set_epsilon = set_epsilon
    return fn
