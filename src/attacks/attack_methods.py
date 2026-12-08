
import torch
import torch.nn.functional as F


# =========================================================
# INPUT VALIDATION
# =========================================================

def validate_images(images):
    """
    Expected input:
        images: Float tensor [B, C, H, W] in [0, 1].
    """
    if not isinstance(images, torch.Tensor):
        raise TypeError("images must be a torch.Tensor")

    if images.ndim != 4:
        raise ValueError(
            f"Expected [B, C, H, W], received {tuple(images.shape)}"
        )

    if not images.is_floating_point():
        raise TypeError("images must have a floating-point dtype")

    if images.min().item() < 0 or images.max().item() > 1:
        raise ValueError("Images must be in the [0, 1] range")


def validate_epsilon(epsilon):
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")


# =========================================================
# MODEL PREPROCESSING
# =========================================================

def normalize_images(images, mean=None, std=None):
    """
    Normalize images immediately before model inference.

    Images must remain in [0, 1] before this function.
    """
    if mean is None or std is None:
        return images

    mean = torch.tensor(
        mean, device=images.device, dtype=images.dtype
    ).view(1, -1, 1, 1)

    std = torch.tensor(
        std, device=images.device, dtype=images.dtype
    ).view(1, -1, 1, 1)

    return (images - mean) / std


def get_logits(model, images, mean=None, std=None):
    """
    Forward pass with optional normalization.

    The model must return classification logits:
        [batch_size, num_classes]
    """
    model_input = normalize_images(images, mean, std)
    output = model(model_input)

    if not isinstance(output, torch.Tensor):
        raise TypeError("Model must return a logits tensor")

    if output.ndim != 2:
        raise ValueError(
            f"Expected logits [B, classes], received {tuple(output.shape)}"
        )

    return output


# =========================================================
# 1. FGSM
# =========================================================

def fgsm_attack(
    model,
    images,
    labels,
    epsilon,
    mean=None,
    std=None
):
    """
    Untargeted Fast Gradient Sign Method.

    Args:
        model: Trained classification model.
        images: Clean images in [0, 1].
        labels: Ground-truth class indices.
        epsilon: Maximum L-infinity perturbation.
        mean/std: Model normalization parameters.

    Returns:
        Adversarial images in [0, 1].
    """
    validate_images(images)
    validate_epsilon(epsilon)

    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError("labels must have shape [batch_size]")

    original_training_mode = model.training
    model.eval()

    try:
        clean_images = images.detach()
        attack_images = clean_images.clone().requires_grad_(True)

        logits = get_logits(
            model,
            attack_images,
            mean,
            std
        )

        loss = F.cross_entropy(logits, labels)

        gradient = torch.autograd.grad(
            loss,
            attack_images,
            only_inputs=True
        )[0]

        adversarial_images = (
            attack_images + epsilon * gradient.sign()
        )

        adversarial_images = adversarial_images.clamp(0.0, 1.0)

        return adversarial_images.detach()

    finally:
        model.train(original_training_mode)


# =========================================================
# 2. PGD
# =========================================================

def pgd_attack(
    model,
    images,
    labels,
    epsilon,
    step_size,
    iterations,
    mean=None,
    std=None,
    random_start=True,
    seed=None
):
    """
    Untargeted Projected Gradient Descent (L-infinity).

    Args:
        model: Trained classification model.
        images: Clean images in [0, 1].
        labels: Ground-truth class indices.
        epsilon: Maximum L-infinity perturbation.
        step_size: Update size per iteration.
        iterations: Number of optimization steps.
        mean/std: Model normalization parameters.
        random_start: Initialize inside the epsilon region.
        seed: Optional seed for random initialization.

    Returns:
        Adversarial images in [0, 1].
    """
    validate_images(images)
    validate_epsilon(epsilon)

    if step_size <= 0:
        raise ValueError("step_size must be positive")

    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError("labels must have shape [batch_size]")

    original_training_mode = model.training
    model.eval()

    try:
        clean_images = images.detach()

        if random_start:
            generator = None

            if seed is not None:
                generator = torch.Generator(device=images.device)
                generator.manual_seed(seed)

            delta = torch.empty_like(clean_images).uniform_(
                -epsilon,
                epsilon,
                generator=generator
            )

            adversarial_images = (
                clean_images + delta
            ).clamp(0.0, 1.0)

        else:
            adversarial_images = clean_images.clone()

        for _ in range(iterations):
            adversarial_images = (
                adversarial_images.detach().requires_grad_(True)
            )

            logits = get_logits(
                model,
                adversarial_images,
                mean,
                std
            )

            loss = F.cross_entropy(logits, labels)

            gradient = torch.autograd.grad(
                loss,
                adversarial_images,
                only_inputs=True
            )[0]

            # Gradient ascent: maximize classification loss.
            adversarial_images = (
                adversarial_images.detach()
                + step_size * gradient.sign()
            )

            # Project back into the allowed epsilon region.
            delta = adversarial_images - clean_images
            delta = delta.clamp(-epsilon, epsilon)

            adversarial_images = (
                clean_images + delta
            ).clamp(0.0, 1.0)

        return adversarial_images.detach()

    finally:
        model.train(original_training_mode)


# =========================================================
# 3. BIM
# =========================================================

def bim_attack(
    model,
    images,
    labels,
    epsilon,
    step_size,
    iterations,
    mean=None,
    std=None
):
    """
    Basic Iterative Method (Kurakin et al.): iterative FGSM with a fixed step,
    projected into the L-infinity epsilon ball after every step.

    This is PGD without the random start, so it shares the PGD implementation.
    """
    return pgd_attack(
        model,
        images,
        labels,
        epsilon=epsilon,
        step_size=step_size,
        iterations=iterations,
        mean=mean,
        std=std,
        random_start=False
    )


# =========================================================
# 4. MI-FGSM
# =========================================================

def mifgsm_attack(
    model,
    images,
    labels,
    epsilon,
    step_size,
    iterations,
    decay=1.0,
    mean=None,
    std=None
):
    """
    Momentum Iterative FGSM (Dong et al., 2018), untargeted, L-infinity.

        g_{t+1} = decay * g_t + grad / mean(|grad|)      (per image)
        x_{t+1} = clip(x_t + step_size * sign(g_{t+1}))  (projected into the epsilon ball)

    Args:
        decay: momentum factor (1.0 in the original paper).
        Remaining arguments are as in pgd_attack (there is no random start).
    """
    validate_images(images)
    validate_epsilon(epsilon)

    if step_size <= 0:
        raise ValueError("step_size must be positive")

    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    if decay < 0:
        raise ValueError("decay must be non-negative")

    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError("labels must have shape [batch_size]")

    original_training_mode = model.training
    model.eval()

    try:
        clean_images = images.detach()
        adversarial_images = clean_images.clone()
        momentum = torch.zeros_like(clean_images)

        for _ in range(iterations):
            adversarial_images = (
                adversarial_images.detach().requires_grad_(True)
            )

            logits = get_logits(
                model,
                adversarial_images,
                mean,
                std
            )

            loss = F.cross_entropy(logits, labels)

            gradient = torch.autograd.grad(
                loss,
                adversarial_images,
                only_inputs=True
            )[0]

            # Normalize each image's gradient by its mean absolute value.
            norm = gradient.abs().mean(dim=(1, 2, 3), keepdim=True)
            momentum = decay * momentum + gradient / norm.clamp_min(1e-12)

            adversarial_images = (
                adversarial_images.detach()
                + step_size * momentum.sign()
            )

            delta = (adversarial_images - clean_images).clamp(-epsilon, epsilon)

            adversarial_images = (
                clean_images + delta
            ).clamp(0.0, 1.0)

        return adversarial_images.detach()

    finally:
        model.train(original_training_mode)
