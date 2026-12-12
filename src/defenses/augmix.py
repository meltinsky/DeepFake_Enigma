"""
Defense: AugMix (Hendrycks et al., 2020), a training augmentation aimed at robustness to corruptions.

Each training image is replaced by a convex mixture (Dirichlet weights) of `mixture_width` randomly
augmented chains of up to `chain_depth` operations, mixed back with the original image (Beta weight).
Implemented with torchvision.transforms.AugMix, applied to the resized PIL image (training only).

With all_ops: false (default) only the geometric operations plus auto-contrast/equalize are used. The
colour operations (brightness, contrast, colour, sharpness, posterize, solarize) are left out, as in the
original paper, so the model is not trained directly on the brightness/contrast corruptions it is
evaluated on. The Jensen-Shannon consistency loss of the paper is NOT used (it triples the cost of every
step); only the augmentation is.
"""


def build_augmix(cfg):
    """torchvision AugMix transform from the `defense.augmix` section of a training config."""
    from torchvision import transforms

    if not hasattr(transforms, "AugMix"):
        raise RuntimeError("torchvision.transforms.AugMix needs torchvision >= 0.13.")

    severity = int(cfg.get("severity", 3))
    if not 1 <= severity <= 10:
        raise ValueError("augmix.severity must be between 1 and 10.")
    width = int(cfg.get("mixture_width", 3))
    if width < 1:
        raise ValueError("augmix.mixture_width must be at least 1.")
    depth = int(cfg.get("chain_depth", -1))
    if depth == 0 or depth < -1:
        raise ValueError("augmix.chain_depth must be -1 (random 1-3) or a positive integer.")

    return transforms.AugMix(
        severity=severity,
        mixture_width=width,
        chain_depth=depth,
        alpha=float(cfg.get("alpha", 1.0)),
        all_ops=bool(cfg.get("all_ops", False)),
    )
