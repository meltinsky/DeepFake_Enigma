"""Preprocessing constants and transforms shared by training, attacks and evaluation."""

from PIL import Image

INTERPOLATIONS = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
}

# (mean, std) applied after scaling images to [0, 1].
NORM_PRESETS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def build_transforms(data_cfg, train):
    """
    (train only: Gaussian noise at native resolution) -> Resize -> (train only: flip, color jitter)
    -> ToTensor -> Normalize.

    Validation/test never use augmentation. Resize uses the same PIL resampling as the
    attack pipeline (load_clean_uint8), so attacked and trained inputs match.
    """
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    modes = {"bilinear": InterpolationMode.BILINEAR, "bicubic": InterpolationMode.BICUBIC}
    if data_cfg["norm"] not in NORM_PRESETS:
        raise ValueError(f"Invalid norm '{data_cfg['norm']}'. Use: {list(NORM_PRESETS)}")
    if data_cfg["interpolation"] not in modes:
        raise ValueError(f"Invalid interpolation '{data_cfg['interpolation']}'. Use: {list(modes)}")

    mean, std = NORM_PRESETS[data_cfg["norm"]]
    size = int(data_cfg["image_size"])

    steps = []

    # Defense: Gaussian corruption augmentation (training only), like the corruption generator:
    # noise on the native-resolution image, before the resize.
    noise_cfg = data_cfg.get("gaussian_augmentation") or {}
    if train and noise_cfg.get("enabled"):
        from src.defenses.gaussian_augmentation import RandomGaussianNoise
        steps.append(RandomGaussianNoise(noise_cfg["sigmas_255"], noise_cfg.get("probability", 0.5)))

    steps.append(transforms.Resize((size, size), interpolation=modes[data_cfg["interpolation"]]))

    if train:
        flip = float(data_cfg.get("horizontal_flip") or 0)
        if flip > 0:
            steps.append(transforms.RandomHorizontalFlip(p=flip))
        jitter = float(data_cfg.get("color_jitter") or 0)
        if jitter > 0:
            steps.append(transforms.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter))

        # Defense: AugMix (training only), on the resized PIL image.
        augmix_cfg = data_cfg.get("augmix") or {}
        if augmix_cfg.get("enabled"):
            from src.defenses.augmix import build_augmix
            steps.append(build_augmix(augmix_cfg))

    steps += [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    return transforms.Compose(steps)
