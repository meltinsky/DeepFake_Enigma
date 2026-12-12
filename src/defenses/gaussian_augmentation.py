"""
Defense: Gaussian corruption augmentation.

Adds Gaussian noise to TRAINING images only (validation and test data are never augmented), so a model
sees the kind of noise it is later evaluated on (Data/Corrupted_dat/Gaussian). It works exactly like the
Gaussian corruption generator: noise in [0, 1] pixel space on the native-resolution image, rounded back
to 8 bits, applied BEFORE the resize to the model input size.
"""

import numpy as np
import torch
from PIL import Image


class RandomGaussianNoise:
    """With probability p, add N(0, sigma^2) noise with sigma drawn uniformly from sigmas_255 / 255."""

    def __init__(self, sigmas_255, probability=0.5):
        sigmas = [float(s) for s in sigmas_255]
        if not sigmas or any(s < 0 for s in sigmas):
            raise ValueError("sigmas_255 must be a non-empty list of non-negative values.")
        if not 0.0 <= float(probability) <= 1.0:
            raise ValueError("probability must be in [0, 1].")
        self.sigmas = [s / 255.0 for s in sigmas]
        self.probability = float(probability)

    def __call__(self, image):
        """image: RGB PIL image. The torch RNG is used so DataLoader worker seeding applies."""
        if torch.rand(1).item() >= self.probability:
            return image
        sigma = self.sigmas[int(torch.randint(len(self.sigmas), (1,)).item())]
        base = np.asarray(image, dtype=np.float32) / 255.0
        noise = torch.randn(base.shape).numpy() * sigma
        noisy = np.clip(base + noise, 0.0, 1.0)
        return Image.fromarray(np.round(noisy * 255.0).astype(np.uint8))

    def __repr__(self):
        return f"RandomGaussianNoise(sigmas={[round(s * 255, 3) for s in self.sigmas]}/255, p={self.probability})"
