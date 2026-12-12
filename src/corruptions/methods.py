"""
Image corruptions (random or fixed degradations, NOT adversarial attacks).

Every function takes an RGB uint8 array [H, W, 3] (native resolution), a level and a seeded
numpy Generator, and returns (corrupted uint8 array with the same shape, details dict).
`details` holds per-image random choices (e.g. the occluded box) and is stored in the metadata.
JPEG is the exception: it returns the encoded file bytes, so the saved file carries the exact
JPEG artifacts (no second encode).
"""

import io

import numpy as np
from PIL import Image, ImageEnhance


def gaussian_noise(image, sigma_255, rng):
    """x_noisy = clip(x + N(0, sigma^2), 0, 1) in [0, 1] pixel space, sigma = sigma_255 / 255."""
    sigma = sigma_255 / 255.0
    base = image.astype(np.float32) / 255.0
    noise = rng.normal(loc=0.0, scale=sigma, size=base.shape).astype(np.float32)
    noisy = np.clip(base + noise, 0.0, 1.0)
    return np.round(noisy * 255.0).astype(np.uint8), {}


def gaussian_blur(image, kernel, rng):
    """Gaussian blur with a kernel x kernel window; sigma is derived from the kernel size (OpenCV)."""
    import cv2

    return cv2.GaussianBlur(image, (kernel, kernel), 0), {}


def jpeg_bytes(image, quality):
    """JPEG-encode the image at the given quality (1-100) and return the file bytes."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=int(quality))
    return buffer.getvalue()


def brightness(image, factor, rng):
    """Brightness scaled by factor (< 1 darker, > 1 brighter), PIL ImageEnhance semantics."""
    out = ImageEnhance.Brightness(Image.fromarray(image)).enhance(factor)
    return np.asarray(out, dtype=np.uint8).copy(), {}


def contrast(image, factor, rng):
    """Contrast scaled by factor around the mean gray level, PIL ImageEnhance semantics."""
    out = ImageEnhance.Contrast(Image.fromarray(image)).enhance(factor)
    return np.asarray(out, dtype=np.uint8).copy(), {}


def motion_blur(image, kernel, rng):
    """Linear motion blur with a kernel-long line at a random angle in [0, 180) degrees."""
    import cv2

    angle = float(rng.uniform(0.0, 180.0))
    center = (kernel - 1) / 2.0
    dx = np.cos(np.radians(angle)) * center
    dy = np.sin(np.radians(angle)) * center

    line = np.zeros((kernel, kernel), dtype=np.float32)
    start = (int(round(center - dx)), int(round(center - dy)))
    end = (int(round(center + dx)), int(round(center + dy)))
    cv2.line(line, start, end, 1.0, 1)
    line /= line.sum()

    blurred = cv2.filter2D(image, -1, line, borderType=cv2.BORDER_REFLECT_101)
    return blurred, {"angle_deg": round(angle, 2)}


def occlusion(image, area_percent, rng):
    """Black square covering about area_percent % of the image at a random position."""
    height, width = image.shape[:2]
    side = int(round(np.sqrt(area_percent / 100.0 * height * width)))
    side = max(1, min(side, height, width))
    y = int(rng.integers(0, height - side + 1))
    x = int(rng.integers(0, width - side + 1))

    out = image.copy()
    out[y:y + side, x:x + side] = 0
    return out, {"x": x, "y": y, "size": side,
                 "area_percent_actual": round(100.0 * side * side / (height * width), 2)}
