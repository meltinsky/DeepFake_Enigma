"""Reproducibility helpers shared by every pipeline."""

import hashlib
import random

import numpy as np


def stable_seed(*parts, bits=63):
    """Deterministic seed derived from arbitrary parts (bits=64 keeps the full 8-byte digest)."""
    text = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** bits)


def stable_id(*parts):
    """Deterministic 16-character identifier derived from arbitrary parts."""
    text = "|".join(str(p) for p in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def set_reproducibility(seed):
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """DataLoader worker_init_fn: seeds numpy and random from the worker's torch seed."""
    import torch

    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
