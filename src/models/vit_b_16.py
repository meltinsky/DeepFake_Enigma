"""ViT-B/16 binary detector (torchvision), at any input size that is a multiple of 16 (default 224; 256 here)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH_SIZE = 16


def resize_pos_embedding(pos_embedding, new_grid):
    """
    Bicubic interpolation of the ViT position embeddings [1, 1 + g*g, D] to a new_grid x new_grid patch grid
    (the class-token embedding is kept as is). Standard way of fine-tuning a ViT at a different resolution.
    """
    cls_token, grid = pos_embedding[:, :1], pos_embedding[:, 1:]
    old_grid = int(round(grid.shape[1] ** 0.5))
    if old_grid * old_grid != grid.shape[1]:
        raise ValueError(f"Position embedding with {grid.shape[1]} patches is not a square grid.")
    if old_grid == new_grid:
        return pos_embedding

    dim = grid.shape[2]
    grid = grid.reshape(1, old_grid, old_grid, dim).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, dim)
    return torch.cat([cls_token, grid], dim=1)


def build_vit_b_16(pretrained=False, num_classes=1, freeze_backbone=False, image_size=224):
    """
    torchvision vit_b_16 with heads.head = Linear(768, num_classes) for image_size x image_size inputs.

    The ImageNet weights are trained at 224; for another size their position embeddings are interpolated,
    everything else is loaded unchanged. Checkpoints must be loaded into a model built with the same image_size.
    """
    from torchvision import models

    if image_size % PATCH_SIZE != 0:
        raise ValueError(f"image_size must be a multiple of {PATCH_SIZE} for ViT-B/16, got {image_size}.")

    # Built without weights: torchvision refuses a non-224 image_size when weights are requested.
    model = models.vit_b_16(weights=None, image_size=image_size)

    if pretrained:
        state = models.ViT_B_16_Weights.DEFAULT.get_state_dict(progress=True)
        state["encoder.pos_embedding"] = resize_pos_embedding(
            state["encoder.pos_embedding"], image_size // PATCH_SIZE
        )
        model.load_state_dict(state, strict=True)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model
