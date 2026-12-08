"""ViT-B/16 binary detector (torchvision)."""

import torch.nn as nn


def build_vit_b_16(pretrained=False, num_classes=1, freeze_backbone=False):
    """torchvision vit_b_16 with heads.head = Linear(768, num_classes). Requires 224x224 inputs."""
    from torchvision import models

    weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
    model = models.vit_b_16(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model
