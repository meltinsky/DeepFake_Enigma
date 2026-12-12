"""ResNet50 binary detector (head preserved from the original main.py)."""

import torch.nn as nn


def build_resnet50(pretrained=False, num_classes=1, head_dropout=None, freeze_backbone=False):
    """ResNet50 with fc = Sequential(Dropout(p), Linear(2048, num_classes)); plain Linear if no dropout."""
    from torchvision import models

    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    if head_dropout is None:
        model.fc = nn.Linear(in_features, num_classes)
    else:
        model.fc = nn.Sequential(
            nn.Dropout(p=float(head_dropout)),
            nn.Linear(in_features, num_classes),
        )
    return model
