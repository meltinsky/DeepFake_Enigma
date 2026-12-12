"""Model construction and checkpoint loading shared by training, attacks and evaluation."""

import torch
import torch.nn as nn

from src.models.resnet50 import build_resnet50
from src.models.vit_b_16 import build_vit_b_16
from src.utils.io import file_sha256


def arch_description(args):
    return args.model


def head_description(args):
    if args.num_classes == 1:
        return "single logit (sigmoid/BCE), wrapped as [0, z]"
    return f"{args.num_classes} logits (cross-entropy)"


class SingleLogitAdapter(nn.Module):
    """
    Wrap a one-logit binary model (sigmoid / BCE) so it returns two logits [0, z].

    Softmax cross-entropy on [0, z] is identical to BCE-with-logits on z (same
    loss, same gradient), and argmax([0, z]) == (sigmoid(z) >= 0.5) except for
    the exact tie z == 0. Label 1 is the positive class (here: real).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        z = self.model(x)
        if z.ndim == 1:
            z = z.unsqueeze(1)
        return torch.cat([torch.zeros_like(z), z], dim=1)


def create_model(name, pretrained=False, num_classes=1, head_dropout=None, freeze_backbone=False, image_size=224):
    """Architecture selected by name, with a num_classes-wide head. image_size only matters for the ViT."""
    if name == "resnet50":
        return build_resnet50(pretrained, num_classes, head_dropout, freeze_backbone)

    if name == "vit_b_16":
        if head_dropout is not None:
            raise ValueError("head_dropout is only supported for resnet50.")
        return build_vit_b_16(pretrained, num_classes, freeze_backbone, image_size)

    raise ValueError(f"Unknown model: {name}")


def build_model(args):
    """Untrained architecture for loading a checkpoint (used by attacks and evaluation)."""
    return create_model(
        args.model,
        pretrained=False,
        num_classes=args.num_classes,
        head_dropout=getattr(args, "head_dropout", None),
        image_size=int(getattr(args, "image_size", 224)),
    )


def _load_checkpoint_object(path, trust):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not trust:
            raise RuntimeError(
                "Checkpoint could not be loaded with weights_only=True "
                f"({exc!r}). If you trust the file, rerun with --trust-checkpoint."
            ) from exc
        return torch.load(path, map_location="cpu", weights_only=False)


def _extract_state(obj):
    if isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            inner = obj.get(key)
            if isinstance(inner, (dict, nn.Module)):
                obj = inner
                break
        if isinstance(obj, nn.Module):
            return obj
        return {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in obj.items()
        }
    raise TypeError(f"Unsupported checkpoint type: {type(obj)}")


def load_model(args, device):
    """Returns (model in eval mode returning [B, C>=2] logits, sha256 of the checkpoint file)."""
    path = args.checkpoint.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = _extract_state(_load_checkpoint_object(path, args.trust_checkpoint))

    if isinstance(state, nn.Module):
        model = state
    else:
        model = build_model(args)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "Checkpoint does not match the architecture built from "
                "model/num_classes/head_dropout "
                f"in the config: {exc}"
            ) from exc

    if args.num_classes == 1:
        model = SingleLogitAdapter(model)

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, file_sha256(path)
