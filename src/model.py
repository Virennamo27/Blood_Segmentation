"""UNet model factory for binary blood cell segmentation.

Wraps ``segmentation_models_pytorch.Unet`` with a ResNet34 encoder
pretrained on ImageNet. Output is a single-channel logit map; pair with
``BCEWithLogitsLoss`` + Dice loss and apply ``torch.sigmoid`` at inference.
"""

from __future__ import annotations

from typing import Tuple

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


# Defaults are kept module-level so train.py and api/ can import them
# rather than hardcoding strings.
ENCODER_NAME: str = "resnet34"
ENCODER_WEIGHTS: str = "imagenet"
IN_CHANNELS: int = 3
NUM_CLASSES: int = 1  # binary foreground vs. background


def build_unet(
    encoder_name: str = ENCODER_NAME,
    encoder_weights: str | None = ENCODER_WEIGHTS,
    in_channels: int = IN_CHANNELS,
    classes: int = NUM_CLASSES,
) -> nn.Module:
    """Build an unmoved UNet model.

    Args:
        encoder_name: Name of the SMP encoder backbone.
        encoder_weights: Pretrained weights identifier, or ``None`` to
            train from scratch.
        in_channels: Number of input channels (3 for RGB microscopy).
        classes: Number of output channels (1 for binary segmentation).

    Returns:
        A ``torch.nn.Module`` instance on CPU. Call :func:`get_model` to
        also move it to a device.
    """
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )


def get_model(
    device: str | torch.device,
    encoder_name: str = ENCODER_NAME,
    encoder_weights: str | None = ENCODER_WEIGHTS,
    in_channels: int = IN_CHANNELS,
    classes: int = NUM_CLASSES,
) -> nn.Module:
    """Build a UNet and move it to the requested device.

    Args:
        device: Torch device or device string (e.g. ``"cuda"``, ``"cpu"``,
            ``"mps"``).
        encoder_name: SMP encoder backbone name.
        encoder_weights: Pretrained weights identifier, or ``None``.
        in_channels: Number of input channels.
        classes: Number of output channels.

    Returns:
        The model already moved to ``device``.
    """
    model = build_unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
    return model.to(device)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Print and return ``(total, trainable)`` parameter counts.

    Args:
        model: A PyTorch module.

    Returns:
        A tuple ``(total_params, trainable_params)``.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    return total, trainable
