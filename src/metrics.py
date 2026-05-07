"""Loss functions and evaluation metrics for binary segmentation.

All operations expect raw model **logits** of shape ``(B, 1, H, W)`` and
binary ground-truth masks of the same shape with values in ``{0, 1}``.

- Losses use the differentiable *soft* Dice formulation (sigmoid, no
  thresholding) so gradients flow.
- Metrics threshold the sigmoid probabilities at 0.5 to produce hard
  predictions before computing Dice / IoU.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# Default threshold for converting probabilities to a binary mask.
DEFAULT_THRESHOLD: float = 0.5

# Default smoothing constant — avoids division by zero on empty masks
# and stabilizes the gradient when foreground pixels are sparse.
DEFAULT_SMOOTH: float = 1.0


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation.

    Computes ``1 - (2 * |P ∩ G| + smooth) / (|P| + |G| + smooth)`` where
    ``P`` is the sigmoid of the model logits and ``G`` is the ground-truth
    mask. Operates per-sample then averages across the batch.

    Args:
        smooth: Additive smoothing constant in numerator and denominator.
    """

    def __init__(self, smooth: float = DEFAULT_SMOOTH) -> None:
        super().__init__()
        self.smooth: float = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the loss.

        Args:
            logits: Raw model output of shape ``(B, 1, H, W)``.
            target: Binary ground-truth mask of shape ``(B, 1, H, W)``.

        Returns:
            A scalar tensor (mean Dice loss across the batch).
        """
        if logits.shape != target.shape:
            raise ValueError(
                f"Shape mismatch: logits {tuple(logits.shape)} vs "
                f"target {tuple(target.shape)}"
            )

        probs = torch.sigmoid(logits)
        target = target.float()

        # Flatten spatial dims per sample so each example contributes equally.
        batch_size = probs.shape[0]
        probs_flat = probs.view(batch_size, -1)
        target_flat = target.view(batch_size, -1)

        intersection = (probs_flat * target_flat).sum(dim=1)
        cardinality = probs_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """Equal-weight combination of Dice loss and BCE-with-logits loss.

    ``loss = 0.5 * DiceLoss(logits, target) + 0.5 * BCEWithLogitsLoss(logits, target)``

    BCE provides a stable per-pixel signal; Dice rewards spatial overlap
    and is more robust to class imbalance. The blend works well on BCCD
    where foreground (cells) varies in density across images.

    Args:
        dice_weight: Weight on the Dice term (default ``0.5``).
        bce_weight: Weight on the BCE term (default ``0.5``).
        smooth: Smoothing constant forwarded to :class:`DiceLoss`.
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        smooth: float = DEFAULT_SMOOTH,
    ) -> None:
        super().__init__()
        self.dice_weight: float = dice_weight
        self.bce_weight: float = bce_weight
        self.dice: DiceLoss = DiceLoss(smooth=smooth)
        self.bce: nn.BCEWithLogitsLoss = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the weighted sum of Dice and BCE losses."""
        return (
            self.dice_weight * self.dice(logits, target)
            + self.bce_weight * self.bce(logits, target.float())
        )


@torch.no_grad()
def dice_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = DEFAULT_THRESHOLD,
    smooth: float = DEFAULT_SMOOTH,
) -> float:
    """Compute mean Dice score over a batch.

    Args:
        pred: Raw logits of shape ``(B, 1, H, W)``. A sigmoid + threshold
            is applied internally.
        target: Binary ground-truth mask of shape ``(B, 1, H, W)``.
        threshold: Probability cutoff for converting to a binary mask.
        smooth: Additive smoothing constant.

    Returns:
        Mean per-sample Dice score as a Python float in ``[0, 1]``.
    """
    pred_bin, target_bin = _binarize_pair(pred, target, threshold)

    batch_size = pred_bin.shape[0]
    pred_flat = pred_bin.view(batch_size, -1)
    target_flat = target_bin.view(batch_size, -1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    cardinality = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (cardinality + smooth)
    return float(dice.mean().item())


@torch.no_grad()
def iou_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = DEFAULT_THRESHOLD,
    smooth: float = DEFAULT_SMOOTH,
) -> float:
    """Compute mean Intersection-over-Union over a batch.

    Args:
        pred: Raw logits of shape ``(B, 1, H, W)``.
        target: Binary ground-truth mask of shape ``(B, 1, H, W)``.
        threshold: Probability cutoff for converting to a binary mask.
        smooth: Additive smoothing constant.

    Returns:
        Mean per-sample IoU as a Python float in ``[0, 1]``.
    """
    pred_bin, target_bin = _binarize_pair(pred, target, threshold)

    batch_size = pred_bin.shape[0]
    pred_flat = pred_bin.view(batch_size, -1)
    target_flat = target_bin.view(batch_size, -1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection

    iou = (intersection + smooth) / (union + smooth)
    return float(iou.mean().item())


def _binarize_pair(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate shapes and return ``(pred_bin, target_bin)`` as floats."""
    if pred.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: pred {tuple(pred.shape)} vs "
            f"target {tuple(target.shape)}"
        )
    if pred.ndim != 4 or pred.shape[1] != 1:
        raise ValueError(
            f"Expected (B, 1, H, W) tensors, got {tuple(pred.shape)}"
        )

    probs = torch.sigmoid(pred)
    pred_bin = (probs > threshold).float()
    target_bin = (target > 0.5).float()
    return pred_bin, target_bin
