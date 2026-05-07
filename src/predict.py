"""Inference pipeline for the BCCD blood cell segmentation UNet.

Provides a small set of composable helpers plus a top-level
:func:`run_inference` that takes an image path + checkpoint path and
returns an API-ready dict (base64 overlay, soft-Dice confidence, cell
count).
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch

from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.model import get_model


# Inference image size. Larger than the 256 used in training is fine —
# the UNet is fully convolutional. Must be a multiple of 32.
INFERENCE_SIZE: int = 512

# Probability cutoff for converting sigmoid output to a binary mask.
DEFAULT_THRESHOLD: float = 0.5

# Overlay color (teal) in BGR for OpenCV, plus blend opacity.
OVERLAY_COLOR_BGR: Tuple[int, int, int] = (128, 128, 0)
OVERLAY_ALPHA: float = 0.4

# Connected-component noise filter. Anything below this many pixels is
# treated as a spurious blob and not counted as a cell.
MIN_CELL_AREA_PX: int = 25


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_model(checkpoint_path: str | Path, device: str | torch.device) -> torch.nn.Module:
    """Build the UNet and restore weights from a training checkpoint.

    Args:
        checkpoint_path: Path to a ``.pth`` file produced by ``src.train``.
        device: Torch device or device string (``"cuda"``, ``"cpu"``,
            ``"mps"``).

    Returns:
        The model in ``eval`` mode, on ``device``, ready for inference.
    """
    model = get_model(device=device)
    state = torch.load(str(checkpoint_path), map_location=device)

    # Accept either a raw state_dict or the full checkpoint dict written
    # by train.save_checkpoint.
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------


def preprocess_image(
    image_path: str | Path,
    size: int = INFERENCE_SIZE,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Read, resize, and normalize an image for the model.

    Args:
        image_path: Path to a JPEG/PNG file on disk.
        size: Square side length (pixels) the model will receive.

    Returns:
        A tuple ``(tensor, original_bgr)`` where:
            - ``tensor`` has shape ``(1, 3, size, size)`` and is normalized
              with ImageNet statistics.
            - ``original_bgr`` is the unmodified image as read by OpenCV
              (BGR, original resolution) — useful for overlaying the mask
              back onto the input.
    """
    image_path = Path(image_path)
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Failed to read image: {image_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)

    arr = resized.astype(np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
        IMAGENET_STD, dtype=np.float32
    )

    # HWC -> CHW -> 1CHW
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor, bgr


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_mask(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    threshold: float = DEFAULT_THRESHOLD,
) -> np.ndarray:
    """Run the model and return a binary mask.

    Args:
        model: A UNet already on the correct device and in ``eval`` mode.
        image_tensor: Pre-processed input of shape ``(1, 3, H, W)``.
        threshold: Probability cutoff for the binary mask.

    Returns:
        A ``uint8`` array of shape ``(H, W)`` with values in ``{0, 1}``.
    """
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)

    logits = model(image_tensor)
    probs = torch.sigmoid(logits)
    binary = (probs > threshold).float()

    # Strip batch and channel dims: (1, 1, H, W) -> (H, W)
    return binary.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)


@torch.no_grad()
def predict_with_probs(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray]:
    """Like :func:`predict_mask` but also returns the float probability map.

    Returns:
        ``(binary_mask, prob_map)`` where ``prob_map`` is a ``float32``
        array in ``[0, 1]`` of shape ``(H, W)``.
    """
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)

    logits = model(image_tensor)
    probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    binary = (probs > threshold).astype(np.uint8)
    return binary, probs


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def overlay_mask(
    original_image: np.ndarray,
    mask: np.ndarray,
    color_bgr: Tuple[int, int, int] = OVERLAY_COLOR_BGR,
    alpha: float = OVERLAY_ALPHA,
) -> np.ndarray:
    """Blend a binary mask onto the original image as a colored overlay.

    Args:
        original_image: BGR image of any shape (typically the unmodified
            input from :func:`preprocess_image`).
        mask: Binary mask of shape ``(H, W)`` with values in ``{0, 1}``.
            Resized to match ``original_image`` if dimensions differ.
        color_bgr: Overlay color as a BGR tuple. Default is teal.
        alpha: Blend strength in ``[0, 1]``.

    Returns:
        BGR uint8 image with the mask overlaid.
    """
    if original_image.ndim != 3 or original_image.shape[2] != 3:
        raise ValueError(
            f"original_image must be a 3-channel BGR array, got shape "
            f"{original_image.shape}"
        )

    h, w = original_image.shape[:2]
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    color_layer = np.zeros_like(original_image, dtype=np.uint8)
    color_layer[:] = color_bgr

    out = original_image.copy()
    bool_mask = mask.astype(bool)
    out[bool_mask] = cv2.addWeighted(
        original_image, 1.0 - alpha, color_layer, alpha, 0.0
    )[bool_mask]
    return out


def get_cell_count(mask: np.ndarray, min_area: int = MIN_CELL_AREA_PX) -> int:
    """Count distinct cell regions in a binary mask.

    Uses 8-connectivity and discards components below ``min_area`` pixels
    to suppress speckle noise.

    Args:
        mask: Binary mask of shape ``(H, W)`` with values in ``{0, 1}``.
        min_area: Minimum component area in pixels to be counted.

    Returns:
        Number of distinct cell-like components.
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {mask.shape}")

    binary = (mask > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    # Label 0 is background; skip it.
    count = 0
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area >= min_area:
            count += 1
    return count


def encode_image_b64(image_bgr: np.ndarray, ext: str = ".png") -> str:
    """Encode a BGR image to a base64 string suitable for ``data:`` URIs.

    Args:
        image_bgr: BGR uint8 image.
        ext: File extension passed to ``cv2.imencode`` (e.g. ``.png``,
            ``.jpg``).

    Returns:
        Base64-encoded ASCII string (no ``data:`` prefix).
    """
    ok, buf = cv2.imencode(ext, image_bgr)
    if not ok:
        raise RuntimeError(f"cv2.imencode failed for ext={ext!r}")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def confidence_dice(probs: np.ndarray, binary: np.ndarray, smooth: float = 1.0) -> float:
    """Soft-Dice between the probability map and its thresholded mask.

    With no ground truth available at inference time, this serves as a
    confidence proxy: high values mean the network's probabilities are
    sharply peaked (close to 0 or 1), low values mean the prediction is
    fuzzy and uncertain.

    Args:
        probs: Float probability map of shape ``(H, W)``, values in
            ``[0, 1]``.
        binary: Binary mask of shape ``(H, W)``, values in ``{0, 1}``.
        smooth: Additive smoothing constant.

    Returns:
        Dice score in ``[0, 1]``.
    """
    p = probs.astype(np.float32).reshape(-1)
    b = binary.astype(np.float32).reshape(-1)
    intersection = float((p * b).sum())
    cardinality = float(p.sum() + b.sum())
    return (2.0 * intersection + smooth) / (cardinality + smooth)


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------


def _pick_device() -> str:
    """Return the best available device string."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_inference(
    image_path: str | Path,
    checkpoint_path: str | Path,
    device: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, object]:
    """End-to-end inference: image path + checkpoint -> API-ready dict.

    Args:
        image_path: Path to the input image.
        checkpoint_path: Path to a trained model checkpoint.
        device: Optional device override (``"cuda"``, ``"cpu"``, ``"mps"``).
            Auto-selected if ``None``.
        threshold: Probability cutoff for the binary mask.

    Returns:
        Dict with keys:
            - ``overlay_b64`` (str): base64-encoded PNG of the original
              image with the predicted mask overlaid in teal.
            - ``dice_score`` (float): soft-Dice confidence proxy in
              ``[0, 1]`` — agreement between the probability map and its
              own thresholded mask, NOT a metric against ground truth.
            - ``cell_count`` (int): number of distinct cell regions.
    """
    resolved_device = device or _pick_device()

    model = load_model(checkpoint_path, resolved_device)
    image_tensor, original_bgr = preprocess_image(image_path)

    binary_small, probs_small = predict_with_probs(model, image_tensor, threshold)
    overlay_bgr = overlay_mask(original_bgr, binary_small)

    cell_count = get_cell_count(binary_small)
    confidence = confidence_dice(probs_small, binary_small)
    overlay_b64 = encode_image_b64(overlay_bgr, ext=".png")

    return {
        "overlay_b64": overlay_b64,
        "dice_score": float(confidence),
        "cell_count": int(cell_count),
    }
