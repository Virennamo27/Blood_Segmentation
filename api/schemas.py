"""Pydantic response schemas for the FastAPI backend.

Kept in a dedicated module so both the route handlers and any client
codegen (OpenAPI -> TypeScript, etc.) have a single source of truth.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Result of a single segmentation inference call."""

    overlay_b64: str = Field(
        ...,
        description=(
            "Base64-encoded PNG of the input image with the predicted "
            "segmentation mask overlaid in teal. No 'data:' URI prefix."
        ),
    )
    dice_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Soft-Dice confidence proxy between the probability map and "
            "its thresholded mask. Higher means the network is more "
            "confident; this is NOT a metric against ground truth."
        ),
    )
    cell_count: int = Field(
        ...,
        ge=0,
        description="Number of distinct cell regions detected via connected components.",
    )
    inference_time_ms: float = Field(
        ...,
        ge=0.0,
        description="End-to-end inference latency in milliseconds.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "overlay_b64": "iVBORw0KGgoAAAANSUhEUgAA...",
                "dice_score": 0.92,
                "cell_count": 17,
                "inference_time_ms": 84.3,
            }
        }
    }


class HealthResponse(BaseModel):
    """Lightweight liveness/readiness payload for ``/health``."""

    status: str = Field(
        ...,
        description="Service status string, e.g. 'ok'.",
    )
    model_loaded: bool = Field(
        ...,
        description="True once the segmentation model has been loaded into memory.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "status": "ok",
                "model_loaded": True,
            }
        }
    }
