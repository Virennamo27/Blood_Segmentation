"""FastAPI backend for the BCCD blood cell segmentation service.

Endpoints:
    GET  /health   - liveness + model-loaded status
    POST /predict  - upload an image, get back overlay + cell count

The model is loaded once at startup via the lifespan handler and reused
across requests. The vanilla-JS frontend in ``frontend/`` is mounted at
``/`` and serves the demo UI.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.schemas import HealthResponse, PredictionResponse
from src.predict import (
    confidence_dice,
    encode_image_b64,
    get_cell_count,
    load_model,
    overlay_mask,
    predict_with_probs,
    preprocess_image,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Checkpoint path can be overridden with an env var so a containerized
# deployment doesn't need to bake in absolute paths.
CHECKPOINT_PATH: Path = Path(
    os.environ.get("BCCD_CHECKPOINT", "checkpoints/best_model.pth")
)
FRONTEND_DIR: Path = Path(os.environ.get("BCCD_FRONTEND_DIR", "frontend"))

ALLOWED_CONTENT_TYPES: set[str] = {"image/jpeg", "image/jpg", "image/png"}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("bccd.api")


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------


def _pick_device() -> str:
    """Pick the best available torch device for the running host."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Lifespan: load the model once at startup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the segmentation model on startup, drop it on shutdown."""
    app.state.model = None
    app.state.device = _pick_device()

    if CHECKPOINT_PATH.is_file():
        try:
            logger.info("Loading model from %s on %s", CHECKPOINT_PATH, app.state.device)
            app.state.model = load_model(CHECKPOINT_PATH, app.state.device)
            logger.info("Model loaded successfully")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load model: %s", exc)
            app.state.model = None
    else:
        logger.warning(
            "Checkpoint not found at %s — /predict will return 503 until "
            "a model is available.",
            CHECKPOINT_PATH,
        )

    yield

    app.state.model = None
    logger.info("Shutting down")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


app = FastAPI(
    title="BCCD Blood Cell Segmentation",
    description=(
        "Upload a microscopy image and get back a segmentation overlay "
        "plus an estimated cell count."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Permissive CORS for dev. Tighten ``allow_origins`` before deploying.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def access_log_middleware(request: Request, call_next):
    """Log each request as ``METHOD path -> status (Xms)``."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.exception(
            "%s %s -> 500 (%.1fms)", request.method, request.url.path, elapsed_ms
        )
        raise

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "%s %s -> %d (%.1fms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """Liveness probe + model-loaded indicator."""
    return HealthResponse(
        status="ok",
        model_loaded=getattr(app.state, "model", None) is not None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """Run segmentation on an uploaded image.

    Args:
        file: Multipart-uploaded JPEG or PNG.

    Returns:
        :class:`PredictionResponse` with overlay, confidence, cell count,
        and inference latency.
    """
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Train a model and place its "
            "checkpoint at the configured path, then restart the server.",
        )

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type {file.content_type!r}; "
            f"expected one of {sorted(ALLOWED_CONTENT_TYPES)}.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    suffix = Path(file.filename or "upload").suffix or ".png"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        # Time the inference itself (not the upload IO).
        start = time.perf_counter()

        image_tensor, original_bgr = preprocess_image(tmp_path)
        binary, probs = predict_with_probs(model, image_tensor)
        overlay_bgr = overlay_mask(original_bgr, binary)

        cell_count = get_cell_count(binary)
        confidence = confidence_dice(probs, binary)
        overlay_b64 = encode_image_b64(overlay_bgr, ext=".png")

        inference_time_ms = (time.perf_counter() - start) * 1000.0
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError as exc:
                logger.warning("Failed to delete temp file %s: %s", tmp_path, exc)

    return PredictionResponse(
        overlay_b64=overlay_b64,
        dice_score=float(confidence),
        cell_count=int(cell_count),
        inference_time_ms=float(inference_time_ms),
    )


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------

# Mounted last so it doesn't shadow the API routes above. ``html=True``
# makes ``/`` serve ``index.html``.
if FRONTEND_DIR.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )
else:
    logger.warning("Frontend directory %s does not exist; static mount skipped.", FRONTEND_DIR)
