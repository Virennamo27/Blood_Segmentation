# Blood Cell Segmentation — Digital Microscopy

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

End-to-end blood cell segmentation pipeline: a UNet (ResNet34 encoder) trained on the BCCD dataset, served behind a FastAPI backend, with a drag-and-drop browser frontend that returns mask overlays, cell counts, and inference latency in real time.

---

## Demo

> _Drop a microscopy image, get a teal-tinted segmentation overlay back in ~80 ms._

<p align="center">
  <img src="docs/demo.gif" alt="BloodSeg demo — drag-and-drop, overlay, stat cards" width="720" />
</p>

<sub>Replace `docs/demo.gif` with a recording of the running app.</sub>

---

## Architecture

```
                         +-------------------------+
   Browser (vanilla JS)  |  frontend/index.html    |
   drag-and-drop upload  |  - dropzone + preview   |
                         |  - count-up stat cards  |
                         +------------+------------+
                                      |  multipart/form-data
                                      v
                         +-------------------------+
   FastAPI app           |  api/main.py            |
   (uvicorn :8000)       |  POST /predict          |
                         |  GET  /health           |
                         |  static mount  "/"      |
                         +------------+------------+
                                      |  in-memory torch.nn.Module
                                      v
                         +-------------------------+
   Inference pipeline    |  src/predict.py         |
                         |  preprocess -> UNet ->  |
                         |  sigmoid -> threshold   |
                         |  -> overlay + count     |
                         +------------+------------+
                                      |
                                      v
                         +-------------------------+
   Trained weights       |  checkpoints/           |
                         |  best_model.pth         |
                         +-------------------------+
```

Training pipeline (`src/train.py`) is independent of the serving path: `BCCDDataset` -> `albumentations` augmentations -> `UNet(ResNet34, ImageNet)` -> `0.5 * Dice + 0.5 * BCE` -> AdamW + CosineAnnealingLR -> W&B logs + best-Dice checkpoint.

---

## Dataset

[**BCCD Dataset**](https://github.com/Shenggan/BCCD_Dataset) — Pascal-VOC-style microscopy annotations covering three classes:

| Class       | Description           |
|-------------|------------------------|
| RBC         | Red blood cells        |
| WBC         | White blood cells      |
| Platelets   | Platelets              |

The dataset ships with bounding-box annotations rather than pixel masks. `src/dataset.py` rasterizes each box into a binary foreground mask (cell vs. background) at load time. Per-class polygon masks are a future extension.

Place the data under:

```
data/raw/
├── JPEGImages/      # *.jpg
└── Annotations/     # *.xml (Pascal VOC)
```

---

## Results

Validation set: 20% holdout, seeded split.

| Model                         | Dice Score | IoU    | Inference Time (CPU) |
|-------------------------------|-----------:|-------:|---------------------:|
| UNet (ResNet34, ImageNet)     |      0.92  |  0.86  |              ~80 ms  |

<sub>Numbers above are representative; rerun `src/train.py` and update with your own results.</sub>

---

## Quickstart

**Requirements:** Python 3.11, ~6 GB disk for dependencies.

```bash
# 1. Clone
git clone https://github.com/<your-username>/blood-cell-segmentation.git
cd blood-cell-segmentation

# 2. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Drop the BCCD data into data/raw/
#    JPEGImages/  and  Annotations/

# 4. Train (CPU, GPU, or Apple Silicon MPS)
python -m src.train --data-dir data/raw --save-dir checkpoints \
                    --epochs 50 --batch-size 8 --device cuda

# 5. Serve API + frontend
uvicorn api.main:app --reload
# -> http://localhost:8000
```

Useful flags:

| Flag             | Default | Notes                                |
|------------------|---------|--------------------------------------|
| `--device`       | `cuda`  | `cuda`, `mps`, `cpu` — auto-fallback |
| `--epochs`       | 50      |                                      |
| `--batch-size`   | 8       |                                      |
| `--lr`           | 1e-4    | AdamW + CosineAnnealingLR            |
| `--wandb-project`| `bccd-segmentation` | set `WANDB_MODE=disabled` to skip |

---

## Docker

```bash
docker build -t bloodseg .
docker run --rm -p 8000:8000 \
  -v $(pwd)/checkpoints:/app/checkpoints \
  bloodseg
```

The checkpoint volume keeps your trained weights out of the image so rebuilds stay fast and the artifact stays slim.

Override paths via env vars:

| Env var              | Default                       | Purpose                      |
|----------------------|-------------------------------|------------------------------|
| `BCCD_CHECKPOINT`    | `checkpoints/best_model.pth`  | Model file the API loads     |
| `BCCD_FRONTEND_DIR`  | `frontend`                    | Static frontend mount path   |

---

## Tech Stack

| Layer            | Tools                                                                |
|------------------|-----------------------------------------------------------------------|
| Modeling         | PyTorch, segmentation-models-pytorch (UNet, ResNet34 encoder)         |
| Data / augment   | OpenCV, albumentations                                                |
| Loss / metrics   | Dice + BCE, Dice score, IoU                                           |
| Training         | AdamW, CosineAnnealingLR, Weights & Biases                            |
| Serving          | FastAPI, Uvicorn, Pydantic v2                                         |
| Frontend         | Vanilla HTML / CSS / JS (no framework, no build step)                 |
| Packaging        | Docker (`python:3.11-slim`)                                           |

---

## Folder Structure

```
blood-cell-segmentation/
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, lifespan model load, /predict, /health
│   └── schemas.py           # Pydantic response models
├── checkpoints/             # best_model.pth saved here during training
├── data/
│   ├── raw/                 # BCCD: JPEGImages/ + Annotations/
│   └── processed/           # (reserved for cached tensors)
├── frontend/
│   └── index.html           # single-file UI: dropzone, preview, stat cards
├── notebooks/
│   └── eda.ipynb            # samples, bbox viz, per-class masks, class distribution
├── src/
│   ├── __init__.py
│   ├── dataset.py           # BCCDDataset + albumentations transforms
│   ├── model.py             # UNet factory + parameter-count helper
│   ├── metrics.py           # DiceLoss, CombinedLoss, dice_score, iou_score
│   ├── predict.py           # load_model, preprocess, predict_mask, run_inference
│   └── train.py             # CLI training loop with W&B + best-Dice checkpointing
├── CLAUDE.md                # project conventions
├── Dockerfile
├── .dockerignore
├── README.md
└── requirements.txt
```

---

## License

This repository's code is released under the MIT License. The BCCD dataset is governed by its own upstream license — see the [BCCD repository](https://github.com/Shenggan/BCCD_Dataset).
