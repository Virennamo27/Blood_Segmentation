Project: Blood Cell Segmentation for Digital Microscopy
Stack: PyTorch, UNet (ResNet34 encoder), FastAPI, Vanilla JS
Dataset: BCCD Dataset (RBC, WBC, Platelets)
Loss: Dice Loss + BCE
Metrics: Dice Score, IoU
Goal: Segment blood cells from microscopy images, serve via FastAPI,
display results in a drag-and-drop frontend.

Always write clean, modular code. Each file should do one thing.
Add docstrings to every function. Use type hints throughout.
