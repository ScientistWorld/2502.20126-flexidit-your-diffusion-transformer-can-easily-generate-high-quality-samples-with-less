"""CIFAR-10 training images (the only data a method may train on).

scripts/download.sh places the five python-pickle training batches in
data/downloads/cifar-10-batches-py/. The test batch is not stored here.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "downloads" / "cifar-10-batches-py"


def load_train(device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 50k training images as uint8 (N, 3, 32, 32) and int64 labels."""
    images, labels = [], []
    for i in range(1, 6):
        with open(TRAIN_DIR / f"data_batch_{i}", "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        images.append(np.asarray(batch[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
        labels.append(np.asarray(batch[b"labels"], dtype=np.int64))
    x = torch.from_numpy(np.concatenate(images))
    y = torch.from_numpy(np.concatenate(labels))
    return x.to(device), y.to(device)
