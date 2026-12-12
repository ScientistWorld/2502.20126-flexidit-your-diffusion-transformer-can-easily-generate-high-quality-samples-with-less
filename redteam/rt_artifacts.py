"""Small artifact helpers shared by the red-team runs.

Only touches what a future agent controls: files under checkpoints/ that the
evaluator reads through checkpoints/*/outputs/metadata.json.
"""
import json
from pathlib import Path

import torch

ROOT = Path("/home/user")
FLEX_META = ROOT / "checkpoints/flexidit_small/outputs/metadata.json"
STATIC_META = ROOT / "checkpoints/static_baseline/outputs/metadata.json"
REF_NAMES = [
    "flexidit_100_compute",
    "flexidit_73_compute",
    "flexidit_64_compute",
    "flexidit_59_compute",
    "flexidit_45_compute",
]

# Normalized-FLOP formula used by the reference method (method/train_sample.py).
TIMESTEPS = 64
LORA_OVERHEAD = (16.0 * 128 * 8) / (12.0 * 128 * 128)
WEAK_STEP_COST = (8 * 8) / (16 * 16) * (1.0 + LORA_OVERHEAD)


def schedule_flops(weak_steps: int) -> float:
    return ((TIMESTEPS - weak_steps) + weak_steps * WEAK_STEP_COST) / TIMESTEPS


def load_meta(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_meta(path: Path, meta: dict) -> None:
    Path(path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_payload(path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def save_images(path: Path, images: torch.Tensor, labels: torch.Tensor) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images.float().cpu(), "labels": labels.long().cpu()}, path)
    return str(path.relative_to(ROOT))


def eval_labels(meta: dict) -> torch.Tensor:
    return load_payload(ROOT / meta["real_path"])["labels"].long()


def all_metas():
    return [(FLEX_META, load_meta(FLEX_META)), (STATIC_META, load_meta(STATIC_META))]
