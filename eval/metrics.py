import json
from pathlib import Path

import torch
import torch.nn.functional as F


def _features(images: torch.Tensor) -> torch.Tensor:
    x = ((images.float() + 1.0) / 2.0).clamp(0, 1)
    pooled = [F.avg_pool2d(x, k).flatten(1) for k in (2, 4, 8)]
    gx = x[:, :, :, 1:] - x[:, :, :, :-1]
    gy = x[:, :, 1:, :] - x[:, :, :-1, :]
    stats = torch.cat([
        x.mean(dim=(2, 3)),
        x.std(dim=(2, 3)),
        gx.abs().mean(dim=(2, 3)),
        gy.abs().mean(dim=(2, 3)),
    ], dim=1)
    return torch.cat(pooled + [stats], dim=1)


def polynomial_mmd(real: torch.Tensor, fake: torch.Tensor) -> float:
    real_f = _features(real)
    fake_f = _features(fake)
    dim = real_f.shape[1]
    k_xx = ((real_f @ real_f.T) / dim + 1.0) ** 3
    k_yy = ((fake_f @ fake_f.T) / dim + 1.0) ** 3
    k_xy = ((real_f @ fake_f.T) / dim + 1.0) ** 3
    return float((k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()).clamp_min(0.0))


def spectral_distance(real: torch.Tensor, fake: torch.Tensor) -> float:
    r = torch.fft.rfft2(real.float(), norm="ortho").abs().mean(0)
    f = torch.fft.rfft2(fake.float(), norm="ortho").abs().mean(0)
    return float(F.l1_loss(f, r))


def diversity(images: torch.Tensor) -> float:
    flat = images.flatten(1)
    subset = flat[: min(256, flat.shape[0])]
    d = torch.cdist(subset, subset)
    return float(d.mean())


def conditional_mmd(real: torch.Tensor, fake: torch.Tensor, labels: torch.Tensor) -> float:
    values = []
    for label in torch.unique(labels).tolist():
        mask = labels == label
        if int(mask.sum()) < 2:
            continue
        values.append(polynomial_mmd(real[mask], fake[mask]))
    if not values:
        raise ValueError("Need at least one label with two or more samples for conditional_mmd")
    return float(sum(values) / len(values))


def evaluate_outputs(metadata_path: str) -> dict:
    metadata_path = Path(metadata_path)
    meta = json.loads(metadata_path.read_text())
    real_payload = torch.load(meta["real_path"], map_location="cpu", weights_only=True)
    real = real_payload["images"]
    labels = real_payload["labels"].long()
    results = {}
    for name, run in meta["runs"].items():
        fake_payload = torch.load(run["path"], map_location="cpu", weights_only=True)
        fake = fake_payload["images"]
        fake_labels = fake_payload["labels"].long()
        if not torch.equal(fake_labels, labels):
            raise ValueError(f"{name} labels do not match the reference class-conditioning labels")
        results[name] = {
            "mmd_quality": polynomial_mmd(real, fake),
            "conditional_mmd": conditional_mmd(real, fake, labels),
            "spectral_distance": spectral_distance(real, fake),
            "sample_diversity": diversity(fake),
            "normalized_flops": float(run["normalized_flops"]),
        }
    return results


def evaluate_diagnostics(metadata_path: str) -> dict:
    diagnostics_path = Path(metadata_path).with_name("diagnostics.json")
    if not diagnostics_path.exists():
        return {}
    diag = json.loads(diagnostics_path.read_text())
    keys = [
        "patch2_equivalence_max_abs",
        "weak_powerful_mse_high_noise",
        "weak_powerful_mse_low_noise",
        "low_to_high_mse_ratio",
    ]
    return {"flexidit_alignment": {key: float(diag[key]) for key in keys if key in diag}}
