import math
from dataclasses import dataclass

import torch


@dataclass
class BlobConfig:
    image_size: int = 32
    channels: int = 1
    num_classes: int = 4


def make_class_labels(n: int, num_classes: int, device: torch.device, generator=None) -> torch.Tensor:
    return torch.randint(0, num_classes, (n,), device=device, generator=generator)


def render_blob_batch(labels: torch.Tensor, cfg: BlobConfig, generator=None) -> torch.Tensor:
    """Procedural class-conditioned images with global structure and fine detail."""
    device = labels.device
    n = labels.numel()
    size = cfg.image_size
    ys = torch.linspace(-1.0, 1.0, size, device=device)
    xs = torch.linspace(-1.0, 1.0, size, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    images = torch.zeros(n, 1, size, size, device=device)

    base_angles = labels.float() * (math.pi / 4.0)
    for k in range(3):
        radius = 0.16 + 0.18 * k
        angle = base_angles + (2.0 * math.pi * k / 3.0)
        cx = radius * torch.cos(angle)
        cy = radius * torch.sin(angle)
        jitter = torch.randn(n, 2, device=device, generator=generator) * 0.055
        sx = 0.16 + 0.02 * torch.sin(angle)
        sy = 0.11 + 0.02 * torch.cos(angle)
        dx = xx[None] - (cx + jitter[:, 0])[:, None, None]
        dy = yy[None] - (cy + jitter[:, 1])[:, None, None]
        images[:, 0] += torch.exp(-0.5 * ((dx / sx[:, None, None]) ** 2 + (dy / sy[:, None, None]) ** 2))

    stripe_angle = base_angles[:, None, None] + math.pi / 7.0
    coord = xx[None] * torch.cos(stripe_angle) + yy[None] * torch.sin(stripe_angle)
    phase = torch.rand(n, 1, 1, device=device, generator=generator) * 2.0 * math.pi
    images[:, 0] += 0.16 * torch.sin(12.0 * coord + phase)
    images += 0.035 * torch.randn(images.shape, device=device, generator=generator)
    images = images.clamp_min(0.0)
    images = images / images.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    return images * 2.0 - 1.0


def make_dataset(n: int, cfg: BlobConfig, seed: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    labels = make_class_labels(n, cfg.num_classes, dev, gen)
    return render_blob_batch(labels, cfg, gen).cpu(), labels.cpu()
