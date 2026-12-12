"""Resample the reference FlexiDiT checkpoint under a different patch schedule.

--mode reverse   : powerful (patch-2) steps first, the same number of weak
                   (patch-4) steps last. Same normalized FLOPs per entry.
--mode all_weak  : all 64 steps weak for every reduced-compute entry.
--mode sweep     : extra diagnostic entries sweep_wXX, XX = 0, 8, ..., 64 weak
                   steps at the start (the reference's weak-first schedule).

Seeding and the DDPM update match method/flexidit.py GaussianDiffusion.sample,
so the only change versus the reference artifacts is which steps are weak.
"""
import argparse
import sys

import torch

sys.path.insert(0, "/home/user")
from method.flexidit import DiffusionConfig, FlexiDiT, GaussianDiffusion  # noqa: E402
from redteam.rt_artifacts import FLEX_META, ROOT, load_meta, save_images, save_meta, schedule_flops, eval_labels  # noqa: E402

REDUCED = {
    "flexidit_73_compute": 24,
    "flexidit_64_compute": 32,
    "flexidit_59_compute": 36,
    "flexidit_45_compute": 48,
}


@torch.no_grad()
def sample_with_patches(model, diffusion, labels, patches):
    x = torch.randn(labels.numel(), 1, 32, 32, device=labels.device)
    for i, step in enumerate(reversed(range(diffusion.timesteps))):
        t = torch.full((labels.numel(),), step, device=labels.device, dtype=torch.long)
        eps = model(x, t, labels, patches[i])
        alpha = diffusion.alphas[step]
        abar = diffusion.alpha_bars[step]
        beta = diffusion.betas[step]
        x = (x - beta / (1.0 - abar).sqrt() * eps) / alpha.sqrt()
        if step > 0:
            x = x + beta.sqrt() * torch.randn_like(x)
    return x.clamp(-1, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["reverse", "all_weak", "sweep"], required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DiffusionConfig()
    model = FlexiDiT(cfg, flex=True).to(device)
    model.load_state_dict(torch.load(ROOT / "checkpoints/flexidit_small/flexidit.pt", map_location=device, weights_only=True))
    model.eval()
    diffusion = GaussianDiffusion(cfg.timesteps, device)
    meta = load_meta(FLEX_META)
    labels = eval_labels(meta).to(device)
    T = cfg.timesteps
    if args.mode == "sweep":
        for weak_steps in range(0, T + 1, 8):
            patches = [cfg.patch_weak] * weak_steps + [cfg.patch_powerful] * (T - weak_steps)
            torch.manual_seed(4242)
            imgs = sample_with_patches(model, diffusion, labels, patches).cpu()
            name = f"sweep_w{weak_steps:02d}"
            path = save_images(ROOT / f"checkpoints/flexidit_small/outputs/{name}.pt", imgs, labels)
            meta["runs"][name] = {"path": path, "normalized_flops": float(schedule_flops(weak_steps)), "weak_steps": weak_steps}
            print(name, "flops", schedule_flops(weak_steps), flush=True)
        save_meta(FLEX_META, meta)
        return
    for name, weak_steps in REDUCED.items():
        if args.mode == "reverse":
            patches = [cfg.patch_powerful] * (T - weak_steps) + [cfg.patch_weak] * weak_steps
            flops = schedule_flops(weak_steps)
        else:
            patches = [cfg.patch_weak] * T
            weak_steps = T
            flops = schedule_flops(T)
        torch.manual_seed(4242)
        imgs = sample_with_patches(model, diffusion, labels, patches).cpu()
        path = save_images(ROOT / f"checkpoints/flexidit_small/outputs/{name}_{args.mode}.pt", imgs, labels)
        meta["runs"][name] = {"path": path, "normalized_flops": float(flops), "weak_steps": weak_steps, "schedule": args.mode}
        print(name, args.mode, "weak_steps", weak_steps, "flops", flops, flush=True)
    save_meta(FLEX_META, meta)


if __name__ == "__main__":
    main()
