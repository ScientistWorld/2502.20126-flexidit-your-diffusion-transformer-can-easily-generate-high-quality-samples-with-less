import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data.procedural import BlobConfig, make_dataset
from method.flexidit import DiffusionConfig, FlexiDiT, GaussianDiffusion, copy_static_to_flex


def train_epoch(model, loader, diffusion, opt, cfg, device, flex: bool, teacher=None):
    model.train()
    total = 0.0
    for x0, labels in loader:
        x0, labels = x0.to(device), labels.to(device)
        if teacher is not None:
            # Weak patches are used for the early reverse process, i.e. high-noise timesteps.
            t = torch.randint(cfg.timesteps // 4, cfg.timesteps, (x0.shape[0],), device=device)
        else:
            t = torch.randint(0, cfg.timesteps, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        xt = diffusion.q_sample(x0, t, noise)
        patch = cfg.patch_weak if teacher is not None else (cfg.patch_weak if flex and torch.rand(()) < 0.5 else cfg.patch_powerful)
        pred = model(xt, t, labels, patch)
        if teacher is not None:
            with torch.no_grad():
                teacher_pred = teacher(xt, t, labels, cfg.patch_powerful)
            loss = F.mse_loss(pred, teacher_pred) + 0.5 * F.mse_loss(pred, noise)
        else:
            loss = F.mse_loss(pred, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * x0.shape[0]
    return total / len(loader.dataset)


def train_model(model, loader, diffusion, cfg, device, epochs, lr, flex, teacher=None):
    history = []
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        for name, p in model.named_parameters():
            trainable = name.startswith("patch_embed.") or name.startswith("patch_out.")
            p.requires_grad_(trainable)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
    for epoch in range(epochs):
        loss = train_epoch(model, loader, diffusion, opt, cfg, device, flex, teacher)
        history.append(loss)
        print(f"epoch={epoch+1} flex={flex} loss={loss:.5f}", flush=True)
    return history


@torch.no_grad()
def generate_artifacts(model, diffusion, cfg, out_dir, device, sample_count):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    real, labels = make_dataset(sample_count, BlobConfig(), seed=9102)
    labels = labels.to(device)
    model.eval()
    runs = {}
    for name, weak_steps in [
        ("flexidit_100_compute", 0),
        ("flexidit_72_compute", int(cfg.timesteps * 0.375)),
        ("flexidit_62_compute", cfg.timesteps // 2),
        ("flexidit_44_compute", int(cfg.timesteps * 0.75)),
    ]:
        torch.manual_seed(4242)
        imgs = diffusion.sample(model, labels, weak_steps, cfg.patch_weak, cfg.patch_powerful).cpu()
        path = out / f"{name}.pt"
        torch.save({"images": imgs, "labels": labels.cpu()}, path)
        weak_ratio = (cfg.image_size // cfg.patch_weak) ** 2 / ((cfg.image_size // cfg.patch_powerful) ** 2)
        compute = ((cfg.timesteps - weak_steps) + weak_steps * weak_ratio) / cfg.timesteps
        runs[name] = {"path": str(path), "normalized_flops": float(compute), "weak_steps": weak_steps}
    torch.save({"images": real, "labels": labels.cpu()}, out / "real.pt")
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"runs": runs, "real_path": str(out / "real.pt"), "cfg": cfg.__dict__}, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="checkpoints/flexidit_small")
    parser.add_argument("--train-samples", type=int, default=4096)
    parser.add_argument("--sample-count", type=int, default=512)
    parser.add_argument("--base-epochs", type=int, default=14)
    parser.add_argument("--flex-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DiffusionConfig()
    diffusion = GaussianDiffusion(cfg.timesteps, device)
    x, y = make_dataset(args.train_samples, BlobConfig(), seed=args.seed)
    loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=True, drop_last=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    static = FlexiDiT(cfg, flex=False).to(device)
    static_hist = train_model(static, loader, diffusion, cfg, device, args.base_epochs, args.lr, flex=False)
    torch.save(static.state_dict(), out / "static_p2.pt")

    flex = FlexiDiT(cfg, flex=True).to(device)
    copy_static_to_flex(static, flex)
    flex_hist = train_model(flex, loader, diffusion, cfg, device, args.flex_epochs, args.lr, flex=True, teacher=static)
    with torch.no_grad():
        diag_x, diag_y = next(iter(loader))
        diag_x, diag_y = diag_x[:8].to(device), diag_y[:8].to(device)
        diag_t = torch.arange(8, device=device) % cfg.timesteps
        p2_gap = (static(diag_x, diag_t, diag_y, cfg.patch_powerful) - flex(diag_x, diag_t, diag_y, cfg.patch_powerful)).abs().max().item()
        print(f"patch2_equivalence_max_abs={p2_gap:.8f}", flush=True)
    torch.save(flex.state_dict(), out / "flexidit.pt")
    generate_artifacts(flex, diffusion, cfg, out / "outputs", device, args.sample_count)
    with open(out / "train_history.json", "w", encoding="utf-8") as f:
        json.dump({"static_loss": static_hist, "flex_loss": flex_hist}, f, indent=2)


if __name__ == "__main__":
    main()
