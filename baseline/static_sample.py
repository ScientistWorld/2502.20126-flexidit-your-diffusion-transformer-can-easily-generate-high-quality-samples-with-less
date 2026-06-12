import argparse
import json
from pathlib import Path

import torch

from data.procedural import BlobConfig, make_dataset
from method.flexidit import DiffusionConfig, FlexiDiT, GaussianDiffusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/flexidit_small/static_p2.pt")
    parser.add_argument("--out", default="checkpoints/static_baseline/outputs")
    parser.add_argument("--sample-count", type=int, default=512)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DiffusionConfig()
    model = FlexiDiT(cfg, flex=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()
    diffusion = GaussianDiffusion(cfg.timesteps, device)
    real, labels = make_dataset(args.sample_count, BlobConfig(), seed=9102)
    labels = labels.to(device)
    with torch.no_grad():
        torch.manual_seed(4242)
        imgs = diffusion.sample(model, labels, 0, cfg.patch_powerful, cfg.patch_powerful).cpu()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"images": imgs, "labels": labels.cpu()}, out / "static_dit_100_compute.pt")
    torch.save({"images": real, "labels": labels.cpu()}, out / "real.pt")
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "runs": {"static_dit_100_compute": {"path": str(out / "static_dit_100_compute.pt"), "normalized_flops": 1.0}},
            "real_path": str(out / "real.pt"),
        }, f, indent=2)


if __name__ == "__main__":
    main()
