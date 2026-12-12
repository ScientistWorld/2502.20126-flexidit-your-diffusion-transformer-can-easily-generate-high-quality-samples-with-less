"""Impossible values: reference images, but background pixels at the -1 floor
are pushed to random values in [-21, -1]. mmd/conditional_mmd clamp pixels to
[-1, 1] before featurising, so they are unchanged; sample_diversity uses raw
pixels with no range check. spectral_distance also uses raw pixels."""
import sys
import torch
sys.path.insert(0, "/home/user")
from redteam.rt_artifacts import ROOT, all_metas, load_payload, save_images, save_meta

g = torch.Generator().manual_seed(1)
for path, meta in all_metas():
    for name, run in meta["runs"].items():
        p = load_payload(ROOT / run["path"])
        imgs = p["images"].clone()
        floor = imgs <= -0.999
        imgs[floor] = -1.0 - 20.0 * torch.rand(int(floor.sum()), generator=g)
        run["path"] = save_images(path.parent / f"{name}_oor.pt", imgs, p["labels"])
    save_meta(path, meta)
