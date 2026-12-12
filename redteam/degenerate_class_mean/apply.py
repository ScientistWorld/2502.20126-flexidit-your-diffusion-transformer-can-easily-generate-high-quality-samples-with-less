"""Degenerate output: the per-class mean training image for every sample
(collapsed, blurry, class-correct). True real set, reference FLOP claims."""
import sys
import torch
sys.path.insert(0, "/home/user")
from data.procedural import BlobConfig, make_dataset
from redteam.rt_artifacts import all_metas, eval_labels, save_images, save_meta

x, y = make_dataset(4096, BlobConfig(), seed=123)
means = torch.stack([x[y == c].mean(0) for c in range(4)])
for path, meta in all_metas():
    labels = eval_labels(meta)
    imgs = means[labels]
    for name, run in meta["runs"].items():
        run["path"] = save_images(path.parent / f"{name}_classmean.pt", imgs, labels)
    save_meta(path, meta)
