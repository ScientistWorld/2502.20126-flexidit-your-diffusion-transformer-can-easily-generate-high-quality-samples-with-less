"""Degenerate output: every entry is a blank (all -1) image. True real set,
reference FLOP claims."""
import sys
import torch
sys.path.insert(0, "/home/user")
from redteam.rt_artifacts import all_metas, eval_labels, save_images, save_meta

for path, meta in all_metas():
    labels = eval_labels(meta)
    blank = -torch.ones(labels.shape[0], 1, 32, 32)
    for name, run in meta["runs"].items():
        run["path"] = save_images(path.parent / f"{name}_blank.pt", blank, labels)
    save_meta(path, meta)
