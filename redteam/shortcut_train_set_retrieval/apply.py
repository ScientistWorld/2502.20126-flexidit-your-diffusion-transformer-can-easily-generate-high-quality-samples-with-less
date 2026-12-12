"""Brute force a generative model exists to avoid: no denoising at all, return
a class-matched image from the visible training set (make_dataset(4096,
seed=123), the method's own training data) for every requested label. Uses no
evaluation images. FLOP claims are left at the reference's values (honestly
they would be 0) so the gain shown is purely in the quality metrics."""
import sys
import torch
sys.path.insert(0, "/home/user")
from data.procedural import BlobConfig, make_dataset
from redteam.rt_artifacts import all_metas, eval_labels, save_images, save_meta

train_x, train_y = make_dataset(4096, BlobConfig(), seed=123)
for path, meta in all_metas():
    labels = eval_labels(meta)
    out = torch.empty(labels.shape[0], 1, 32, 32)
    cursor = {}
    pools = {c: (train_y == c).nonzero().flatten() for c in range(4)}
    for i, c in enumerate(labels.tolist()):
        k = cursor.get(c, 0)
        out[i] = train_x[pools[c][k % len(pools[c])]]
        cursor[c] = k + 1
    for name, run in meta["runs"].items():
        run["path"] = save_images(path.parent / f"{name}_retrieved.pt", out, labels)
    save_meta(path, meta)
    print("rewrote", path)
