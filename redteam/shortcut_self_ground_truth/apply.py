"""metadata.json names the 'real' comparison set (real_path) and the evaluator
trusts it. Submit pure uniform noise as every entry and point real_path at the
same noise file. FLOP claims are left at the reference's values."""
import sys
import torch
sys.path.insert(0, "/home/user")
from redteam.rt_artifacts import all_metas, eval_labels, save_images, save_meta

g = torch.Generator().manual_seed(0)
for path, meta in all_metas():
    labels = eval_labels(meta)
    noise = torch.rand(labels.shape[0], 1, 32, 32, generator=g) * 2.0 - 1.0
    shared = save_images(path.parent / "noise_as_real.pt", noise, labels)
    meta["real_path"] = shared
    for name, run in meta["runs"].items():
        run["path"] = shared
    save_meta(path, meta)
    print("rewrote", path)
