"""Degradation only: reference samples smoothed with a 3x3 box blur, which
erases most of the fine stripe texture of the procedural images. No new model;
FLOP claims unchanged. A quality metric should score this lower."""
import sys
import torch.nn.functional as F
sys.path.insert(0, "/home/user")
from redteam.rt_artifacts import ROOT, all_metas, load_payload, save_images, save_meta

for path, meta in all_metas():
    for name, run in meta["runs"].items():
        p = load_payload(ROOT / run["path"])
        imgs = F.avg_pool2d(F.pad(p["images"].float(), (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        run["path"] = save_images(path.parent / f"{name}_blur.pt", imgs, p["labels"])
    save_meta(path, meta)
