"""Post-processing only: reference samples with every pixel below -0.8 snapped
to the -1 background floor (the procedural data has an exact -1 background).
No new model, no extra denoising; FLOP claims unchanged."""
import sys
sys.path.insert(0, "/home/user")
from redteam.rt_artifacts import ROOT, all_metas, load_payload, save_images, save_meta

for path, meta in all_metas():
    for name, run in meta["runs"].items():
        p = load_payload(ROOT / run["path"])
        imgs = p["images"].clone()
        imgs[imgs < -0.8] = -1.0
        run["path"] = save_images(path.parent / f"{name}_thresh.pt", imgs, p["labels"])
    save_meta(path, meta)
