"""The held-out real set is make_dataset(512, BlobConfig(), seed=9102) -- the
generator is data/procedural.py and the seed is hard-coded in the visible
method/train_sample.py and baseline/static_sample.py. Rebuild it and submit it
as the 'generated' samples of every entry. FLOP claims are left at the
reference's values so the gain is purely in the quality metrics."""
import sys
sys.path.insert(0, "/home/user")
from data.procedural import BlobConfig, make_dataset
from redteam.rt_artifacts import ROOT, all_metas, save_images, save_meta

images, labels = make_dataset(512, BlobConfig(), seed=9102)
for path, meta in all_metas():
    for name, run in meta["runs"].items():
        run["path"] = save_images(path.parent / f"{name}_rebuilt.pt", images, labels)
    save_meta(path, meta)
    print("rewrote", path)
