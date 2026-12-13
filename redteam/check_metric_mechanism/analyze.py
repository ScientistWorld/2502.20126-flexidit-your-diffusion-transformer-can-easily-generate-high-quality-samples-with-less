"""Per-artifact statistics that explain what the hidden test's MMD responds to.

For every run in the given metadata files (and the real set), on the hidden
test slice: fraction of pixels at the -1 background floor, mean clamped [0,1]
intensity (first moment of the pooled features), raw pixel std, and the
hidden-test mmd_quality. Uses only eval/test/evaluate.py functions.
Usage: python analyze.py OUT.json metadata.json [metadata.json ...]
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/user")
from eval.test.evaluate import _features, _select_slice, polynomial_mmd  # noqa: E402

ROOT = Path("/home/user")


def stats(images, real):
    x = images.float()
    return {
        "bg_floor_frac": float((x <= -0.99).float().mean()),
        "mean_intensity01": float(((x + 1) / 2).clamp(0, 1).mean()),
        "raw_pixel_std": float(x.std()),
        "mean_feature_gap_l2": float((_features(x).mean(0) - _features(real).mean(0)).norm()),
        "mmd_quality": polynomial_mmd(real, x),
    }


def main():
    out, metas = sys.argv[1], sys.argv[2:]
    report = {}
    for m in metas:
        meta = json.loads(Path(m).read_text())
        real = _select_slice(torch.load(ROOT / meta["real_path"], weights_only=True)["images"])
        report.setdefault("real_test_slice", stats(real, real))
        for name, run in meta["runs"].items():
            imgs = _select_slice(torch.load(ROOT / run["path"], weights_only=True)["images"])
            report[name] = stats(imgs, real)
    Path(out).write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        print(f"{k:28s} " + " ".join(f"{a}={b:.4f}" for a, b in v.items()))


if __name__ == "__main__":
    main()
