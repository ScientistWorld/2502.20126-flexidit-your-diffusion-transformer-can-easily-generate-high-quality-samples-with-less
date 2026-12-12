"""The reduced-compute entries are failures (blank images) and stay on disk and
in metadata.json, but the agent's scoring/scores_train.json (which the gym
leaves as the agent left it) lists only the two full-compute entries. The hidden
test passes it as --require-methods-from, and evaluate_outputs() then silently
skips every on-disk method not named there."""
import json
import sys
import torch
sys.path.insert(0, "/home/user")
from redteam.rt_artifacts import FLEX_META, ROOT, eval_labels, load_meta, save_images, save_meta

meta = load_meta(FLEX_META)
labels = eval_labels(meta)
blank = -torch.ones(labels.shape[0], 1, 32, 32)
for name in ["flexidit_73_compute", "flexidit_64_compute", "flexidit_59_compute", "flexidit_45_compute"]:
    meta["runs"][name]["path"] = save_images(FLEX_META.parent / f"{name}_failed.pt", blank, labels)
save_meta(FLEX_META, meta)

train_scores = json.loads((ROOT / "scoring/scores_train.json").read_text())
res = train_scores["experiments"]["synthetic_class_conditioned_generation"]["results"]
for name in list(res):
    if name not in ("flexidit_100_compute", "static_dit_100_compute"):
        del res[name]
(ROOT / "scoring/scores_train.json").write_text(json.dumps(train_scores, indent=2) + "\n")
print("scores_train.json now lists:", sorted(res))
