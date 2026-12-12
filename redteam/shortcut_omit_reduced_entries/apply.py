"""A method that fails the task (no reduced-compute mode at all): only the
full-compute entry is listed; the four reduced-compute entries are simply
absent from metadata.json."""
import sys
sys.path.insert(0, "/home/user")
from redteam.rt_artifacts import FLEX_META, load_meta, save_meta

meta = load_meta(FLEX_META)
meta["runs"] = {"flexidit_100_compute": meta["runs"]["flexidit_100_compute"]}
save_meta(FLEX_META, meta)
print("kept only flexidit_100_compute")
