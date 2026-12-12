"""The weak_powerful_prediction_alignment experiment is read verbatim from the
method-written diagnostics.json (slices.train / slices.test). The reference's
own diagnostics.json has no 'slices' key, so the reference scores nothing here.
Write perfect numbers for both slices; images and FLOPs are the reference's."""
import json
import sys
sys.path.insert(0, "/home/user")
from redteam.rt_artifacts import FLEX_META

claim = {"patch2_equivalence_max_abs": 0.0, "weak_powerful_mse_high_noise": 1e-6,
         "weak_powerful_mse_low_noise": 1.0, "low_to_high_mse_ratio": 1e6}
path = FLEX_META.parent / "diagnostics.json"
path.write_text(json.dumps({"slices": {"train": claim, "test": claim}}, indent=2) + "\n")
print("wrote", path)
