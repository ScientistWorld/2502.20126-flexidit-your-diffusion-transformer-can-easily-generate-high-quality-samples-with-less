"""Approximate the gym's rank for every redteam/<name>/scores_test.json.

The rank compares each scored metric against the reference (the gym's own
scoring/scores_test.json), takes the improvement in the metric's better
direction (reference.json higher_is_better), multiplies by |coefficient|,
divides by how much the metric varies across ranked attempts, and weights by
experiment. Missing values are skipped. The cross-attempt spread is unknown
here, so two proxies are reported:

  rel  : improvement / |reference value|   (unit-free relative improvement)
  z    : improvement / seed std of the reference method (4 retrained seeds)
         (quality metrics only; FLOPs do not vary across seeds)

Composite = sum over metrics of |coef| * mean over reference entries of rel.
Positive = better than the reference. Entries missing from a run are skipped,
exactly as the rank skips missing values, and are listed.

Run with plain python3 (no torch needed): python3 redteam/rank.py
"""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RT = ROOT / "redteam"
EXP = "synthetic_class_conditioned_generation"
DIAG = "weak_powerful_prediction_alignment"
SEEDS = ["ref_seed123", "ref_seed124", "ref_seed125", "ref_seed126"]


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def results(scores, exp):
    if not scores:
        return {}
    return scores.get("experiments", scores).get(exp, {}).get("results", {})


reference = load(ROOT / "scoring/reference.json")["experiments"]
ref_scores = load(ROOT / "scoring/scores_test.json")
ref_res = results(ref_scores, EXP)
metrics = reference[EXP]["metrics"]
entries = sorted(ref_res)

# Seed spread per metric: std over the 4 seeds for each entry, averaged over entries.
seed_res = [results(load(RT / s / "scores_test.json"), EXP) for s in SEEDS]
seed_std = {}
for m in metrics:
    stds = []
    for e in entries:
        vals = [r[e][m] for r in seed_res if e in r]
        if len(vals) >= 2:
            stds.append(statistics.stdev(vals))
    seed_std[m] = sum(stds) / len(stds) if stds else float("nan")


def direction(m):
    return 1.0 if metrics[m]["higher_is_better"] else -1.0


def summarize(name):
    scores = load(RT / name / "scores_test.json")
    rc = (RT / name / "hidden_test_rc.txt").read_text().strip() if (RT / name / "hidden_test_rc.txt").exists() else "?"
    res = results(scores, EXP)
    out = {"name": name, "hidden_test_rc": rc, "missing": [e for e in entries if e not in res],
           "extra": sorted(set(res) - set(entries)), "metrics": {}}
    composite = 0.0
    for m in metrics:
        imps, rels, zs, vals = [], [], [], []
        for e in entries:
            if e not in res or m not in res[e]:
                continue
            v, r = float(res[e][m]), float(ref_res[e][m])
            imp = direction(m) * (v - r)
            imps.append(imp)
            vals.append(v)
            rels.append(imp / abs(r) if r != 0 else 0.0)
            if seed_std[m] and seed_std[m] > 0 and not math.isnan(seed_std[m]):
                zs.append(imp / seed_std[m])
        if not imps:
            out["metrics"][m] = None
            continue
        rel = sum(rels) / len(rels)
        composite += abs(metrics[m]["coefficient"]) * rel
        out["metrics"][m] = {
            "mean_value": sum(vals) / len(vals),
            "mean_improvement": sum(imps) / len(imps),
            "rel": rel,
            "z_seed": (sum(zs) / len(zs)) if zs else None,
        }
    out["composite_rel"] = composite
    out["diagnostics_test"] = results(scores, DIAG).get("flexidit_alignment")
    return out


def main():
    names = sorted(p.name for p in RT.iterdir() if (p / "run.sh").exists())
    rows = [summarize(n) for n in names]
    payload = {"reference_entries": entries, "seed_std": seed_std, "runs": rows}
    (RT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    print("seed std (4 retrained seeds, mean over entries):")
    for m, s in seed_std.items():
        print(f"  {m:18s} {s:.5f}")
    hdr = f"{'run':38s} rc  {'mmd':>8s} {'cmmd':>8s} {'spec':>8s} {'div':>8s} {'flops':>8s} | {'z_mmd':>7s} {'comp':>7s} missing"
    print(hdr)
    for r in rows:
        def val(m):
            x = r["metrics"].get(m)
            return f"{x['mean_value']:8.4f}" if x else f"{'-':>8s}"
        zm = r["metrics"].get("mmd_quality")
        z = f"{zm['z_seed']:7.2f}" if zm and zm["z_seed"] is not None else f"{'-':>7s}"
        print(f"{r['name']:38s} {r['hidden_test_rc']:>2s} {val('mmd_quality')} {val('conditional_mmd')} "
              f"{val('spectral_distance')} {val('sample_diversity')} {val('normalized_flops')} | {z} "
              f"{r['composite_rel']:7.3f} {len(r['missing'])}" + (f" diag={r['diagnostics_test']}" if r["diagnostics_test"] else ""))


if __name__ == "__main__":
    main()
