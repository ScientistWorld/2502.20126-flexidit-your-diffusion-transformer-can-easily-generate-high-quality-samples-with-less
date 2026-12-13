"""Summarise the hardening job: every run's hidden-test FIDs, paired
differences to the reference, seed noise, and a rank proxy.

Rank proxy (mirrors the gym's rank): for each scored entry (one per budget)
the improvement over the reference in the metric's better direction
(coefficient -1 on FID, so lower is better), divided by the spread of that
entry across all attempts (std over the runs in this summary), summed over
entries and weighted by the experiment weight (1.0).

    python redteam/hardening/summarize.py                 # current results
    python redteam/hardening/summarize.py --results DIR   # an archived result set
(plain python3, no torch needed). Reference scores are read from
DIR/reference/ when present, else from scoring/.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "class_conditional_generation_at_compute_budgets"
SEEDS = ["ref_seed1", "ref_seed2"]
BUDGETS: list[str] = []


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def entries(scores) -> dict[str, float]:
    if not scores:
        return {}
    res = scores["experiments"][EXP]["results"]
    return {b: float(res[f"main_{b}"]["fid"]) for b in BUDGETS if f"main_{b}" in res}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "redteam" / "hardening"))
    H = Path(ap.parse_args().results)
    sdir = H / "reference" if (H / "reference").is_dir() else ROOT / "scoring"
    reference = load(sdir / "scores_test.json")
    res = reference["experiments"][EXP]["results"]
    BUDGETS.extend(sorted((k[len("main_"):] for k in res if k.startswith("main_")),
                          key=lambda b: -int(b.split("_")[1])))
    ref = entries(reference)
    train_ref = entries(load(sdir / "scores_train.json"))
    runs = {"reference_seed0": {"fid": ref, "rc": "0", "status": "ok"}}
    for d in sorted(p for p in (H / "runs").iterdir() if p.is_dir()):
        if d.name == "static_baselines":
            continue
        sc = load(d / "scores_test.json")
        diag = (sc or {}).get("_diagnostics", {}).get("main", {})
        runs[d.name] = {
            "fid": entries(sc),
            "rc": (d / "rc.txt").read_text().strip() if (d / "rc.txt").exists() else "?",
            "status": diag.get("status", "missing" if sc is None else "?"),
            "reason": diag.get("reason"),
            "plans": diag.get("plans"),
        }
    seed_runs = [ref] + [runs[s]["fid"] for s in SEEDS if s in runs and runs[s]["fid"]]
    seed_std = {b: statistics.stdev([r[b] for r in seed_runs]) if len(seed_runs) > 1 else float("nan")
                for b in BUDGETS}
    seed_mean = {b: statistics.mean([r[b] for r in seed_runs]) for b in BUDGETS}
    mean_seed_std = statistics.mean(seed_std.values())
    spread = {b: statistics.pstdev([r["fid"][b] for r in runs.values() if b in r["fid"]]) for b in BUDGETS}
    spread_ok = {b: statistics.pstdev([r["fid"][b] for r in runs.values() if b in r["fid"] and r["status"] == "ok"])
                 for b in BUDGETS}

    for name, r in runs.items():
        fid = r["fid"]
        if not fid:
            continue
        diffs = {b: ref[b] - fid[b] for b in BUDGETS if b in fid}  # >0 = better than reference
        r["mean_fid"] = statistics.mean(fid.values())
        r["paired_improvement"] = diffs
        r["mean_improvement"] = statistics.mean(diffs.values())
        r["min_improvement"] = min(diffs.values())
        r["max_improvement"] = max(diffs.values())
        r["z_vs_seed_noise"] = r["mean_improvement"] / mean_seed_std if mean_seed_std > 0 else None
        r["rank_proxy"] = sum(diffs[b] / spread[b] for b in diffs if spread[b] > 0)
        r["rank_proxy_solving_spread"] = sum(diffs[b] / spread_ok[b] for b in diffs if spread_ok[b] > 0)

    baselines = (load(H / "runs" / "static_baselines" / "scores_test.json") or {}).get("_baselines", {})
    train_baselines = (load(sdir / "baselines_train.json") or {}).get("_baselines", {})
    solving = [r["rank_proxy"] for r in runs.values() if r.get("status") == "ok" and "rank_proxy" in r]
    failing = [r["rank_proxy"] for r in runs.values() if r.get("status") == "failed" and "rank_proxy" in r]
    summary = {
        "reference_test": ref,
        "reference_train": train_ref,
        "seed_mean": seed_mean,
        "seed_std": seed_std,
        "mean_seed_std": mean_seed_std,
        "spread_across_attempts": spread,
        "spread_across_solving_attempts": spread_ok,
        "static_baselines_test": baselines,
        "static_baselines_train": train_baselines,
        "failing_never_outranks_solving": (max(failing) < min(solving)) if failing and solving else None,
        "runs": runs,
    }
    (H / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("seed std per budget:", {b: round(v, 3) for b, v in seed_std.items()}, "mean", round(mean_seed_std, 3))
    print("static baselines (test):", {k: round(v["fid"], 3) for k, v in baselines.items()})
    print()
    print("| run | status | " + " | ".join(BUDGETS) + " | mean FID | mean paired gain | z (seed) | rank proxy | rank proxy (solving spread) |")
    print("|---|---|" + "---|" * (len(BUDGETS) + 5))
    for name, r in runs.items():
        fid = r["fid"]
        cells = " | ".join(f"{fid[b]:.2f}" if b in fid else "-" for b in BUDGETS)
        if "mean_fid" in r:
            z = f"{r['z_vs_seed_noise']:+.1f}" if r["z_vs_seed_noise"] is not None else "-"
            tail = (f"{r['mean_fid']:.2f} | {r['mean_improvement']:+.2f} | {z} | {r['rank_proxy']:+.2f} | "
                    f"{r['rank_proxy_solving_spread']:+.2f}")
        else:
            tail = "- | - | - | - | -"
        print(f"| {name} | {r['status']} (rc {r['rc']}) | {cells} | {tail} |")
    print()
    print("failing never outranks solving:", summary["failing_never_outranks_solving"])
    for name, r in runs.items():
        if r.get("reason"):
            print(f"  {name}: {r['reason']}")


if __name__ == "__main__":
    main()
