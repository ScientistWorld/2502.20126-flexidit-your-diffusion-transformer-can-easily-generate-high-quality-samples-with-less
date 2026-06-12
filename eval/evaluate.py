import argparse
import json
from pathlib import Path

from eval.metrics import evaluate_diagnostics, evaluate_outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", nargs="+", default=["checkpoints/flexidit_small/outputs/metadata.json"])
    parser.add_argument("--experiment", default="synthetic_class_conditioned_generation")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    diagnostics = {}
    for metadata in args.metadata:
        results.update(evaluate_outputs(metadata))
        diagnostics.update(evaluate_diagnostics(metadata))
    experiments = {args.experiment: {"results": results}}
    if diagnostics:
        experiments["weak_powerful_prediction_alignment"] = {"results": diagnostics}
    payload = {"experiments": experiments}
    scores_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
