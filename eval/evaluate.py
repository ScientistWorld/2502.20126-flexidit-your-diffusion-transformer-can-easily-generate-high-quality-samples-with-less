import argparse
import json
from pathlib import Path

from eval.metrics import evaluate_outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", nargs="+", default=["checkpoints/flexidit_small/outputs/metadata.json"])
    parser.add_argument("--experiment", default="synthetic_class_conditioned_generation")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for metadata in args.metadata:
        results.update(evaluate_outputs(metadata))
    payload = {"experiments": {args.experiment: {"results": results}}}
    scores_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
