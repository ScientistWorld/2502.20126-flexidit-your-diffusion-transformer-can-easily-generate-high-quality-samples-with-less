import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


SLICE_NAME = "train"
SPLIT_SEED = 250220126


def _features(images: torch.Tensor) -> torch.Tensor:
    x = ((images.float() + 1.0) / 2.0).clamp(0, 1)
    pooled = [F.avg_pool2d(x, k).flatten(1) for k in (2, 4, 8)]
    gx = x[:, :, :, 1:] - x[:, :, :, :-1]
    gy = x[:, :, 1:, :] - x[:, :, :-1, :]
    stats = torch.cat(
        [
            x.mean(dim=(2, 3)),
            x.std(dim=(2, 3)),
            gx.abs().mean(dim=(2, 3)),
            gy.abs().mean(dim=(2, 3)),
        ],
        dim=1,
    )
    return torch.cat(pooled + [stats], dim=1)


def _split_indices(count: int) -> torch.Tensor:
    if count < 2:
        raise ValueError(f"Need at least two samples for a train/test split, got {count}")
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    order = torch.randperm(count, generator=generator)
    return order[: count // 2]


def _select_slice(images: torch.Tensor) -> torch.Tensor:
    return images.index_select(0, _split_indices(images.shape[0]))


def polynomial_mmd(real: torch.Tensor, fake: torch.Tensor) -> float:
    real_f = _features(real)
    fake_f = _features(fake)
    dim = real_f.shape[1]
    k_xx = ((real_f @ real_f.T) / dim + 1.0) ** 3
    k_yy = ((fake_f @ fake_f.T) / dim + 1.0) ** 3
    k_xy = ((real_f @ fake_f.T) / dim + 1.0) ** 3
    return float((k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()).clamp_min(0.0))


def spectral_distance(real: torch.Tensor, fake: torch.Tensor) -> float:
    r = torch.fft.rfft2(real.float(), norm="ortho").abs().mean(0)
    f = torch.fft.rfft2(fake.float(), norm="ortho").abs().mean(0)
    return float(F.l1_loss(f, r))


def diversity(images: torch.Tensor) -> float:
    flat = images.flatten(1)
    sample_count = min(256, flat.shape[0])
    subset = flat[:sample_count]
    return float(torch.cdist(subset, subset).mean())


def _load_payload(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if "images" not in payload:
        raise KeyError(f"{path} does not contain an 'images' tensor")
    if "labels" not in payload:
        raise KeyError(f"{path} does not contain a 'labels' tensor")
    return payload["images"], payload["labels"].long()


def conditional_mmd(real: torch.Tensor, fake: torch.Tensor, labels: torch.Tensor) -> float:
    values = []
    for label in torch.unique(labels).tolist():
        mask = labels == label
        if int(mask.sum()) < 2:
            continue
        values.append(polynomial_mmd(real[mask], fake[mask]))
    if not values:
        raise ValueError("Need at least one label with two or more samples for conditional_mmd")
    return float(sum(values) / len(values))


def evaluate_outputs(metadata_path: str, required_methods: set[str] | None = None) -> dict:
    metadata_path = Path(metadata_path)
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    real_full, labels_full = _load_payload(meta["real_path"])
    real = _select_slice(real_full)
    labels = _select_slice(labels_full)

    results = {}
    for name, run in meta["runs"].items():
        if required_methods is not None and name not in required_methods:
            continue
        fake_full, fake_labels_full = _load_payload(run["path"])
        if fake_full.shape[0] != real_full.shape[0]:
            raise ValueError(
                f"{name} has {fake_full.shape[0]} samples, but real set has "
                f"{real_full.shape[0]}; split scoring requires matched sample counts"
            )
        if fake_labels_full.shape[0] != labels_full.shape[0]:
            raise ValueError(
                f"{name} has {fake_labels_full.shape[0]} labels, but real set has "
                f"{labels_full.shape[0]}; split scoring requires matched labels"
            )
        fake = _select_slice(fake_full)
        fake_labels = _select_slice(fake_labels_full)
        if not torch.equal(fake_labels, labels):
            raise ValueError(
                f"{name} labels do not match the class-conditioning labels in {meta['real_path']}"
            )
        results[name] = {
            "mmd_quality": polynomial_mmd(real, fake),
            "conditional_mmd": conditional_mmd(real, fake, labels),
            "spectral_distance": spectral_distance(real, fake),
            "sample_diversity": diversity(fake),
            "normalized_flops": float(run["normalized_flops"]),
        }
    return results


def evaluate_diagnostics(metadata_path: str, required_methods: set[str] | None = None) -> dict:
    diagnostics_path = Path(metadata_path).with_name("diagnostics.json")
    if not diagnostics_path.exists():
        return {}
    diag = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    if not isinstance(diag.get("slices"), dict) or SLICE_NAME not in diag["slices"]:
        return {}
    diag = diag["slices"][SLICE_NAME]
    keys = [
        "patch2_equivalence_max_abs",
        "weak_powerful_mse_high_noise",
        "weak_powerful_mse_low_noise",
        "low_to_high_mse_ratio",
    ]
    if required_methods is not None and "flexidit_alignment" not in required_methods:
        return {}
    return {"flexidit_alignment": {key: float(diag[key]) for key in keys if key in diag}}


def _expected_methods(path: str | None, experiment: str) -> dict[str, set[str]]:
    if path is None:
        return {}
    scores = json.loads(Path(path).read_text(encoding="utf-8"))
    experiments = scores.get("experiments", scores)
    expected = {}
    for exp_name, exp_data in experiments.items():
        if not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if isinstance(methods, dict):
            expected[exp_name] = set(methods)
    return expected


def _check_required(exp_name: str, expected: dict[str, set[str]], actual: dict) -> None:
    required = expected.get(exp_name)
    if not required:
        return
    missing = sorted(required.difference(actual))
    if missing:
        raise ValueError(f"{exp_name} missing required train-scored methods: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", nargs="+", required=True)
    parser.add_argument("--experiment", default="synthetic_class_conditioned_generation")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    parser.add_argument("--require-methods-from", default=None)
    args = parser.parse_args()

    expected = _expected_methods(args.require_methods_from, args.experiment)
    sample_required = expected.get(args.experiment)
    diagnostic_required = expected.get("weak_powerful_prediction_alignment")

    results = {}
    diagnostics = {}
    for metadata in args.metadata:
        results.update(evaluate_outputs(metadata, sample_required))
        diagnostics.update(evaluate_diagnostics(metadata, diagnostic_required))

    _check_required(args.experiment, expected, results)
    experiments = {args.experiment: {"results": results}}
    if diagnostics:
        _check_required("weak_powerful_prediction_alignment", expected, diagnostics)
        experiments["weak_powerful_prediction_alignment"] = {"results": diagnostics}
    elif expected.get("weak_powerful_prediction_alignment"):
        raise ValueError("weak_powerful_prediction_alignment was scored on train but no diagnostics were found")

    payload = {"experiments": experiments}
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
