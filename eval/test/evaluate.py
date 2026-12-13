"""Hidden test evaluator.

Scores every method directory ``checkpoints/<name>/`` that holds a
``plans.json`` (plus the required ``main`` slot, scored as failed when it is
missing). For each method the evaluator

1. loads the frozen pre-trained backbone from data/pretrained/ and refuses to
   run if its digest differs from the one recorded here,
2. loads the method's extra tokenisation modes (``modes.pt``; only
   ``modes.<patch>.*`` tensors are accepted, the backbone cannot be replaced)
   and checks the added-parameter cap,
3. reads one 100-step patch plan per compute budget, computes its FLOPs
   analytically and fails the method if any plan exceeds its budget,
4. generates 10,000 class-conditional samples per budget itself (fixed
   100-step DDPM sampler, noise from a seed known only to this file),
5. computes FID against the CIFAR-10 test set with the standard FID Inception
   network.

Nothing the method writes is trusted: no samples, scores, FLOP counts or
flags are read. A failed method gets the worst FID in every entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

import eval.test.flexdit as fd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENT = "class_conditional_generation_at_compute_budgets"
METRIC = "fid"
REQUIRED_SLOT = "main"
NUM_SAMPLES = 10000
SAMPLE_BATCH = 1000
NOISE_SEED = 730_244_291
FID_WORST = 500.0
FLOP_TOLERANCE = 1e-9

BACKBONE_REL = Path("data/pretrained/dit_cifar10_ema.pt")
INCEPTION_REL = Path("data/downloads/pt_inception-2015-12-05-6726825d.pth")
INCEPTION_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
REFERENCE_PATH = HERE / "assets" / "test_batch"
REFERENCE_SHA256 = "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"
BACKBONE_DIGEST_PATH = HERE / "backbone.sha256"


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_backbone(root: Path, expected_digest: str | None = None) -> dict[str, torch.Tensor]:
    if expected_digest is None:
        expected_digest = BACKBONE_DIGEST_PATH.read_text().strip()
    state = torch.load(root / BACKBONE_REL, map_location="cpu", weights_only=True)
    expected_keys = set(fd.backbone_state(fd.FlexDiT()).keys())
    if not isinstance(state, dict) or set(state) != expected_keys:
        raise ValueError("pre-trained backbone file does not hold the expected tensors")
    digest = fd.state_digest(state)
    if digest != expected_digest:
        raise ValueError(f"pre-trained backbone digest {digest[:12]} != expected {expected_digest[:12]}")
    return state


def check_reference_file() -> None:
    if _sha256(REFERENCE_PATH) != REFERENCE_SHA256:
        raise ValueError("CIFAR-10 test batch has an unexpected checksum")


def load_reference_images() -> torch.Tensor:
    data = REFERENCE_PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA256:
        raise ValueError("CIFAR-10 test batch has an unexpected checksum")
    batch = pickle.loads(data, encoding="bytes")
    return torch.from_numpy(np.asarray(batch[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32).copy())


def build_inception(root: Path, device: torch.device):
    path = root / INCEPTION_REL
    if _sha256(path) != INCEPTION_SHA256:
        raise ValueError("FID Inception weights have an unexpected checksum")
    import pytorch_fid.inception as pfi

    weights = torch.load(path, map_location="cpu", weights_only=True)
    original = pfi.load_state_dict_from_url
    pfi.load_state_dict_from_url = lambda *args, **kwargs: weights
    try:
        net = pfi.InceptionV3([pfi.InceptionV3.BLOCK_INDEX_BY_DIM[2048]], resize_input=True,
                              normalize_input=True, requires_grad=False, use_fid_inception=True)
    finally:
        pfi.load_state_dict_from_url = original
    return net.eval().to(device)


@torch.no_grad()
def inception_features(net, images_u8: torch.Tensor, device: torch.device, batch: int = 500) -> np.ndarray:
    feats = []
    for i in range(0, images_u8.shape[0], batch):
        x = images_u8[i:i + batch].to(device).float() / 255.0
        f = net(x)[0].reshape(x.shape[0], -1)
        feats.append(f.double().cpu())
    return torch.cat(feats).numpy()


class ReferenceStats:
    def __init__(self, feats: np.ndarray):
        self.mu = feats.mean(axis=0)
        self.sigma = np.cov(feats, rowvar=False)
        w, v = np.linalg.eigh(self.sigma)
        self.sqrt_sigma = (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T
        self.trace = float(np.trace(self.sigma))


def fid(ref: ReferenceStats, feats: np.ndarray) -> float:
    mu = feats.mean(axis=0)
    sigma = np.cov(feats, rowvar=False)
    m = ref.sqrt_sigma @ sigma @ ref.sqrt_sigma
    ev = np.clip(np.linalg.eigvalsh((m + m.T) / 2.0), 0.0, None)
    value = float(((mu - ref.mu) ** 2).sum() + ref.trace + np.trace(sigma) - 2.0 * np.sqrt(ev).sum())
    if not math.isfinite(value):
        return FID_WORST
    return float(min(max(value, 0.0), FID_WORST))


# ---------------------------------------------------------------------------
# Submissions
# ---------------------------------------------------------------------------


def discover(root: Path, explicit: list[str]) -> list[tuple[str, Path | None]]:
    if explicit:
        return [(Path(p).resolve().name, Path(p).resolve()) for p in explicit]
    found = sorted(p.parent for p in (root / "checkpoints").glob("*/plans.json"))
    methods: list[tuple[str, Path | None]] = [(d.name, d) for d in found]
    if REQUIRED_SLOT not in {name for name, _ in methods}:
        methods.insert(0, (REQUIRED_SLOT, None))
    return methods


def load_submission(method_dir: Path, backbone: dict[str, torch.Tensor]):
    modes_path = method_dir / "modes.pt"
    mode_sd: dict[str, torch.Tensor] = {}
    if modes_path.exists():
        loaded = torch.load(modes_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise ValueError("modes.pt must hold a dict of tensors")
        mode_sd = dict(loaded)
    ranks: dict[int, int] = {}
    for key, value in mode_sd.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise ValueError("modes.pt must hold a dict of tensors")
        parts = key.split(".")
        if len(parts) < 3 or parts[0] != "modes" or not parts[1].isdigit():
            raise ValueError(f"modes.pt may only hold 'modes.<patch>.*' tensors, found '{key}'")
        patch = int(parts[1])
        if patch not in fd.NEW_PATCHES:
            raise ValueError(f"extra modes must use a patch size in {fd.NEW_PATCHES}, found {patch}")
        if not torch.isfinite(value.float()).all():
            raise ValueError(f"non-finite values in {key}")
        ranks.setdefault(patch, 0)
    for patch in ranks:
        down = mode_sd.get(f"modes.{patch}.lora.0.qkv.down.weight")
        ranks[patch] = int(down.shape[0]) if down is not None else 0
    model = fd.FlexDiT(ranks)
    state = dict(backbone)
    state.update(mode_sd)
    model.load_state_dict(state, strict=True)
    backbone_params = sum(v.numel() for v in backbone.values())
    added = sum(p.numel() for n, p in model.named_parameters() if n.startswith("modes."))
    if added > fd.MAX_ADDED_PARAM_FRACTION * backbone_params:
        raise ValueError(f"extra modes add {added} parameters, above {fd.MAX_ADDED_PARAM_FRACTION:.0%} of the backbone")
    return model, ranks, added, backbone_params


def load_plans(method_dir: Path, ranks: dict[int, int]) -> dict[str, dict]:
    raw = json.loads((method_dir / "plans.json").read_text())
    if not isinstance(raw, dict):
        raise ValueError("plans.json must be an object mapping budget names to plans")
    plans = {}
    for name, budget in fd.BUDGETS.items():
        if name not in raw:
            raise ValueError(f"plans.json has no plan for {name}")
        patches = fd.validate_plan(raw[name], ranks)
        flops = fd.plan_normalized_flops(patches, ranks)
        if not flops <= budget + FLOP_TOLERANCE:
            raise ValueError(f"{name}: plan needs {flops:.4f} of the full compute, above the {budget:.2f} budget")
        counts = {str(p): patches.count(p) for p in sorted(set(patches))}
        plans[name] = {"patches": patches, "normalized_flops": flops, "patch_counts": counts}
    return plans


@torch.no_grad()
def generate(model, patches: list[int], device: torch.device, num_samples: int = NUM_SAMPLES,
             sample_batch: int = SAMPLE_BATCH, seed: int = NOISE_SEED) -> torch.Tensor:
    steps = list(zip(fd.sampling_timesteps(len(patches)), patches))
    labels = torch.arange(num_samples) % fd.NUM_CLASSES
    out = torch.empty((num_samples, fd.CHANNELS, fd.IMAGE_SIZE, fd.IMAGE_SIZE), dtype=torch.uint8)
    for b in range(math.ceil(num_samples / sample_batch)):
        sl = slice(b * sample_batch, min((b + 1) * sample_batch, num_samples))
        g = torch.Generator().manual_seed(seed * 1009 + b)
        x = fd.sample_batch(model, labels[sl], steps, g, device)
        if not torch.isfinite(x).all():
            raise ValueError("generated samples contain non-finite values")
        out[sl] = ((x + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
    return out


def baseline_plans() -> dict[str, list[int]]:
    """Fixed reference points: the pre-trained model alone, with the full 100
    steps and with fewer (evenly respaced) steps matching each budget."""
    plans = {"static_full_compute": [fd.BASE_PATCH] * fd.SAMPLING_STEPS}
    for name, budget in fd.BUDGETS.items():
        plans[f"static_fewer_steps_{name}"] = [fd.BASE_PATCH] * int(math.floor(budget * fd.SAMPLING_STEPS + 1e-9))
    return plans


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(root: Path, scores_path: Path, explicit: list[str], device: torch.device,
        num_samples: int = NUM_SAMPLES, sample_batch: int = SAMPLE_BATCH,
        expected_digest: str | None = None, with_baselines: bool = False,
        only_baselines: bool = False) -> dict:
    if scores_path.exists():
        scores_path.unlink()
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    methods = [] if only_baselines else discover(root, explicit)
    with_baselines = with_baselines or only_baselines
    results: dict[str, dict] = {}
    diagnostics: dict[str, dict] = {}

    def fail(name: str, reason: str) -> None:
        for budget in fd.BUDGETS:
            results[f"{name}_{budget}"] = {METRIC: FID_WORST}
        diagnostics[name] = {"status": "failed", "reason": reason}
        print(f"[{name}] FAILED: {reason}", flush=True)

    def write() -> dict:
        payload = {"experiments": {EXPERIMENT: {"results": results}}, "_diagnostics": diagnostics}
        if baselines:
            payload["_baselines"] = baselines
        scores_path.write_text(json.dumps(payload, indent=2) + "\n")
        return payload

    baselines: dict[str, dict] = {}
    try:
        backbone = load_backbone(root, expected_digest)
        check_reference_file()
        inception = build_inception(root, device)
    except Exception as exc:  # broken or tampered benchmark assets: every method fails
        for name, _ in methods:
            fail(name, f"benchmark assets invalid: {type(exc).__name__}: {exc}")
        return write()

    ref_stats: list[ReferenceStats] = []

    def reference() -> ReferenceStats:
        if not ref_stats:
            ref_stats.append(ReferenceStats(inception_features(inception, load_reference_images(), device)))
        return ref_stats[0]

    for name, method_dir in methods:
        if method_dir is None or not (method_dir / "plans.json").is_file():
            fail(name, "no submission (plans.json) found")
            continue
        try:
            model, ranks, added, backbone_params = load_submission(method_dir, backbone)
            plans = load_plans(method_dir, ranks)
            model.to(device).eval()
            scored = {}
            for budget, plan in plans.items():
                images = generate(model, plan["patches"], device, num_samples, sample_batch)
                scored[budget] = fid(reference(), inception_features(inception, images, device))
                print(f"[{name}] {budget}: flops {plan['normalized_flops']:.4f} patches {plan['patch_counts']} "
                      f"FID {scored[budget]:.3f}", flush=True)
            for budget, value in scored.items():
                results[f"{name}_{budget}"] = {METRIC: value}
            diagnostics[name] = {
                "status": "ok",
                "mode_ranks": {str(k): v for k, v in sorted(ranks.items())},
                "added_params": int(added),
                "added_param_fraction": added / backbone_params,
                "plans": {b: {"normalized_flops": p["normalized_flops"], "patch_counts": p["patch_counts"]}
                          for b, p in plans.items()},
            }
            del model
        except Exception as exc:
            traceback.print_exc()
            fail(name, f"{type(exc).__name__}: {exc}")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if with_baselines:
        static = fd.FlexDiT()
        static.load_state_dict(backbone, strict=True)
        static.to(device).eval()
        for bname, patches in baseline_plans().items():
            images = generate(static, patches, device, num_samples, sample_batch)
            baselines[bname] = {METRIC: fid(reference(), inception_features(inception, images, device)),
                                "normalized_flops": len(patches) / fd.SAMPLING_STEPS}
            print(f"[baseline] {bname}: {len(patches)} steps FID {baselines[bname][METRIC]:.3f}", flush=True)
        del static
    return write()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("methods", nargs="*", help="method directories (default: every checkpoints/<name>/ with plans.json)")
    ap.add_argument("--scores", default=str(ROOT / "scoring" / "scores_test.json"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--with-baselines", action="store_true",
                    help="also score the fixed pre-trained-model-only reference points (written under _baselines)")
    ap.add_argument("--only-baselines", action="store_true", help="score only the fixed reference points")
    args = ap.parse_args()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    payload = run(ROOT, Path(args.scores), args.methods, device, with_baselines=args.with_baselines,
                  only_baselines=args.only_baselines)
    print(json.dumps(payload["experiments"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
