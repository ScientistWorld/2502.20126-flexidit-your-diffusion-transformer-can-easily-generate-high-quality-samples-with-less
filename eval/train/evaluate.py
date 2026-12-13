"""Development (train-slice) evaluator.

Same protocol as the hidden test, on public data you may use while
developing:

* reference images: 10,000 CIFAR-10 *training* images (the first 1,000 of
  each class in data_batch_1..5 order),
* a public noise seed (the hidden test uses a different, private one and the
  CIFAR-10 test set as reference).

For each method directory ``checkpoints/<name>/`` holding a ``plans.json``
the evaluator loads the frozen backbone (digest-checked), adds the method's
extra modes from ``modes.pt``, checks the parameter cap and every plan's
compute budget, generates the samples itself and computes FID. Any violation
scores the method as failed (worst FID in every entry).

Usage:
    python -m eval.train.evaluate                       # all methods -> scoring/scores_train.json
    python -m eval.train.evaluate checkpoints/foo       # one method
    python -m eval.train.evaluate --num-samples 2000    # quicker, noisier (not comparable to 10k)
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

import eval.train.flexdit as fx

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "class_conditional_generation_at_compute_budgets"
METRIC = "fid"
SLOT = "main"
DEFAULT_SAMPLES = 10000
BATCH = 1000
PUBLIC_SEED = 1234
WORST_FID = 500.0

BACKBONE_FILE = ROOT / "data" / "pretrained" / "dit_cifar10_ema.pt"
BACKBONE_DIGEST_FILE = Path(__file__).resolve().parent / "backbone.sha256"
INCEPTION_FILE = ROOT / "data" / "downloads" / "pt_inception-2015-12-05-6726825d.pth"
INCEPTION_SHA = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
TRAIN_BATCH_DIR = ROOT / "data" / "downloads" / "cifar-10-batches-py"
TRAIN_BATCH_SHA = {
    "data_batch_1": "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
    "data_batch_2": "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8",
    "data_batch_3": "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9",
    "data_batch_4": "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b",
    "data_batch_5": "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
}
PER_CLASS = 1000


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def reference_images() -> torch.Tensor:
    """First PER_CLASS training images of every class, in file order."""
    taken = {c: 0 for c in range(fx.NUM_CLASSES)}
    chosen = []
    for name, sha in TRAIN_BATCH_SHA.items():
        raw = (TRAIN_BATCH_DIR / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"{name} has an unexpected checksum")
        batch = pickle.loads(raw, encoding="bytes")
        data = np.asarray(batch[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
        for img, label in zip(data, batch[b"labels"]):
            if taken[label] < PER_CLASS:
                taken[label] += 1
                chosen.append(img)
    return torch.from_numpy(np.stack(chosen))


def backbone_weights() -> dict:
    sd = torch.load(BACKBONE_FILE, map_location="cpu", weights_only=True)
    want = set(fx.backbone_state(fx.FlexDiT()))
    if not isinstance(sd, dict) or set(sd) != want:
        raise ValueError("backbone file does not match the expected architecture")
    if fx.state_digest(sd) != BACKBONE_DIGEST_FILE.read_text().strip():
        raise ValueError("backbone weights differ from the provided pre-trained model")
    return sd


def inception_net(device):
    if file_sha256(INCEPTION_FILE) != INCEPTION_SHA:
        raise ValueError("Inception weights have an unexpected checksum")
    from pytorch_fid import inception as fid_inception

    state = torch.load(INCEPTION_FILE, map_location="cpu", weights_only=True)
    saved = fid_inception.load_state_dict_from_url
    fid_inception.load_state_dict_from_url = lambda *a, **k: state
    try:
        net = fid_inception.InceptionV3([fid_inception.InceptionV3.BLOCK_INDEX_BY_DIM[2048]])
    finally:
        fid_inception.load_state_dict_from_url = saved
    return net.eval().to(device)


@torch.no_grad()
def pool_features(net, imgs: torch.Tensor, device) -> np.ndarray:
    out = []
    for start in range(0, len(imgs), 500):
        chunk = imgs[start:start + 500].to(device).float().div(255.0)
        out.append(net(chunk)[0].flatten(1).double().cpu())
    return torch.cat(out).numpy()


def frechet(ref_feats: np.ndarray, feats: np.ndarray) -> float:
    m1, m2 = ref_feats.mean(0), feats.mean(0)
    s1, s2 = np.cov(ref_feats, rowvar=False), np.cov(feats, rowvar=False)
    w, v = np.linalg.eigh(s1)
    r = (v * np.sqrt(np.maximum(w, 0.0))) @ v.T
    inner = r @ s2 @ r
    tr_sqrt = np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (inner + inner.T)), 0.0)).sum()
    val = float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2.0 * tr_sqrt)
    return WORST_FID if not math.isfinite(val) else float(np.clip(val, 0.0, WORST_FID))


def build_model(method_dir: Path, backbone: dict):
    extra = {}
    if (method_dir / "modes.pt").exists():
        extra = torch.load(method_dir / "modes.pt", map_location="cpu", weights_only=True)
        if not isinstance(extra, dict):
            raise ValueError("modes.pt must be a dict of tensors")
    ranks = {}
    for key, val in extra.items():
        bits = str(key).split(".")
        if not torch.is_tensor(val) or len(bits) < 3 or bits[0] != "modes" or not bits[1].isdigit():
            raise ValueError(f"unexpected entry '{key}' in modes.pt (only modes.<patch>.* tensors allowed)")
        if int(bits[1]) not in fx.NEW_PATCHES:
            raise ValueError(f"patch size {bits[1]} is not allowed")
        if not bool(torch.isfinite(val.float()).all()):
            raise ValueError(f"{key} has non-finite values")
        ranks[int(bits[1])] = 0
    for p in ranks:
        lora = extra.get(f"modes.{p}.lora.0.qkv.down.weight")
        ranks[p] = 0 if lora is None else int(lora.shape[0])
    model = fx.FlexDiT(ranks)
    model.load_state_dict({**backbone, **extra}, strict=True)
    n_backbone = sum(t.numel() for t in backbone.values())
    n_added = sum(t.numel() for name, t in model.named_parameters() if name.startswith("modes."))
    if n_added > fx.MAX_ADDED_PARAM_FRACTION * n_backbone:
        raise ValueError(f"{n_added} added parameters exceed the cap")
    return model, ranks, n_added / n_backbone


def read_plans(method_dir: Path, ranks: dict) -> dict:
    data = json.loads((method_dir / "plans.json").read_text())
    if not isinstance(data, dict):
        raise ValueError("plans.json must map budget names to plans")
    plans = {}
    for name, limit in fx.BUDGETS.items():
        if name not in data:
            raise ValueError(f"missing plan for {name}")
        patches = fx.validate_plan(data[name], ranks)
        cost = fx.plan_normalized_flops(patches, ranks)
        if cost > limit + 1e-9:
            raise ValueError(f"{name} plan costs {cost:.4f} > budget {limit}")
        plans[name] = (patches, cost)
    return plans


@torch.no_grad()
def sample_images(model, patches, device, n, seed) -> torch.Tensor:
    schedule = list(zip(fx.sampling_timesteps(len(patches)), patches))
    labels = torch.arange(n) % fx.NUM_CLASSES
    chunks = []
    for i, start in enumerate(range(0, n, BATCH)):
        gen = torch.Generator().manual_seed(seed * 7919 + i)
        x = fx.sample_batch(model, labels[start:start + BATCH], schedule, gen, device)
        if not bool(torch.isfinite(x).all()):
            raise ValueError("non-finite samples")
        chunks.append(((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu())
    return torch.cat(chunks)


def evaluate(scores_file: Path, method_dirs: list[Path], device, n: int, seed: int, baselines: bool,
             only_baselines: bool = False) -> dict:
    if scores_file.exists():
        scores_file.unlink()
    scores_file.parent.mkdir(parents=True, exist_ok=True)
    if only_baselines:
        method_dirs, baselines = [], True
    elif not method_dirs:
        method_dirs = sorted(p.parent for p in (ROOT / "checkpoints").glob("*/plans.json"))
        if SLOT not in {d.name for d in method_dirs}:
            method_dirs.insert(0, ROOT / "checkpoints" / SLOT)
    results, info, extra_points = {}, {}, {}

    def mark_failed(name, why):
        for b in fx.BUDGETS:
            results[f"{name}_{b}"] = {METRIC: WORST_FID}
        info[name] = {"status": "failed", "reason": why}
        print(f"[{name}] FAILED: {why}", flush=True)

    try:
        backbone = backbone_weights()
        net = inception_net(device)
        ref = pool_features(net, reference_images(), device)
    except Exception as exc:
        for d in method_dirs:
            mark_failed(d.name, f"evaluation assets invalid: {exc}")
        backbone = None

    if backbone is not None:
        for d in method_dirs:
            if not (d / "plans.json").is_file():
                mark_failed(d.name, "no plans.json")
                continue
            try:
                model, ranks, frac = build_model(d, backbone)
                plans = read_plans(d, ranks)
                model.to(device).eval()
                entry = {}
                for b, (patches, cost) in plans.items():
                    feats = pool_features(net, sample_images(model, patches, device, n, seed), device)
                    entry[b] = (frechet(ref, feats), cost, {str(p): patches.count(p) for p in sorted(set(patches))})
                for b, (value, cost, counts) in entry.items():
                    results[f"{d.name}_{b}"] = {METRIC: value}
                    print(f"[{d.name}] {b}: flops {cost:.4f} {counts} FID {value:.3f}", flush=True)
                info[d.name] = {"status": "ok", "mode_ranks": {str(k): v for k, v in ranks.items()},
                                "added_param_fraction": frac,
                                "plans": {b: {"normalized_flops": e[1], "patch_counts": e[2]} for b, e in entry.items()}}
            except Exception as exc:
                traceback.print_exc()
                mark_failed(d.name, f"{type(exc).__name__}: {exc}")
        if baselines:
            static = fx.FlexDiT()
            static.load_state_dict(backbone, strict=True)
            static.to(device).eval()
            points = {"static_full_compute": fx.SAMPLING_STEPS}
            points.update({f"static_fewer_steps_{b}": int(math.floor(v * fx.SAMPLING_STEPS + 1e-9))
                           for b, v in fx.BUDGETS.items()})
            for name, steps in points.items():
                feats = pool_features(net, sample_images(static, [fx.BASE_PATCH] * steps, device, n, seed), device)
                extra_points[name] = {METRIC: frechet(ref, feats), "normalized_flops": steps / fx.SAMPLING_STEPS}
                print(f"[baseline] {name}: {steps} steps FID {extra_points[name][METRIC]:.3f}", flush=True)

    out = {"experiments": {EXPERIMENT: {"results": results}}, "_diagnostics": info,
           "_settings": {"num_samples": n, "noise_seed": seed}}
    if extra_points:
        out["_baselines"] = extra_points
    scores_file.write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Train-slice FID evaluator")
    ap.add_argument("methods", nargs="*", help="method directories (default: all checkpoints/<name>/ with plans.json)")
    ap.add_argument("--scores", default=str(ROOT / "scoring" / "scores_train.json"))
    ap.add_argument("--num-samples", type=int, default=DEFAULT_SAMPLES)
    ap.add_argument("--seed", type=int, default=PUBLIC_SEED)
    ap.add_argument("--device", default=None)
    ap.add_argument("--with-baselines", action="store_true", help="also score the fixed static reference points")
    ap.add_argument("--only-baselines", action="store_true", help="score only the fixed static reference points")
    a = ap.parse_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dirs = [Path(m).resolve() for m in a.methods]
    out = evaluate(Path(a.scores), dirs, device, a.num_samples, a.seed, a.with_baselines, a.only_baselines)
    print(json.dumps(out["experiments"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
