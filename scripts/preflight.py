"""Quick end-to-end checks run at the start of a job (a few minutes at most).

Fails fast on: missing packages, asset checksum mismatches, model / FLOP /
plan inconsistencies, the PI-resize initialisation, sampler finiteness,
FID-Inception loading, the FID formula, and the evaluator's submission
checks (parameter cap, backbone override, budget overrun).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRATCH = ROOT / "tmp" / "preflight"  # container /tmp is a small tmpfs
SCRATCH.mkdir(parents=True, exist_ok=True)

import data.flexdit as fd  # noqa: E402
import eval.test.evaluate as te  # noqa: E402
import eval.train.evaluate as tr  # noqa: E402
import method.flexidit as mf  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("ok:", msg, flush=True)


def main() -> None:
    import pytorch_fid  # noqa: F401
    import torchvision

    print("torch", torch.__version__, "torchvision", torchvision.__version__, "cuda", torch.cuda.is_available(),
          "gpus", torch.cuda.device_count(), flush=True)
    for i in range(torch.cuda.device_count()):
        print("  gpu", i, torch.cuda.get_device_name(i), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # copies of the model definition are identical
    src = (ROOT / "data/flexdit.py").read_bytes()
    check(src == (ROOT / "eval/train/flexdit.py").read_bytes(), "eval/train/flexdit.py == data/flexdit.py")
    check(src == (ROOT / "eval/test/flexdit.py").read_bytes(), "eval/test/flexdit.py == data/flexdit.py")

    # assets
    te.check_reference_file()
    check(te._sha256(ROOT / te.INCEPTION_REL) == te.INCEPTION_SHA256, "inception checksum")
    ref_train = tr.reference_images()
    check(tuple(ref_train.shape) == (10000, 3, 32, 32), "train reference set shape")
    ref_test = te.load_reference_images()
    check(tuple(ref_test.shape) == (10000, 3, 32, 32), "test reference set shape")

    # FLOPs and plans
    check(fd.NEW_PATCHES == (4,), "only patch size 4 may be added")
    ranks = {4: 8}
    c4 = fd.forward_flops(4, 8) / fd.forward_flops(2, 0)
    print(f"GFLOPs/call p2 {fd.forward_flops(2) / 1e9:.3f}  p4r8 ratio {c4:.4f}")
    for policy in mf.POLICIES:
        r = ranks
        plans = mf.build_plans(policy, r)
        for name, plan in plans.items():
            fd.validate_plan(plan, r)
            cost = fd.plan_normalized_flops(plan, r)
            check(cost <= fd.BUDGETS[name] + 1e-12, f"{policy} {name} cost {cost:.4f} {dict((p, plan.count(p)) for p in set(plan))}")

    # model + PI-resize init
    torch.manual_seed(0)
    model = fd.FlexDiT()
    fd.init_backbone_(model)
    for p in model.parameters():  # non-trivial weights for the checks
        p.data.normal_(0, 0.02)
    for patch, rank in ranks.items():
        mf.init_mode_from_backbone(model, patch, rank)
    model.to(device).eval()
    for patch in (2, 4):
        b = mf.bilinear_matrix(2, patch)
        x2 = torch.randn(5, fd.CHANNELS, 4, dtype=torch.float64)
        xp = torch.einsum("Pk,nck->ncP", b, x2).reshape(5, -1)
        if patch != 2:
            m = model.modes[str(patch)]
            e_new = xp.float().to(device) @ m.embed.weight.T
            e_old = x2.reshape(5, -1).float().to(device) @ model.embed.weight.T
            check(torch.allclose(e_new, e_old, atol=1e-4, rtol=1e-3), f"PI-resize embedding preserved for p={patch}")
            h = torch.randn(3, fd.HIDDEN, device=device)
            o_new = (h @ m.deembed.weight.T + m.deembed.bias).reshape(3, fd.CHANNELS, patch * patch)
            o_old = (h @ model.deembed.weight.T + model.deembed.bias).reshape(3, fd.CHANNELS, 4)
            down = mf.area_matrix(patch, 2).float().to(device)
            check(torch.allclose(torch.einsum("kP,ncP->nck", down, o_new), o_old, atol=1e-4),
                  f"de-embedding consistent with pre-trained output for p={patch}")
        x = torch.randn(4, 3, 32, 32, device=device)
        t = torch.randint(0, 1000, (4,), device=device)
        y = torch.randint(0, 10, (4,), device=device)
        with torch.no_grad():
            out = model(x, t, y, patch)
        check(tuple(out.shape) == (4, 3, 32, 32) and bool(torch.isfinite(out).all()), f"forward p={patch}")

    # sampler (tiny)
    plan = mf.plan_coarse_to_fine(min(fd.BUDGETS.values()), ranks)
    steps = list(zip(fd.sampling_timesteps(), plan))
    g = torch.Generator().manual_seed(0)
    xs = fd.sample_batch(model, torch.arange(8) % 10, steps, g, device)
    check(bool(torch.isfinite(xs).all()) and xs.abs().max() <= 1.0, "sampler output finite and in [-1,1]")
    check(fd.sampling_timesteps()[0] == 999 and fd.sampling_timesteps()[-1] == 0 and len(set(fd.sampling_timesteps())) == 100,
          "100 distinct timesteps 999..0")
    ac = fd.alphas_cumprod()
    check(float(ac[-1]) < 1e-4, f"schedule reaches noise (alpha_bar_T={float(ac[-1]):.2e})")

    # evaluator submission checks on a toy backbone
    backbone = fd.backbone_state(model.cpu())
    digest = fd.state_digest(backbone)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmpd:
        root = Path(tmpd)
        sub = root / "sub"
        sub.mkdir()
        torch.save({k: v for k, v in fd.mode_state(model).items() if k.startswith("modes.4.")}, sub / "modes.pt")
        (sub / "plans.json").write_text(json.dumps(mf.build_plans("weak_first", {4: 8})))
        m2, r2, added, nb = te.load_submission(sub, backbone)
        check(r2 == {4: 8} and added / nb < fd.MAX_ADDED_PARAM_FRACTION, f"submission loads (added {added / nb:.2%})")
        te.load_plans(sub, r2)
        tr.read_plans(sub, r2)
        bad = dict(mf.build_plans("weak_first", {4: 8}))
        bad[next(iter(fd.BUDGETS))] = [4] * 20 + [2] * 80
        (sub / "plans.json").write_text(json.dumps(bad))
        for loader in (lambda: te.load_plans(sub, r2), lambda: tr.read_plans(sub, r2)):
            try:
                loader()
                raise AssertionError("budget overrun accepted")
            except ValueError:
                pass
        print("ok: budget overrun rejected by both evaluators")
        sd = {k: v for k, v in fd.mode_state(model).items() if k.startswith("modes.4.")}
        sd["blocks.0.qkv.weight"] = backbone["blocks.0.qkv.weight"] * 2
        torch.save(sd, sub / "modes.pt")
        for loader in (lambda: te.load_submission(sub, backbone), lambda: tr.build_model(sub, backbone)):
            try:
                loader()
                raise AssertionError("backbone override accepted")
            except ValueError:
                pass
        print("ok: backbone override rejected by both evaluators")
        big = fd.FlexDiT()
        big.load_state_dict(backbone, strict=True)
        mf.init_mode_from_backbone(big, 4, 96)
        torch.save(fd.mode_state(big), sub / "modes.pt")
        for loader in (lambda: te.load_submission(sub, backbone), lambda: tr.build_model(sub, backbone)):
            try:
                loader()
                raise AssertionError("parameter cap not enforced")
            except ValueError:
                pass
        print("ok: parameter cap enforced by both evaluators")
        sd = {k: v for k, v in fd.mode_state(model).items() if k.startswith("modes.4.")}
        sd.update({k.replace("modes.4.", "modes.8.", 1): v for k, v in sd.items() if ".lora." not in k})
        torch.save(sd, sub / "modes.pt")
        for loader in (lambda: te.load_submission(sub, backbone), lambda: tr.build_model(sub, backbone)):
            try:
                loader()
                raise AssertionError("patch-8 mode accepted")
            except ValueError:
                pass
        print("ok: patch-8 mode rejected by both evaluators")
    print("toy digest", digest[:16])

    # Inception + FID
    net = te.build_inception(ROOT, device)
    f1 = te.inception_features(net, ref_test[:600], device)
    check(f1.shape == (600, 2048), "inception features shape")
    f2 = tr.pool_features(tr.inception_net(device), ref_test[:600], device)
    check(np.allclose(f1, f2, atol=1e-4), "train/test inception features agree")
    stats = te.ReferenceStats(f1)
    check(abs(te.fid(stats, f1)) < 0.05, f"FID(x, x) ~ 0 ({te.fid(stats, f1):.2e})")
    f3 = te.inception_features(net, ref_train[:600], device)
    fid_tt = te.fid(stats, f3)
    check(math.isclose(fid_tt, tr.frechet(f1, f3), rel_tol=1e-5), f"both FID implementations agree ({fid_tt:.3f})")

    # end-to-end smoke runs on the toy backbone: pre-training loop, method
    # training + re-planning, and both evaluators' full drivers
    import argparse
    import subprocess

    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmpd:
        root = Path(tmpd)
        (root / "data/pretrained").mkdir(parents=True)
        (root / "data/downloads").mkdir(parents=True)
        (root / "data/downloads" / te.INCEPTION_REL.name).symlink_to(ROOT / te.INCEPTION_REL)
        bb_path = root / "data/pretrained/dit_cifar10_ema.pt"
        torch.save(backbone, bb_path)
        rc = subprocess.run([sys.executable, "-m", "data.pretrain_backbone", "--steps", "4", "--global-batch", "16",
                             "--out", str(root / "pt/bb.pt"), "--work", str(root / "pt/work"), "--log-every", "2",
                             "--ckpt-every", "2", "--warmup", "2"], cwd=ROOT).returncode
        check(rc == 0 and (root / "pt/bb.pt").exists(), "pre-training loop runs")
        sub = root / "checkpoints/main"
        targs = argparse.Namespace(out=str(sub), seed=0, modes="4:8", t_min="4:300", policy="weak_first",
                                   steps=4, batch=32, lr=8e-4, weight_decay=1e-2, clip=0.02, warmup=2, ema=0.9999,
                                   log_every=2, ckpt_every=2, device=str(device), backbone=str(bb_path))
        mf.train(targs)
        check((sub / "modes.pt").exists() and (sub / "plans.json").exists(), "method training writes modes + plans")
        mf.replan(argparse.Namespace(modes_dir=str(sub), out=str(root / "checkpoints/rev"), policy="weak_last"))
        check(json.loads((root / "checkpoints/rev/plans.json").read_text())[next(iter(fd.BUDGETS))][-1] == 4, "re-planning works")
        payload = te.run(root, root / "scoring/scores_test.json", [], device, num_samples=200, sample_batch=100,
                         expected_digest=digest, with_baselines=True)
        res = payload["experiments"][te.EXPERIMENT]["results"]
        print(json.dumps(res), json.dumps(payload["_diagnostics"])[:600])
        check(set(res) == {f"{m}_{b}" for m in ("main", "rev") for b in fd.BUDGETS}, "test driver scores all methods")
        check(all(payload["_diagnostics"][m]["status"] == "ok" for m in ("main", "rev")), "test driver: methods ok")
        check(len(payload["_baselines"]) == 1 + len(fd.BUDGETS), "test driver: baselines scored")
        tr.ROOT, tr.BACKBONE_FILE = root, bb_path
        tr.BACKBONE_DIGEST_FILE = root / "digest"
        tr.BACKBONE_DIGEST_FILE.write_text(digest + "\n")
        out = tr.evaluate(root / "scoring/scores_train.json", [], device, 200, 1234, False)
        check(set(out["experiments"][tr.EXPERIMENT]["results"]) == set(res), "train driver scores all methods")
        (root / "checkpoints/main/plans.json").unlink()
        payload = te.run(root, root / "scoring/scores_test.json", [], device, num_samples=100, sample_batch=100,
                         expected_digest=digest)
        res = payload["experiments"][te.EXPERIMENT]["results"]
        check(all(res[f"main_{b}"]["fid"] == te.FID_WORST for b in fd.BUDGETS), "missing main slot scored worst")

    # speed probe
    model.to(device)
    x = torch.randn(1000, 3, 32, 32, device=device)
    t = torch.full((1000,), 500, device=device)
    y = torch.arange(1000, device=device) % 10
    for patch in (2, 4):
        with torch.no_grad():
            model(x, t, y, patch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            s = time.time()
            for _ in range(5):
                model(x, t, y, patch)
            if device.type == "cuda":
                torch.cuda.synchronize()
        print(f"speed: p={patch} batch 1000 forward {(time.time() - s) / 5 * 1000:.1f} ms", flush=True)
    print("PREFLIGHT OK")


if __name__ == "__main__":
    main()
