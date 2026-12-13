"""FlexiDiT reference method (paper Sec. 3.2, "Different LoRAs for each sequence").

Turns the frozen pre-trained patch-2 DiT into a flexible model that can also
denoise with larger patch sizes (fewer tokens, less compute):

* for every new patch size a new tokeniser / de-tokeniser initialised from the
  pre-trained ones through the pseudo-inverse of the bilinear resize
  (FlexiViT-style PI-resize), a learned patch-size token, and per-patch-size
  LoRAs on the attention and MLP projections of every block;
* the pre-trained weights stay frozen, so the patch-2 ("powerful") forward
  pass is preserved exactly;
* the new parameters are trained by distillation, minimising
  ||eps(x_t; p_powerful) - eps(x_t; p_weak)||^2 with the powerful prediction
  as a fixed target (Table 5 settings: AdamW, lr 8e-4, wd 1e-2, gradient
  clipping 0.02, batch 512, EMA 0.9999).

Inference scheduler: the weak model runs the first T_weak (noisiest)
sampling steps, the powerful model the rest; T_weak is the smallest number of
weak steps that fits each compute budget.

    python -m method.flexidit train --out checkpoints/main --seed 0
    python -m method.flexidit plan --modes-dir checkpoints/main --out DIR --policy weak_last
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import data.cifar10 as cifar
import data.flexdit as fd

ROOT = Path(__file__).resolve().parents[1]
BACKBONE_PATH = ROOT / "data" / "pretrained" / "dit_cifar10_ema.pt"


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def bilinear_matrix(src: int, dst: int) -> torch.Tensor:
    """(dst*dst, src*src) matrix of bilinear resizing a src x src patch to dst x dst."""
    eye = torch.eye(src * src, dtype=torch.float64).reshape(src * src, 1, src, src)
    out = F.interpolate(eye, size=(dst, dst), mode="bilinear", align_corners=False)
    return out.reshape(src * src, dst * dst).T.contiguous()


def area_matrix(src: int, dst: int) -> torch.Tensor:
    """(dst*dst, src*src) matrix of area down-sampling a src x src patch to dst x dst."""
    eye = torch.eye(src * src, dtype=torch.float64).reshape(src * src, 1, src, src)
    out = F.adaptive_avg_pool2d(eye, dst)
    return out.reshape(src * src, dst * dst).T.contiguous()


@torch.no_grad()
def init_mode_from_backbone(model: fd.FlexDiT, patch: int, rank: int) -> fd.Mode:
    """Add a mode whose (de-)tokeniser reproduces the pre-trained one on
    smooth inputs (PI-resize of the embedding; pseudo-inverse of the
    down-sampling for the de-embedding)."""
    mode = model.add_mode(patch, rank)
    p0, c, d = fd.BASE_PATCH, fd.CHANNELS, fd.HIDDEN
    q_embed = torch.linalg.pinv(bilinear_matrix(p0, patch).T)          # (P^2, p0^2)
    w = model.embed.weight.detach().double().cpu().reshape(d, c, p0 * p0)
    w_new = torch.einsum("Pk,dck->dcP", q_embed, w).reshape(d, c * patch * patch)
    mode.embed.weight.copy_(w_new.to(mode.embed.weight))
    mode.embed.bias.copy_(model.embed.bias)
    q_de = torch.linalg.pinv(area_matrix(patch, p0))                   # (P^2, p0^2)
    wd = model.deembed.weight.detach().double().cpu().reshape(c, p0 * p0, d)
    bd = model.deembed.bias.detach().double().cpu().reshape(c, p0 * p0)
    mode.deembed.weight.copy_(torch.einsum("Pk,ckd->cPd", q_de, wd).reshape(-1, d).to(mode.deembed.weight))
    mode.deembed.bias.copy_(torch.einsum("Pk,ck->cP", q_de, bd).reshape(-1).to(mode.deembed.bias))
    return mode


def load_backbone(device: torch.device, modes: dict[int, int] | None = None,
                  path: Path = BACKBONE_PATH) -> fd.FlexDiT:
    model = fd.FlexDiT()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    for patch, rank in sorted((modes or {}).items()):
        init_mode_from_backbone(model, patch, rank)
    return model


# ---------------------------------------------------------------------------
# Compute plans (inference scheduler)
# ---------------------------------------------------------------------------


def plan_weak_first(budget: float, ranks: dict[int, int], weak: int = 4) -> list[int]:
    """Weak model for the first T_weak steps, powerful for the rest; smallest
    T_weak that fits the budget."""
    for w in range(fd.SAMPLING_STEPS + 1):
        plan = [weak] * w + [fd.BASE_PATCH] * (fd.SAMPLING_STEPS - w)
        if fd.plan_normalized_flops(plan, ranks) <= budget:
            return plan
    raise ValueError(f"budget {budget} is below the all-weak cost")


def plan_weak_last(budget: float, ranks: dict[int, int], weak: int = 4) -> list[int]:
    """Same number of weak steps, but at the end of sampling (paper Fig. 19 ablation)."""
    return plan_weak_first(budget, ranks, weak)[::-1]


def plan_all_weak(budget: float, ranks: dict[int, int], weak: int = 4) -> list[int]:
    plan = [weak] * fd.SAMPLING_STEPS
    if fd.plan_normalized_flops(plan, ranks) > budget:
        raise ValueError(f"budget {budget} is below the all-weak cost")
    return plan


def plan_coarse_to_fine(budget: float, ranks: dict[int, int], max_coarsest: int = 40) -> list[int]:
    """Several weak modes, coarsest first: maximise powerful steps at the end;
    among the weak steps use the coarsest mode only as much as the budget
    requires (and at most for the first ``max_coarsest`` steps)."""
    weak_modes = sorted(ranks)
    if len(weak_modes) == 1:
        return plan_weak_first(budget, ranks, weak_modes[0])
    fine, coarse = weak_modes[0], weak_modes[-1]
    n = fd.SAMPLING_STEPS
    for n_pow in range(n, -1, -1):
        n_weak = n - n_pow
        for k in range(0, min(n_weak, max_coarsest) + 1):
            plan = [coarse] * k + [fine] * (n_weak - k) + [fd.BASE_PATCH] * n_pow
            if fd.plan_normalized_flops(plan, ranks) <= budget:
                return plan
    raise ValueError(f"budget {budget} cannot be met")


POLICIES = {
    "weak_first": plan_weak_first,
    "weak_last": plan_weak_last,
    "all_weak": plan_all_weak,
    "coarse_to_fine": plan_coarse_to_fine,
}


def build_plans(policy: str, ranks: dict[int, int]) -> dict[str, list[int]]:
    fn = POLICIES[policy]
    plans = {}
    for name, budget in fd.BUDGETS.items():
        if policy == "coarse_to_fine":
            plans[name] = fn(budget, ranks)
        else:
            plans[name] = fn(budget, ranks, min(ranks))
    return plans


def write_plans(out: Path, policy: str, ranks: dict[int, int]) -> dict:
    plans = build_plans(policy, ranks)
    (out / "plans.json").write_text(json.dumps(plans) + "\n")
    summary = {}
    for name, plan in plans.items():
        summary[name] = {
            "normalized_flops": fd.plan_normalized_flops(plan, ranks),
            "patch_counts": {str(p): plan.count(p) for p in sorted(set(plan))},
        }
        print(f"  {name}: {summary[name]}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Distillation fine-tuning
# ---------------------------------------------------------------------------


def parse_map(text: str) -> dict[int, int]:
    out = {}
    for item in filter(None, (s.strip() for s in text.split(","))):
        k, v = item.split(":")
        out[int(k)] = int(v)
    return out


def train(args) -> None:
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ranks = parse_map(args.modes)
    t_min = {p: 0 for p in ranks}
    t_min.update(parse_map(args.t_min))
    torch.manual_seed(args.seed)
    model = load_backbone(device, ranks, Path(args.backbone))
    params = [p for n, p in model.named_parameters() if n.startswith("modes.")]
    for p in params:
        p.requires_grad_(True)
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    images, labels = cifar.load_train(device)
    ac = fd.alphas_cumprod().to(device=device, dtype=torch.float32)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    gen = torch.Generator(device=device)

    start, history = 0, []
    ckpt_path = work / "ckpt.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        for p, v in zip(params, ck["params"]):
            p.data.copy_(v)
        for e, v in zip(ema, ck["ema"]):
            e.copy_(v)
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        history = json.loads((work / "history.json").read_text())
        print(f"resumed at step {start}", flush=True)

    t0 = time.time()
    running = {p: 0.0 for p in ranks}
    for step in range(start, args.steps):
        lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for mi, (patch, _) in enumerate(sorted(ranks.items())):
            gen.manual_seed(args.seed * 1_000_003 + step * 16 + mi)
            idx = torch.randint(0, images.shape[0], (args.batch,), device=device, generator=gen)
            x0 = images[idx].float() / 127.5 - 1.0
            flip = torch.rand(args.batch, device=device, generator=gen) < 0.5
            x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
            y = labels[idx]
            t = torch.randint(t_min[patch], fd.NUM_TRAIN_TIMESTEPS, (args.batch,), device=device, generator=gen)
            noise = torch.randn(x0.shape, device=device, generator=gen)
            a = ac[t][:, None, None, None]
            xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                with torch.no_grad():
                    target = model(xt, t, y, fd.BASE_PATCH).float()
                pred = model(xt, t, y, patch).float()
            loss = F.mse_loss(pred, target)
            loss.backward()
            running[patch] += float(loss.detach())
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        decay = min(args.ema, (1 + step) / (10 + step))
        torch._foreach_mul_(ema, decay)
        torch._foreach_add_(ema, [p.detach() for p in params], alpha=1 - decay)

        if (step + 1) % args.log_every == 0:
            rec = {"step": step + 1, "lr": lr, "seconds": round(time.time() - t0, 1)}
            for p in ranks:
                rec[f"distill_loss_p{p}"] = running[p] / args.log_every
                running[p] = 0.0
            history.append(rec)
            print(json.dumps(rec), flush=True)
        if (step + 1) % args.ckpt_every == 0 and step + 1 < args.steps:
            tmp = work / "ckpt.tmp"
            torch.save({"params": [p.detach() for p in params], "ema": ema, "opt": opt.state_dict(),
                        "step": step + 1}, tmp)
            (work / "history.json").write_text(json.dumps(history))
            os.replace(tmp, ckpt_path)

    with torch.no_grad():
        for p, e in zip(params, ema):
            p.copy_(e)
    state = {k: v.detach().float().cpu().contiguous() for k, v in fd.mode_state(model).items()}
    torch.save(state, out / "modes.pt")
    summary = write_plans(out, args.policy, ranks)
    n_backbone = sum(v.numel() for v in fd.backbone_state(model).values())
    n_added = sum(v.numel() for v in state.values())
    log = {
        "method": "flexidit_lora_distillation",
        "config": vars(args),
        "mode_ranks": {str(k): v for k, v in ranks.items()},
        "t_min": {str(k): v for k, v in t_min.items()},
        "added_params": n_added,
        "added_param_fraction": n_added / n_backbone,
        "plans": summary,
        "history": history,
    }
    (out / "train_log.json").write_text(json.dumps(log, indent=2) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    print(f"saved {out}/modes.pt ({n_added} params, {n_added / n_backbone:.2%} of backbone)", flush=True)


def replan(args) -> None:
    src, out = Path(args.modes_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(src / "modes.pt", map_location="cpu", weights_only=True)
    ranks = {}
    for key in state:
        patch = int(key.split(".")[1])
        down = state.get(f"modes.{patch}.lora.0.qkv.down.weight")
        ranks[patch] = 0 if down is None else int(down.shape[0])
    if src.resolve() != out.resolve():
        shutil.copy(src / "modes.pt", out / "modes.pt")
    summary = write_plans(out, args.policy, ranks)
    log_path = out / "train_log.json"
    if log_path.exists():  # keep the training log consistent with the new plans
        log = json.loads(log_path.read_text())
        log["plans"], log["policy"] = summary, args.policy
        log_path.write_text(json.dumps(log, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="distil new patch-size modes and write modes.pt + plans.json")
    tr.add_argument("--out", required=True)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--modes", default="4:8", help="patch:lora_rank list, e.g. 4:8 or 4:8,8:4")
    tr.add_argument("--t-min", default="", help="patch:min_timestep list restricting training timesteps")
    tr.add_argument("--policy", default="weak_first", choices=sorted(POLICIES))
    tr.add_argument("--steps", type=int, default=6000)
    tr.add_argument("--batch", type=int, default=512)
    tr.add_argument("--lr", type=float, default=8e-4)
    tr.add_argument("--weight-decay", type=float, default=1e-2)
    tr.add_argument("--clip", type=float, default=0.02)
    tr.add_argument("--warmup", type=int, default=250)
    tr.add_argument("--ema", type=float, default=0.9999)
    tr.add_argument("--log-every", type=int, default=250)
    tr.add_argument("--ckpt-every", type=int, default=2000)
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--backbone", default=str(BACKBONE_PATH), help="the provided pre-trained backbone")
    pl = sub.add_parser("plan", help="write plans.json for existing modes with another policy")
    pl.add_argument("--modes-dir", required=True)
    pl.add_argument("--out", required=True)
    pl.add_argument("--policy", required=True, choices=sorted(POLICIES))
    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        replan(args)


if __name__ == "__main__":
    main()
