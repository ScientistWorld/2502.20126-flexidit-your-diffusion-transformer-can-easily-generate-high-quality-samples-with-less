"""Train the benchmark's pre-trained backbone: a patch-2 class-conditional DiT
on CIFAR-10 (epsilon prediction, linear 1000-step DDPM schedule, EMA weights).

This builds a fixed asset of the benchmark (the model every submission starts
from). It is not part of any method. Run through scripts/pretrain_backbone.sh;
the result is committed as data/pretrained/dit_cifar10_ema.pt.

Single process or DDP (torchrun). The global batch is fixed regardless of the
number of GPUs, and all randomness is derived from (seed, step, rank), so a
resumed run continues exactly where it stopped.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

import data.flexdit as fd
from data.cifar10 import load_train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/pretrained/dit_cifar10_ema.pt")
    ap.add_argument("--work", default="checkpoints/pretrain_work")
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--global-batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=500)
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local)
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.global_batch % world:
        raise ValueError("global batch must be divisible by the number of processes")
    per_rank = args.global_batch // world

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ckpt_path = work / "ckpt.pt"

    x_train, y_train = load_train(device)
    n_train = x_train.shape[0]

    torch.manual_seed(args.seed)
    model = fd.FlexDiT()
    fd.init_backbone_(model)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    start = 0
    history = []
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        start = int(state["step"])
        history = state.get("history", [])
        if rank == 0:
            print(f"resumed from step {start}", flush=True)

    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local]) if world > 1 else model
    ac = fd.alphas_cumprod().float().to(device)
    ema_params = list(ema.parameters())
    model_params = list(model.parameters())

    def save(step: int) -> None:
        if rank == 0:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "history": history}, tmp)
            os.replace(tmp, ckpt_path)
        if world > 1:
            dist.barrier()

    t0 = time.time()
    running = 0.0
    count = 0
    for step in range(start, args.steps):
        g = torch.Generator(device=device).manual_seed(args.seed * 100_000_000 + step * 64 + rank)
        idx = torch.randint(0, n_train, (per_rank,), device=device, generator=g)
        x0 = x_train[idx].float() / 127.5 - 1.0
        flip = torch.rand(per_rank, device=device, generator=g) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
        y = y_train[idx]
        t = torch.randint(0, fd.NUM_TRAIN_TIMESTEPS, (per_rank,), device=device, generator=g)
        noise = torch.randn(x0.shape, device=device, generator=g)
        a = ac[t].view(-1, 1, 1, 1)
        xt = a.sqrt() * x0 + (1.0 - a).sqrt() * noise
        lr = args.lr * min(1.0, (step + 1) / max(args.warmup, 1))
        for group in opt.param_groups:
            group["lr"] = lr
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred = net(xt, t, y)
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ema_params, args.ema)
            torch._foreach_add_(ema_params, [p.detach() for p in model_params], alpha=1.0 - args.ema)
        running += loss.item() if (step + 1) % 50 == 0 else 0.0
        count += 1 if (step + 1) % 50 == 0 else 0
        if (step + 1) % args.log_every == 0:
            avg = running / max(count, 1)
            history.append({"step": step + 1, "loss": avg})
            if rank == 0:
                rate = (step + 1 - start) / max(time.time() - t0, 1e-6)
                print(f"step {step + 1} loss {avg:.5f} lr {lr:.2e} it/s {rate:.2f}", flush=True)
            running, count = 0.0, 0
        if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
            save(step + 1)

    if rank == 0:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu().float().contiguous() for k, v in fd.backbone_state(ema).items()}
        tmp = out.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, out)
        info = {
            "steps": args.steps, "global_batch": args.global_batch, "lr": args.lr, "warmup": args.warmup,
            "ema": args.ema, "seed": args.seed, "world_size": world, "bf16": use_bf16,
            "params": int(sum(v.numel() for v in state.values())),
            "digest": fd.state_digest(state), "loss_history": history,
        }
        out.with_name("pretrain_log.json").write_text(json.dumps(info, indent=1) + "\n")
        print(f"saved {out} digest {info['digest']}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
