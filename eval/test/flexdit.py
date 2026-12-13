"""Flexible-tokenisation class-conditional diffusion transformer for CIFAR-10.

This module fixes everything a submission and the evaluator have to agree on:

* the shape of the provided pre-trained backbone (a DiT with patch size 2,
  256 tokens per 32x32 image),
* the optional extra tokenisation mode a submission may add (patch size 4,
  i.e. 4x fewer tokens; its own tokeniser, de-tokeniser, mode token and optional
  low-rank adapters on the attention / MLP projections),
* the DDPM noise schedule and the fixed 100-step ancestral sampler,
* the analytic per-call FLOP count used to normalise compute.

eval/train/flexdit.py and eval/test/flexdit.py are verbatim copies of this
file. The evaluators only ever use their own copy, so editing this file cannot
change how a submission is scored.
"""
from __future__ import annotations

import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 32
CHANNELS = 3
NUM_CLASSES = 10
HIDDEN = 256
DEPTH = 8
HEADS = 4
MLP_RATIO = 4
FREQ_DIM = 256
BASE_PATCH = 2
# Only patch size 4 may be added: a patch-8 mode (16 tokens, ~6% of the cost)
# lets a training-free rule (an untrained patch-8 mode on the noisiest steps)
# outrank trained methods, see HARDENING.md.
NEW_PATCHES = (4,)
LORA_TARGETS = ("qkv", "proj", "fc1", "fc2")
NUM_TRAIN_TIMESTEPS = 1000
SAMPLING_STEPS = 100
MAX_ADDED_PARAM_FRACTION = 0.10

# Compute budgets (fraction of the FLOPs of 100 sampling steps with the
# pre-trained patch-2 model). Every submission provides one plan per budget.
BUDGETS = {
    "budget_70": 0.70,
    "budget_65": 0.65,
    "budget_60": 0.60,
}


def lora_shapes() -> dict[str, tuple[int, int]]:
    d = HIDDEN
    m = MLP_RATIO * HIDDEN
    return {"qkv": (d, 3 * d), "proj": (d, d), "fc1": (d, m), "fc2": (m, d)}


# ---------------------------------------------------------------------------
# Diffusion schedule and sampler
# ---------------------------------------------------------------------------


def alphas_cumprod() -> torch.Tensor:
    """Linear beta schedule of DDPM / DiT (1e-4 .. 0.02 over 1000 steps)."""
    betas = torch.linspace(1e-4, 0.02, NUM_TRAIN_TIMESTEPS, dtype=torch.float64)
    return torch.cumprod(1.0 - betas, dim=0)


def sampling_timesteps(num_steps: int = SAMPLING_STEPS) -> list[int]:
    """Evenly respaced timesteps from 999 down to 0 (improved-DDPM respacing)."""
    if num_steps < 1:
        raise ValueError("need at least one sampling step")
    if num_steps == 1:
        return [NUM_TRAIN_TIMESTEPS - 1]
    last = NUM_TRAIN_TIMESTEPS - 1
    return [int(round(i * last / (num_steps - 1))) for i in range(num_steps)][::-1]


@torch.no_grad()
def sample_batch(model, labels, steps, generator, device) -> torch.Tensor:
    """Ancestral DDPM sampling over the respaced timesteps in ``steps``.

    ``steps`` is a list of ``(timestep, patch)`` pairs in sampling order with
    strictly decreasing timesteps. Uses the posterior variance and clips the
    predicted clean image to [-1, 1] at every step. All noise is drawn on the
    CPU from ``generator`` (one fresh draw per step, whatever the step does),
    so every method sees the same initial noise and per-step noise.
    """
    ac = alphas_cumprod()
    b = labels.shape[0]
    shape = (b, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
    x = torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
    y = labels.to(device)
    for k, (t, patch) in enumerate(steps):
        a_t = float(ac[t])
        a_prev = float(ac[steps[k + 1][0]]) if k + 1 < len(steps) else 1.0
        z = torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
        tt = torch.full((b,), int(t), dtype=torch.long, device=device)
        eps = model(x, tt, y, int(patch)).float()
        x0 = ((x - math.sqrt(1.0 - a_t) * eps) / math.sqrt(a_t)).clamp(-1.0, 1.0)
        eps = (x - math.sqrt(a_t) * x0) / math.sqrt(1.0 - a_t)
        var = (1.0 - a_prev) / (1.0 - a_t) * (1.0 - a_t / a_prev)
        sigma = math.sqrt(max(var, 0.0))
        coef = math.sqrt(max(1.0 - a_prev - var, 0.0))
        x = math.sqrt(a_prev) * x0 + coef * eps + sigma * z
    return x.clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Compute accounting
# ---------------------------------------------------------------------------


def forward_flops(patch: int, rank: int = 0) -> int:
    """Theoretical FLOPs (2 x multiply-accumulates) of one model call on one image.

    Counts every matrix product: tokeniser, timestep MLP, attention
    projections, attention scores and weighted sum, MLP, adaLN modulation,
    low-rank adapters (kept unmerged) and the de-tokeniser.
    """
    n = (IMAGE_SIZE // patch) ** 2
    d = HIDDEN
    m = MLP_RATIO * HIDDEN
    pd = CHANNELS * patch * patch
    flops = 2 * n * pd * d
    flops += 2 * (FREQ_DIM * d + d * d)
    per_block = 2 * n * (3 * d * d + d * d + d * m + m * d)
    per_block += 2 * 2 * n * n * d
    per_block += 2 * d * 6 * d
    if rank:
        per_block += 2 * n * rank * sum(i + o for i, o in lora_shapes().values())
    flops += DEPTH * per_block
    flops += 2 * d * 2 * d + 2 * n * d * pd
    return int(flops)


def reference_flops() -> int:
    """FLOPs of the full-compute reference: 100 steps of the patch-2 model."""
    return SAMPLING_STEPS * forward_flops(BASE_PATCH, 0)


def plan_normalized_flops(patches, ranks: dict[int, int]) -> float:
    total = 0
    for p in patches:
        total += forward_flops(p, 0 if p == BASE_PATCH else ranks[p])
    return total / reference_flops()


def validate_plan(plan, ranks: dict[int, int]) -> list[int]:
    """A plan is a list of SAMPLING_STEPS patch sizes, one per sampling step
    (first entry = noisiest step at t=999, last entry = t=0)."""
    if not isinstance(plan, list) or len(plan) != SAMPLING_STEPS:
        raise ValueError(f"a plan must be a list of exactly {SAMPLING_STEPS} patch sizes")
    patches = []
    for p in plan:
        if isinstance(p, bool) or not isinstance(p, int):
            raise ValueError(f"patch sizes must be integers, got {p!r}")
        if p != BASE_PATCH and p not in ranks:
            raise ValueError(f"plan uses patch size {p}, which the submission does not provide")
        patches.append(int(p))
    return patches


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def timestep_embedding(t: torch.Tensor, dim: int = FREQ_DIM, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _sincos(dim: int, pos: torch.Tensor) -> torch.Tensor:
    omega = 1.0 / (10000.0 ** (torch.arange(dim // 2, dtype=torch.float64) / (dim / 2.0)))
    out = pos[:, None] * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def pos_embed(patch: int) -> torch.Tensor:
    """Fixed 2D sin-cos position embedding at each token's centre, measured in
    units of base-patch cells (so all patch sizes share one coordinate frame)."""
    n = IMAGE_SIZE // patch
    centre = (torch.arange(n, dtype=torch.float64) * patch + (patch - BASE_PATCH) / 2.0) / BASE_PATCH
    gy, gx = torch.meshgrid(centre, centre, indexing="ij")
    emb = torch.cat([_sincos(HIDDEN // 2, gy.reshape(-1)), _sincos(HIDDEN // 2, gx.reshape(-1))], dim=1)
    return emb.float()


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class LoRA(nn.Module):
    def __init__(self, fin: int, fout: int, rank: int):
        super().__init__()
        self.down = nn.Linear(fin, rank, bias=False)
        self.up = nn.Linear(rank, fout, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = HIDDEN
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(d, MLP_RATIO * d)
        self.fc2 = nn.Linear(MLP_RATIO * d, d)
        self.ada = nn.Linear(d, 6 * d)

    def _lin(self, name: str, h: torch.Tensor, lora) -> torch.Tensor:
        out = getattr(self, name)(h)
        if lora is not None:
            out = out + lora[name](h)
        return out

    def forward(self, x: torch.Tensor, c: torch.Tensor, lora=None) -> torch.Tensor:
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(c)).chunk(6, dim=-1)
        h = modulate(self.norm1(x), sh1, sc1)
        b, n, d = h.shape
        qkv = self._lin("qkv", h, lora).reshape(b, n, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        a = a.transpose(1, 2).reshape(b, n, d)
        x = x + g1[:, None] * self._lin("proj", a, lora)
        h = modulate(self.norm2(x), sh2, sc2)
        h = self._lin("fc2", F.gelu(self._lin("fc1", h, lora), approximate="tanh"), lora)
        return x + g2[:, None] * h


class Mode(nn.Module):
    """Extra tokenisation mode for a larger patch size."""

    def __init__(self, patch: int, rank: int):
        super().__init__()
        if patch not in NEW_PATCHES:
            raise ValueError(f"extra modes must use a patch size in {NEW_PATCHES}, got {patch}")
        if rank < 0:
            raise ValueError("LoRA rank must be >= 0")
        self.patch = int(patch)
        self.rank = int(rank)
        dim = CHANNELS * patch * patch
        self.embed = nn.Linear(dim, HIDDEN)
        self.deembed = nn.Linear(HIDDEN, dim)
        self.token = nn.Parameter(torch.zeros(HIDDEN))
        self.lora = nn.ModuleList()
        if rank > 0:
            for _ in range(DEPTH):
                self.lora.append(nn.ModuleDict({k: LoRA(i, o, rank) for k, (i, o) in lora_shapes().items()}))
        self.register_buffer("pos", pos_embed(patch), persistent=False)


class FlexDiT(nn.Module):
    """Pre-trained patch-2 DiT backbone plus optional extra patch-size modes.

    Backbone parameters are every state_dict key not starting with ``modes.``.
    Patch size 2 always runs the backbone exactly as pre-trained.
    """

    def __init__(self, modes: dict[int, int] | None = None):
        super().__init__()
        d = HIDDEN
        self.t_mlp = nn.Sequential(nn.Linear(FREQ_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.y_embed = nn.Embedding(NUM_CLASSES, d)
        self.embed = nn.Linear(CHANNELS * BASE_PATCH * BASE_PATCH, d)
        self.blocks = nn.ModuleList([Block() for _ in range(DEPTH)])
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Linear(d, 2 * d)
        self.deembed = nn.Linear(d, CHANNELS * BASE_PATCH * BASE_PATCH)
        self.register_buffer("pos", pos_embed(BASE_PATCH), persistent=False)
        self.modes = nn.ModuleDict()
        for patch, rank in sorted((modes or {}).items()):
            self.add_mode(patch, rank)

    def add_mode(self, patch: int, rank: int) -> Mode:
        key = str(int(patch))
        if key in self.modes:
            raise ValueError(f"mode {patch} already exists")
        ref = next(self.parameters())
        self.modes[key] = Mode(int(patch), int(rank)).to(device=ref.device, dtype=ref.dtype)
        return self.modes[key]

    def mode_ranks(self) -> dict[int, int]:
        return {int(k): m.rank for k, m in self.modes.items()}

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, patch: int = BASE_PATCH) -> torch.Tensor:
        patch = int(patch)
        tokens = F.unfold(x, kernel_size=patch, stride=patch).transpose(1, 2)
        if patch == BASE_PATCH:
            mode = None
            h = self.embed(tokens) + self.pos
        else:
            mode = self.modes[str(patch)]
            h = mode.embed(tokens) + mode.pos + mode.token
        c = self.t_mlp(timestep_embedding(t)) + self.y_embed(y)
        for i, block in enumerate(self.blocks):
            lora = mode.lora[i] if (mode is not None and mode.rank > 0) else None
            h = block(h, c, lora)
        shift, scale = self.final_ada(F.silu(c)).chunk(2, dim=-1)
        h = modulate(self.final_norm(h), shift, scale)
        out = self.deembed(h) if mode is None else mode.deembed(h)
        return F.fold(out.transpose(1, 2), output_size=(IMAGE_SIZE, IMAGE_SIZE), kernel_size=patch, stride=patch)


def init_backbone_(model: FlexDiT) -> None:
    """DiT initialisation (xavier linears, adaLN-Zero, zero output layer)."""
    for name, module in model.named_modules():
        if name.startswith("modes"):
            continue
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    nn.init.normal_(model.y_embed.weight, std=0.02)
    nn.init.normal_(model.t_mlp[0].weight, std=0.02)
    nn.init.normal_(model.t_mlp[2].weight, std=0.02)
    for block in model.blocks:
        nn.init.zeros_(block.ada.weight)
        nn.init.zeros_(block.ada.bias)
    nn.init.zeros_(model.final_ada.weight)
    nn.init.zeros_(model.final_ada.bias)
    nn.init.zeros_(model.deembed.weight)
    nn.init.zeros_(model.deembed.bias)


def backbone_state(model: FlexDiT) -> dict[str, torch.Tensor]:
    return {k: v for k, v in model.state_dict().items() if not k.startswith("modes.")}


def mode_state(model: FlexDiT) -> dict[str, torch.Tensor]:
    return {k: v for k, v in model.state_dict().items() if k.startswith("modes.")}


def state_digest(state: dict[str, torch.Tensor]) -> str:
    """SHA-256 over keys, shapes and float32 bytes of a state dict."""
    h = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(key.encode())
        h.update(repr(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()
