import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class DiffusionConfig:
    image_size: int = 32
    channels: int = 1
    num_classes: int = 4
    hidden: int = 128
    depth: int = 4
    heads: int = 4
    timesteps: int = 64
    patch_powerful: int = 2
    patch_weak: int = 4
    lora_rank: int = 8


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / max(half - 1, 1))
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class LoRALinear(nn.Module):
    """Linear layer with an optional unmerged LoRA branch for weak-patch inference."""

    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.rank = rank
        if rank > 0:
            self.lora_down = nn.Linear(in_features, rank, bias=False)
            self.lora_up = nn.Linear(rank, out_features, bias=False)
            nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor, use_lora: bool = False) -> torch.Tensor:
        y = self.linear(x)
        if use_lora and self.rank > 0:
            y = y + self.lora_up(self.lora_down(x))
        return y


class AdaBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, lora_rank: int):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.qkv = LoRALinear(hidden, 3 * hidden, lora_rank)
        self.proj = LoRALinear(hidden, hidden, lora_rank)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.mlp_fc1 = LoRALinear(hidden, 4 * hidden, lora_rank)
        self.mlp_fc2 = LoRALinear(4 * hidden, hidden, lora_rank)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden))

    def _attention(self, h: torch.Tensor, use_lora: bool) -> torch.Tensor:
        b, n, _ = h.shape
        q, k, v = self.qkv(h, use_lora).chunk(3, dim=-1)
        q = q.view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.heads, self.head_dim).transpose(1, 2)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(b, n, self.hidden)
        return self.proj(h, use_lora)

    def _mlp(self, h: torch.Tensor, use_lora: bool) -> torch.Tensor:
        return self.mlp_fc2(F.gelu(self.mlp_fc1(h, use_lora)), use_lora)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, use_lora: bool = False) -> torch.Tensor:
        s1, b1, g1, s2, b2, g2 = self.ada(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + s1[:, None]) + b1[:, None]
        h = self._attention(h, use_lora)
        x = x + (1 + g1[:, None]) * h
        h = self.norm2(x) * (1 + s2[:, None]) + b2[:, None]
        x = x + (1 + g2[:, None]) * self._mlp(h, use_lora)
        return x


def _resize_matrix(src: int, dst: int, device: torch.device) -> torch.Tensor:
    eye = torch.eye(src * src, device=device).view(src * src, 1, src, src)
    out = F.interpolate(eye, size=(dst, dst), mode="bilinear", align_corners=False)
    return out.view(src * src, dst * dst).T


def _project_spatial_weight(weight: torch.Tensor, src_patch: int, dst_patch: int, channels: int) -> torch.Tensor:
    if src_patch == dst_patch:
        return weight
    device = weight.device
    q = torch.linalg.pinv(_resize_matrix(src_patch, dst_patch, device))
    # weight: [out, channels * src^2]. Project independently per channel.
    out_dim = weight.shape[0]
    w = weight.view(out_dim, channels, src_patch * src_patch)
    projected = torch.einsum("ocp,pq->ocq", w, q)
    return projected.reshape(out_dim, channels * dst_patch * dst_patch)


class FlexiDiT(nn.Module):
    def __init__(self, cfg: DiffusionConfig, flex: bool = True):
        super().__init__()
        self.cfg = cfg
        self.flex = flex
        self.base_patch = cfg.patch_weak if flex else cfg.patch_powerful
        self.in_dim = cfg.channels * self.base_patch * self.base_patch
        self.out_dim = cfg.channels * self.base_patch * self.base_patch
        self.patch_embed = nn.Linear(self.in_dim, cfg.hidden)
        self.patch_out = nn.Linear(cfg.hidden, self.out_dim)
        if flex:
            powerful_dim = cfg.channels * cfg.patch_powerful * cfg.patch_powerful
            self.powerful_patch_embed = nn.Linear(powerful_dim, cfg.hidden)
            self.powerful_patch_out = nn.Linear(cfg.hidden, powerful_dim)
        max_tokens = (cfg.image_size // cfg.patch_powerful) ** 2
        self.pos_embed = nn.Parameter(torch.randn(max_tokens, cfg.hidden) * 0.02)
        self.patch_embed_id = nn.Embedding(8, cfg.hidden)
        if flex:
            # The preservation variant keeps the original patch-size path unchanged
            # and learns a separate patch-size token only for the new weak mode.
            self.weak_patch_embed = nn.Parameter(torch.zeros(cfg.hidden))
        self.time_mlp = nn.Sequential(nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(), nn.Linear(cfg.hidden, cfg.hidden))
        self.class_embed = nn.Embedding(cfg.num_classes, cfg.hidden)
        self.blocks = nn.ModuleList([AdaBlock(cfg.hidden, cfg.heads, cfg.lora_rank) for _ in range(cfg.depth)])
        self.final_norm = nn.LayerNorm(cfg.hidden)

    def _patchify(self, x: torch.Tensor, patch: int) -> torch.Tensor:
        b, c, h, w = x.shape
        return F.unfold(x, kernel_size=patch, stride=patch).transpose(1, 2)

    def _unpatchify(self, tokens: torch.Tensor, patch: int) -> torch.Tensor:
        b, n, dim = tokens.shape
        side = int(math.sqrt(n))
        x = tokens.transpose(1, 2)
        return F.fold(x, output_size=(side * patch, side * patch), kernel_size=patch, stride=patch)

    def _embed(self, patches: torch.Tensor, patch: int) -> torch.Tensor:
        if self.flex and patch == self.cfg.patch_powerful:
            return self.powerful_patch_embed(patches)
        if not self.flex or patch == self.base_patch:
            return F.linear(patches, self.patch_embed.weight, self.patch_embed.bias)
        w = _project_spatial_weight(self.patch_embed.weight, self.base_patch, patch, self.cfg.channels)
        return F.linear(patches, w, self.patch_embed.bias)

    def _decode(self, x: torch.Tensor, patch: int) -> torch.Tensor:
        if self.flex and patch == self.cfg.patch_powerful:
            return self.powerful_patch_out(x)
        if not self.flex or patch == self.base_patch:
            return self.patch_out(x)
        # De-embedding maps hidden to pixels, so project transposed spatial weights.
        w = self.patch_out.weight.T
        w = _project_spatial_weight(w, self.base_patch, patch, self.cfg.channels).T
        b = self.patch_out.bias.view(self.cfg.channels, self.base_patch * self.base_patch)
        q = torch.linalg.pinv(_resize_matrix(self.base_patch, patch, b.device))
        b = torch.einsum("cp,pq->cq", b, q).reshape(-1)
        return F.linear(x, w, b)

    def _pos(self, patch: int, batch: int, device: torch.device) -> torch.Tensor:
        side = self.cfg.image_size // patch
        full = int(math.sqrt(self.pos_embed.shape[0]))
        pos = self.pos_embed.view(1, full, full, -1).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(side, side), mode="bilinear", align_corners=False)
        return pos.permute(0, 2, 3, 1).reshape(1, side * side, -1).expand(batch, -1, -1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, labels: torch.Tensor, patch: int) -> torch.Tensor:
        patches = self._patchify(x, patch)
        h = self._embed(patches, patch)
        h = h + self._pos(patch, x.shape[0], x.device)
        use_weak_adapters = self.flex and patch == self.cfg.patch_weak
        if use_weak_adapters:
            h = h + self.weak_patch_embed[None, None]
        else:
            h = h + self.patch_embed_id(torch.full((x.shape[0],), patch, device=x.device))[:, None]
        cond = self.time_mlp(timestep_embedding(t, self.cfg.hidden)) + self.class_embed(labels)
        for block in self.blocks:
            h = block(h, cond, use_lora=use_weak_adapters)
        out = self._decode(self.final_norm(h), patch)
        return self._unpatchify(out, patch)


class GaussianDiffusion:
    def __init__(self, timesteps: int, device: torch.device):
        self.timesteps = timesteps
        betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
        alphas = 1.0 - betas
        self.alphas = alphas
        self.alpha_bars = torch.cumprod(alphas, dim=0)
        self.betas = betas

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bars[t].view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise

    @torch.no_grad()
    def sample(self, model: nn.Module, labels: torch.Tensor, weak_steps: int, patch_weak: int, patch_powerful: int) -> torch.Tensor:
        x = torch.randn(labels.numel(), 1, 32, 32, device=labels.device)
        for i, step in enumerate(reversed(range(self.timesteps))):
            t = torch.full((labels.numel(),), step, device=labels.device, dtype=torch.long)
            patch = patch_weak if i < weak_steps else patch_powerful
            eps = model(x, t, labels, patch)
            alpha = self.alphas[step]
            abar = self.alpha_bars[step]
            beta = self.betas[step]
            x = (x - beta / (1.0 - abar).sqrt() * eps) / alpha.sqrt()
            if step > 0:
                x = x + beta.sqrt() * torch.randn_like(x)
        return x.clamp(-1, 1)


def copy_static_to_flex(static: FlexiDiT, flex: FlexiDiT) -> None:
    flex.blocks.load_state_dict(static.blocks.state_dict())
    flex.final_norm.load_state_dict(static.final_norm.state_dict())
    flex.time_mlp.load_state_dict(static.time_mlp.state_dict())
    flex.class_embed.load_state_dict(static.class_embed.state_dict())
    with torch.no_grad():
        flex.pos_embed.copy_(static.pos_embed)
        flex.patch_embed_id.load_state_dict(static.patch_embed_id.state_dict())
        flex.powerful_patch_embed.load_state_dict(static.patch_embed.state_dict())
        flex.powerful_patch_out.load_state_dict(static.patch_out.state_dict())
        # Initialize weak underlying patch-4 weights from patch-2 static weights by bilinear projection.
        w = _project_spatial_weight(static.patch_embed.weight, static.cfg.patch_powerful, flex.cfg.patch_weak, static.cfg.channels)
        flex.patch_embed.weight.copy_(w)
        flex.patch_embed.bias.copy_(static.patch_embed.bias)
        wout = _project_spatial_weight(static.patch_out.weight.T, static.cfg.patch_powerful, flex.cfg.patch_weak, static.cfg.channels).T
        flex.patch_out.weight.copy_(wout)
        b = static.patch_out.bias.view(static.cfg.channels, static.cfg.patch_powerful ** 2)
        q = torch.linalg.pinv(_resize_matrix(static.cfg.patch_powerful, flex.cfg.patch_weak, b.device))
        flex.patch_out.bias.copy_(torch.einsum("cp,pq->cq", b, q).reshape(-1))
