"""
Self-contained exact PyTorch implementation of Meta DINOv2 ViT-B/14 with 4 Register Tokens
(`dinov2_vitb14_reg4_pretrain.pth`), supporting arbitrary input resolutions (bicubic pos_embed
interpolation) and intermediate layer extraction on CUDA, Apple MPS, or CPU.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, N, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoV2RegViT(nn.Module):
    """Exact loader for official Meta DINOv2 ViT-B/14 (or ViT-L/14) with 4 register tokens."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        patch_size: int = 14,
        num_register_tokens: int = 4,
        num_pos_patches: int = 1369,  # 37 x 37 for 518px pretrain
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_pos_patches, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.patch_embed = PatchEmbed(patch_size=patch_size, embed_dim=embed_dim)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def _interpolate_pos_encoding(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        npatch = x.shape[1] - 1
        n_orig = self.pos_embed.shape[1] - 1
        if npatch == n_orig and h == w:
            return self.pos_embed
        class_pos = self.pos_embed[:, 0:1]
        patch_pos = self.pos_embed[:, 1:]
        orig_size = int(math.isqrt(n_orig))
        patch_pos = patch_pos.reshape(1, orig_size, orig_size, self.embed_dim).permute(0, 3, 1, 2)
        h_p, w_p = h // self.patch_size, w // self.patch_size
        patch_pos = F.interpolate(
            patch_pos.float(), size=(h_p, w_p), mode="bicubic", align_corners=False
        ).to(x.dtype)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h_p * w_p, self.embed_dim)
        return torch.cat([class_pos, patch_pos], dim=1)

    @torch.no_grad()
    def forward_intermediate_patches(
        self, x: torch.Tensor, layer_indices: Sequence[int] = (6, 7, 8, 9)
    ) -> torch.Tensor:
        """Extract mean of patch tokens across specified 0-indexed block outputs.
        Default (6, 7, 8, 9) corresponds to middle-upper layers of 12-layer ViT-B/14
        (equivalent to layers 22-28 of 40-layer ViT-G/14 in SubspaceAD).
        """
        b, _, h, w = x.shape
        tokens = self.patch_embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        x_tok = torch.cat([cls, tokens], dim=1)
        x_tok = x_tok + self._interpolate_pos_encoding(x_tok, h, w)
        # Insert register tokens right after CLS token (official DINOv2-reg order!)
        reg = self.register_tokens.expand(b, -1, -1)
        x_tok = torch.cat([x_tok[:, :1], reg, x_tok[:, 1:]], dim=1)

        drop_front = 1 + self.num_register_tokens
        norm_indices = set(idx if idx >= 0 else self.depth + idx for idx in layer_indices)
        acc = None
        for i, blk in enumerate(self.blocks):
            x_tok = blk(x_tok)
            if i in norm_indices:
                patch_tok = x_tok[:, drop_front:, :]
                acc = patch_tok if acc is None else (acc + patch_tok)
        assert acc is not None
        return acc / float(len(norm_indices))

    @classmethod
    def from_pretrained_pth(cls, ckpt_path: str | Path, device: torch.device) -> "DinoV2RegViT":
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        embed_dim = sd["cls_token"].shape[-1]
        depth = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1
        num_heads = embed_dim // 64
        num_reg = sd["register_tokens"].shape[1]
        num_pos = sd["pos_embed"].shape[1] - 1
        model = cls(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            patch_size=14,
            num_register_tokens=num_reg,
            num_pos_patches=num_pos,
        )
        missing, unexpected = model.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, f"Mismatch: {missing}, {unexpected}"
        return model.eval().to(device)


OFFICIAL_DINOV2_URLS = {
    "vitb14_reg4": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
    "vitl14_reg4": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
}


def load_dinov2_reg(
    variant: str = "vitb14_reg4",
    cache_dir: str | Path = "~/.cache/spechp",
    device: str | torch.device = "cpu",
) -> DinoV2RegViT:
    """Download (if needed) and load an official frozen Meta DINOv2-reg checkpoint."""
    import urllib.request

    if variant not in OFFICIAL_DINOV2_URLS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(OFFICIAL_DINOV2_URLS)}.")
    cache = Path(cache_dir).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    ckpt = cache / f"dinov2_{variant}_pretrain.pth"
    if not ckpt.exists():
        url = OFFICIAL_DINOV2_URLS[variant]
        print(f"Downloading official Meta DINOv2 checkpoint: {url} -> {ckpt}", flush=True)
        urllib.request.urlretrieve(url, ckpt)
    return DinoV2RegViT.from_pretrained_pth(ckpt, device=torch.device(device))
