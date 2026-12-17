"""Core zero-parameter feature-space spectral filtering operators for SpecHP."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def spechp_filter(
    feats: torch.Tensor,
    cutoff: float = 0.04,
    pad: int = 8,
    grid_hw: Optional[tuple[int, int]] = None,
) -> torch.Tensor:
    """Apply reflection-padded 2-D isotropic Gaussian high-pass filtering (SpecHP).

    Args:
        feats: Patch-token tensor of shape ``(B, P, C)`` or ``(B, C, H, W)``.
        cutoff: Normalized spatial cutoff frequency ``omega_c`` in cycles/patch (default ``0.04``).
        pad: Whole-sample reflection padding width ``p`` in patches (``0`` = periodic FFT control).
        grid_hw: Optional ``(H_g, W_g)`` when ``feats`` is 3-D non-square.

    Returns:
        Filtered tensor with the exact same shape and float32 dtype as input.
    """
    is_3d = feats.ndim == 3
    if is_3d:
        b, p_tok, c = feats.shape
        if grid_hw is None:
            g = int(round(math.sqrt(p_tok)))
            if g * g != p_tok:
                raise ValueError(f"Non-square token count {p_tok}; pass grid_hw=(H, W).")
            h_g, w_g = g, g
        else:
            h_g, w_g = grid_hw
        x = feats.reshape(b, h_g, w_g, c).permute(0, 3, 1, 2).to(torch.float32)
    elif feats.ndim == 4:
        b, c, h_g, w_g = feats.shape
        x = feats.to(torch.float32)
    else:
        raise ValueError(f"Expected 3-D (B, P, C) or 4-D (B, C, H, W) tensor, got {feats.shape}.")

    if pad > 0:
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    hp_h, hp_w = x.shape[-2], x.shape[-1]

    fy = torch.fft.fftfreq(hp_h, device=x.device, dtype=torch.float32)[:, None]
    fx = torch.fft.rfftfreq(hp_w, device=x.device, dtype=torch.float32)[None, :]
    r2 = fy * fy + fx * fx
    h_filt = (1.0 - torch.exp(-r2 / (2.0 * cutoff * cutoff)))[None, None, :, :]

    y = torch.fft.irfft2(torch.fft.rfft2(x) * h_filt, s=(hp_h, hp_w))
    if pad > 0:
        y = y[:, :, pad:-pad, pad:-pad]

    if is_3d:
        return y.permute(0, 2, 3, 1).reshape(b, h_g * w_g, c)
    return y


@torch.no_grad()
def dc_only_filter(feats: torch.Tensor) -> torch.Tensor:
    """DC-Only spatial mean-subtraction control (zeroes only omega=0)."""
    if feats.ndim == 3:
        return feats - feats.mean(dim=1, keepdim=True)
    if feats.ndim == 4:
        return feats - feats.mean(dim=(-2, -1), keepdim=True)
    raise ValueError(f"Expected 3-D or 4-D tensor, got {feats.shape}.")


def median_debias(score_maps: np.ndarray) -> np.ndarray:
    """Optional single-image median residual debiasing (MedDeb)."""
    med = np.median(score_maps, axis=(-2, -1), keepdims=True)
    return np.maximum(0.0, score_maps - med).astype(np.float32)


@torch.no_grad()
def fit_nfad_projector(
    feats_clean: torch.Tensor,
    feats_aug: torch.Tensor,
    ev_ratio: float = 0.50,
) -> torch.Tensor:
    """Fit channel-wise photometric nuisance projector P_perp = I - U U^T (NFAD).

    Args:
        feats_clean: Normal training patch features ``(N, P, C)``.
        feats_aug: Photometrically augmented paired features ``(N, P, C)``.
        ev_ratio: Fraction of nuisance difference variance projected out (default ``0.50``).

    Returns:
        Channel projection matrix ``P_perp`` of shape ``(C, C)`` in float32.
    """
    diff = (feats_aug - feats_clean).reshape(-1, feats_clean.shape[-1]).to(torch.float64)
    diff = diff - diff.mean(dim=0, keepdim=True)
    cov = (diff.T @ diff) / max(diff.shape[0] - 1, 1)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = torch.clamp(eigvals.flip(0), min=0.0)
    eigvecs = eigvecs.flip(1)
    cum = torch.cumsum(eigvals, dim=0) / torch.clamp(eigvals.sum(), min=1e-12)
    k = int((cum < ev_ratio).sum().item()) + 1
    k = max(1, min(k, eigvecs.shape[1]))
    u = eigvecs[:, :k]
    p_perp = torch.eye(cov.shape[0], device=cov.device, dtype=torch.float64) - u @ u.T
    return p_perp.to(torch.float32)
