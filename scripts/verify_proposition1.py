"""One-second numerical verification of Proposition 1 (SpecHP spectral & boundary properties)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spechp import spechp_filter


def main() -> None:
    torch.manual_seed(42)
    wc = 0.04
    pad = 8
    g = 32
    c = 64

    # 1. Exact Constant-Shift Annihilation: T(F + 1 x b) == T(F)
    f_base = torch.randn(1, c, g, g, dtype=torch.float32)
    b_shift = torch.randn(1, c, 1, 1, dtype=torch.float32) * 10.0
    out_base = spechp_filter(f_base, cutoff=wc, pad=pad)
    out_shift = spechp_filter(f_base + b_shift, cutoff=wc, pad=pad)
    dc_err = float((out_shift - out_base).abs().max().item())

    # 2. Smooth Spotlight Attenuation (1 - ||T(L)||_F^2 / ||L||_F^2)
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, g), torch.linspace(0.0, 1.0, g), indexing="ij"
    )
    spot = torch.exp(-((yy - 0.35) ** 2 + (xx - 0.40) ** 2) / (2.0 * 0.28 ** 2))
    l_field = spot[None, None, :, :].expand(1, c, g, g).clone()
    l_filt = spechp_filter(l_field, cutoff=wc, pad=pad)
    atten_pct = 100.0 * (1.0 - float((l_filt ** 2).sum() / (l_field ** 2).sum()))

    # 3. Theoretical Localized Defect Retention at omega_1 = 3 * omega_c
    w1_retain_pct = 100.0 * ((1.0 - math.exp(-(3.0 ** 2) / 2.0)) ** 2)

    # 4. Boundary Ringing Suppression: Periodic vs Reflect on a linear ramp (Delta B != 0)
    ramp = xx[None, None, :, :].expand(1, c, g, g).clone()
    out_ref = spechp_filter(ramp, cutoff=wc, pad=pad)
    out_per = spechp_filter(ramp, cutoff=wc, pad=0)
    border_mask = torch.zeros((g, g), dtype=torch.bool)
    border_mask[:2, :] = border_mask[-2:, :] = border_mask[:, :2] = border_mask[:, -2:] = True
    ring_ref = float((out_ref[:, :, border_mask] ** 2).mean().sqrt().item())
    ring_per = float((out_per[:, :, border_mask] ** 2).mean().sqrt().item())
    ring_ratio = ring_per / max(ring_ref, 1e-12)

    # 5. Exact Spatial-Channel Commutation: T(F P^T) == T(F) P^T
    f_tok = torch.randn(2, g * g, c, dtype=torch.float32)
    q, _ = torch.linalg.qr(torch.randn(c, c))
    p_perp = torch.eye(c) - q[:, :16] @ q[:, :16].T
    lhs = spechp_filter(f_tok @ p_perp.T, cutoff=wc, pad=pad)
    rhs = spechp_filter(f_tok, cutoff=wc, pad=pad) @ p_perp.T
    comm_err = float((lhs - rhs).abs().max().item())

    print("=== Proposition 1 Numerical Verification (wc=0.04, p=8) ===")
    print(f"  (1) Exact DC shift max abs error  : {dc_err:.3e}  (PASS < 1e-5)")
    print(f"  (2) Spotlight energy attenuation  : {atten_pct:.2f}%")
    print(f"  (3) Defect energy retention (3wc) : {w1_retain_pct:.2f}%  (paper: 97.79%)")
    print(f"  (4) Border ringing reduction      : {ring_ratio:.2f}x  (periodic RMS / reflect RMS)")
    print(f"  (5) Spatial-channel commute error : {comm_err:.3e}  (PASS < 1e-5)")

    assert dc_err < 1e-5, f"DC error too large: {dc_err}"
    assert ring_ratio > 3.0, f"Expected >3x ringing reduction, got {ring_ratio}"
    assert comm_err < 1e-5, f"Commutation error too large: {comm_err}"
    print("ALL PROPOSITION 1 CHECKS PASSED!")


if __name__ == "__main__":
    main()
