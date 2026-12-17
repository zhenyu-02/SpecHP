# SpecHP: Training-Free Feature-Space Harmonic Filtering for Illumination-Robust Industrial Anomaly Detection

Official PyTorch implementation and verification artifacts for **"SpecHP: Training-Free Feature-Space Harmonic Filtering for Illumination-Robust Industrial Anomaly Detection"** (2026).

[English](README.md) | [简体中文](README.zh-CN.md) | [Author Preprint (8p PDF)](paper/SpecHP-Preprint-8p.pdf)

<p align="center">
  <img src="figures/fig1_teaser.png" width="96%" alt="SpecHP Teaser: Illumination-Robust Industrial Anomaly Detection" />
</p>

---

## Core Idea (8 Lines of PyTorch)

**SpecHP** lifts reflection-padded 2-D isotropic Gaussian high-pass filtering from raw pixels onto the frozen **DINOv2-reg** patch-token lattice (`32x32xC`), removing smooth unseen illumination drift *after* semantic foreground–background separation — with **0 trainable parameters**, **0 synthetic augmentations**, and **0.17 ms/image** overhead on an NVIDIA L4 GPU.

```python
import torch
import torch.nn.functional as F

def spechp(feats: torch.Tensor, wc: float = 0.04, p: int = 8) -> torch.Tensor:
    """feats: (B, C, H, W) frozen ViT patch-token lattice."""
    x = F.pad(feats, (p, p, p, p), mode="reflect")
    Hp, Wp = x.shape[-2:]
    fy = torch.fft.fftfreq(Hp, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(Wp, device=x.device)[None, :]
    H = 1.0 - torch.exp(-(fy**2 + fx**2) / (2.0 * wc * wc))
    y = torch.fft.irfft2(torch.fft.rfft2(x) * H, s=(Hp, Wp))
    return y[:, :, p:-p, p:-p] if p > 0 else y
```

<p align="center">
  <img src="figures/fig2_mechanism.png" width="96%" alt="SpecHP Feature-Space 2D FFT High-Pass Mechanism" />
</p>

## Headline Results (AU-PRO@0.05 %, Frozen DINOv2-B/14, Locked `wc=0.04`)

| Benchmark | PatchCore (WRN50-2) | SubspaceAD | NFAD (Proj.-only) | **SpecHP (0-Aug)** | **SpecHP + NFAD** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AeBAD-S** (Real 4-Domain) | 40.78 | 60.23 | 63.94 | **66.12** (`+5.89`) | **68.00** |
| **MVTec AD 2** (8-Cat `test_public`, All Shifted) | 15.04 | 34.56 | 34.23 | **36.37** (7/8 wins) | 35.80 |
| **MVTec AD 2** (Official Blind Server `priv` / `mix`) | 37.64 / 35.11 | — | — | **46.37 / 39.82** (`6 ms`) | — |
| **VisA** (12-Cat 5-Shift Avg) | — | 69.29 | 72.85 | **76.94** (12/12 wins) | **78.84** |
| **MVTec AD** (15-Cat 5-Shift Avg) | 47.98 | 65.96 | 73.71 | 72.80 (12/15 wins) | **76.95** |
| **27-Cat Pooled Spotlight** (VisA + MVTec) | — | 53.18 | 54.79 | **73.36** (`+18.57` vs NFAD) | **73.63** |

<p align="center">
  <img src="figures/fig4_quantitative_analysis.png" width="96%" alt="Quantitative Shift Breakdown and Ablations" />
</p>

### Qualitative Localization & Failure Mode Analysis

<p align="center">
  <img src="figures/fig3_qualitative.png" width="96%" alt="Qualitative Anomaly Localization Heatmaps and Tile Failure Mode" />
</p>

## Quick Verification (CPU, < 3 Seconds, No Dataset Download Required)

```bash
pip install -r requirements.txt

# 1. Run unit tests (DC invariance, spatial-channel commutation, PCA scorer, shifts)
python -m unittest discover -s tests -v

# 2. Numerically verify Proposition 1 (DC < 1e-14, 85.7% attenuation, 4.4x ringing reduction)
python scripts/verify_proposition1.py

# 3. Verify all paper & supplementary table numbers against SHA-256 locked JSON logs
python scripts/verify_tables.py
```

## Model Weights & Datasets

- **Custom weights:** **None required** — SpecHP has **0 trainable parameters**.
- **Pretrained backbone:** `spechp.load_dinov2_reg("vitb14_reg4")` automatically downloads official frozen Meta DINOv2-reg weights (`dinov2_vitb14_reg4_pretrain.pth` or `dinov2_vitl14_reg4_pretrain.pth`) to `~/.cache/spechp/`.
- **Single-category evaluation CLI:**
  ```bash
  python scripts/eval_benchmark.py \
      --train-dir /path/to/mvtec/bottle/train/good \
      --test-dir /path/to/mvtec/bottle/test \
      --method spechp --shift spotlight --backbone vitb14_reg4
  ```

## Repository Structure

- `spechp/` — Core modular library (`operator.py`, `pca_scorer.py`, `backbone.py`, `shifts.py`)
- `scripts/` — Proposition 1 verification, table re-verification, and benchmark evaluation CLI
- `tests/` — Unit tests (`test_spechp.py`)
- `verified_results/` — Locked experimental JSON logs + `SHA256SUMS.txt`
- `figures/` — High-resolution mechanism, quantitative, and qualitative figures
- `paper/` — Author Preprint PDF (8 pages)

## License

MIT License (see [LICENSE](LICENSE)). Official Meta DINOv2 weights remain subject to Meta's DINOv2 license.
