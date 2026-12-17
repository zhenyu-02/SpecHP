# SpecHP：面向抗光照工业异常检测的免训练特征空间谐波滤波

论文 **"SpecHP: Training-Free Feature-Space Harmonic Filtering for Illumination-Robust Industrial Anomaly Detection"** 的官方 PyTorch 实现与可复现验证包。

[English](README.md) | [简体中文](README.zh-CN.md) | [作者预印本 (8页 PDF)](paper/SpecHP-Preprint-8p.pdf)

<p align="center">
  <img src="figures/fig1_teaser.png" width="96%" alt="SpecHP 效果总览：真实未见光照与局部聚光灯下的工业异常定位" />
</p>

---

## 核心方法（8 行 PyTorch 代码）

**SpecHP** 将经典镜像延拓二维各向同性高斯高通滤波从像素域移入冻结 **DINOv2-reg** 的特征块网格（`32×32×C`），在完成语义前景/背景分离后再滤除平滑光照漂移：**零可训练参数、零合成数据增强、NVIDIA L4 仅增加 `0.17 ms/图` 推理开销**。

```python
import torch
import torch.nn.functional as F

def spechp(feats: torch.Tensor, wc: float = 0.04, p: int = 8) -> torch.Tensor:
    """feats: (B, C, H, W) 冻结 ViT 特征网格。"""
    x = F.pad(feats, (p, p, p, p), mode="reflect")
    Hp, Wp = x.shape[-2:]
    fy = torch.fft.fftfreq(Hp, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(Wp, device=x.device)[None, :]
    H = 1.0 - torch.exp(-(fy**2 + fx**2) / (2.0 * wc * wc))
    y = torch.fft.irfft2(torch.fft.rfft2(x) * H, s=(Hp, Wp))
    return y[:, :, p:-p, p:-p] if p > 0 else y
```

<p align="center">
  <img src="figures/fig2_mechanism.png" width="96%" alt="SpecHP 特征空间二维傅里叶高通滤波机理图" />
</p>

## 核心指标（AU-PRO@0.05 %，冻结 DINOv2-B/14，全局锁死 `wc=0.04`）

| 基准 | PatchCore (WRN50-2) | SubspaceAD | NFAD (投影分支) | **SpecHP (零增强)** | **SpecHP + NFAD** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AeBAD-S**（真实 4 域） | 40.78 | 60.23 | 63.94 | **66.12**（`+5.89`） | **68.00** |
| **MVTec AD 2**（8 类 `test_public`） | 15.04 | 34.56 | 34.23 | **36.37**（7/8 胜） | 35.80 |
| **MVTec AD 2**（官方盲测 `priv` / `mix`） | 37.64 / 35.11 | — | — | **46.37 / 39.82**（`6 ms`） | — |
| **VisA**（12 类 5 漂移均值） | — | 69.29 | 72.85 | **76.94**（12/12 胜） | **78.84** |
| **MVTec AD**（15 类 5 漂移均值） | 47.98 | 65.96 | 73.71 | 72.80（12/15 胜） | **76.95** |
| **27 类局部聚光灯 Spotlight** | — | 53.18 | 54.79 | **73.36**（超 NFAD `+18.57`） | **73.63** |

<p align="center">
  <img src="figures/fig4_quantitative_analysis.png" width="96%" alt="分光照漂移定量对比与消融实验" />
</p>

### 定性热力图与失效边界分析

<p align="center">
  <img src="figures/fig3_qualitative.png" width="96%" alt="真实未见光照与聚光灯定性热力图及 tile 失效边界" />
</p>

## 3 秒零数据集快速验证（CPU 即可运行）

```bash
pip install -r requirements.txt

# 1. 运行单元测试（精确 DC 湮灭、空间-通道交换律、float64 PCA、光照漂移）
python -m unittest discover -s tests -v

# 2. 数值验证 Proposition 1（DC 误差 < 1e-14、聚光灯衰减 85.7%、边界振铃降 4.4 倍）
python scripts/verify_proposition1.py

# 3. 对照 SHA-256 锁定 JSON 日志逐项复算论文全部主表与附表
python scripts/verify_tables.py
```

## 权重与复现说明

- **自训权重**：**无需任何自训权重**（`SpecHP` 零参数）。
- **预训练主干**：调用 `spechp.load_dinov2_reg("vitb14_reg4")` 时自动从 Meta 官方地址下载冻结 DINOv2-reg 权重至 `~/.cache/spechp/`。
- **单类评测命令**：
  ```bash
  python scripts/eval_benchmark.py \
      --train-dir /path/to/mvtec/bottle/train/good \
      --test-dir /path/to/mvtec/bottle/test \
      --method spechp --shift spotlight --backbone vitb14_reg4
  ```

## 开源许可

本项目代码采用 MIT 协议（见 [LICENSE](LICENSE)）；Meta 官方 DINOv2 预训练权重遵循 Meta DINOv2 许可协议。
