"""Clean end-to-end evaluation CLI for SpecHP on industrial anomaly detection datasets.

Example:
    python scripts/eval_benchmark.py \\
        --train-dir /path/to/mvtec/bottle/train/good \\
        --test-dir /path/to/mvtec/bottle/test \\
        --gt-dir /path/to/mvtec/bottle/ground_truth \\
        --method spechp --shift spotlight --backbone vitb14_reg4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spechp import (
    SubspacePCAScorer,
    apply_shift,
    dc_only_filter,
    load_dinov2_reg,
    median_debias,
    spechp_filter,
)


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    paths: List[Path],
    res: int,
    layers: tuple[int, ...],
    shift: str,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    chunks = []
    for i in range(0, len(paths), batch_size):
        imgs = []
        for p in paths[i : i + batch_size]:
            im = np.array(Image.open(p).convert("RGB").resize((res, res), Image.BICUBIC), dtype=np.uint8)
            if shift != "clean":
                im = apply_shift(im, shift)
            imgs.append(im)
        x = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        x = (x - mean) / std
        chunks.append(model.forward_intermediate_patches(x, layer_indices=layers).cpu())
    return torch.cat(chunks, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SpecHP / SubspaceAD / DC-Only on one category.")
    parser.add_argument("--train-dir", type=Path, required=True, help="Directory of normal training PNG/JPG images.")
    parser.add_argument("--test-dir", type=Path, required=True, help="Test root containing good/ and defect subdirs.")
    parser.add_argument("--method", choices=["subspacead", "dc_only", "spechp", "spechp_periodic"], default="spechp")
    parser.add_argument("--shift", default="clean", help="Shift: clean, dark, over_exp, gamma, spotlight, color_temp.")
    parser.add_argument("--backbone", choices=["vitb14_reg4", "vitl14_reg4"], default="vitb14_reg4")
    parser.add_argument("--res", type=int, default=448)
    parser.add_argument("--cutoff", type=float, default=0.04)
    parser.add_argument("--pad", type=int, default=8)
    parser.add_argument("--max-train", type=int, default=120)
    parser.add_argument("--meddeb", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = (6, 7, 8, 9) if args.backbone == "vitb14_reg4" else (13, 14, 15, 16, 17, 18)
    model = load_dinov2_reg(args.backbone, device=device)

    tr_paths = sorted(list(args.train_dir.glob("*.png")) + list(args.train_dir.glob("*.jpg")))
    if args.max_train > 0 and len(tr_paths) > args.max_train:
        rng = np.random.default_rng(42)
        idx = sorted(rng.choice(len(tr_paths), size=args.max_train, replace=False))
        tr_paths = [tr_paths[i] for i in idx]

    te_paths, y_true = [], []
    for sub in sorted(args.test_dir.iterdir()):
        if not sub.is_dir():
            continue
        is_anom = 0 if sub.name == "good" else 1
        for p in sorted(list(sub.glob("*.png")) + list(sub.glob("*.jpg"))):
            te_paths.append(p)
            y_true.append(is_anom)

    def transform(feats: torch.Tensor) -> torch.Tensor:
        if args.method == "subspacead":
            return feats
        if args.method == "dc_only":
            return dc_only_filter(feats)
        if args.method == "spechp_periodic":
            return spechp_filter(feats.to(device), cutoff=args.cutoff, pad=0).cpu()
        return spechp_filter(feats.to(device), cutoff=args.cutoff, pad=args.pad).cpu()

    f_tr = transform(extract_features(model, tr_paths, args.res, layers, "clean", args.batch_size, device))
    scorer = SubspacePCAScorer(ev_ratio=0.99, device=device).fit(f_tr)

    f_te = transform(extract_features(model, te_paths, args.res, layers, args.shift, args.batch_size, device))
    patch_scores = scorer.score(f_te)
    g = int(round(patch_scores.shape[1] ** 0.5))
    maps = np.stack([gaussian_filter(cv2.resize(s.reshape(g, g), (256, 256)), sigma=4.0) for s in patch_scores])
    if args.meddeb:
        maps = median_debias(maps)

    img_scores = maps.reshape(len(maps), -1).max(axis=1)
    i_auroc = 100.0 * roc_auc_score(y_true, img_scores)
    print(f"Method={args.method} | Shift={args.shift} | n_train={len(tr_paths)} | n_test={len(te_paths)} | I-AUROC={i_auroc:.2f}%")


if __name__ == "__main__":
    main()
