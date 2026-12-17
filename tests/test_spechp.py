"""Unit tests for SpecHP operators, PCA scorer, and illumination shifts."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from spechp import (
    ILLUMINATION_SHIFTS,
    SubspacePCAScorer,
    apply_shift,
    dc_only_filter,
    fit_nfad_projector,
    median_debias,
    spechp_filter,
)


class TestSpecHP(unittest.TestCase):
    def test_exact_dc_annihilation(self) -> None:
        torch.manual_seed(0)
        f = torch.randn(2, 32, 16, 16)
        b = torch.randn(2, 32, 1, 1) * 25.0
        y1 = spechp_filter(f, cutoff=0.04, pad=4)
        y2 = spechp_filter(f + b, cutoff=0.04, pad=4)
        self.assertLess(float((y1 - y2).abs().max().item()), 5e-5)

    def test_3d_and_4d_equivalence(self) -> None:
        torch.manual_seed(1)
        f4 = torch.randn(2, 16, 12, 12)
        f3 = f4.permute(0, 2, 3, 1).reshape(2, 144, 16)
        y4 = spechp_filter(f4, cutoff=0.04, pad=4)
        y3 = spechp_filter(f3, cutoff=0.04, pad=4)
        y3_as_4 = y3.reshape(2, 12, 12, 16).permute(0, 3, 1, 2)
        self.assertLess(float((y4 - y3_as_4).abs().max().item()), 1e-6)

    def test_spatial_channel_commutation(self) -> None:
        torch.manual_seed(2)
        f = torch.randn(2, 256, 32)
        p_perp = fit_nfad_projector(f, f + 0.5 * torch.randn_like(f), ev_ratio=0.50)
        lhs = spechp_filter(f @ p_perp.T, cutoff=0.04, pad=4)
        rhs = spechp_filter(f, cutoff=0.04, pad=4) @ p_perp.T
        self.assertLess(float((lhs - rhs).abs().max().item()), 1e-5)

    def test_dc_only_and_pca_scorer(self) -> None:
        torch.manual_seed(3)
        x_tr = torch.randn(10, 64, 24)
        x_dc = dc_only_filter(x_tr)
        self.assertLess(float(x_dc.mean(dim=1).abs().max().item()), 1e-6)
        scorer = SubspacePCAScorer(ev_ratio=0.95).fit(x_tr)
        scores = scorer.score(x_tr[:2])
        self.assertEqual(scores.shape, (2, 64))
        self.assertTrue(np.all(scores >= 0.0))

    def test_shifts_and_meddeb(self) -> None:
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        for name in ILLUMINATION_SHIFTS:
            out = apply_shift(img, name)
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, np.uint8)
        m = np.array([[[1.0, 2.0], [3.0, 10.0]]], dtype=np.float32)
        deb = median_debias(m)
        self.assertAlmostEqual(float(deb[0, 1, 1]), 7.5, places=5)
        self.assertAlmostEqual(float(deb[0, 0, 0]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
