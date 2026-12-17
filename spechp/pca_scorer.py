"""Closed-form float64 PCA Euclidean subspace anomaly scorer (SubspaceAD-compatible)."""

from __future__ import annotations

import numpy as np
import torch


class SubspacePCAScorer:
    """Norm-preserving Euclidean residual scorer on a 99%-variance normal PCA subspace."""

    def __init__(self, ev_ratio: float = 0.99, device: str | torch.device = "cpu") -> None:
        self.ev_ratio = ev_ratio
        self.device = torch.device(device)
        self.mu: torch.Tensor | None = None
        self.comp: torch.Tensor | None = None
        self.rank: int = 0

    @torch.no_grad()
    def fit(self, feats: np.ndarray | torch.Tensor) -> "SubspacePCAScorer":
        """Fit exact float64 covariance PCA on normal training features ``(N, P, C)``."""
        t = torch.as_tensor(feats, device=self.device, dtype=torch.float64)
        flat = t.reshape(-1, t.shape[-1])
        mu = flat.mean(dim=0)
        tc = flat - mu
        cov = (tc.T @ tc) / max(tc.shape[0] - 1, 1)
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = torch.clamp(eigvals.flip(0), min=0.0)
        eigvecs = eigvecs.flip(1)
        cum = torch.cumsum(eigvals, dim=0) / torch.clamp(eigvals.sum(), min=1e-12)
        r = int((cum < self.ev_ratio).sum().item()) + 1
        r = max(1, min(r, eigvecs.shape[1]))
        self.rank = r
        self.comp = eigvecs[:, :r].to(torch.float32)
        self.mu = mu.to(torch.float32)
        return self

    @torch.no_grad()
    def score(self, feats: np.ndarray | torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """Compute per-patch squared Euclidean subspace residual ``(N, P)``."""
        if self.mu is None or self.comp is None:
            raise RuntimeError("Call fit() before score().")
        n, p_tok, _ = feats.shape
        out = np.zeros((n, p_tok), dtype=np.float32)
        for i in range(0, n, batch_size):
            chunk = torch.as_tensor(feats[i : i + batch_size], device=self.device, dtype=torch.float32)
            tc = chunk - self.mu
            proj = (tc @ self.comp) @ self.comp.T
            out[i : i + batch_size] = ((tc - proj) ** 2).sum(dim=-1).cpu().numpy()
        return out
