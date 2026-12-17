"""Shift- and global-phase-invariant per-mask Global Context Encoders (NA-0012).

Strict METHOD-0003:77 & NA-0012 boundaries:
- Computed strictly PER MASK (never pooled or BatchNorm-mixed across mini-batch).
- Side-channel into Mode Head only (zero fourth node type, zero extra graph edges).
- Strictly 0*Delta shift-invariant and global-phase invariant so Mode Head outputs
  b_r(k; M) remain 0*Delta shift-invariant (guaranteeing 1*Delta aerial shift-equivariance).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .fft_ops import _promote_complex_dtype, _promote_real_dtype, disable_autocast, safe_complex_abs


class ShiftInvariantG2Encoder(nn.Module):
    """Encoder beta: lightweight per-mask full-spectrum shift-invariant 2D ConvNet.

    Takes full complex spectrum A_full of shape (B, H, W), constructs 5 strictly
    0*Delta shift-invariant & global-phase-invariant channels:
        X_spec^{inv}(j) = [|A(j)|, log(|A(j)| + eps), |A(j)|^2, jx_tilde, jy_tilde]
    and encodes them with GroupNorm + SiLU strided 2D convolutions + global mean & max
    spatial pooling into a per-mask descriptor g_M of shape (B, d_g).
    """

    def __init__(self, d_g: int = 64, base_channels: int = 32, eps: float = 1e-8) -> None:
        super().__init__()
        self.d_g = d_g
        self.eps = float(eps)
        c1 = base_channels
        c2 = base_channels * 2

        g1 = min(8, c1)
        g2 = min(8, c2)
        self.conv = nn.Sequential(
            nn.Conv2d(5, c1, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(g1, c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(g2, c2),
            nn.SiLU(),
            nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(g2, c2),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * c2),
            nn.Linear(2 * c2, d_g),
            nn.SiLU(),
            nn.Linear(d_g, d_g),
        )

    def forward(self, A_full: torch.Tensor) -> torch.Tensor:
        """Encode full complex spectrum (B, H, W) -> per-mask invariant vector (B, d_g)."""
        with disable_autocast(A_full.device):
            A_full = A_full.to(_promote_complex_dtype(self.conv[0].weight.dtype))
            bsz, h, w = A_full.shape
            real_dtype = A_full.real.dtype
            dev = A_full.device

            amp = safe_complex_abs(A_full)  # (B, H, W), 0*Delta & global-phase inv
            log_amp = torch.log(amp + self.eps)
            power = A_full.real.square() + A_full.imag.square()

            jx = (torch.arange(w, device=dev, dtype=real_dtype) - float(w // 2)) / max(w / 2.0, 1.0)
            jy = (torch.arange(h, device=dev, dtype=real_dtype) - float(h // 2)) / max(h / 2.0, 1.0)
            jy_grid, jx_grid = torch.meshgrid(jy, jx, indexing="ij")
            jx_b = jx_grid.unsqueeze(0).expand(bsz, h, w)
            jy_b = jy_grid.unsqueeze(0).expand(bsz, h, w)

            x = torch.stack([amp, log_amp, power, jx_b, jy_b], dim=1)  # (B, 5, H, W)

            # Keep the descriptor in the same precision as the invariant mode head.
            feat = self.conv(x)
            pool_mean = feat.mean(dim=(-2, -1))
            pool_max = feat.amax(dim=(-2, -1))
            return self.head(torch.cat([pool_mean, pool_max], dim=-1))


class ShiftInvariantG1Encoder(nn.Module):
    """Per-mask graph-global shift-invariant readout over active Frequency Nodes.

    Computes degree-weighted mean, max, and normalized sum over strictly invariant
    node summaries [h_inv, Re(u), Im(u)] -> per-mask descriptor g_M of shape (B, d_g).
    """

    def __init__(self, in_dim: int, d_g: int = 64) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.d_g = d_g
        self.head = nn.Sequential(
            nn.LayerNorm(3 * in_dim),
            nn.Linear(3 * in_dim, d_g),
            nn.SiLU(),
            nn.Linear(d_g, d_g),
        )

    def forward(self, node_feat: torch.Tensor, node_deg: torch.Tensor) -> torch.Tensor:
        """Read out invariant node features (B, N, in_dim) -> per-mask vector (B, d_g)."""
        with disable_autocast(node_feat.device):
            node_feat = node_feat.to(_promote_real_dtype(self.head[0].weight.dtype))
            bsz, num_nodes, _ = node_feat.shape
            if num_nodes == 0:
                return node_feat.new_zeros(bsz, self.d_g)
            w = (node_deg.to(node_feat) + 1.0).view(1, num_nodes, 1)
            deg_w_mean = (w * node_feat).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            node_max = node_feat.amax(dim=1)
            node_sum = node_feat.sum(dim=1) / math.sqrt(float(num_nodes))
            return self.head(torch.cat([deg_w_mean, node_max, node_sum], dim=-1))
