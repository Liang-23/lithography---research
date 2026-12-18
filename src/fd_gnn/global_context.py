"""Shift- and global-phase-invariant per-mask Global Context Encoders (NA-0012).

Strict METHOD-0003:77 & NA-0012 boundaries:
- Computed strictly PER MASK (never pooled or BatchNorm-mixed across mini-batch).
- EXP-0004 uses the mode head only. EXP-0005 also tests invariant FiLM, without
  introducing a fourth node type or additional graph edges.
- Strictly 0*Delta shift-invariant and global-phase invariant so Mode Head outputs
  b_r(k; M) remain 0*Delta shift-invariant (guaranteeing 1*Delta aerial shift-equivariance).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import torch
import torch.nn as nn

from .fft_ops import _promote_complex_dtype, _promote_real_dtype, disable_autocast, safe_complex_abs


class ConstantG0Encoder(nn.Module):
    """Capacity control with one trainable descriptor shared by all masks."""

    def __init__(self, d_g: int = 64) -> None:
        super().__init__()
        self.d_g = d_g
        self.g_const = nn.Parameter(torch.zeros(d_g))

    def forward(self, A_full: torch.Tensor) -> torch.Tensor:
        return self.g_const.expand(A_full.shape[0], -1)


def _spectral_conv(base_channels: int) -> nn.Sequential:
    layers = []
    in_channels = 5
    for channels in (base_channels, 2 * base_channels, 2 * base_channels):
        layers.extend([
            nn.Conv2d(in_channels, channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(channels if channels < 8 else math.gcd(8, channels), channels),
            nn.SiLU(),
        ])
        in_channels = channels
    return nn.Sequential(*layers)


def _descriptor_head(features: int, d_g: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(features),
        nn.Linear(features, d_g),
        nn.SiLU(),
        nn.Linear(d_g, d_g),
    )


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
        self.conv = _spectral_conv(base_channels)
        self.head = _descriptor_head(4 * base_channels, d_g)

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


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _band_geometry(
    h: int, w: int, k_cut: float, device: torch.device, dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centered coordinates and averaging weights for six rings and 5 x 4 sectors."""
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype) - h // 2,
        torch.arange(w, device=device, dtype=dtype) - w // 2,
        indexing="ij",
    )
    r = torch.sqrt(x.square() + y.square())
    limits = r.new_tensor([0, 0.5, 0.875, 1, 2]) * k_cut
    # Boundaries belong to the lower ring. Opposite wave vectors share an orientation.
    ring = torch.bucketize(r, limits)
    sector = torch.floor(torch.atan2(y, x) * (4.0 / math.pi) + 0.5).long() % 4
    radial = ring == torch.arange(6, device=device)[:, None, None]
    angular = sector == torch.arange(4, device=device)[:, None, None]
    directional = radial[1:, None] & angular[None]
    bins = torch.cat([radial, directional.flatten(0, 1)]).flatten(1).to(dtype)
    weights = bins / bins.sum(1, keepdim=True).clamp_min(1)
    return x / (w / 2), y / (h / 2), weights


class ShiftInvariantMultiBandG2Encoder(nn.Module):
    """EXP-0005 G2. Pool smooth CNN moments and normalized power moments per mask."""

    def __init__(
        self, d_g: int = 64, k_cut: float = 16, base_channels: int = 32, eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if not (k_cut > 0 and eps > 0):
            raise ValueError("k_cut and eps must be positive")
        self.d_g, self.k_cut, self.eps = d_g, float(k_cut), float(eps)
        self.conv = _spectral_conv(base_channels)
        self.head = _descriptor_head(4 * base_channels + 2 * (6 + 5 * 4), d_g)

    def _rms(self, second_moment: torch.Tensor) -> torch.Tensor:
        # Finite derivative at zero, including empty sectors on small grids.
        return (second_moment + self.eps ** 2).sqrt() - self.eps

    def forward(self, A_full: torch.Tensor) -> torch.Tensor:
        with disable_autocast(A_full.device):
            spectrum = A_full.to(_promote_complex_dtype(self.conv[0].weight.dtype))
            amp = safe_complex_abs(spectrum)
            x, y, weights = _band_geometry(*amp.shape[-2:], self.k_cut, amp.device, amp.dtype)
            # The peak is a scale only. No feature or log-amplitude max pooling.
            peak = torch.linalg.vector_norm(amp, ord=math.inf, dim=(-2, -1), keepdim=True)
            normalized = amp / (peak + self.eps)
            channels = torch.stack([
                amp, torch.log(normalized + 1e-4), amp.square(), x.expand_as(amp), y.expand_as(amp),
            ], dim=1)
            feat = self.conv(channels)
            power = normalized.square().flatten(1)
            return self.head(torch.cat([
                feat.mean((-2, -1)), self._rms(feat.square().mean((-2, -1))),
                power @ weights.T, self._rms(power.square() @ weights.T),
            ], dim=1))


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
