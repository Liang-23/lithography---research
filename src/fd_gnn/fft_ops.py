"""Frozen FFT contracts, Alt 4 decoupled SOCS-FFT renderer, and W3 sparse diagnostic.

Mathematical contracts (matching METHOD-0003 & NA-0011):
- Forward mask spectrum (resolution-invariant Fourier-series convention):
      A(k) = fftshift(fft2(M, norm="backward")) / (H * W)
- Alt 4 exact all-pairs decoupled SOCS-FFT renderer with p >= 2 frequency zero-padding:
      psi_r(k) = b_r(k; M) * A(k)
      E_r(x_pad) = ifft2(ifftshift(psi_pad_r), norm="forward")
      I_pad(x_pad) = sum_{r=1}^R (Re(E_r)^2 + Im(E_r)^2) >= 0
      I(x) = I_pad[:, ::p, ::p]
- Guaranteed realness, Hermitian symmetry, nonnegativity I(x) >= 0, and exact
  amplitude consistency across pad_factor=1 and pad_factor=2.
- All complex/FFT ops execute in fp32 (or fp64 if input is fp64) with AMP disabled
  to prevent fp16 complex instability.
"""

from __future__ import annotations

import contextlib
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


def disable_autocast(device: torch.device):
    """Never silently fall back to mixed precision on CPU or CUDA."""
    if device.type in ("cpu", "cuda"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    if device.type in ("xpu", "mps"):
        try:
            return torch.amp.autocast(device_type=device.type, enabled=False)
        except (RuntimeError, ValueError):  # Older backends without AMP
            pass
    return contextlib.nullcontext()


def _promote_real_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote fp16/bf16 to fp32 while preserving fp32 and fp64."""
    if dtype == torch.float64:
        return torch.float64
    return torch.float32


def _promote_complex_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote complex inputs to complex64 or preserve complex128."""
    if dtype in (torch.float64, torch.complex128):
        return torch.complex128
    return torch.complex64


def safe_complex_abs(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Smooth U(1)-invariant modulus |z| with strictly finite zero-gradient at z=0.

    Computes sqrt(Re(z)^2 + Im(z)^2 + eps^2) - eps, clamped at >= 0.
    Exact 0 at z=0 (with derivative 0/(2*eps) = 0) and exact |z| to O(eps) elsewhere.
    """
    with disable_autocast(z.device):
        z = z.to(_promote_complex_dtype(z.dtype))
        mag_sq = z.real.square() + z.imag.square()
        return (torch.sqrt(mag_sq + (eps * eps)) - eps).clamp_min(0.0)


def mask_to_spectrum(mask: torch.Tensor) -> torch.Tensor:
    """Compute centered Fourier-series spectrum A(k) of a 2D spatial mask.

    Args:
        mask: Real (or complex) spatial mask tensor of shape (..., H, W).

    Returns:
        Complex spectrum tensor of shape (..., H, W), fftshifted so DC is at
        (H // 2, W // 2), preserving float32 -> complex64 and float64 -> complex128.
    """
    with disable_autocast(mask.device):
        if mask.is_complex():
            x = mask.to(_promote_complex_dtype(mask.dtype))
        else:
            x = mask.to(_promote_real_dtype(mask.dtype))
        h, w = x.shape[-2], x.shape[-1]
        spec = torch.fft.fft2(x, norm="backward") / float(h * w)
        return torch.fft.fftshift(spec, dim=(-2, -1))


def spectrum_from_intensity(intensity: torch.Tensor) -> torch.Tensor:
    """Compute centered Fourier-series spectrum I_hat(q) of a spatial intensity image."""
    return mask_to_spectrum(intensity)


def hermitian_residual(I_hat: torch.Tensor, reduce: str = "max") -> torch.Tensor:
    """Compute Hermitian symmetry residual |I_hat(-q) - conj(I_hat(q))| on fftshifted grid.

    Handles both even and odd grid sizes accurately, including the self-conjugate
    Nyquist frequency bin on even-sized DFT grids.

    Args:
        I_hat: Centered complex spectrum of shape (..., H, W).
        reduce: "max" (scalar max), "batch" (per-item max over H, W), or "none".
    """
    with disable_autocast(I_hat.device):
        x = I_hat.to(_promote_complex_dtype(I_hat.dtype))
        h, w = x.shape[-2], x.shape[-1]
        iy = torch.arange(h, device=x.device)
        ix = torch.arange(w, device=x.device)
        iy_neg = (2 * (h // 2) - iy) % h
        ix_neg = (2 * (w // 2) - ix) % w
        x_neg = x[..., iy_neg[:, None], ix_neg[None, :]]
        diff = (x_neg - x.conj()).abs()
        if reduce == "max":
            return diff.amax()
        if reduce == "batch":
            return diff.amax(dim=(-2, -1))
        if reduce == "none":
            return diff
        raise ValueError(f"Unsupported reduce mode: {reduce!r}")


def _parse_grid_size(grid_size: Union[int, Tuple[int, int], Sequence[int]]) -> Tuple[int, int]:
    if isinstance(grid_size, int):
        return (grid_size, grid_size)
    if len(grid_size) != 2:
        raise ValueError(f"grid_size must be int or length-2 sequence, got {grid_size!r}")
    return (int(grid_size[0]), int(grid_size[1]))


class SOCSFFTRenderer(nn.Module):
    """Alt 4 exact decoupled Sum-of-Coherent-Systems (SOCS) FFT renderer.

    Executes the unique valid optical order:
        1. Frequency-domain multiply: psi_r(k) = b_r(k; M) * A(k)
        2. Embed into centered (p*H, p*W) zero-padded frequency grid
        3. 2D IFFT (norm="forward") to spatial complex field E_r(x_pad)
        4. Spatial squared modulus and sum over r = 1..R: I_pad = sum_r |E_r|^2 >= 0
        5. Subsample original grid I = I_pad[:, ::p, ::p]
    """

    def __init__(
        self,
        grid_size: Union[int, Tuple[int, int]],
        pupil_coords_yx: torch.Tensor,
        pad_factor: int = 2,
    ) -> None:
        super().__init__()
        h, w = _parse_grid_size(grid_size)
        p = int(pad_factor)
        if p < 1:
            raise ValueError(f"pad_factor must be >= 1, got {pad_factor}")

        coords = torch.as_tensor(pupil_coords_yx, dtype=torch.long)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"pupil_coords_yx must have shape (N, 2), got {tuple(coords.shape)}")

        self.grid_h = h
        self.grid_w = w
        self.pad_factor = p
        self.pad_h = p * h
        self.pad_w = p * w
        self.num_nodes = int(coords.shape[0])

        ky = coords[:, 0]
        kx = coords[:, 1]
        pad_y = self.pad_h // 2 + ky
        pad_x = self.pad_w // 2 + kx
        if (pad_y < 0).any() or (pad_y >= self.pad_h).any() or (pad_x < 0).any() or (pad_x >= self.pad_w).any():
            raise ValueError("pupil_coords_yx out of bounds for padded frequency grid")

        pad_flat_idx = pad_y * self.pad_w + pad_x
        self.register_buffer("pupil_coords_yx", coords.clone())
        self.register_buffer("pad_flat_idx", pad_flat_idx.long())

    def forward(
        self,
        b: torch.Tensor,
        A_active: torch.Tensor,
        return_padded: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Render spatial aerial intensity from active-node effective modes.

        Args:
            b: Complex effective modes of shape (B, N, R).
            A_active: Complex mask Fourier coefficients on active nodes, shape (B, N).
            return_padded: If True, returns (I, I_pad) where I_pad has shape (B, pH, pW).

        Returns:
            Strictly real, nonnegative intensity I of shape (B, H, W) (or tuple with I_pad).
        """
        with disable_autocast(b.device):
            target_cdtype = _promote_complex_dtype(torch.promote_types(b.dtype, A_active.dtype))
            b_c = b.to(target_cdtype)
            a_c = A_active.to(target_cdtype)
            real_dtype = torch.float64 if target_cdtype == torch.complex128 else torch.float32

            bsz, n_nodes, rank = b_c.shape
            if n_nodes != self.num_nodes:
                raise ValueError(f"Expected {self.num_nodes} active nodes, got {n_nodes}")

            # 1. Frequency-domain multiply preserving full complex phase
            psi_active = b_c * a_c.unsqueeze(-1)  # (B, N, R)
            psi_brn = psi_active.permute(0, 2, 1)  # (B, R, N)

            # 2. Out-of-place scatter onto centered zero-padded (pH, pW) grid
            flat_size = self.pad_h * self.pad_w
            idx_exp = self.pad_flat_idx.view(1, 1, n_nodes).expand(bsz, rank, n_nodes)
            psi_r = torch.zeros(bsz, rank, flat_size, dtype=real_dtype, device=b_c.device).scatter(
                2, idx_exp, psi_brn.real
            )
            psi_i = torch.zeros(bsz, rank, flat_size, dtype=real_dtype, device=b_c.device).scatter(
                2, idx_exp, psi_brn.imag
            )
            psi_pad = torch.complex(psi_r, psi_i).view(bsz, rank, self.pad_h, self.pad_w)

            # 3. 2D IFFT (norm="forward") -> spatial complex fields E_r(x_pad)
            E_pad = torch.fft.ifft2(torch.fft.ifftshift(psi_pad, dim=(-2, -1)), norm="forward")

            # 4. Spatial squared modulus summed over rank R -> strictly real & >= 0
            I_pad = (E_pad.real.square() + E_pad.imag.square()).sum(dim=1)  # (B, pH, pW)

            # 5. Subsample original H x W grid
            p = self.pad_factor
            I = I_pad[:, ::p, ::p]
            if return_padded:
                return I, I_pad
            return I


class SparsePairRenderer(nn.Module):
    """W3 diagnostic sparse-pair quadratic renderer.

    Computes I_hat_P(q) = sum_{(k,l) in P, k-l=q} sum_r psi_r(k) psi_r^*(l)
    followed by 2D IFFT. Used strictly for W3 ablation comparing sparse-pair
    rendering against Alt 4 SOCS-FFT and reproducing the Check M5 negative-intensity
    Hadamard counterexample.
    """

    def __init__(
        self,
        grid_size: Union[int, Tuple[int, int]],
        pupil_coords_yx: torch.Tensor,
        pair_k_idx: torch.Tensor,
        pair_l_idx: torch.Tensor,
        pad_factor: int = 1,
        include_diagonal: bool = True,
        ifft_norm: str = "forward",
    ) -> None:
        super().__init__()
        h, w = _parse_grid_size(grid_size)
        p = int(pad_factor)
        if p < 1:
            raise ValueError(f"pad_factor must be >= 1, got {pad_factor}")

        coords = torch.as_tensor(pupil_coords_yx, dtype=torch.long)
        n_nodes = int(coords.shape[0])
        pk = torch.as_tensor(pair_k_idx, dtype=torch.long).tolist()
        pl = torch.as_tensor(pair_l_idx, dtype=torch.long).tolist()

        seen = set()
        eff_k = []
        eff_l = []
        for k_i, l_i in zip(pk, pl):
            if (k_i, l_i) not in seen:
                seen.add((k_i, l_i))
                eff_k.append(k_i)
                eff_l.append(l_i)
        if include_diagonal:
            for k_i in range(n_nodes):
                if (k_i, k_i) not in seen:
                    seen.add((k_i, k_i))
                    eff_k.append(k_i)
                    eff_l.append(k_i)

        self.grid_h = h
        self.grid_w = w
        self.pad_factor = p
        self.pad_h = p * h
        self.pad_w = p * w
        self.ifft_norm = ifft_norm

        eff_k_t = torch.tensor(eff_k, dtype=torch.long)
        eff_l_t = torch.tensor(eff_l, dtype=torch.long)
        qy = coords[eff_k_t, 0] - coords[eff_l_t, 0]
        qx = coords[eff_k_t, 1] - coords[eff_l_t, 1]
        qy_idx = (self.pad_h // 2 + qy) % self.pad_h
        qx_idx = (self.pad_w // 2 + qx) % self.pad_w
        q_flat_idx = qy_idx * self.pad_w + qx_idx

        self.register_buffer("pair_k_idx", eff_k_t)
        self.register_buffer("pair_l_idx", eff_l_t)
        self.register_buffer("q_flat_idx", q_flat_idx)

    def render_from_psi(
        self,
        psi_active: torch.Tensor,
        return_spectrum: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Render complex spatial intensity directly from modulated field psi_active (B, N, R)."""
        with disable_autocast(psi_active.device):
            cdtype = _promote_complex_dtype(psi_active.dtype)
            real_dtype = torch.float64 if cdtype == torch.complex128 else torch.float32
            psi = psi_active.to(cdtype)
            bsz = psi.shape[0]
            flat_size = self.pad_h * self.pad_w

            psi_k = psi[:, self.pair_k_idx, :]  # (B, P_eff, R)
            psi_l = psi[:, self.pair_l_idx, :]  # (B, P_eff, R)
            c_kl = (psi_k * psi_l.conj()).sum(dim=-1)  # (B, P_eff)

            out_r = torch.zeros(bsz, flat_size, dtype=real_dtype, device=psi.device).index_add(
                1, self.q_flat_idx, c_kl.real
            )
            out_i = torch.zeros(bsz, flat_size, dtype=real_dtype, device=psi.device).index_add(
                1, self.q_flat_idx, c_kl.imag
            )
            I_hat_pad = torch.complex(out_r, out_i).view(bsz, self.pad_h, self.pad_w)
            I_complex_pad = torch.fft.ifft2(
                torch.fft.ifftshift(I_hat_pad, dim=(-2, -1)), norm=self.ifft_norm
            )
            p = self.pad_factor
            I_complex = I_complex_pad[:, ::p, ::p]
            if return_spectrum:
                return I_complex, I_hat_pad
            return I_complex

    def forward(
        self,
        b: torch.Tensor,
        A_active: torch.Tensor,
        return_spectrum: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Render complex spatial intensity from modes b (B, N, R) and spectrum A_active (B, N)."""
        with disable_autocast(b.device):
            cdtype = _promote_complex_dtype(torch.promote_types(b.dtype, A_active.dtype))
            psi_active = b.to(cdtype) * A_active.to(cdtype).unsqueeze(-1)
            return self.render_from_psi(psi_active, return_spectrum=return_spectrum)


def reproduce_check_m5_counterexample() -> Dict[str, object]:
    """Reproduce the exact W3 / Check M5 1D N=4 sparse-Hadamard counterexample.

    From NA0011.md §4.2 (W3):
      - Frequencies k in {0, 1, 2, 3} on 1D grid of length N=4 (represented as 1x4).
      - Rank-1 PSD mode vector psi = [1, 1, 1, 0]^T.
      - Removing the single transpose-symmetric pair (0, 2) and (2, 0) preserves
        Hermitian symmetry yet yields I_P(x=2) = -0.25 < 0 under standard 1/N IDFT,
        whereas full all-pairs rendering yields I_full(x=2) = +0.25 >= 0.
    """
    coords_yx = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 3]], dtype=torch.long)
    psi = torch.tensor([[[1.0], [1.0], [1.0], [0.0]]], dtype=torch.complex64)  # (1, 4, 1)

    all_k, all_l = [], []
    sparse_k, sparse_l = [], []
    for k in range(4):
        for l in range(4):
            all_k.append(k)
            all_l.append(l)
            if (k, l) not in ((0, 2), (2, 0)):
                sparse_k.append(k)
                sparse_l.append(l)

    full_renderer = SparsePairRenderer(
        grid_size=(1, 4),
        pupil_coords_yx=coords_yx,
        pair_k_idx=torch.tensor(all_k, dtype=torch.long),
        pair_l_idx=torch.tensor(all_l, dtype=torch.long),
        pad_factor=1,
        include_diagonal=False,
        ifft_norm="backward",
    )
    sparse_renderer = SparsePairRenderer(
        grid_size=(1, 4),
        pupil_coords_yx=coords_yx,
        pair_k_idx=torch.tensor(sparse_k, dtype=torch.long),
        pair_l_idx=torch.tensor(sparse_l, dtype=torch.long),
        pad_factor=1,
        include_diagonal=False,
        ifft_norm="backward",
    )

    I_full, I_hat_full = full_renderer.render_from_psi(psi, return_spectrum=True)
    I_sparse, I_hat_sparse = sparse_renderer.render_from_psi(psi, return_spectrum=True)

    return {
        "I_full": I_full[0, 0].real,
        "I_sparse": I_sparse[0, 0].real,
        "I_hat_full": I_hat_full[0, 0],
        "I_hat_sparse": I_hat_sparse[0, 0],
        "I_full_at_2": float(I_full[0, 0, 2].real.item()),
        "I_sparse_at_2": float(I_sparse[0, 0, 2].real.item()),
        "min_full": float(I_full.real.min().item()),
        "min_sparse": float(I_sparse.real.min().item()),
        "hermitian_residual_sparse": float(hermitian_residual(I_hat_sparse).item()),
        "imag_leakage_sparse": float(I_sparse.imag.abs().max().item()),
    }
