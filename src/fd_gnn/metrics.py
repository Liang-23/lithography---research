"""Pure-PyTorch Lithography Evaluation Metrics & Symmetry Diagnostics.

Zero scikit-image dependency: implements MSE, NMSE, Gaussian SSIM, Sobel gradient
& mid-threshold contour errors, radial difference-frequency error E(q), spatial &
spectral 1*Delta shift-equivariance error, and global-phase invariance error.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fft_ops import hermitian_residual, mask_to_spectrum, spectrum_from_intensity


def _ensure_bhw(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(0)
    if x.ndim == 4 and x.shape[1] == 1:
        return x[:, 0]
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected tensor of shape (H,W), (B,H,W), or (B,1,H,W), got {tuple(x.shape)}")


def require_same_shape(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    if actual.shape != expected.shape:
        raise ValueError(f"{label} shape mismatch: {tuple(actual.shape)} vs {tuple(expected.shape)}")


def validate_batch(masks: torch.Tensor, targets: torch.Tensor, stems: Sequence[str]) -> None:
    """Loader batches have exactly one BHW mask and target per stem."""
    if masks.ndim != 3 or not all(masks.shape):
        raise ValueError(f"Expected nonempty (B,H,W) masks, got {tuple(masks.shape)}")
    require_same_shape(targets, masks, "target/mask")
    if not isinstance(stems, (list, tuple)) or len(stems) != len(masks):
        raise ValueError(f"Expected one stem per mask for batch of size {len(masks)}")


def _image_pair(pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    require_same_shape(pred, target, "prediction/target")
    return _ensure_bhw(pred), _ensure_bhw(target)


def mse(pred: torch.Tensor, target: torch.Tensor, *, per_sample: bool = False) -> torch.Tensor:
    """Mean squared error over the spatial grid, averaged over the batch by default."""
    p, t = (x.float() for x in _image_pair(pred, target))
    if per_sample:
        return (p - t).square().mean(dim=(-2, -1))
    return F.mse_loss(p, t)


def nmse(
    pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12, *, per_sample: bool = False
) -> torch.Tensor:
    """Per-sample normalized MSE averaged across batch."""
    p, t = (x.float() for x in _image_pair(pred, target))
    num = (p - t).square().sum(dim=(-2, -1))
    den = t.square().sum(dim=(-2, -1)) + eps
    values = num / den
    return values if per_sample else values.mean()


def _gaussian_kernel_1d(
    window_size: int, sigma: float, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords.square()) / (2.0 * sigma * sigma))
    return (g1d / g1d.sum()).view(1, 1, 1, window_size)


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
    k1: float = 0.01,
    k2: float = 0.03,
    *,
    per_sample: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch 2D Gaussian SSIM (Wang et al. 2004), zero external dependencies."""
    # Accumulate moments in FP64: E[x²] - E[x]² loses the local contrast
    # of nearly uniform FP32 patches. Separable filtering retains zero padding.
    p, t = (x.double().unsqueeze(1) for x in _image_pair(pred, target))
    h, w = p.shape[-2], p.shape[-1]
    ws = min(int(window_size), h, w)
    if ws % 2 == 0:
        ws = max(ws - 1, 1)

    kernel = _gaussian_kernel_1d(ws, sigma, p.dtype, p.device)
    pad = ws // 2

    def blur(x: torch.Tensor) -> torch.Tensor:
        rows = F.conv2d(x, kernel, padding=(0, pad))
        return F.conv2d(rows, kernel.transpose(2, 3), padding=(pad, 0))

    mu_p = blur(p)
    mu_t = blur(t)
    mu_p_sq = mu_p.square()
    mu_t_sq = mu_t.square()
    mu_pt = mu_p * mu_t

    sigma_p_sq = (blur(p.square()) - mu_p_sq).clamp_min(0.0)
    sigma_t_sq = (blur(t.square()) - mu_t_sq).clamp_min(0.0)
    # Enforce Cauchy-Schwarz even at zero variance. The roundoff guard
    # must not backpropagate through sqrt(0) when SSIM is used as a loss.
    bound = (sigma_p_sq * sigma_t_sq).detach().sqrt()
    sigma_pt = (blur(p * t) - mu_pt).clamp(-bound, bound)

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    num = (2.0 * mu_pt + c1) * (2.0 * sigma_pt + c2)
    den = (mu_p_sq + mu_t_sq + c1) * (sigma_p_sq + sigma_t_sq + c2)
    ssim_map = (num / den.clamp_min(1e-12)).clamp(-1.0, 1.0)
    values = ssim_map.mean(dim=(1, 2, 3))
    return (values if per_sample else values.mean()).float()


def edge_contour_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: Optional[float] = None,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Compute Sobel edge-gradient L1 error plus mid-threshold contour MAE & IoU."""
    p, t = (x.float().unsqueeze(1) for x in _image_pair(pred, target))
    dev, dtype = p.device, p.dtype

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=dtype, device=dev)
    ky = kx.t()
    sobel_x = kx.view(1, 1, 3, 3)
    sobel_y = ky.view(1, 1, 3, 3)

    gx_p = F.conv2d(p, sobel_x, padding=1)
    gy_p = F.conv2d(p, sobel_y, padding=1)
    gx_t = F.conv2d(t, sobel_x, padding=1)
    gy_t = F.conv2d(t, sobel_y, padding=1)

    g_p = torch.sqrt(gx_p.square() + gy_p.square() + eps * eps)
    g_t = torch.sqrt(gx_t.square() + gy_t.square() + eps * eps)
    sobel_l1 = float(F.l1_loss(g_p, g_t).item())

    if threshold is None:
        t_min = t.amin(dim=(-2, -1), keepdim=True)
        t_max = t.amax(dim=(-2, -1), keepdim=True)
        thr = 0.5 * (t_min + t_max)
    else:
        thr = torch.tensor(float(threshold), dtype=dtype, device=dev)

    p_bin = (p >= thr).float()
    t_bin = (t >= thr).float()
    contour_mae = float((p_bin - t_bin).abs().mean().item())
    inter = (p_bin * t_bin).sum(dim=(-2, -1))
    union = ((p_bin + t_bin) > 0.5).float().sum(dim=(-2, -1)).clamp_min(1.0)
    contour_iou = float((inter / union).mean().item())

    return {
        "sobel_grad_l1": sobel_l1,
        "contour_mae": contour_mae,
        "contour_iou": contour_iou,
        "contour_err": 1.0 - contour_iou,
    }


def _spectral_error(
    pred: torch.Tensor, target: torch.Tensor, eps: float,
) -> Tuple[torch.Tensor, float]:
    """Share the exact FFT and per-image reduction between validation and reporting."""
    p, t = (x.float() for x in _image_pair(pred, target))
    p_hat = spectrum_from_intensity(p)
    t_hat = spectrum_from_intensity(t)
    diff_mag = (p_hat - t_hat).abs()
    rel_l2 = float(
        (
            torch.sqrt(diff_mag.square().sum(dim=(-2, -1)))
            / torch.sqrt(t_hat.abs().square().sum(dim=(-2, -1))).clamp_min(eps)
        )
        .mean()
        .item()
    )
    return diff_mag, rel_l2


def spectral_rel_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> float:
    """Mean relative spectral L2 without radial bins or per-band scalar transfers."""
    return _spectral_error(pred, target, eps)[1]


def diff_freq_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    max_q: Optional[int] = None,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Compute difference-frequency spectral error E(q) between pred and target intensities."""
    diff_mag, rel_l2 = _spectral_error(pred, target, eps)
    h, w = diff_mag.shape[-2:]
    dev = diff_mag.device
    qy = torch.arange(h, device=dev) - (h // 2)
    qx = torch.arange(w, device=dev) - (w // 2)
    qyy, qxx = torch.meshgrid(qy, qx, indexing="ij")
    q_rad = torch.sqrt(qyy.float().square() + qxx.float().square())

    q_cap = int(max_q) if max_q is not None else min(h, w) // 4
    low_mask = q_rad <= max(q_cap / 3.0, 2.0)
    mid_mask = (q_rad > max(q_cap / 3.0, 2.0)) & (q_rad <= q_cap)
    high_mask = q_rad > q_cap

    def _band_err(mask: torch.Tensor) -> float:
        if not mask.any():
            return 0.0
        return float(diff_mag[:, mask].mean().item())

    q_bins = torch.round(q_rad).long()
    radial_profile: Dict[int, float] = {}
    for r in range(0, min(q_cap, 32) + 1):
        m = q_bins == r
        if m.any():
            radial_profile[r] = float(diff_mag[:, m].mean().item())

    return {
        "spectral_rel_l2": rel_l2,
        "low_q_mae": _band_err(low_mask),
        "mid_q_mae": _band_err(mid_mask),
        "high_q_mae": _band_err(high_mask),
        "radial_eq": radial_profile,
    }


spectral_error_metrics = diff_freq_error


def _require_finite(x: torch.Tensor, label: str) -> None:
    if not torch.isfinite(x).all():
        raise ValueError(f"Non-finite value in {label} (NaN or Inf)")


def _max_relative_l2(actual: torch.Tensor, expected: torch.Tensor, eps: float, label: str) -> float:
    """Only return finite scalars to the across-transform max/mean reductions."""
    require_same_shape(actual, expected, label)
    _require_finite(actual, label)
    _require_finite(expected, f"{label} reference")
    batch = expected.shape[0]
    num = torch.linalg.vector_norm((actual - expected).reshape(batch, -1), dim=1)
    den = torch.linalg.vector_norm(expected.reshape(batch, -1), dim=1).clamp_min(eps)
    rel = num / den
    # Even finite inputs can overflow a norm. An infinite denominator can
    # otherwise turn a nonzero error into a seemingly perfect zero.
    _require_finite(torch.stack((num, den, rel)), f"{label} relative L2")
    return float(rel.max().item())


def _finite_max(values: torch.Tensor | Sequence[float], label: str) -> float:
    """Check pixel errors or the entire transform sequence before taking its maximum."""
    if not isinstance(values, torch.Tensor):
        values = torch.tensor(values, dtype=torch.float64)
    _require_finite(values, label)
    return float(values.max().item())


@torch.no_grad()
def shift_equivariance_error(
    model: nn.Module,
    mask: torch.Tensor,
    shifts: Sequence[Tuple[int, int]] = ((3, -5), (-7, 4), (11, 9)),
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Measure exact 1*Delta spatial/spectral shift-equivariance and 0*Delta mode invariance."""
    was_training = model.training
    model.eval()
    try:
        m = _ensure_bhw(mask)
        _require_finite(m, "shift input")
        h, w = m.shape[-2], m.shape[-1]
        I_0 = model(m)
        require_same_shape(I_0, m, "shift prediction/mask")
        I_0_hat = spectrum_from_intensity(I_0)
        require_same_shape(I_0_hat, m, "shift spectrum/mask")
        has_modes = hasattr(model, "predict_modes")
        b_0 = model.predict_modes(m) if has_modes else None
        if b_0 is not None and b_0.shape[0] != len(m):
            raise ValueError("Shift modes batch size mismatch")

        qy = (torch.arange(h, device=m.device, dtype=torch.float64) - (h // 2)).view(1, h, 1)
        qx = (torch.arange(w, device=m.device, dtype=torch.float64) - (w // 2)).view(1, 1, w)

        spatial_errs = []
        spectral_errs = []
        mode_errs = []

        for dy, dx in shifts:
            m_s = torch.roll(m, shifts=(dy, dx), dims=(-2, -1))
            I_s = model(m_s)
            I_exp = torch.roll(I_0, shifts=(dy, dx), dims=(-2, -1))

            label = f"shift {(dy, dx)}"
            spatial_errs.append(_max_relative_l2(I_s, I_exp, eps, f"{label} spatial"))

            I_s_hat = spectrum_from_intensity(I_s)
            phase = -2.0 * math.pi * (qy * float(dy) / float(h) + qx * float(dx) / float(w))
            ramp = torch.complex(torch.cos(phase), torch.sin(phase)).to(I_0_hat.dtype)
            I_hat_exp = ramp * I_0_hat
            spectral_errs.append(_max_relative_l2(I_s_hat, I_hat_exp, eps, f"{label} spectral"))

            if has_modes and b_0 is not None:
                b_s = model.predict_modes(m_s)
                mode_errs.append(_max_relative_l2(b_s, b_0, eps, f"{label} modes"))

        out = {
            "max_spatial_rel_l2": _finite_max(spatial_errs, "shift spatial") if spatial_errs else 0.0,
            "mean_spatial_rel_l2": sum(spatial_errs) / max(len(spatial_errs), 1),
            "max_spectral_rel_l2": _finite_max(spectral_errs, "shift spectral") if spectral_errs else 0.0,
            "mean_spectral_rel_l2": sum(spectral_errs) / max(len(spectral_errs), 1),
        }
        if mode_errs:
            out["max_mode_rel_l2"] = _finite_max(mode_errs, "shift modes")
            out["mean_mode_rel_l2"] = sum(mode_errs) / len(mode_errs)
        return out
    finally:
        model.train(was_training)


@torch.no_grad()
def global_phase_invariance_error(
    model: nn.Module,
    mask: torch.Tensor,
    phases: Sequence[float] = (0.73, math.pi),
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Measure global-phase invariance A -> e^{i phi_0} A and polarity flip M -> -M."""
    was_training = model.training
    model.eval()
    try:
        m = _ensure_bhw(mask)
        _require_finite(m, "phase input")
        A_0 = mask_to_spectrum(m)
        _require_finite(A_0, "phase spectrum")
        I_0 = model(m)
        require_same_shape(I_0, m, "phase prediction/mask")

        # Always test real polarity flip M -> -M (phi_0 = pi)
        I_neg = model(-m)
        neg_rel_l2 = _max_relative_l2(I_neg, I_0, eps, "polarity flip")
        neg_linf = _finite_max((I_neg - I_0).abs(), "polarity flip Linf")

        phase_linfs = [neg_linf]
        phase_rel_l2s = [neg_rel_l2]
        mode_rel_l2s = []

        if hasattr(model, "forward_from_spectrum"):
            b_0 = model.predict_modes_from_spectrum(A_0) if hasattr(model, "predict_modes_from_spectrum") else None
            if b_0 is not None and b_0.shape[0] != len(m):
                raise ValueError("Phase modes batch size mismatch")
            for phi in phases:
                if not math.isfinite(phi):
                    raise ValueError(f"Non-finite phase angle: {phi}")
                label = f"phase {phi}"
                rot = complex(math.cos(phi), math.sin(phi))
                A_rot = A_0 * rot
                _require_finite(A_rot, f"{label} spectrum")
                I_rot = model.forward_from_spectrum(A_rot)
                phase_rel_l2s.append(_max_relative_l2(I_rot, I_0, eps, label))
                phase_linfs.append(_finite_max((I_rot - I_0).abs(), f"{label} Linf"))
                if b_0 is not None:
                    b_rot = model.predict_modes_from_spectrum(A_rot)
                    mode_rel_l2s.append(_max_relative_l2(b_rot, b_0, eps, f"{label} modes"))

        out = {
            "polarity_flip_linf": neg_linf,
            "polarity_flip_rel_l2": neg_rel_l2,
            "max_phase_linf": _finite_max(phase_linfs, "phase Linf"),
            "max_phase_rel_l2": _finite_max(phase_rel_l2s, "phase relative L2"),
        }
        if mode_rel_l2s:
            out["max_mode_phase_rel_l2"] = _finite_max(mode_rel_l2s, "phase modes")
        return out
    finally:
        model.train(was_training)


def physical_validity_diagnostics(intensity: torch.Tensor) -> Dict[str, float]:
    """Report Hermitian residual, negative intensity fraction, and min/max intensity."""
    x = _ensure_bhw(intensity).float()
    x_hat = spectrum_from_intensity(x)
    return {
        "min_intensity": float(x.min().item()),
        "max_intensity": float(x.max().item()),
        "neg_fraction": float((x < 0.0).float().mean().item()),
        "hermitian_residual": float(hermitian_residual(x_hat).item()),
    }
