"""Pure-PyTorch Lithography Evaluation Metrics & Symmetry Diagnostics.

Zero scikit-image dependency: implements MSE, NMSE, Gaussian SSIM, Sobel gradient
& mid-threshold contour errors, radial difference-frequency error E(q), spatial &
spectral 1*Delta shift-equivariance error, and global-phase invariance error.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    if pred.is_complex() or target.is_complex() or not pred.numel():
        raise ValueError("Expected nonempty real images")
    _require_finite(pred, "prediction")
    _require_finite(target, "target")
    return _ensure_bhw(pred), _ensure_bhw(target)


def _check_eps(eps: float) -> None:
    if type(eps) not in (float, int) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")


def per_mask_error_evidence(
    pred: torch.Tensor, target: torch.Tensor, *, eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """FP64 evaluation path. Range checks belong to the decoded-data boundary."""
    return _error_evidence(pred, target, eps=eps)[1]


def _error_evidence(pred, target, *, eps=1e-12, target_energy_fp64=None):
    """Return the FP64 residual and scores, optionally reusing one decoded image's energy."""
    _check_eps(eps)
    p, t = (x.double() for x in _image_pair(pred, target))
    residual = p - t
    squared = residual.square().sum((-2, -1))
    if target_energy_fp64 is None:
        energy = t.square().sum((-2, -1))
    else:
        if len(t) != 1 or target_energy_fp64 < 0:
            raise ValueError("Expected one nonnegative target energy")
        energy = squared.new_tensor([target_energy_fp64])
    den = energy + eps
    ratio = squared / den
    _require_finite(torch.stack((squared, energy, den, ratio)), "per-mask error")
    return residual, dict(squared_error_sum_fp64=squared, target_energy_fp64=energy,
                          mse=squared / (p.size(-2) * p.size(-1)), nmse=ratio)


def mse(pred: torch.Tensor, target: torch.Tensor, *, per_sample: bool = False) -> torch.Tensor:
    """Mean squared error over the spatial grid, averaged over the batch by default."""
    p, t = (x.float() for x in _image_pair(pred, target))
    loss = (p - t).square().mean(dim=(-2, -1)) if per_sample else F.mse_loss(p, t)
    _require_finite(loss, "MSE loss")
    return loss


def nmse(
    pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12, *, per_sample: bool = False
) -> torch.Tensor:
    """Per-sample normalized MSE averaged across batch."""
    values = per_mask_error_evidence(pred, target, eps=eps)["nmse"]
    result = values if per_sample else values.mean()
    _require_finite(result, "NMSE")
    return result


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
    _require_finite(num, "SSIM numerator")
    _require_finite(den, "SSIM denominator")
    ratio = num / den.clamp_min(1e-12)
    _require_finite(ratio, "SSIM")
    ssim_map = ratio.clamp(-1.0, 1.0)
    values = ssim_map.mean(dim=(1, 2, 3))
    return values if per_sample else values.mean()


def contour_counts_per_mask(
    pred: torch.Tensor, target: torch.Tensor, threshold: float | None = None,
) -> dict[str, torch.Tensor]:
    p, t = (x.double() for x in _image_pair(pred, target))
    if threshold is None:
        levels = (t.amin((-2, -1)) + t.amax((-2, -1))) * 0.5
    else:
        levels = t.new_full((len(t),), threshold)
    _require_finite(levels, "contour threshold")
    p_bin, t_bin = p >= levels[:, None, None], t >= levels[:, None, None]
    inter = (p_bin & t_bin).sum((-2, -1))
    union = (p_bin | t_bin).sum((-2, -1))
    empty = union == 0
    if threshold is None and empty.any():
        raise ValueError("Empty automatic contour union")
    count = torch.full_like(inter, p.size(-2) * p.size(-1))
    xor = union - inter
    return dict(contour_threshold_fp64=levels, contour_inter=inter, contour_union=union,
                contour_xor=xor, pixel_count=count, empty_union=empty,
                contour_iou=inter.double() / union.clamp_min(1), contour_mae=xor.double() / count)


def contour_iou_per_mask(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return contour_counts_per_mask(pred, target)["contour_iou"]


def edge_contour_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: Optional[float] = None,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Compute Sobel edge-gradient L1 error plus mid-threshold contour MAE & IoU."""
    _check_eps(eps)
    p, t = (x.double().unsqueeze(1) for x in _image_pair(pred, target))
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
    loss = F.l1_loss(g_p, g_t)
    _require_finite(loss, "Sobel")
    sobel_l1 = loss.item()
    counts = contour_counts_per_mask(pred, target, threshold)
    contour_mae = counts["contour_mae"].mean().item()
    contour_iou = counts["contour_iou"].mean().item()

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
    _check_eps(eps)
    p, t = (x.double() for x in _image_pair(pred, target))
    diff_mag = spectrum_from_intensity(p - t).abs()
    target_mag = spectrum_from_intensity(t).abs()
    num = diff_mag.square().sum((-2, -1)).sqrt()
    den = target_mag.square().sum((-2, -1)).sqrt().clamp_min(eps)
    ratio = num / den
    _require_finite(torch.stack((num, den, ratio)), "spectral L2")
    mean = ratio.mean()
    _require_finite(mean, "mean spectral L2")
    return diff_mag, mean.item()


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
    q_rad = torch.sqrt(qyy.double().square() + qxx.double().square())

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


def difference_set_mask(coords_yx: torch.Tensor, grid_size: Tuple[int, int]) -> torch.Tensor:
    """Exact discrete K-K on a centered DFT grid, independent of the sparse MP stencil."""
    h, w = grid_size
    if h <= 0 or w <= 0:
        raise ValueError("The DFT grid must have positive dimensions")
    if (coords_yx.ndim != 2 or coords_yx.size(1) != 2 or not len(coords_yx)
            or coords_yx.is_floating_point() or coords_yx.is_complex() or coords_yx.dtype == torch.bool):
        raise ValueError("Expected a nonempty integer pupil of shape (N,2)")
    y, x = coords_yx.long().unbind(1)
    support = torch.zeros((h, w), dtype=torch.bool, device=y.device)
    # Bound the temporary pair arrays for larger pupils.
    for block in coords_yx.long().split(256):
        qy = (block[:, :1] - y + h // 2) % h
        qx = (block[:, 1:] - x + w // 2) % w
        support[qy, qx] = True
    return support


def spectral_ring_evidence(
    pred: torch.Tensor, target: torch.Tensor, support: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """All rounded radii, including the corners beyond the plotted range."""
    p, t = (x.double() for x in _image_pair(pred, target))
    h, w = p.shape[-2:]
    if support.shape != (h, w) or support.dtype != torch.bool or not support[h // 2, w // 2]:
        raise ValueError("K-K support must be a boolean grid and include DC")
    y = torch.arange(h, device=p.device, dtype=torch.float64) - h // 2
    x = torch.arange(w, device=p.device, dtype=torch.float64) - w // 2
    radii = (y[:, None].square() + x.square()).sqrt().round().long().flatten()
    mag = spectrum_from_intensity(p - t).abs().flatten(1)
    energy = mag.square()
    _require_finite(energy, "ring energy")
    n = int(radii.max()) + 1
    index = radii.expand(len(p), -1)

    def bins(values):
        return values.new_zeros((len(p), n)).scatter_add_(1, index, values)

    inside = support.flatten().expand_as(mag)
    count = bins(torch.ones_like(index))
    count_in = bins(inside.long())
    amp, power = bins(mag), bins(energy)
    result = dict(count=count, abs_sum=amp, energy=power, in_count=count_in,
                  out_count=count - count_in, in_energy=bins(energy * inside),
                  out_energy=bins(energy * ~inside), radial_eq=amp / count.clamp_min(1))
    for key, value in result.items():
        _require_finite(value, key)
    return result


def spectral_mse_decomposition(
    pred: torch.Tensor, target: torch.Tensor, support: torch.Tensor, *, per_sample: bool = False,
) -> Dict[str, Any]:
    """Two independent partitions of spatial MSE. The exact in-band set includes DC."""
    p, t = _image_pair(pred, target)
    residual = p.double() - t.double()
    spatial = residual.square().sum((-2, -1)) / (p.size(-2) * p.size(-1))
    return _spectral_mse_parts(residual, support, spatial, per_sample=per_sample)


def _spectral_mse_parts(residual, support, spatial, *, per_sample):
    """Compare the independent FFT partitions with the recorded spatial S / pixels."""
    if support.shape != residual.shape[-2:] or support.dtype != torch.bool:
        raise ValueError("K-K support must be an H by W boolean mask")
    if not support[support.size(0) // 2, support.size(1) // 2]:
        raise ValueError("K-K support must include DC")
    energy = spectrum_from_intensity(residual).abs().square()
    h, w = support.shape
    dc = energy[:, h // 2, w // 2]
    flat = energy.flatten(1)
    center = (h // 2) * w + w // 2
    # Sum the AC coefficients directly so a large DC term cannot erase a small AC residual.
    ac = flat[:, :center].sum(1) + flat[:, center + 1:].sum(1)
    inside = energy.masked_fill(~support, 0).sum((-2, -1))
    outside = energy.masked_fill(support, 0).sum((-2, -1))
    error = torch.maximum((dc + ac - spatial).abs(), (inside + outside - spatial).abs())
    _require_finite(torch.stack((spatial, dc, ac, inside, outside, error)), "Parseval")
    if (error > 1e-12).any() or (error > 1e-12 * spatial).any():
        raise FloatingPointError("Parseval check failed")
    parts = dict(mse=spatial, dc_mse=dc, ac_mse=ac, in_band_mse=inside, out_of_band_mse=outside)
    raw = dc / torch.where(spatial > 0, spatial, 1.0)
    if (raw > 1 + 32 * torch.finfo(torch.float64).eps).any():
        raise FloatingPointError("DC exceeds total MSE")
    if per_sample:
        return {**parts, "dc_mse_fraction": raw.clamp_max(1), "dc_mse_fraction_raw": raw,
                "zero_total_mse": spatial == 0, "parseval_error": error}
    means = {name: values.mean().item() for name, values in parts.items()}
    if not all(math.isfinite(v) for v in means.values()):
        raise FloatingPointError("Non-finite spectral mean")
    total = math.fsum(spatial.tolist())
    ratio = math.fsum(dc.tolist()) / total if total else 0.0
    return {**means, "dc_mse_fraction": min(1.0, ratio), "dc_mse_fraction_raw": ratio,
            "zero_total_mse": not total, "parseval_error": error.max().item()}


def cross_family_donors(stems: Sequence[str], family_ids: Sequence[str]) -> List[int]:
    """Derange a whole split. Sorting makes the pairs independent of loader order.

    A block of siblings cannot overlap itself when rotated by the largest
    family size, provided that no family owns more than half the split.
    """
    n = len(stems)
    if (not n or len(family_ids) != n or len(set(stems)) != n
            or not all(isinstance(s, str) and s.strip() for s in (*stems, *family_ids))):
        raise ValueError("Cross-family shuffle requires unique stems and nonempty family IDs")
    step = max(Counter(family_ids).values())
    if 2 * step > n:
        raise ValueError("No cross-family permutation exists for this split")
    order = sorted(range(n), key=lambda i: (family_ids[i], stems[i]))
    donors = [0] * n
    for j, recipient in enumerate(order):
        donors[recipient] = order[(j + step) % n]
    return donors


def gm_collapse_metrics(descriptors: torch.Tensor) -> Dict[str, float]:
    """Population variability over all masks. No batch-wise centering."""
    if descriptors.ndim != 2 or not all(descriptors.shape) or descriptors.is_complex():
        raise ValueError("Expected real descriptors of shape (B,d_g)")
    g = descriptors.double()
    _require_finite(g, "g_M")
    norms = g.norm(dim=1)
    _require_finite(norms, "descriptor norms")
    norm = norms.mean().item()
    std = g.std(dim=0, unbiased=False).norm().item()
    if not all(math.isfinite(v) for v in (norm, std, std / (norm + 1e-12))):
        raise ValueError("Non-finite descriptor statistics")
    return {"gm_mean_l2_norm": norm, "gm_inter_mask_std_l2": std,
            "gm_collapse_ratio": std / (norm + 1e-12)}


def _require_finite(x: torch.Tensor, label: str) -> None:
    if not x.numel():
        raise ValueError(f"Empty {label}")
    if not torch.isfinite(x).all():
        raise ValueError(f"Non-finite value in {label} (NaN or Inf)")


def _relative_l2(actual, expected, eps, label):
    _check_eps(eps)
    require_same_shape(actual, expected, label)
    _require_finite(actual, label)
    _require_finite(expected, f"{label} reference")
    dtype = torch.complex128 if actual.is_complex() or expected.is_complex() else torch.float64
    ref = expected.to(dtype)
    delta = actual.to(dtype) - ref
    num = torch.linalg.vector_norm(delta.reshape(len(ref), -1), dim=1)
    norm = torch.linalg.vector_norm(ref.reshape(len(ref), -1), dim=1)
    ratio = num / norm.clamp_min(eps)
    _require_finite(torch.stack((num, norm, ratio)), f"{label} relative L2")
    return ratio, num, norm


def _max_relative_l2(actual: torch.Tensor, expected: torch.Tensor, eps: float, label: str) -> float:
    return _relative_l2(actual, expected, eps, label)[0].max().item()


def _observe(rows, key, actual, expected, eps, label):
    ratio, num, norm = _relative_l2(actual, expected, eps, label)
    if not rows:
        return ratio.max().item()
    # Strict peaks are replayed with Python division from the recorded norms.
    # Use that quotient for both the observation and the extremum.
    for row, (err, ref) in zip(rows, torch.stack((num, norm), 1).tolist()):
        row[key + "_error_norm"], row[key + "_reference_norm"] = err, ref
        row[key + "_rel_l2"] = err / max(ref, eps)
    return max(row[key + "_rel_l2"] for row in rows)


def _finite_max(values: torch.Tensor | Sequence[float], label: str) -> float:
    """Check pixel errors or the entire transform sequence before taking its maximum."""
    if not isinstance(values, torch.Tensor):
        values = torch.tensor(values, dtype=torch.float64)
    _require_finite(values, label)
    return float(values.max().item())


DIAGNOSTIC_SHIFTS = ((3, -5), (-7, 4), (11, 9), (1, 0), (0, 1))
DIAGNOSTIC_PHASES = (0.73, math.pi)


@torch.no_grad()
def shift_equivariance_error(
    model: nn.Module,
    mask: torch.Tensor,
    shifts: Sequence[Tuple[int, int]] = DIAGNOSTIC_SHIFTS,
    eps: float = 1e-12,
    return_observations: bool = False,
) -> Dict[str, Any]:
    """Measure exact 1*Delta spatial/spectral shift-equivariance and 0*Delta mode invariance."""
    was_training = model.training
    model.eval()
    try:
        m = _ensure_bhw(mask)
        _require_finite(m, "shift input")
        _check_eps(eps)
        if not shifts or any(len(d) != 2 or any(type(v) != int for v in d) for d in shifts):
            raise ValueError("Expected nonempty integer shifts")
        observations = [[] for _ in m]
        h, w = m.shape[-2], m.shape[-1]
        I_0 = model(m)
        require_same_shape(I_0, m, "shift prediction/mask")
        _require_finite(I_0, "shift spatial reference")
        if I_0.is_complex():
            raise ValueError("Expected real images")
        has_spectrum = hasattr(model, "forward_from_spectrum")
        if has_spectrum:
            I_0_hat = spectrum_from_intensity(I_0.double())
            _require_finite(I_0_hat, "shift spectral reference")
            require_same_shape(I_0_hat, m, "shift spectrum/mask")
        has_modes = hasattr(model, "predict_modes")
        b_0 = model.predict_modes(m) if has_modes else None
        if has_modes:
            _require_finite(b_0, "shift modes reference")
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
            if I_s.is_complex():
                raise ValueError("Expected real images")
            I_exp = torch.roll(I_0, shifts=(dy, dx), dims=(-2, -1))

            label = f"shift {(dy, dx)}"
            rows = [dict(shift_yx=[dy, dx]) for _ in m] if return_observations else []
            spatial_errs.append(_observe(rows, "spatial", I_s, I_exp, eps, f"{label} spatial"))
            if has_spectrum:
                I_s_hat = spectrum_from_intensity(I_s.double())
                phase = -2.0 * math.pi * (qy * dy / h + qx * dx / w)
                ramp = torch.complex(torch.cos(phase), torch.sin(phase))
                spectral_errs.append(_observe(rows, "spectral", I_s_hat, ramp * I_0_hat,
                                               eps, f"{label} spectral"))
            if has_modes:
                mode_errs.append(_observe(rows, "mode", model.predict_modes(m_s), b_0, eps, f"{label} modes"))
            for items, row in zip(observations, rows):
                items.append(row)

        out = {}
        for name, values in (("spatial", spatial_errs), ("spectral", spectral_errs), ("mode", mode_errs)):
            if values:
                out[f"max_{name}_rel_l2"] = _finite_max(values, "shift " + name)
                out[f"mean_{name}_rel_l2"] = math.fsum(values) / len(values)
        if return_observations:
            out["shift_observations"] = observations
        return out
    finally:
        model.train(was_training)


@torch.no_grad()
def global_phase_invariance_error(
    model: nn.Module,
    mask: torch.Tensor,
    phases: Sequence[float] = DIAGNOSTIC_PHASES,
    eps: float = 1e-12,
    return_observations: bool = False,
) -> Dict[str, Any]:
    """Measure global-phase invariance A -> e^{i phi_0} A and polarity flip M -> -M."""
    was_training = model.training
    model.eval()
    try:
        m = _ensure_bhw(mask)
        _require_finite(m, "phase input")
        _check_eps(eps)
        if not phases or any(type(phi) not in (float, int) or not math.isfinite(phi) for phi in phases):
            raise ValueError("Non-finite or empty phase angles")
        I_0 = model(m)
        require_same_shape(I_0, m, "phase prediction/mask")
        _require_finite(I_0, "polarity reference")
        observations = [[] for _ in m]
        phase_linfs, phase_rel_l2s, mode_rel_l2s = [], [], []

        def observe(pred, transform, label, modes=None):
            rows = [dict(transform=transform) for _ in m] if return_observations else []
            phase_rel_l2s.append(_observe(rows, "phase", pred, I_0, eps, label))
            if pred.is_complex() or I_0.is_complex():
                raise ValueError("Expected real images")
            diff = (pred.double() - I_0.double()).abs()
            phase_linfs.append(_finite_max(diff, f"{label} Linf"))
            if modes is not None:
                mode_rel_l2s.append(_observe(rows, "mode", modes, b_0, eps, f"{label} modes"))
            if rows:
                for items, row, linf in zip(observations, rows, diff.flatten(1).amax(1).tolist()):
                    items.append(dict(row, linf=linf))

        observe(model(-m), "polarity", "polarity flip")
        neg_linf, neg_rel_l2 = phase_linfs[0], phase_rel_l2s[0]
        if hasattr(model, "forward_from_spectrum"):
            A_0 = getattr(model, "mask_spectrum", mask_to_spectrum)(m)
            _require_finite(A_0, "phase spectrum")
            b_0 = None
            if hasattr(model, "predict_modes_from_spectrum"):
                b_0 = model.predict_modes_from_spectrum(A_0)
                _require_finite(b_0, "phase modes reference")
                if b_0.shape[0] != len(m):
                    raise ValueError("Phase modes batch size mismatch")
            for phi in phases:
                label = f"phase {phi}"
                A_rot = A_0 * complex(math.cos(phi), math.sin(phi))
                _require_finite(A_rot, f"{label} spectrum")
                rotated = model.forward_from_spectrum(A_rot)
                modes = model.predict_modes_from_spectrum(A_rot) if b_0 is not None else None
                observe(rotated, phi, label, modes)

        out = {
            "polarity_flip_linf": neg_linf,
            "polarity_flip_rel_l2": neg_rel_l2,
            "max_phase_linf": _finite_max(phase_linfs, "phase Linf"),
            "max_phase_rel_l2": _finite_max(phase_rel_l2s, "phase relative L2"),
        }
        if mode_rel_l2s:
            out["max_mode_phase_rel_l2"] = _finite_max(mode_rel_l2s, "phase modes")
        if return_observations:
            out["phase_observations"] = observations
        return out
    finally:
        model.train(was_training)


def physical_validity_diagnostics(intensity: torch.Tensor) -> Dict[str, float]:
    """Report Hermitian residual, negative intensity fraction, and min/max intensity."""
    if intensity.is_complex():
        raise ValueError("Expected real images")
    x = _ensure_bhw(intensity).double()
    _require_finite(x, "intensity")
    x_hat = spectrum_from_intensity(x)
    _require_finite(x_hat, "intensity spectrum")
    residual = hermitian_residual(x_hat)
    _require_finite(residual, "Hermitian residual")
    negative = int((x < 0).sum())
    return dict(min_intensity=x.min().item(), max_intensity=x.max().item(),
                negative_pixel_count=negative, pixel_count=x.numel(),
                neg_fraction=negative / x.numel(), hermitian_residual=residual.item())
