"""Model suite for METHOD-0003 / EXP-0004 and EXP-0005.

Models implemented:
- StaticSOCSBaseline (`b0`): Mandatory W5 fixed-optics mask-independent baseline b_r(k) + Alt 4 SOCS-FFT.
- NaiveAttnMaxFDGNN (`b2`): METHOD-0003 working candidate (raw [Re, Im] Attn+Max) + Alt 4 SOCS-FFT.
- FDGNNModel: Alt 1 Dual-Stream Equivariant MPNN + Bidirectional D_q
  4-Point Trispectrum + optional G0/G1/G2 or multi-band FiLM + Alt 4 SOCS-FFT.
- DirectCNNBaseline (`direct_cnn`): Compact 4-block residual spatial CNN with matched parameter budget.
- Optional pointwise and circular resist readouts downstream of SOCS-FFT.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fft_ops import (
    SOCSFFTRenderer,
    _promote_complex_dtype,
    _promote_real_dtype,
    disable_autocast,
    mask_to_spectrum,
    safe_complex_abs,
)
from .global_context import (
    ConstantG0Encoder, ShiftInvariantG1Encoder, ShiftInvariantG2Encoder, ShiftInvariantMultiBandG2Encoder,
)
from .graph_builder import DEFAULT_MULTISCALE_OFFSETS, PupilFrequencyGraph, build_hex_triples
from .layers import Alt1DualStreamLayer, NaiveAttnMaxLayer, ZeroInitLinear, bounded_film_gamma


MODEL_NAMES = ("b0", "b2", "c2_l0", "c2_g0", "c2_g1", "c2_g2", "c2_g2_film", "direct_cnn")
RESIST_HEAD_TYPES = ("none", "legacy_sigmoid", "anchored_sigmoid", "circular_cnn", "circular_cnn_film")
FILM_SCOPES = {"none": (False, False, False), "all": (True, True, True),
               "readout_only": (False, False, True), "graph_mode": (True, True, False)}
FILM_FLAGS = ("graph_film", "mode_film", "readout_film")
MODEL_OPTIONS = (*FILM_FLAGS, "film_scope", "context_norm", "film_gamma_bound",
                 "resist_norm_type", "resist_norm_eps", "hex_closure_mode", "complex_transport_mode")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


@dataclass(frozen=True)
class FilmPolicy:
    graph_film: bool
    mode_film: bool
    readout_film: bool
    context_norm: str
    gamma_bound: Optional[float]


def resolve_film_policy(model_name: str, model_cfg: dict, *, global_context: str,
                        resist_head_type: str) -> FilmPolicy:
    if model_cfg.get("global_context", global_context) != global_context:
        raise ValueError(f"global_context conflicts with {model_name}")
    scope = model_cfg.get("film_scope")
    optical = global_context == "g2_film"
    if scope is None:
        defaults = (optical, optical, resist_head_type == "circular_cnn_film")
    elif isinstance(scope, str) and scope in FILM_SCOPES:
        defaults = FILM_SCOPES[scope]
    else:
        raise ValueError(f"Unknown film_scope: {scope!r}")
    flags = []
    for key, default in zip(FILM_FLAGS, defaults):
        flag = model_cfg.get(key, default)
        if not isinstance(flag, bool) or (scope is not None and flag != default):
            raise ValueError(f"Invalid or conflicting {key}")
        flags.append(flag)
    norm = model_cfg.get("context_norm", "none")
    if norm not in ("none", "layernorm"):
        raise ValueError("Unknown context_norm")
    if global_context in ("l0", "none") and (any(flags) or norm != "none"):
        raise ValueError("FiLM and context normalization require a descriptor")
    if flags[0] and global_context == "g1":
        raise ValueError("G1 is only available after message passing")
    if flags[2] and resist_head_type not in ("circular_cnn", "circular_cnn_film"):
        raise ValueError("Readout FiLM requires a circular resist head")
    bound = model_cfg.get("film_gamma_bound")
    if bound is not None:
        bound = _positive(bound, "film_gamma_bound")
    return FilmPolicy(*flags, norm, bound)


def _validate_options(cfg: dict) -> None:
    if cfg.get("resist_norm_type", "groupnorm") not in ("groupnorm", "pixel_rmsnorm", "none"):
        raise ValueError("Unknown resist_norm_type")
    if "resist_norm_eps" in cfg:
        _positive(cfg["resist_norm_eps"], "resist_norm_eps")
    closure = cfg.get("hex_closure_mode", "none")
    transport = cfg.get("complex_transport_mode", "legacy")
    if closure not in ("none", "triples_22", "triples_22_mag_ctrl"):
        raise ValueError("Unknown hex_closure_mode")
    if transport not in ("legacy", "smooth_gauge"):
        raise ValueError("Unknown complex_transport_mode")
    if closure != "none" and (int(cfg.get("num_layers", 2)) < 1 or transport != "legacy"):
        raise ValueError("Closure needs message passing and legacy transport")
    if transport == "smooth_gauge" and cfg.get("use_equivariant_stream", True) is not True:
        raise ValueError("smooth_gauge requires the equivariant stream")


def hex_closure_features(diff: torch.Tensor, triples: torch.Tensor, mode: str = "triples_22",
                         *, return_confidence: bool = False):
    """Normalized last-round difference products. Confidence never gates the projection."""
    with disable_autocast(diff.device):
        diff = diff.to(_promote_complex_dtype(diff.dtype))
        energy = diff.real.square() + diff.imag.square()
        denom = energy + 1e-12  # independent closure scale lambda = 1e-6
        unit = diff * torch.rsqrt(denom)
        q, r, qr = unit[:, triples].unbind(2)
        z = q * r * qr.conj()
        if mode == "triples_22":
            parts = z.real, z.imag
        elif mode == "triples_22_mag_ctrl":
            mag = safe_complex_abs(z)
            parts = mag, mag.square()
        else:
            raise ValueError("Invalid closure feature mode")
        features = torch.cat(parts, dim=-1).flatten(1)
        if return_confidence:
            return features, (energy / denom)[:, triples].amin(dim=2)
        return features


class ResistSigmoidHead(nn.Module):
    """Learnable pointwise scalar sigmoid calibration sigmoid(a * I + c) for W5 resist probe.

    Strictly pointwise => preserves exact 1*Delta shift-equivariance and global-phase invariance.
    """

    def __init__(self, init_scale: float = 5.0, init_bias: float = -1.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))

    def forward(self, intensity: torch.Tensor) -> torch.Tensor:
        with disable_autocast(intensity.device):
            return torch.sigmoid(self.scale * intensity.to(_promote_real_dtype(intensity.dtype)) + self.bias)


class ResistAnchoredSigmoidHead(ResistSigmoidHead):
    """Normalized pointwise sigmoid, with optional exact anchoring at zero intensity."""

    def __init__(self, init_scale: float = 15.0, init_bias: float = -6.0, anchored: bool = True) -> None:
        super().__init__(init_scale, init_bias)
        self.anchored = anchored

    def forward(self, intensity: torch.Tensor) -> torch.Tensor:
        with disable_autocast(intensity.device):
            dtype = _promote_real_dtype(torch.promote_types(intensity.dtype, self.scale.dtype))
            if not self.anchored:
                return torch.sigmoid(self.scale.to(dtype) * intensity.to(dtype) + self.bias.to(dtype))
            # Subtracting nearby FP32 sigmoid values loses relative precision
            # in the dark regime. Evaluate the scalar map in FP64, cast once.
            x = intensity.double()
            c = self.bias.double().expand_as(x)
            response = torch.sigmoid(self.scale.double() * x + c)
            floor = torch.sigmoid(c)
            anchored = (response - floor) / (1.0 - floor).clamp_min(1e-6)
            # Keep the upper end open even if sigmoid saturates in machine precision.
            upper = 1.0 - torch.finfo(dtype).eps / 2
            return anchored.clamp(0.0, upper).to(dtype)


def _circular_conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1, padding_mode="circular", bias=False)


class PixelRMSNorm(nn.Module):
    """Normalize channels independently at each NCHW pixel."""

    def __init__(self, channels: int, eps: float = 1e-4, affine: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.eps = _positive(eps, "eps")
        self.weight = nn.Parameter(torch.ones(channels)) if affine else None
        self.bias = nn.Parameter(torch.zeros(channels)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.size(1) != self.channels or not x.is_floating_point():
            raise ValueError("PixelRMSNorm requires real NCHW features")
        with disable_autocast(x.device):
            x = x.to(_promote_real_dtype(x.dtype))
            y = x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + self.eps)
            if self.weight is not None:
                y = y * self.weight[None, :, None, None] + self.bias[None, :, None, None]
            return y


def make_resist_norm(channels: int, norm_type: str, *, eps: Optional[float] = None) -> nn.Module:
    if eps is not None:
        eps = _positive(eps, "resist_norm_eps")
    if norm_type == "groupnorm":
        return nn.GroupNorm(math.gcd(8, channels), channels, eps=eps or 1e-5)
    if norm_type == "pixel_rmsnorm":
        return PixelRMSNorm(channels, eps=eps or 1e-4)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"Unknown resist_norm_type: {norm_type!r}")


class _CircularResistBlock(nn.Module):
    def __init__(self, channels: int, film_dim: int, norm_type: str = "groupnorm",
                 norm_eps: Optional[float] = None) -> None:
        super().__init__()
        self.conv = _circular_conv(channels, channels)
        self.norm = make_resist_norm(channels, norm_type, eps=norm_eps)
        self.film = ZeroInitLinear(film_dim, 2 * channels) if film_dim else None

    def forward(self, x: torch.Tensor, g_m: Optional[torch.Tensor]) -> torch.Tensor:
        feat = self.norm(self.conv(x))
        if self.film is not None:
            gamma, beta = self.film(g_m)[:, :, None, None].chunk(2, dim=1)
            feat = (1.0 + gamma) * feat + beta
        return x + F.silu(feat)


class CircularResistHead(nn.Module):
    """One-pass, stride-one resist stage. Accept B1HW or the renderer's BHW."""

    def __init__(
        self, hidden_channels: int = 24, num_blocks: int = 3, init_bias: float = -4.0,
        use_film: bool = False, d_g: int = 64,
        norm_type: str = "groupnorm", norm_eps: Optional[float] = None,
    ) -> None:
        super().__init__()
        if hidden_channels < 1 or num_blocks < 1 or (use_film and d_g < 1):
            raise ValueError("Invalid circular resist head dimensions")
        self.use_film, self.d_g = use_film, d_g
        self.stem = nn.Sequential(
            _circular_conv(1, hidden_channels),
            make_resist_norm(hidden_channels, norm_type, eps=norm_eps),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            _CircularResistBlock(hidden_channels, d_g if use_film else 0, norm_type, norm_eps)
            for _ in range(num_blocks)
        ])
        self.out_conv = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        # Start near the dark prior without cutting the gradient to the stem.
        with torch.no_grad():
            self.out_conv.weight.mul_(0.25)
        nn.init.constant_(self.out_conv.bias, init_bias)

    def forward(self, intensity: torch.Tensor, g_m: Optional[torch.Tensor] = None) -> torch.Tensor:
        with disable_autocast(intensity.device):
            x = intensity.unsqueeze(1) if intensity.ndim == 3 else intensity
            if x.ndim != 4 or x.shape[1] != 1 or x.is_complex():
                raise ValueError("Resist intensity must be real BHW or B1HW")
            dtype = _promote_real_dtype(torch.promote_types(x.dtype, self.out_conv.weight.dtype))
            if self.use_film:
                if g_m is None or g_m.shape != (len(x), self.d_g) or g_m.is_complex():
                    raise ValueError("Resist FiLM requires a real descriptor per mask")
                g_m = g_m.to(dtype)
            if self.out_conv.weight.dtype != dtype:
                # B0 can render a higher precision spectrum than its parameter dtype.
                params = {name: p.to(dtype) for name, p in self.named_parameters()}
                return torch.func.functional_call(self, params, (intensity, g_m))
            feat = self.stem(x.to(dtype))
            for block in self.blocks:
                feat = block(feat, g_m)
            result = torch.sigmoid(self.out_conv(feat))
            return result.squeeze(1) if intensity.ndim == 3 else result


def resolve_resist_head_type(head_type: Optional[str], legacy: bool = False) -> str:
    if head_type is None:
        return "legacy_sigmoid" if legacy else "none"
    if head_type not in RESIST_HEAD_TYPES:
        raise ValueError(f"Invalid resist_head_type: {head_type!r}")
    if legacy and head_type != "legacy_sigmoid":
        raise ValueError("resist_sigmoid_head conflicts with resist_head_type")
    return head_type


class _GraphBuffersMixin(nn.Module):
    """Registers immutable PupilFrequencyGraph tensors as non-persistent/persistent module buffers."""

    def _register_graph_buffers(self, graph: PupilFrequencyGraph) -> None:
        self.graph = graph
        self.num_nodes = graph.num_nodes
        self.num_pairs = graph.num_pairs
        self.num_diff_nodes = graph.num_diff_nodes
        self.delta = graph.delta
        self.grid_size = graph.grid_size
        self.register_buffer("coords_yx", graph.coords_yx.clone())
        self.register_buffer("k_norm", graph.k_norm.clone())
        self.register_buffer("grid_flat_idx", graph.grid_flat_idx.clone())
        self.register_buffer("pair_k_idx", graph.pair_k_idx.clone())
        self.register_buffer("pair_l_idx", graph.pair_l_idx.clone())
        self.register_buffer("pair_q_idx", graph.pair_q_idx.clone())
        self.register_buffer("pair_q_norm", graph.pair_q_norm.clone())
        self.register_buffer("node_deg", graph.node_deg.clone())

    def _extract_active(self, A_full: torch.Tensor) -> torch.Tensor:
        bsz, h, w = A_full.shape
        return A_full.reshape(bsz, h * w)[:, self.grid_flat_idx]

    def _init_resist_head(self, head_type: Optional[str], legacy: bool, d_g: int = 0,
                          norm_type: str = "groupnorm", norm_eps: Optional[float] = None,
                          readout_film: Optional[bool] = None) -> None:
        self.resist_head_type = resolve_resist_head_type(head_type, legacy)
        self.resist_head: Optional[nn.Module] = None
        if self.resist_head_type == "legacy_sigmoid":
            self.resist_head = ResistSigmoidHead()
        elif self.resist_head_type == "anchored_sigmoid":
            self.resist_head = ResistAnchoredSigmoidHead()
        elif self.resist_head_type in ("circular_cnn", "circular_cnn_film"):
            film = self.resist_head_type == "circular_cnn_film" if readout_film is None else readout_film
            if film and not d_g:
                raise ValueError("circular_cnn_film requires global context")
            self.resist_head = CircularResistHead(use_film=film, d_g=d_g, norm_type=norm_type, norm_eps=norm_eps)


class StaticSOCSBaseline(_GraphBuffersMixin):
    """B0: Mandatory W5 fixed-optics mask-independent static modes b_r(k) + Alt 4 SOCS-FFT."""

    def __init__(
        self,
        graph: PupilFrequencyGraph,
        rank: int = 12,
        pad_factor: int = 2,
        resist_sigmoid_head: bool = False,
        resist_head_type: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._register_graph_buffers(graph)
        self.rank = int(rank)
        self.pad_factor = int(pad_factor)
        init_std = 1.0 / math.sqrt(2.0 * max(self.rank, 1))
        self.b_real = nn.Parameter(torch.randn(self.num_nodes, self.rank) * init_std)
        self.b_imag = nn.Parameter(torch.randn(self.num_nodes, self.rank) * init_std)
        self.renderer = SOCSFFTRenderer(graph.grid_size, graph.coords_yx, pad_factor=pad_factor)
        self._init_resist_head(resist_head_type, resist_sigmoid_head)

    def predict_modes_from_spectrum(self, A_full: torch.Tensor) -> torch.Tensor:
        bsz = A_full.shape[0]
        with disable_autocast(A_full.device):
            dtype = _promote_real_dtype(self.b_real.dtype)
            b = torch.complex(self.b_real.to(dtype), self.b_imag.to(dtype)).unsqueeze(0).expand(bsz, -1, -1)
        return b

    def predict_modes(self, mask: torch.Tensor) -> torch.Tensor:
        A_full = mask_to_spectrum(mask)
        return self.predict_modes_from_spectrum(A_full)

    def forward_from_spectrum(self, A_full: torch.Tensor) -> torch.Tensor:
        A_active = self._extract_active(A_full)
        b = self.predict_modes_from_spectrum(A_full)
        intensity = self.renderer(b, A_active)
        if self.resist_head is not None:
            intensity = self.resist_head(intensity)
        return intensity

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        A_full = mask_to_spectrum(mask)
        return self.forward_from_spectrum(A_full)


class FDGNNModel(_GraphBuffersMixin):
    """C2 (Alt 1 + invariant global context + Alt 4 SOCS-FFT) candidate model.

    Guarantees:
    - Exact 0*Delta mode shift-invariance: b(k; T_Delta M) == b(k; M)
    - Exact 1*Delta intensity shift-equivariance: I(T_Delta M)(x) == I(M)(x - Delta)
    - Exact global-phase invariance (including real polarity flip M -> -M)
    - Non-trivial 4-point relative-phase sensitivity via D_q trispectrum tau_{k,l} even when A(q)=0
    - Strict physical validity I(x) >= 0 and Hermitian realness via Alt 4 SOCS-FFT
    """

    def __init__(
        self,
        graph: PupilFrequencyGraph,
        rank: int = 12,
        num_layers: int = 2,
        d_inv: int = 64,
        d_eq: int = 16,
        d_q: int = 16,
        d_g: int = 64,
        global_context: str = "g2",
        use_equivariant_stream: bool = True,
        pad_factor: int = 2,
        eps: float = 1e-8,
        softmod_tau: float = 1.0,
        resist_sigmoid_head: bool = False,
        resist_head_type: Optional[str] = None,
        input_fft_fp64: Optional[bool] = None,
        *,
        film_scope: Optional[str] = None,
        graph_film: Optional[bool] = None,
        mode_film: Optional[bool] = None,
        readout_film: Optional[bool] = None,
        resist_norm_type: str = "groupnorm",
        context_norm: str = "none",
        film_gamma_bound: Optional[float] = None,
        resist_norm_eps: Optional[float] = None,
        hex_closure_mode: str = "none",
        complex_transport_mode: str = "legacy",
    ) -> None:
        super().__init__()
        gc = global_context.lower()
        if gc == "none":
            gc = "l0"
        if gc not in ("l0", "g0", "g1", "g2", "g2_film"):
            raise ValueError(f"Unknown global_context: {global_context!r}")
        if gc != "l0" and d_g < 1:
            raise ValueError("Global context requires d_g > 0")
        options = dict(film_scope=film_scope, context_norm=context_norm, film_gamma_bound=film_gamma_bound,
                       num_layers=num_layers, use_equivariant_stream=use_equivariant_stream,
                       resist_norm_type=resist_norm_type, hex_closure_mode=hex_closure_mode,
                       complex_transport_mode=complex_transport_mode)
        for key, value in zip(FILM_FLAGS, (graph_film, mode_film, readout_film)):
            if value is not None:
                options[key] = value
        if resist_norm_eps is not None:
            options["resist_norm_eps"] = resist_norm_eps
        _validate_options(options)
        self.film_policy = resolve_film_policy(
            "c2_" + gc, options, global_context=gc,
            resist_head_type=resolve_resist_head_type(resist_head_type, resist_sigmoid_head))
        self.context_norm = (nn.LayerNorm(d_g, eps=1e-5, elementwise_affine=False)
                             if context_norm == "layernorm" else None)
        self.hex_closure_mode = hex_closure_mode
        self.complex_transport_mode = complex_transport_mode
        self.observer = None
        if hex_closure_mode != "none":
            triples = build_hex_triples(graph.q_coords_yx)
            if (set(map(tuple, graph.q_coords_yx.tolist())) != set(DEFAULT_MULTISCALE_OFFSETS)
                    or triples.shape != (22, 3) or (triples[:, 0] == triples[:, 1]).sum().item() != 10):
                raise ValueError("Closure requires all 28 default differences and 22 triples")
            self.register_buffer("hex_triples", triples, persistent=False)

        self._register_graph_buffers(graph)
        self.rank = int(rank)
        self.num_layers = int(num_layers)
        self.d_inv = int(d_inv)
        self.d_eq = int(d_eq)
        self.d_q = int(d_q)
        self.d_g = int(d_g)
        self.global_context = gc
        # Individual near-zero coefficients enter local and pair logarithms.
        # Avoid amplifying FP32 FFT roundoff before either stream sees them.
        new_path = gc in ("g0", "g2_film") or resist_head_type in (
            "anchored_sigmoid", "circular_cnn", "circular_cnn_film",
        )
        self.input_fft_fp64 = new_path if input_fft_fp64 is None else input_fft_fp64
        self.use_equivariant_stream = bool(use_equivariant_stream)
        self.pad_factor = int(pad_factor)
        self.eps = float(eps)

        # Step 1: Dual-stream initialization
        # h_inv_0 = MLP_init(|A(k)|, log(|A(k)| + eps), kx_tilde, ky_tilde)
        self.mlp_init = nn.Sequential(
            nn.Linear(4, d_inv),
            nn.SiLU(),
            nn.Linear(d_inv, d_inv),
        )
        # z_eq_0 = A(k) * u_theta(kx_tilde, ky_tilde)
        if self.use_equivariant_stream:
            self.u_theta = nn.Sequential(
                nn.Linear(2, d_inv),
                nn.SiLU(),
                nn.Linear(d_inv, 2 * d_eq),
            )

        # T rounds of Alt 1 Dual-Stream MPNN + D_q 4-point trispectrum
        self.layers = nn.ModuleList(
            [
                Alt1DualStreamLayer(
                    d_inv=d_inv,
                    d_eq=d_eq,
                    d_q=d_q,
                    eps=eps,
                    softmod_tau=softmod_tau,
                    use_equivariant_stream=use_equivariant_stream,
                    film_dim=d_g if self.film_policy.graph_film else 0,
                    film_gamma_bound=self.film_policy.gamma_bound,
                    complex_transport_mode=complex_transport_mode,
                )
                for _ in range(self.num_layers)
            ]
        )

        local_head_dim = d_inv + (2 * d_eq if self.use_equivariant_stream else 0)
        self.hex_proj = ZeroInitLinear(44 * d_q, d_inv, bias=False) if hex_closure_mode != "none" else None
        self.global_encoder: Optional[nn.Module] = None
        self.mode_film: Optional[nn.Module] = None
        if gc == "g0":
            self.global_encoder = ConstantG0Encoder(d_g)
        elif gc == "g1":
            self.global_encoder = ShiftInvariantG1Encoder(in_dim=local_head_dim, d_g=d_g)
        elif gc == "g2":
            self.global_encoder = ShiftInvariantG2Encoder(d_g=d_g, eps=eps)
        elif gc == "g2_film":
            self.global_encoder = ShiftInvariantMultiBandG2Encoder(d_g=d_g, k_cut=graph.k_cut, eps=eps)
        if self.film_policy.mode_film:
            # Predict four coefficients per local channel for both gamma and beta.
            self.mode_film = ZeroInitLinear(d_g, 4 * 2 * local_head_dim)
        mode_in_dim = local_head_dim + (d_g if self.global_encoder is not None else 0)

        # Shared-weight Mode Head G_theta -> 2R real channels interpreted as R complex modes
        self.mode_head = nn.Sequential(
            nn.LayerNorm(mode_in_dim),
            nn.Linear(mode_in_dim, d_inv),
            nn.SiLU(),
            nn.Linear(d_inv, 2 * self.rank),
        )
        # Well-conditioned initial optical gain ~ O(1 / sqrt(R))
        with torch.no_grad():
            self.mode_head[-1].weight.mul_(0.5 / math.sqrt(max(self.rank, 1)))
            self.mode_head[-1].bias.zero_()

        self.renderer = SOCSFFTRenderer(graph.grid_size, graph.coords_yx, pad_factor=pad_factor)
        self._init_resist_head(resist_head_type, resist_sigmoid_head, d_g if gc != "l0" else 0,
                               resist_norm_type, resist_norm_eps, self.film_policy.readout_film)

    def _prepare_context(self, g_m):
        return self.context_norm(g_m) if self.context_norm is not None else g_m

    def encode_context(self, A_full: torch.Tensor, *, return_raw: bool = False):
        """Return the descriptor consumed by the model, including any normalization."""
        with disable_autocast(A_full.device):
            if self.global_context == "g1":
                _, aux = self.predict_modes_from_spectrum(A_full, return_aux=True)
                raw, prepared = aux["g_m_raw"], aux["g_m"]
            else:
                spectrum = A_full.to(_promote_complex_dtype(self.mlp_init[0].weight.dtype))
                raw = self.global_encoder(spectrum) if self.global_encoder is not None else None
                prepared = self._prepare_context(raw)
        return (raw, prepared) if return_raw else prepared

    def _encode_modes_from_spectrum(
        self,
        A_full: torch.Tensor,
        return_aux: bool = False,
        context_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        with disable_autocast(A_full.device):
            A_full = A_full.to(_promote_complex_dtype(self.mlp_init[0].weight.dtype))
            A_active = self._extract_active(A_full)  # (B, N) complex
            bsz, num_nodes = A_active.shape
            real_dtype = A_active.real.dtype
            observe = self.observer
            raw = None
            g_m = context_override
            if g_m is not None:
                if self.global_encoder is None or g_m.shape != (bsz, self.d_g) or g_m.is_complex():
                    raise ValueError("Invalid descriptor override")
                g_m = g_m.to(device=A_full.device, dtype=real_dtype)
            elif self.global_encoder is not None and self.global_context != "g1":
                raw, g_m = self.encode_context(A_full, return_raw=True)
            if observe is not None and raw is not None:
                observe("g_m_raw_norm", raw.detach().norm(dim=-1))
                observe("g_m_norm", g_m.detach().norm(dim=-1))

            # Step 1: Dual-stream initialization
            a_abs = safe_complex_abs(A_active)  # (B, N)
            a_log = torch.log(a_abs + self.eps)
            k_feat = self.k_norm.unsqueeze(0).expand(bsz, num_nodes, 2).to(real_dtype)
            init_in = torch.cat([a_abs.unsqueeze(-1), a_log.unsqueeze(-1), k_feat], dim=-1)
            h_inv = self.mlp_init(init_in)  # (B, N, d_inv)

            z_eq: Optional[torch.Tensor] = None
            a_sq = a_scale = None
            if self.use_equivariant_stream:
                u_ri = self.u_theta(k_feat)  # (B, N, 2*d_eq)
                u_c = torch.complex(u_ri[..., : self.d_eq], u_ri[..., self.d_eq :])
                if self.complex_transport_mode == "smooth_gauge":
                    a_sq = A_active.real.square() + A_active.imag.square()
                    a_scale = torch.sqrt(a_sq + self.eps * self.eps)
                    z_eq = a_scale.unsqueeze(-1) * u_c
                else:
                    z_eq = A_active.unsqueeze(-1) * u_c

            # Deterministic Known Pair Product p_{k,l} = A(k) A^*(l)
            if self.num_pairs > 0:
                p_kl = A_active[:, self.pair_k_idx] * A_active[:, self.pair_l_idx].conj()
                p_abs = safe_complex_abs(p_kl)
                p_log = torch.log(p_abs + self.eps)
            else:
                p_kl = torch.empty((bsz, 0), dtype=A_active.dtype, device=A_active.device)
                p_abs = torch.empty((bsz, 0), dtype=real_dtype, device=A_active.device)
                p_log = torch.empty((bsz, 0), dtype=real_dtype, device=A_active.device)

            # Steps 2-4: T rounds of Alt 1 MPNN
            tau_list = []
            for i, layer in enumerate(self.layers):
                need_diff = self.hex_proj is not None and i == self.num_layers - 1
                layer_observe = None
                if observe is not None:
                    def layer_observe(name, value, index=i):
                        observe(f"layers.{index}.{name}", value)
                result = layer(
                    h_inv=h_inv,
                    z_eq=z_eq,
                    p_kl=p_kl,
                    p_abs=p_abs,
                    p_log=p_log,
                    pair_k_idx=self.pair_k_idx,
                    pair_l_idx=self.pair_l_idx,
                    pair_q_idx=self.pair_q_idx,
                    k_norm=self.k_norm,
                    pair_q_norm=self.pair_q_norm,
                    node_deg=self.node_deg,
                    delta=self.delta,
                    num_diff_nodes=self.num_diff_nodes,
                    return_tau=return_aux,
                    g_m=g_m if self.film_policy.graph_film else None,
                    a_sq=a_sq, a_scale=a_scale, return_diff=need_diff, observe=layer_observe,
                )
                h_inv, z_eq, tau_kl = result[:3]
                if need_diff:
                    features = hex_closure_features(result[3], self.hex_triples, self.hex_closure_mode,
                                                    return_confidence=return_aux or observe is not None)
                    if return_aux or observe is not None:
                        features, confidence = features
                    if observe is not None:
                        observe("hex_coverage", (confidence.detach() >= 100 / 101).float().mean())
                    h_inv = h_inv + self.hex_proj(features).unsqueeze(1)
                if observe is not None:
                    layer_observe("h_inv", h_inv)
                    if z_eq is not None:
                        with torch.no_grad():
                            physical = z_eq if a_scale is None else (A_active / a_scale).unsqueeze(-1) * z_eq
                            layer_observe("z_eq", physical)
                if return_aux and tau_kl is not None:
                    tau_list.append(tau_kl)

            # Step 5: Exact 0*Delta & global-phase invariant contraction before Mode Head
            if self.use_equivariant_stream:
                assert z_eq is not None
                if a_scale is None:
                    u_k = (A_active.conj() / (a_abs + self.eps)).unsqueeze(-1) * z_eq
                else:
                    factor = (a_sq / a_scale) / (a_abs + self.eps)
                    u_k = factor.unsqueeze(-1) * z_eq
                local_feat = torch.cat([h_inv, u_k.real, u_k.imag], dim=-1)
            else:
                u_k = None
                local_feat = h_inv

            # Only G1 depends on the completed local message passing.
            if self.global_context == "g1" and g_m is None:
                assert isinstance(self.global_encoder, ShiftInvariantG1Encoder)
                raw = self.global_encoder(local_feat, self.node_deg)
                g_m = self._prepare_context(raw)
            b = self._modes_from_features(local_feat, g_m)

        aux: Dict[str, Any] = {"g_m": g_m}
        if return_aux:
            if self.hex_proj is not None:
                aux.update(hex_features=features, hex_confidence=confidence)
            aux.update({
                "g_m_raw": raw,
                "tau_per_layer": tau_list,
                "h_inv": h_inv,
                "u_k": u_k,
                "A_full": A_full,
                "A_active": A_active,
            })
        return b, A_active, aux

    def _modes_from_features(self, local_feat: torch.Tensor, g_m: Optional[torch.Tensor]) -> torch.Tensor:
        with disable_autocast(local_feat.device):
            head_in = local_feat
            if g_m is not None:
                if self.mode_film is not None:
                    # The coefficients depend on g_M, so the effect of a donor
                    # swap can vary with both frequency and orientation.
                    k = self.k_norm.to(local_feat)
                    basis = torch.cat([torch.ones_like(k[:, :1]), k, k.norm(dim=1, keepdim=True)], dim=1)
                    coefficients = self.mode_film(g_m).reshape(len(g_m), 4, -1)
                    raw, beta = (basis @ coefficients).chunk(2, dim=-1)
                    gamma = bounded_film_gamma(raw, self.film_policy.gamma_bound)
                    if self.observer is not None:
                        self.observer("mode.gamma_raw", raw)
                        self.observer("mode.gamma", gamma)
                        self.observer("mode.beta", beta)
                    local_feat = (1.0 + gamma) * local_feat + beta
                # Keep the G2 concatenation path active even at FiLM step zero.
                descriptor = g_m.unsqueeze(1).expand(-1, local_feat.shape[1], -1)
                head_in = torch.cat([local_feat, descriptor], dim=-1)
            modes_ri = self.mode_head(head_in)
            modes = torch.complex(modes_ri[..., : self.rank], modes_ri[..., self.rank :])
            if self.observer is not None:
                self.observer("modes", modes)
            return modes

    def _readout(self, b: torch.Tensor, A_active: torch.Tensor, g_m: Optional[torch.Tensor]) -> torch.Tensor:
        intensity = self.renderer(b, A_active)
        if self.observer is not None:
            self.observer("socs", intensity)
        if isinstance(self.resist_head, CircularResistHead):
            return self.resist_head(intensity, g_m if self.film_policy.readout_film else None)
        return self.resist_head(intensity) if self.resist_head is not None else intensity

    def render_with_shuffled_context(
        self, aux: Dict[str, Any], shuffled_g_m: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Replay all context-dependent stages on the recipient's original spectrum.

        Omit the donor tensor for the legacy EXP-0004 within-batch rotation.
        Explicit external donors also support singleton recipient batches.
        """
        g_m = aux["g_m"]
        if g_m is None or (shuffled_g_m is None and len(g_m) < 2):
            raise ValueError("Context shuffle requires global context and a donor")
        donor = g_m.roll(1, dims=0) if shuffled_g_m is None else shuffled_g_m
        if donor.shape != g_m.shape or donor.is_complex():
            raise ValueError("Donor descriptor shape or dtype mismatch")
        donor = donor.to(g_m)
        with disable_autocast(g_m.device):
            if self.film_policy.graph_film:
                modes, active, _ = self._encode_modes_from_spectrum(aux["A_full"], context_override=donor)
                return self._readout(modes, active, donor)
            local_feat = aux["h_inv"]
            u_k = aux["u_k"]
            if u_k is not None:
                local_feat = torch.cat([local_feat, u_k.real, u_k.imag], dim=-1)
            return self._readout(self._modes_from_features(local_feat, donor), aux["A_active"], donor)

    def predict_modes_from_spectrum(
        self, A_full: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        b, _, aux = self._encode_modes_from_spectrum(A_full, return_aux=return_aux)
        if return_aux:
            return b, aux
        return b

    def predict_modes(
        self, mask: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        A_full = self.mask_spectrum(mask)
        return self.predict_modes_from_spectrum(A_full, return_aux=return_aux)

    def mask_spectrum(self, mask: torch.Tensor) -> torch.Tensor:
        if not self.input_fft_fp64:
            return mask_to_spectrum(mask)
        x = mask.to(torch.complex128 if mask.is_complex() else torch.float64)
        return mask_to_spectrum(x).to(_promote_complex_dtype(self.mlp_init[0].weight.dtype))

    def forward_from_spectrum(
        self, A_full: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        b, A_active, aux = self._encode_modes_from_spectrum(A_full, return_aux=return_aux)
        intensity = self._readout(b, A_active, aux["g_m"])
        if return_aux:
            aux["modes"] = b
            return intensity, aux
        return intensity

    def forward(
        self, mask: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        A_full = self.mask_spectrum(mask)
        return self.forward_from_spectrum(A_full, return_aux=return_aux)


class NaiveAttnMaxFDGNN(_GraphBuffersMixin):
    """B2 baseline: raw [Re, Im] Attn+Max FD-GNN with Alt 4 SOCS-FFT renderer."""

    def __init__(
        self,
        graph: PupilFrequencyGraph,
        rank: int = 12,
        num_layers: int = 2,
        d_hidden: int = 64,
        pad_factor: int = 2,
        resist_sigmoid_head: bool = False,
        resist_head_type: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._register_graph_buffers(graph)
        self.rank = int(rank)
        self.num_layers = int(num_layers)
        self.d_hidden = int(d_hidden)
        self.pad_factor = int(pad_factor)

        # Raw [Re(A), Im(A), kx_tilde, ky_tilde] initialization (W1 baseline)
        self.mlp_init = nn.Sequential(
            nn.Linear(4, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
        )
        self.layers = nn.ModuleList([NaiveAttnMaxLayer(d_hidden=d_hidden) for _ in range(num_layers)])
        self.mode_head = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 2 * self.rank),
        )
        with torch.no_grad():
            self.mode_head[-1].weight.mul_(0.5 / math.sqrt(max(self.rank, 1)))
            self.mode_head[-1].bias.zero_()

        self.renderer = SOCSFFTRenderer(graph.grid_size, graph.coords_yx, pad_factor=pad_factor)
        self._init_resist_head(resist_head_type, resist_sigmoid_head)

    def _encode_modes_from_spectrum(self, A_full: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with disable_autocast(A_full.device):
            A_full = A_full.to(_promote_complex_dtype(self.mlp_init[0].weight.dtype))
            A_active = self._extract_active(A_full)
            bsz, num_nodes = A_active.shape
            real_dtype = A_active.real.dtype
            # Per-mask RMS scaling brings raw [Re, Im] spectrum & pair products to O(1)
            # comparable with normalized coords while preserving raw [Re, Im] W1 behavior.
            a_rms = torch.sqrt(
                (A_active.real.square() + A_active.imag.square()).mean(dim=-1, keepdim=True)
            ).clamp_min(1e-8)
            a_scaled = A_active / a_rms
            k_feat = self.k_norm.unsqueeze(0).expand(bsz, num_nodes, 2).to(real_dtype)
            init_in = torch.cat(
                [a_scaled.real.unsqueeze(-1), a_scaled.imag.unsqueeze(-1), k_feat], dim=-1
            )
            h = self.mlp_init(init_in)
            if self.num_pairs > 0:
                p_kl = a_scaled[:, self.pair_k_idx] * a_scaled[:, self.pair_l_idx].conj()
            else:
                p_kl = torch.empty((bsz, 0), dtype=A_active.dtype, device=A_active.device)
            for layer in self.layers:
                h = layer(h, p_kl, self.pair_k_idx, self.pair_l_idx, self.pair_q_norm)
            modes_ri = self.mode_head(h)
            b = torch.complex(modes_ri[..., : self.rank], modes_ri[..., self.rank :])
        return b, A_active

    def predict_modes_from_spectrum(self, A_full: torch.Tensor) -> torch.Tensor:
        b, _ = self._encode_modes_from_spectrum(A_full)
        return b

    def predict_modes(self, mask: torch.Tensor) -> torch.Tensor:
        return self.predict_modes_from_spectrum(mask_to_spectrum(mask))

    def forward_from_spectrum(self, A_full: torch.Tensor) -> torch.Tensor:
        b, A_active = self._encode_modes_from_spectrum(A_full)
        intensity = self.renderer(b, A_active)
        if self.resist_head is not None:
            intensity = self.resist_head(intensity)
        return intensity

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        return self.forward_from_spectrum(mask_to_spectrum(mask))


class _ResConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.block(x))


DIRECT_CNN_ACTIVATIONS = ("softplus", "sigmoid")


def resolve_model_config(
    model_name: str, config: Dict[str, Any], *,
    resist_sigmoid_head: Optional[bool] = None, direct_cnn_activation: Optional[str] = None,
    resist_head_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve CLI overrides and migrate the legacy shared YAML/checkpoint flag."""
    cfg = dict(config)
    if model_name == "direct_cnn":
        if resist_sigmoid_head is not None or resist_head_type is not None or cfg.get("resist_head_type") not in (None, "none"):
            raise ValueError("SOCS head flags do not apply to direct_cnn. Use --direct-cnn-activation.")
        activation = direct_cnn_activation if direct_cnn_activation is not None else cfg.get("direct_cnn_activation")
        if activation is None:
            activation = "sigmoid" if cfg.get("resist_sigmoid_head", False) else "softplus"
        if activation not in DIRECT_CNN_ACTIVATIONS:
            raise ValueError(f"Invalid direct_cnn_activation: {activation!r}")
        cfg.update(direct_cnn_activation=activation, resist_sigmoid_head=False)
    else:
        if direct_cnn_activation is not None:
            raise ValueError("--direct-cnn-activation requires --model direct_cnn")
        cfg.pop("direct_cnn_activation", None)
        if resist_sigmoid_head is not None and resist_head_type is not None:
            raise ValueError("Use only one of --resist-head-type and the legacy sigmoid flags")
        if resist_head_type is not None:
            cfg["resist_head_type"] = resolve_resist_head_type(resist_head_type)
            cfg["resist_sigmoid_head"] = resist_head_type == "legacy_sigmoid"
        elif resist_sigmoid_head is not None:
            cfg.pop("resist_head_type", None)
            cfg["resist_sigmoid_head"] = resist_sigmoid_head
        elif cfg.get("resist_head_type") is not None:
            head = resolve_resist_head_type(cfg["resist_head_type"], cfg.get("resist_sigmoid_head", False))
            cfg["resist_sigmoid_head"] = head == "legacy_sigmoid"
    if model_name.startswith("c2_"):
        head = resolve_resist_head_type(cfg.get("resist_head_type"), cfg.get("resist_sigmoid_head", False))
        resolve_film_policy(model_name, cfg, global_context=model_name[3:], resist_head_type=head)
        _validate_options(cfg)
        if "shared_init_policy" in cfg and (cfg["shared_init_policy"] != "reference_007_v1"
                or model_name not in ("c2_g0", "c2_g2_film") or not head.startswith("circular_cnn")):
            raise ValueError("reference_007_v1 requires a G0 or multi-band circular model")
    elif cfg.keys() & {*MODEL_OPTIONS, "shared_init_policy", "global_context"}:
        raise ValueError(f"Descriptor and dual-stream options do not apply to {model_name}")
    return cfg


def resolve_exp0006_model_config(model_name: str, config: dict) -> dict:
    """Materialize effective settings for EXP-0006 only, before hashing or dispatch."""
    cfg = resolve_model_config(model_name, config)
    if not model_name.startswith("c2_"):
        return cfg
    head = resolve_resist_head_type(cfg.get("resist_head_type"), cfg.get("resist_sigmoid_head", False))
    gc = model_name[3:]
    policy = resolve_film_policy(model_name, cfg, global_context=gc, resist_head_type=head)
    cfg.update(global_context=gc, graph_film=policy.graph_film, mode_film=policy.mode_film,
               readout_film=policy.readout_film, context_norm=policy.context_norm,
               film_gamma_bound=policy.gamma_bound)
    closure = cfg.setdefault("hex_closure_mode", "none")
    transport = cfg.setdefault("complex_transport_mode", "legacy")
    if closure == "triples_22_mag_ctrl":
        raise ValueError("Magnitude control is synthetic only")
    if head.startswith("circular_cnn"):
        norm = cfg.setdefault("resist_norm_type", "groupnorm")
        if norm != "none":
            expected = 1e-4 if norm == "pixel_rmsnorm" else 1e-5
            if cfg.setdefault("resist_norm_eps", expected) != expected:
                raise ValueError("Unexpected formal resist_norm_eps")
        if gc in ("g0", "g2_film"):
            cfg.setdefault("shared_init_policy", "reference_007_v1")
    if closure != "none" or transport != "legacy":
        if (gc != "g0" or head != "circular_cnn_film" or cfg["resist_norm_type"] != "groupnorm"
                or policy != FilmPolicy(True, True, True, "none", None)):
            raise ValueError("G5 variants require the unchanged r2 base")
    return cfg


class DirectCNNBaseline(nn.Module):
    """Compact 4-block residual spatial CNN / UNet-lite with ~matched parameter budget."""

    def __init__(
        self,
        base_channels: int = 40,
        direct_cnn_activation: str = "softplus",
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        g1 = min(8, c1)
        g2 = min(8, c2)
        if direct_cnn_activation not in DIRECT_CNN_ACTIVATIONS:
            raise ValueError(f"Invalid direct_cnn_activation: {direct_cnn_activation!r}")
        self.direct_cnn_activation = direct_cnn_activation

        # Encoder (2 residual blocks at full & half resolution)
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.GroupNorm(g1, c1),
            nn.SiLU(),
        )
        self.enc1 = _ResConvBlock(c1)
        self.down = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(g2, c2),
            nn.SiLU(),
        )
        self.enc2 = _ResConvBlock(c2)
        self.bottleneck = _ResConvBlock(c2)

        # Decoder with skip connection
        self.up_proj = nn.Sequential(
            nn.Conv2d(c2 + c1, c1, kernel_size=3, padding=1),
            nn.GroupNorm(g1, c1),
            nn.SiLU(),
        )
        self.dec1 = _ResConvBlock(c1)
        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        x = mask.unsqueeze(1)  # (B, 1, H, W)
        f1 = self.enc1(self.stem(x))
        f2 = self.bottleneck(self.enc2(self.down(f1)))
        f2_up = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up_proj(torch.cat([f2_up, f1], dim=1)))
        raw = self.out_conv(d1).squeeze(1)  # (B, H, W)
        if self.direct_cnn_activation == "sigmoid":
            return torch.sigmoid(raw)
        return F.softplus(raw)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count total (or trainable-only) scalar parameters in a model."""
    return sum(p.numel() for p in model.parameters() if (not trainable_only or p.requires_grad))


@torch.no_grad()
def _share_007_initialization(model: FDGNNModel, reference: FDGNNModel) -> None:
    """Copy only semantically shared parameters of a freshly constructed 007."""
    source = dict(reference.named_parameters())
    modules = dict(model.named_modules())
    shared, private = [], []
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        owner = modules[name.rsplit(".", 1)[0]]
        if (name.startswith("global_encoder.") or isinstance(owner, PixelRMSNorm)
                or name not in source or source[name].shape != param.shape):
            private.append(name)
            continue
        param.copy_(source[name])
        shared.append(name)
        digest.update(name.encode())
        digest.update(param.detach().cpu().numpy().tobytes())
    model.shared_init_summary = dict(policy="reference_007_v1", shared=shared, unshared=private,
                                     sha256=digest.hexdigest())


def build_model(
    model_name: str,
    graph: PupilFrequencyGraph,
    cfg: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Construct by canonical model key, preserving historical initialization by default."""
    m = model_name.lower().strip()
    mcfg = resolve_model_config(m, (cfg or {}).get("model", cfg or {}))
    if (cfg or {}).get("experiment_id") == "EXP-0006":
        mcfg = resolve_exp0006_model_config(m, mcfg)

    rank = int(mcfg.get("rank", 12))
    num_layers = int(mcfg.get("num_layers", 2))
    d_inv = int(mcfg.get("d_inv", 64))
    d_eq = int(mcfg.get("d_eq", 16))
    d_q = int(mcfg.get("d_q", 16))
    d_g = int(mcfg.get("d_g", 64))
    pad_factor = int(mcfg.get("pad_factor", 2))
    eps = float(mcfg.get("eps", 1e-8))
    softmod_tau = float(mcfg.get("softmod_tau", 1.0))
    use_equivariant_stream = bool(mcfg.get("use_equivariant_stream", True))
    resist_sigmoid_head = bool(mcfg.get("resist_sigmoid_head", False))
    resist_head_type = mcfg.get("resist_head_type")
    b2_hidden = int(mcfg.get("b2_hidden", d_inv))
    cnn_channels = int(mcfg.get("cnn_channels", 40))

    if m == "b0":
        return StaticSOCSBaseline(
            graph=graph,
            rank=rank,
            pad_factor=pad_factor,
            resist_sigmoid_head=resist_sigmoid_head,
            resist_head_type=resist_head_type,
        )
    if m == "b2":
        return NaiveAttnMaxFDGNN(
            graph=graph,
            rank=rank,
            num_layers=num_layers,
            d_hidden=b2_hidden,
            pad_factor=pad_factor,
            resist_sigmoid_head=resist_sigmoid_head,
            resist_head_type=resist_head_type,
        )
    if m in MODEL_NAMES and m.startswith("c2_"):
        gc = m.split("_", 1)[1]
        reference = None
        if mcfg.get("shared_init_policy") == "reference_007_v1":
            # Restore the exact CPU stream before constructing the candidate.
            with torch.random.fork_rng(devices=[]):
                reference = FDGNNModel(graph, rank, num_layers, d_inv, d_eq, d_q, d_g, "g2_film",
                                       use_equivariant_stream, pad_factor, eps, softmod_tau,
                                       resist_head_type="circular_cnn_film")
        model = FDGNNModel(
            graph=graph,
            rank=rank,
            num_layers=num_layers,
            d_inv=d_inv,
            d_eq=d_eq,
            d_q=d_q,
            d_g=d_g,
            global_context=gc,
            use_equivariant_stream=use_equivariant_stream,
            pad_factor=pad_factor,
            eps=eps,
            softmod_tau=softmod_tau,
            resist_sigmoid_head=resist_sigmoid_head,
            resist_head_type=resist_head_type,
            input_fft_fp64=mcfg.get("input_fft_fp64"),
            **{key: mcfg[key] for key in MODEL_OPTIONS if key in mcfg},
        )
        if reference is not None:
            _share_007_initialization(model, reference)
        return model
    if m == "direct_cnn":
        return DirectCNNBaseline(
            base_channels=cnn_channels,
            direct_cnn_activation=mcfg["direct_cnn_activation"],
        )
    raise ValueError(f"Unknown model_name {model_name!r}, expected one of {MODEL_NAMES}")
