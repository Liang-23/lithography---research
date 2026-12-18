"""Model Suite for METHOD-0003 / EXP-0004 Ablation Ladder.

Models implemented:
- StaticSOCSBaseline (`b0`): Mandatory W5 fixed-optics mask-independent baseline b_r(k) + Alt 4 SOCS-FFT.
- NaiveAttnMaxFDGNN (`b2`): METHOD-0003 working candidate (raw [Re, Im] Attn+Max) + Alt 4 SOCS-FFT.
- FDGNNModel (`c2_l0`, `c2_g1`, `c2_g2`): Alt 1 Dual-Stream Equivariant MPNN + Bidirectional D_q
  4-Point Trispectrum + optional Shift-Invariant G1/G2 + Alt 4 SOCS-FFT.
- DirectCNNBaseline (`direct_cnn`): Compact 4-block residual spatial CNN with matched parameter budget.
- Optional ResistSigmoidHead: Strictly pointwise (1*Delta shift-equivariant) learnable scalar
  sigmoid(a * I + c) enabled ONLY for the W5 resist nonlinearity probe.
"""

from __future__ import annotations

import math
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
from .global_context import ShiftInvariantG1Encoder, ShiftInvariantG2Encoder
from .graph_builder import PupilFrequencyGraph
from .layers import Alt1DualStreamLayer, NaiveAttnMaxLayer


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


class StaticSOCSBaseline(_GraphBuffersMixin):
    """B0: Mandatory W5 fixed-optics mask-independent static modes b_r(k) + Alt 4 SOCS-FFT."""

    def __init__(
        self,
        graph: PupilFrequencyGraph,
        rank: int = 12,
        pad_factor: int = 2,
        resist_sigmoid_head: bool = False,
    ) -> None:
        super().__init__()
        self._register_graph_buffers(graph)
        self.rank = int(rank)
        self.pad_factor = int(pad_factor)
        init_std = 1.0 / math.sqrt(2.0 * max(self.rank, 1))
        self.b_real = nn.Parameter(torch.randn(self.num_nodes, self.rank) * init_std)
        self.b_imag = nn.Parameter(torch.randn(self.num_nodes, self.rank) * init_std)
        self.renderer = SOCSFFTRenderer(graph.grid_size, graph.coords_yx, pad_factor=pad_factor)
        self.resist_head = ResistSigmoidHead() if resist_sigmoid_head else None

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
    """C2 (Alt 1 + Shift-Invariant L0/G1/G2 + Alt 4 SOCS-FFT) Candidate Model.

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
    ) -> None:
        super().__init__()
        gc = global_context.lower()
        if gc == "none":
            gc = "l0"
        if gc not in ("l0", "g1", "g2"):
            raise ValueError(
                f"global_context must be 'l0', 'none', 'g1', or 'g2', got {global_context!r}"
            )

        self._register_graph_buffers(graph)
        self.rank = int(rank)
        self.num_layers = int(num_layers)
        self.d_inv = int(d_inv)
        self.d_eq = int(d_eq)
        self.d_q = int(d_q)
        self.d_g = int(d_g)
        self.global_context = gc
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
                )
                for _ in range(self.num_layers)
            ]
        )

        local_head_dim = d_inv + (2 * d_eq if self.use_equivariant_stream else 0)
        if gc == "g1":
            self.global_encoder: Optional[nn.Module] = ShiftInvariantG1Encoder(
                in_dim=local_head_dim, d_g=d_g
            )
            mode_in_dim = local_head_dim + d_g
        elif gc == "g2":
            self.global_encoder = ShiftInvariantG2Encoder(d_g=d_g, eps=eps)
            mode_in_dim = local_head_dim + d_g
        else:
            self.global_encoder = None
            mode_in_dim = local_head_dim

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
        self.resist_head = ResistSigmoidHead() if resist_sigmoid_head else None

    def _encode_modes_from_spectrum(
        self,
        A_full: torch.Tensor,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        with disable_autocast(A_full.device):
            A_full = A_full.to(_promote_complex_dtype(self.mlp_init[0].weight.dtype))
            A_active = self._extract_active(A_full)  # (B, N) complex
            bsz, num_nodes = A_active.shape
            real_dtype = A_active.real.dtype

            # Step 1: Dual-stream initialization
            a_abs = safe_complex_abs(A_active)  # (B, N)
            a_log = torch.log(a_abs + self.eps)
            k_feat = self.k_norm.unsqueeze(0).expand(bsz, num_nodes, 2).to(real_dtype)
            init_in = torch.cat([a_abs.unsqueeze(-1), a_log.unsqueeze(-1), k_feat], dim=-1)
            h_inv = self.mlp_init(init_in)  # (B, N, d_inv)

            z_eq: Optional[torch.Tensor] = None
            if self.use_equivariant_stream:
                u_ri = self.u_theta(k_feat)  # (B, N, 2*d_eq)
                u_c = torch.complex(u_ri[..., : self.d_eq], u_ri[..., self.d_eq :])
                z_eq = A_active.unsqueeze(-1) * u_c  # (B, N, d_eq), e^{i phi_0} e^{-i 2 pi k . Delta}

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
            for layer in self.layers:
                h_inv, z_eq, tau_kl = layer(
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
                )
                if return_aux and tau_kl is not None:
                    tau_list.append(tau_kl)

            # Step 5: Exact 0*Delta & global-phase invariant contraction before Mode Head
            if self.use_equivariant_stream:
                assert z_eq is not None
                u_k = (A_active.conj() / (a_abs + self.eps)).unsqueeze(-1) * z_eq
                local_feat = torch.cat([h_inv, u_k.real, u_k.imag], dim=-1)
            else:
                u_k = None
                local_feat = h_inv

            # Per-mask global context side-channel (L0 / G1 / G2)
            if self.global_context == "g1":
                assert isinstance(self.global_encoder, ShiftInvariantG1Encoder)
                g_m = self.global_encoder(local_feat, self.node_deg)  # (B, d_g)
            elif self.global_context == "g2":
                assert isinstance(self.global_encoder, ShiftInvariantG2Encoder)
                g_m = self.global_encoder(A_full)  # (B, d_g)
            else:
                g_m = None
            b = self._modes_from_features(local_feat, g_m)

        aux: Dict[str, Any] = {}
        if return_aux:
            aux = {
                "tau_per_layer": tau_list,
                "h_inv": h_inv,
                "u_k": u_k,
                "g_m": g_m,
            }
        return b, A_active, aux

    def _modes_from_features(self, local_feat: torch.Tensor, g_m: Optional[torch.Tensor]) -> torch.Tensor:
        with disable_autocast(local_feat.device):
            head_in = local_feat
            if g_m is not None:
                descriptor = g_m.unsqueeze(1).expand(-1, local_feat.shape[1], -1)
                head_in = torch.cat([local_feat, descriptor], dim=-1)
            modes_ri = self.mode_head(head_in)
            return torch.complex(modes_ri[..., : self.rank], modes_ri[..., self.rank :])

    def render_with_shuffled_context(self, aux: Dict[str, Any]) -> torch.Tensor:
        """Diagnostic only. Rotate g_M by one while holding all local features and A fixed."""
        g_m = aux["g_m"]
        if g_m is None or g_m.shape[0] < 2:
            raise ValueError("Context shuffle requires G1/G2 and at least two masks")
        with disable_autocast(g_m.device):
            local_feat = aux["h_inv"]
            u_k = aux["u_k"]
            if u_k is not None:
                local_feat = torch.cat([local_feat, u_k.real, u_k.imag], dim=-1)
            modes = self._modes_from_features(local_feat, g_m.roll(1, dims=0))
            intensity = self.renderer(modes, aux["A_active"])
            return self.resist_head(intensity) if self.resist_head is not None else intensity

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
        A_full = mask_to_spectrum(mask)
        return self.predict_modes_from_spectrum(A_full, return_aux=return_aux)

    def forward_from_spectrum(
        self, A_full: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        b, A_active, aux = self._encode_modes_from_spectrum(A_full, return_aux=return_aux)
        intensity = self.renderer(b, A_active)
        if self.resist_head is not None:
            intensity = self.resist_head(intensity)
        if return_aux:
            aux["modes"] = b
            aux["A_active"] = A_active
            return intensity, aux
        return intensity

    def forward(
        self, mask: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        A_full = mask_to_spectrum(mask)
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
        self.resist_head = ResistSigmoidHead() if resist_sigmoid_head else None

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
) -> Dict[str, Any]:
    """Resolve CLI overrides and migrate the legacy shared YAML/checkpoint flag."""
    cfg = dict(config)
    if model_name == "direct_cnn":
        if resist_sigmoid_head is not None:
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
        if resist_sigmoid_head is not None:
            cfg["resist_sigmoid_head"] = resist_sigmoid_head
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


def build_model(
    model_name: str,
    graph: PupilFrequencyGraph,
    cfg: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Construct any EXP-0004 model by canonical key.

    Supported keys: b0, b2, c2_l0, c2_g1, c2_g2, direct_cnn.
    """
    m = model_name.lower().strip()
    mcfg = resolve_model_config(m, (cfg or {}).get("model", cfg or {}))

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
    b2_hidden = int(mcfg.get("b2_hidden", d_inv))
    cnn_channels = int(mcfg.get("cnn_channels", 40))

    if m == "b0":
        return StaticSOCSBaseline(
            graph=graph,
            rank=rank,
            pad_factor=pad_factor,
            resist_sigmoid_head=resist_sigmoid_head,
        )
    if m == "b2":
        return NaiveAttnMaxFDGNN(
            graph=graph,
            rank=rank,
            num_layers=num_layers,
            d_hidden=b2_hidden,
            pad_factor=pad_factor,
            resist_sigmoid_head=resist_sigmoid_head,
        )
    if m in ("c2_l0", "c2_g1", "c2_g2"):
        gc = m.split("_")[1]
        return FDGNNModel(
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
        )
    if m == "direct_cnn":
        return DirectCNNBaseline(
            base_channels=cnn_channels,
            direct_cnn_activation=mcfg["direct_cnn_activation"],
        )
    raise ValueError(
        f"Unknown model_name {model_name!r}; expected one of "
        "('b0', 'b2', 'c2_l0', 'c2_g1', 'c2_g2', 'direct_cnn')."
    )
