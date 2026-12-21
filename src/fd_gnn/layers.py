"""Alt 1 Dual-Stream Equivariant MPNN Layer & B2 Naive Attn+Max Layer.

Implements all 5 steps of Alt 1 (NA-0011 §3.4):
  1. Dual-stream initialization (handled in FDGNNModel):
       h_k^{inv,(0)} = MLP_init(|A(k)|, log(|A(k)| + eps), kx_tilde, ky_tilde)
       z_k^{eq,(0)}  = A(k) * u_theta(kx_tilde, ky_tilde)
  2. Bidirectional D_q 4-point trispectrum coupling (P_{k',l'} -> D_q -> P_{k,l}):
       d_q^{eq,(t)} = sum_{k'-l'=q} omega_{k',l'}^{inv,(t)} * p_{k',l'}
       tau_{k,l}^{(t)} = (conj(p_{k,l}) / (|p_{k,l}| + eps)) * d_q^{eq,(t)}
  3. Target-oriented invariant pair descriptor e_{k<-l}^{inv,(t)} on both (k,l) and (l,k).
  4. Parallel dual-stream aggregation & update:
       - Invariant stream: Guarded PNA (sum, mean, std, max, shift-inv attn) with
         guarded degree scalers {1, log(d_k+1)/delta, delta/(log(d_k+1)+eps)} and d_k/N.
       - Equivariant complex stream: transported v_{k<-l} modulated by shift-inv
         complex weights psi_{k<-l}, aggregated by complex sum + shift-inv attn +
         smooth soft-modulus pooling, followed by strictly bias-free W_C and
         magnitude-gated real residual gate g_theta(h_k^{inv,(t+1)}, |m_k^{eq}|).
  5. Shift-invariant contraction u_k^{(T)} = (conj(A(k)) / (|A(k)| + eps)) * z_k^{eq,(T)}
     before Mode Head (handled in FDGNNModel).

Also provides NaiveAttnMaxLayer (B2 baseline) intentionally reproducing W1/W2 for
controlled ablation.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fft_ops import _promote_complex_dtype, _promote_real_dtype, disable_autocast, safe_complex_abs


def segment_sum(src: torch.Tensor, dst_idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Out-of-place real segment sum: (B, P, C) -> (B, N, C)."""
    bsz, _, channels = src.shape
    out = torch.zeros(bsz, num_nodes, channels, dtype=src.dtype, device=src.device)
    return out.index_add(1, dst_idx, src)


def segment_complex_sum(src: torch.Tensor, dst_idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Out-of-place complex segment sum: (B, P, C) complex -> (B, N, C) complex."""
    with disable_autocast(src.device):
        src = src.to(_promote_complex_dtype(src.dtype))
        return torch.complex(
            segment_sum(src.real, dst_idx, num_nodes),
            segment_sum(src.imag, dst_idx, num_nodes),
        )


def segment_max(src: torch.Tensor, dst_idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Out-of-place differentiable segment max returning exact 0 for isolated nodes (d_k=0)."""
    bsz, n_edges, channels = src.shape
    # scatter_reduce backward counts an equal seed even with include_self=False.
    # Only isolated nodes keep zero. Run the reduction even for an empty src
    # so autograd returns an empty gradient instead of losing the connection.
    seed = src.new_zeros(num_nodes)
    if src.is_floating_point():
        seed.index_fill_(0, dst_idx, -torch.inf)
    out = seed.view(1, num_nodes, 1).expand(bsz, num_nodes, channels)
    idx_exp = dst_idx.view(1, n_edges, 1).expand(bsz, n_edges, channels)
    return out.scatter_reduce(1, idx_exp, src, reduce="amax", include_self=False)


def segment_softmax(logits: torch.Tensor, dst_idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable segment softmax over edges sharing the same target node.

    Supports logits of shape (B, P) or (B, P, C). Strictly smooth and permutation-invariant
    under equal logits (including tied conjugate-symmetric moduli).
    """
    squeeze_last = False
    if logits.ndim == 2:
        logits = logits.unsqueeze(-1)
        squeeze_last = True
    bsz, n_edges, channels = logits.shape
    if n_edges == 0:
        return logits.squeeze(-1) if squeeze_last else logits

    idx_exp = dst_idx.view(1, n_edges, 1).expand(bsz, n_edges, channels)
    # Subtract per-target max (detached constant shift does not alter softmax value/grad)
    max_per_node = torch.zeros(
        bsz, num_nodes, channels, dtype=logits.dtype, device=logits.device
    ).scatter_reduce(1, idx_exp, logits.detach(), reduce="amax", include_self=False)
    shifted = logits - max_per_node[:, dst_idx, :]
    exp_vals = torch.exp(shifted)
    denom = torch.zeros(
        bsz, num_nodes, channels, dtype=logits.dtype, device=logits.device
    ).index_add(1, dst_idx, exp_vals)
    probs = exp_vals / denom[:, dst_idx, :].clamp_min(1e-12)
    return probs.squeeze(-1) if squeeze_last else probs


class ComplexLinearNoBias(nn.Module):
    """Strictly bias-free complex linear map W_C = W_r + i W_i.

    Satisfies W_C(lambda * z) = lambda * W_C(z) identically for any complex scalar
    lambda (including spatial shift ramps e^{-i 2 pi k . Delta} and global phase e^{i phi_0}).
    Zero additive bias is a hard equivariance invariant of Alt 1 (NA-0011 §3.4 Step 5).
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.lin_r = nn.Linear(in_features, out_features, bias=False)
        self.lin_i = nn.Linear(in_features, out_features, bias=False)
        # Scale by 1/sqrt(2) so complex output variance matches standard fan-in scaling
        scale = 1.0 / math.sqrt(2.0)
        with torch.no_grad():
            self.lin_r.weight.mul_(scale)
            self.lin_i.weight.mul_(scale)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        with disable_autocast(z.device):
            z = z.to(_promote_complex_dtype(self.lin_r.weight.dtype))
            out_r = self.lin_r(z.real) - self.lin_i(z.imag)
            out_i = self.lin_r(z.imag) + self.lin_i(z.real)
            return torch.complex(out_r, out_i)


class ZeroInitLinear(nn.Linear):
    """Identity FiLM at step zero, without consuming the base model's RNG stream."""

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


def bounded_film_gamma(gamma: torch.Tensor, bound: Optional[float]) -> torch.Tensor:
    if bound is None:
        return gamma
    if isinstance(bound, bool) or not isinstance(bound, (int, float)) or not math.isfinite(bound) or bound <= 0:
        raise ValueError("film_gamma_bound must be finite and positive")
    return bound * torch.tanh(gamma / bound)


def scaled_safe_complex_abs(z: torch.Tensor, rho: torch.Tensor, delta: float = 1e-12) -> torch.Tensor:
    """Recover the physical soft modulus from a smooth-gauge state."""
    with disable_autocast(z.device):
        z = z.to(_promote_complex_dtype(z.dtype))
        energy = z.real.square() + z.imag.square()
        return (torch.sqrt(rho.unsqueeze(-1) * energy + delta * delta) - delta).clamp_min(0.0)


class Alt1DualStreamLayer(nn.Module):
    """Single round of Alt 1 Dual-Stream Equivariant MPNN + Bidirectional D_q Trispectrum."""

    def __init__(
        self,
        d_inv: int = 64,
        d_eq: int = 16,
        d_q: int = 16,
        eps: float = 1e-8,
        softmod_tau: float = 1.0,
        use_equivariant_stream: bool = True,
        film_dim: int = 0,
        film_gamma_bound: Optional[float] = None,
        complex_transport_mode: str = "legacy",
    ) -> None:
        super().__init__()
        if complex_transport_mode not in ("legacy", "smooth_gauge"):
            raise ValueError("Unknown complex_transport_mode")
        if complex_transport_mode == "smooth_gauge" and not use_equivariant_stream:
            raise ValueError("smooth_gauge requires the complex stream")
        self.complex_transport_mode = complex_transport_mode
        self.film_gamma_bound = film_gamma_bound
        if softmod_tau <= 0.0:
            raise ValueError(f"softmod_tau must be > 0, got {softmod_tau}")
        self.d_inv = d_inv
        self.d_eq = d_eq
        self.d_q = d_q
        self.eps = float(eps)
        self.softmod_tau = float(softmod_tau)
        self.use_equivariant_stream = bool(use_equivariant_stream)

        # Step 2: Shift- & global-phase-invariant complex weight MLP_omega for D_q scatter-add
        # Input: [h_k, h_l, |p_kl|, log(|p_kl|+eps), k_tilde(2), l_tilde(2), q_tilde(2)]
        omega_in_dim = 2 * d_inv + 8
        self.mlp_omega = nn.Sequential(
            nn.Linear(omega_in_dim, d_inv),
            nn.SiLU(),
            nn.Linear(d_inv, 2 * d_q),
        )

        # Step 3 & 4a: Target-oriented invariant edge descriptor e_{k<-l} & message MLP_m
        # e_{k<-l} = [Re(tau), Im(tau), |p_kl|, log(|p_kl|+eps), q_tilde(2), k_tilde(2), l_tilde(2)]
        e_inv_dim = 2 * d_q + 8
        msg_in_dim = 2 * d_inv + e_inv_dim
        self.mlp_msg_inv = nn.Sequential(
            nn.Linear(msg_in_dim, d_inv),
            nn.SiLU(),
            nn.Linear(d_inv, d_inv),
        )

        # Shift-invariant dynamic GATv2-style attention for invariant stream
        attn_hid = max(d_inv // 2, 16)
        self.attn_inv_proj = nn.Linear(msg_in_dim, attn_hid)
        self.attn_inv_vec = nn.Linear(attn_hid, 1, bias=False)

        # Guarded PNA: 5 aggregators (sum, mean, std, max, attn) x 3 scalers = 15 * d_inv
        # Residual update takes [LayerNorm(h_inv), scaled_pna_agg, d_k / N]
        self.norm_inv = nn.LayerNorm(d_inv)
        pna_out_dim = 15 * d_inv
        self.mlp_upd_inv = nn.Sequential(
            nn.Linear(d_inv + pna_out_dim + 1, d_inv),
            nn.SiLU(),
            nn.Linear(d_inv, d_inv),
        )

        # Step 4b: Coupled equivariant complex stream
        if self.use_equivariant_stream:
            # Shift- & global-phase-invariant complex edge weights psi_{k<-l}
            self.mlp_psi = nn.Sequential(
                nn.Linear(msg_in_dim, d_inv),
                nn.SiLU(),
                nn.Linear(d_inv, 2 * d_eq),
            )
            # Shift-invariant dynamic attention for equivariant complex stream
            self.attn_eq_proj = nn.Linear(msg_in_dim, attn_hid)
            self.attn_eq_vec = nn.Linear(attn_hid, 1, bias=False)

            # Strictly bias-free complex linear map over 3 aggregated branches:
            # [m_sum, m_attn, m_softmod] -> (3 * d_eq) -> d_eq
            self.w_complex = ComplexLinearNoBias(3 * d_eq, d_eq)

            # Magnitude-gated real residual gate g_theta(h_k^{inv,(t+1)}, |m_k^{eq}|)
            self.mlp_gate = nn.Sequential(
                nn.Linear(d_inv + 3 * d_eq, d_inv),
                nn.SiLU(),
                nn.Linear(d_inv, d_eq),
            )
            # Slightly negative initial gate bias keeps initial complex updates gentle
            nn.init.constant_(self.mlp_gate[-1].bias, -1.0)

        # gamma_inv, beta_inv and (only when present) a real gamma_eq.
        film_width = 2 * d_inv + (d_eq if self.use_equivariant_stream else 0)
        self.film = ZeroInitLinear(film_dim, film_width) if film_dim else None

    def forward(
        self,
        h_inv: torch.Tensor,
        z_eq: Optional[torch.Tensor],
        p_kl: torch.Tensor,
        p_abs: torch.Tensor,
        p_log: torch.Tensor,
        pair_k_idx: torch.Tensor,
        pair_l_idx: torch.Tensor,
        pair_q_idx: torch.Tensor,
        k_norm: torch.Tensor,
        pair_q_norm: torch.Tensor,
        node_deg: torch.Tensor,
        delta: float,
        num_diff_nodes: int,
        return_tau: bool = False,
        g_m: Optional[torch.Tensor] = None,
        *,
        a_sq: Optional[torch.Tensor] = None,
        a_scale: Optional[torch.Tensor] = None,
        return_diff: bool = False,
        observe: Optional[Callable] = None,
    ) -> Union[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
               Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]]:
        """Execute one full Alt 1 Dual-Stream + D_q 4-point trispectrum round."""
        with disable_autocast(h_inv.device):
            bsz, num_nodes, _ = h_inv.shape
            rho = None
            if self.complex_transport_mode == "smooth_gauge":
                if (a_sq is None or a_scale is None or a_sq.shape != (bsz, num_nodes)
                        or a_scale.shape != a_sq.shape):
                    raise ValueError("smooth_gauge requires (B, N) node energies and scales")
                rho = a_sq / a_scale.square()
            num_pairs = int(pair_k_idx.shape[0])
            # Autocast does not upcast tensors produced in an outer AMP region.
            real_dtype = _promote_real_dtype(self.mlp_omega[0].weight.dtype)
            cdtype = _promote_complex_dtype(real_dtype)
            h_inv = h_inv.to(real_dtype)
            p_kl = p_kl.to(cdtype)
            p_abs, p_log = p_abs.to(real_dtype), p_log.to(real_dtype)
            if z_eq is not None:
                z_eq = z_eq.to(cdtype)

            if num_pairs > 0:
                h_k = h_inv[:, pair_k_idx, :]  # (B, P, d_inv)
                h_l = h_inv[:, pair_l_idx, :]  # (B, P, d_inv)
                k_feat = k_norm[pair_k_idx].unsqueeze(0).expand(bsz, -1, -1).to(real_dtype)
                l_feat = k_norm[pair_l_idx].unsqueeze(0).expand(bsz, -1, -1).to(real_dtype)
                q_feat = pair_q_norm.unsqueeze(0).expand(bsz, -1, -1).to(real_dtype)
                p_abs_u = p_abs.unsqueeze(-1).to(real_dtype)
                p_log_u = p_log.unsqueeze(-1).to(real_dtype)

                # --- Step 2: Bidirectional D_q 4-point trispectrum P_{k',l'} -> D_q -> P_{k,l} ---
                omega_in = torch.cat([h_k, h_l, p_abs_u, p_log_u, k_feat, l_feat, q_feat], dim=-1)
                omega_ri = self.mlp_omega(omega_in)
                omega = torch.complex(omega_ri[..., : self.d_q], omega_ri[..., self.d_q :])
                weighted_p = omega * p_kl.unsqueeze(-1)  # (B, P, d_q), e^{-i 2 pi q . Delta}
                d_q_eq = segment_complex_sum(weighted_p, pair_q_idx, num_diff_nodes)  # (B, Q, d_q)

                d_q_for_pair = d_q_eq[:, pair_q_idx, :]  # (B, P, d_q)
                p_conj_norm = p_kl.conj() / (p_abs + self.eps)  # (B, P), e^{+i 2 pi q . Delta}
                tau_kl = p_conj_norm.unsqueeze(-1) * d_q_for_pair  # (B, P, d_q), 0*Delta & U(1)_global inv!

                # --- Step 3: Target-oriented shift- & global-phase-invariant descriptor e_{k<-l} ---
                e_inv = torch.cat(
                    [tau_kl.real, tau_kl.imag, p_abs_u, p_log_u, q_feat, k_feat, l_feat],
                    dim=-1,
                )
                msg_in = torch.cat([h_k, h_l, e_inv], dim=-1)

                # --- Step 4a: Invariant stream update with Guarded PNA + Dynamic Attn ---
                m_inv = self.mlp_msg_inv(msg_in)  # (B, P, d_inv)
                attn_logits = self.attn_inv_vec(F.leaky_relu(self.attn_inv_proj(msg_in), 0.2)).squeeze(-1)
                alpha_inv = segment_softmax(attn_logits, pair_k_idx, num_nodes)  # (B, P)

                deg = node_deg.to(device=h_inv.device, dtype=real_dtype).view(1, num_nodes, 1)
                deg_clamped = deg.clamp_min(1.0)
                has_nbr = (deg > 0.0).to(real_dtype)

                agg_sum = segment_sum(m_inv, pair_k_idx, num_nodes)
                agg_mean = agg_sum / deg_clamped
                # Center first to avoid cancellation on nearly equal messages.
                centered = m_inv - agg_mean[:, pair_k_idx, :]
                agg_var = (segment_sum(centered.square(), pair_k_idx, num_nodes) / deg_clamped).clamp_min(1e-12)
                agg_std = torch.sqrt(agg_var) * has_nbr
                agg_max = segment_max(m_inv, pair_k_idx, num_nodes) * has_nbr
                agg_attn = segment_sum(alpha_inv.unsqueeze(-1) * m_inv, pair_k_idx, num_nodes)
                base_agg = torch.cat([agg_sum, agg_mean, agg_std, agg_max, agg_attn], dim=-1)  # (B, N, 5*d_inv)
            else:
                tau_kl = torch.empty(
                    (bsz, 0, self.d_q),
                    dtype=torch.complex128 if real_dtype == torch.float64 else torch.complex64,
                    device=h_inv.device,
                )
                deg = node_deg.to(device=h_inv.device, dtype=real_dtype).view(1, num_nodes, 1)
                base_agg = torch.zeros(bsz, num_nodes, 5 * self.d_inv, dtype=real_dtype, device=h_inv.device)

            # Guarded PNA degree scalers: {1, log(d_k+1)/delta, delta/(log(d_k+1)+eps)}
            log_deg = torch.log(deg + 1.0)
            delta_safe = max(float(delta), self.eps)
            s_id = torch.ones_like(log_deg)
            s_amp = log_deg / delta_safe
            s_att = delta_safe / (log_deg + self.eps)
            scaled_agg = torch.cat([s_id * base_agg, s_amp * base_agg, s_att * base_agg], dim=-1)

            deg_ratio = (deg / float(max(num_nodes, 1))).expand(bsz, num_nodes, 1)
            upd_in = torch.cat([self.norm_inv(h_inv), scaled_agg, deg_ratio], dim=-1)
            h_inv_next = h_inv + self.mlp_upd_inv(upd_in)

            # --- Step 4b: Coupled equivariant complex stream update ---
            z_eq_next: Optional[torch.Tensor] = z_eq
            if self.use_equivariant_stream:
                if z_eq is None:
                    raise ValueError("z_eq must be provided when use_equivariant_stream=True")
                if num_pairs > 0:
                    if rho is None:
                        p_unit = p_kl / (p_abs + self.eps)
                    else:
                        # z_k = (A_k / s_k) t_k. Never divide by a spectrum coefficient.
                        p_unit = (a_scale[:, pair_k_idx] * (a_sq[:, pair_l_idx] / a_scale[:, pair_l_idx])
                                  / (p_abs + self.eps))
                    z_l = z_eq[:, pair_l_idx, :]  # (B, P, d_eq), e^{-i 2 pi l . Delta}
                    v_kl = p_unit.unsqueeze(-1) * z_l  # (B, P, d_eq), e^{-i 2 pi k . Delta}

                    # Shift- & global-phase-invariant complex edge modulation conditioned on tau_kl
                    psi_ri = self.mlp_psi(msg_in)
                    psi_kl = torch.complex(psi_ri[..., : self.d_eq], psi_ri[..., self.d_eq :])
                    w_v = psi_kl * v_kl  # (B, P, d_eq), strictly e^{i phi_0} e^{-i 2 pi k . Delta}

                    # 1. Unnormalized complex sum
                    m_eq_sum = segment_complex_sum(w_v, pair_k_idx, num_nodes)

                    # 2. Shift-invariant dynamic attention
                    attn_eq_logits = self.attn_eq_vec(
                        F.leaky_relu(self.attn_eq_proj(msg_in), 0.2)
                    ).squeeze(-1)
                    alpha_eq = segment_softmax(attn_eq_logits, pair_k_idx, num_nodes)
                    m_eq_attn = segment_complex_sum(alpha_eq.unsqueeze(-1) * w_v, pair_k_idx, num_nodes)

                    # 3. Smooth soft-modulus pooling (strictly permutation-inv & U(1)-equivariant)
                    v_mod = (safe_complex_abs(v_kl) if rho is None else
                             scaled_safe_complex_abs(v_kl, rho[:, pair_k_idx]))
                    beta = segment_softmax(v_mod / self.softmod_tau, pair_k_idx, num_nodes)  # (B, P, d_eq)
                    m_eq_softmod = segment_complex_sum(beta * w_v, pair_k_idx, num_nodes)

                    m_eq = torch.cat([m_eq_sum, m_eq_attn, m_eq_softmod], dim=-1)  # (B, N, 3*d_eq)
                else:
                    m_eq = torch.zeros(
                        bsz, num_nodes, 3 * self.d_eq, dtype=z_eq.dtype, device=z_eq.device
                    )

                # Strictly bias-free complex linear map + magnitude-gated real residual gate
                m_eq_abs = safe_complex_abs(m_eq) if rho is None else scaled_safe_complex_abs(m_eq, rho)
                gate = torch.sigmoid(self.mlp_gate(torch.cat([h_inv_next, m_eq_abs], dim=-1)))
                if observe is not None:
                    observe("gate", gate)
                z_eq_next = z_eq + gate * self.w_complex(m_eq)

            if self.film is not None:
                if g_m is None or g_m.shape != (bsz, self.film.in_features) or g_m.is_complex():
                    raise ValueError("Layer FiLM requires one real descriptor per mask")
                modulation = self.film(g_m.to(real_dtype)).unsqueeze(1)
                raw, beta = modulation[..., :2 * self.d_inv].chunk(2, dim=-1)
                gamma = bounded_film_gamma(raw, self.film_gamma_bound)
                if observe is not None:
                    observe("gamma_inv_raw", raw)
                    observe("gamma_inv", gamma)
                    observe("beta_inv", beta)
                h_inv_next = (1.0 + gamma) * h_inv_next + beta
                if self.use_equivariant_stream:
                    # Never add an invariant offset to a phase-carrying stream.
                    raw_eq = modulation[..., 2 * self.d_inv:]
                    gamma_eq = bounded_film_gamma(raw_eq, self.film_gamma_bound)
                    if observe is not None:
                        observe("gamma_eq_raw", raw_eq)
                        observe("gamma_eq", gamma_eq)
                    z_eq_next = (1.0 + gamma_eq) * z_eq_next

            result = (h_inv_next, z_eq_next, tau_kl if return_tau else None)
            if return_diff:
                if not num_pairs:
                    d_q_eq = p_kl.new_zeros(bsz, num_diff_nodes, self.d_q)
                return (*result, d_q_eq)
            return result


class NaiveAttnMaxLayer(nn.Module):
    """B2 baseline layer (METHOD-0003:59-60 working candidate) for controlled W1/W2 ablation.

    Intentionally feeds raw [Re(p_kl), Im(p_kl), q] into real MLPs with softmax attention
    and coordinate-wise elementwise max, reproducing shift-equivariance violation (W1)
    and cardinality/chimera-phasor artifacts (W2).
    """

    def __init__(self, d_hidden: int = 64) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        edge_in_dim = 2 * d_hidden + 4  # [h_k, h_l, Re(p_kl), Im(p_kl), qx_tilde, qy_tilde]
        self.mlp_pair = nn.Sequential(
            nn.Linear(edge_in_dim, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
        )
        attn_hid = max(d_hidden // 2, 16)
        self.attn_proj = nn.Linear(edge_in_dim, attn_hid)
        self.attn_vec = nn.Linear(attn_hid, 1, bias=False)
        self.norm = nn.LayerNorm(d_hidden)
        self.mlp_upd = nn.Sequential(
            nn.Linear(3 * d_hidden, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
        )

    def forward(
        self,
        h: torch.Tensor,
        p_kl: torch.Tensor,
        pair_k_idx: torch.Tensor,
        pair_l_idx: torch.Tensor,
        pair_q_norm: torch.Tensor,
    ) -> torch.Tensor:
        bsz, num_nodes, _ = h.shape
        num_pairs = int(pair_k_idx.shape[0])
        if num_pairs > 0:
            h_k = h[:, pair_k_idx, :]
            h_l = h[:, pair_l_idx, :]
            q_feat = pair_q_norm.unsqueeze(0).expand(bsz, -1, -1).to(h.dtype)
            edge_in = torch.cat(
                [h_k, h_l, p_kl.real.unsqueeze(-1).to(h.dtype), p_kl.imag.unsqueeze(-1).to(h.dtype), q_feat],
                dim=-1,
            )
            z_kl = self.mlp_pair(edge_in)
            attn_logits = self.attn_vec(F.leaky_relu(self.attn_proj(edge_in), 0.2)).squeeze(-1)
            alpha = segment_softmax(attn_logits, pair_k_idx, num_nodes)
            agg_attn = segment_sum(alpha.unsqueeze(-1) * z_kl, pair_k_idx, num_nodes)
            agg_max = segment_max(z_kl, pair_k_idx, num_nodes)
        else:
            agg_attn = torch.zeros_like(h)
            agg_max = torch.zeros_like(h)
        return h + self.mlp_upd(torch.cat([self.norm(h), agg_attn, agg_max], dim=-1))
