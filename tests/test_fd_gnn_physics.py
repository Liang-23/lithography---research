"""Gate 0 Physics, Symmetry, Anti-Holonomy-Collapse, Check M5 & Dry-Run Test Suite.

Runnable both with pytest (`pytest tests/test_fd_gnn_physics.py`) and standalone
(`python tests/test_fd_gnn_physics.py`) without requiring pytest to be installed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import statistics
import sys
import tarfile
import tempfile
import traceback
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Tuple
from unittest import SkipTest, TestCase, mock

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for directory in (REPO_ROOT, SRC_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from fd_gnn import evaluate, run_metadata as metadata, train
from fd_gnn.dataset import MetalSetDataset
from fd_gnn.fft_ops import (
    SOCSFFTRenderer,
    SparsePairRenderer,
    disable_autocast,
    hermitian_residual,
    mask_to_spectrum,
    reproduce_check_m5_counterexample,
    spectrum_from_intensity,
)
from fd_gnn.graph_builder import PupilFrequencyGraph
from fd_gnn.metrics import (
    diff_freq_error,
    edge_contour_error,
    global_phase_invariance_error,
    mse,
    nmse,
    shift_equivariance_error,
    ssim,
)
from fd_gnn.models import (
    DirectCNNBaseline,
    FDGNNModel,
    NaiveAttnMaxFDGNN,
    StaticSOCSBaseline,
    build_model,
    count_parameters,
)
from fd_gnn.train import load_config
from scripts import pack_metalset_pilot as pack


def _make_synthetic_masks(batch_size: int = 2, grid_size: int = 32, seed: int = 1234) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    masks = torch.zeros(batch_size, grid_size, grid_size, dtype=torch.float32)
    for b in range(batch_size):
        # Asymmetric Manhattan metal-like bars (rich harmonic & relative-phase content)
        for _ in range(5):
            y0 = int(torch.randint(0, grid_size - 4, (1,), generator=g).item())
            x0 = int(torch.randint(0, grid_size - 4, (1,), generator=g).item())
            h = int(torch.randint(2, max(grid_size // 3, 3), (1,), generator=g).item())
            w = int(torch.randint(2, max(grid_size // 3, 3), (1,), generator=g).item())
            masks[b, y0 : min(y0 + h, grid_size), x0 : min(x0 + w, grid_size)] = 1.0
    return masks


def test_1_shift_equivariance_c2_and_b2_violation() -> None:
    """Test 1: Exact 0*Delta mode invariance & 1*Delta intensity shift-equivariance of C2-G2,
    plus confirmed W1 shift-equivariance violation of B2 (NaiveAttnMaxFDGNN)."""
    torch.manual_seed(7)
    graph = PupilFrequencyGraph(grid_size=32, k_cut=6)
    assert graph.is_transpose_symmetric(), "PupilFrequencyGraph must be strictly transpose-symmetric"

    masks = _make_synthetic_masks(batch_size=2, grid_size=32, seed=101)
    shifts = ((3, -5), (-7, 4), (11, 9), (-1, 13))

    for name, model in [
        ("B0", StaticSOCSBaseline(graph, rank=6, pad_factor=2)),
        ("C2-L0", FDGNNModel(graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, global_context="none")),
        ("C2-G1", FDGNNModel(graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32, global_context="g1")),
        ("C2-G2", FDGNNModel(graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32, global_context="g2")),
        (
            "C2-G2-ResistSigmoid",
            FDGNNModel(
                graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32,
                global_context="g2", resist_sigmoid_head=True,
            ),
        ),
    ]:
        err = shift_equivariance_error(model, masks, shifts=shifts)
        assert err["max_mode_rel_l2"] < 1e-5, f"{name} broke 0*Delta mode invariance: {err}"
        assert err["max_spatial_rel_l2"] < 1e-5, f"{name} broke 1*Delta spatial shift-equivariance: {err}"
        assert err["max_spectral_rel_l2"] < 1e-5, f"{name} broke 1*Delta spectral shift-equivariance: {err}"

    # Verify strictly per-mask global context (zero cross-batch leakage in G2 & G1)
    for gc in ("g1", "g2"):
        m_gc = FDGNNModel(graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32, global_context=gc).eval()
        with torch.no_grad():
            y_pair = m_gc(masks)[0]
            y_alt = m_gc(torch.stack([masks[0], torch.zeros_like(masks[0])], dim=0))[0]
        diff = float((y_pair - y_alt).abs().max().item())
        assert diff < 1e-6, f"Per-mask independence violated for {gc}: max diff={diff}"

    # Confirm B2 (NaiveAttnMaxFDGNN) intentionally violates shift-equivariance (> 1e-2)
    b2 = NaiveAttnMaxFDGNN(graph, rank=6, num_layers=2, d_hidden=32)
    b2_err = shift_equivariance_error(b2, masks, shifts=shifts)
    assert b2_err["max_spatial_rel_l2"] > 1e-2, f"Expected B2 shift violation > 1e-2, got {b2_err}"
    assert b2_err["max_mode_rel_l2"] > 1e-2, f"Expected B2 mode shift violation > 1e-2, got {b2_err}"


def test_2_global_phase_and_polarity_invariance() -> None:
    """Test 2: Exact global-phase invariance A -> e^{i phi_0} A (phi_0=0.73) AND polarity flip M -> -M."""
    torch.manual_seed(11)
    graph = PupilFrequencyGraph(grid_size=32, k_cut=6)
    masks = _make_synthetic_masks(batch_size=2, grid_size=32, seed=202)

    for name, model in [
        ("B0", StaticSOCSBaseline(graph, rank=6, pad_factor=2)),
        ("C2-L0", FDGNNModel(graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, global_context="none")),
        ("C2-G1", FDGNNModel(graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32, global_context="g1")),
        ("C2-G2", FDGNNModel(graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32, global_context="g2")),
    ]:
        err = global_phase_invariance_error(model, masks, phases=(0.73, math.pi, -2.17))
        assert err["polarity_flip_rel_l2"] < 1e-5, f"{name} failed M -> -M invariance: {err}"
        assert err["max_phase_rel_l2"] < 1e-5, f"{name} failed global-phase invariance: {err}"
        assert err["max_mode_phase_rel_l2"] < 1e-5, f"{name} failed mode global-phase invariance: {err}"

    # Confirm B2 fails global-phase invariance
    b2 = NaiveAttnMaxFDGNN(graph, rank=6, num_layers=2, d_hidden=32)
    b2_err = global_phase_invariance_error(b2, masks, phases=(0.73, math.pi))
    assert b2_err["max_phase_rel_l2"] > 1e-2, f"Expected B2 global-phase violation > 1e-2, got {b2_err}"


def test_3_anti_holonomy_collapse_relative_phase_sensitivity() -> None:
    """Test 3: Verify non-flat 4-point trispectrum tau_kl breaks Lemma 1 holonomy collapse.

    (a) Odd-harmonic masks with A(even) = 0 identically (so 3-point bispectrum B_{k,l} == 0)
        and identical |A(k)| everywhere, differing only in relative phase between k=1 and k=3.
    (b) Hermitian phase-scrambled identical-|A(k)| spectra.
    """
    torch.manual_seed(19)
    H = W = 32
    graph = PupilFrequencyGraph(grid_size=32, k_cut=6)
    model = FDGNNModel(
        graph, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32, global_context="g2"
    ).eval()

    # (a) Odd-harmonic masks: ONLY kx in {-3, -1, +1, +3}, ALL even harmonics strictly 0!
    x = torch.arange(W, dtype=torch.float32).view(1, W).expand(H, W)
    m1 = torch.cos(2.0 * math.pi * 1.0 * x / W) + 0.6 * torch.cos(2.0 * math.pi * 3.0 * x / W)
    m2 = torch.cos(2.0 * math.pi * 1.0 * x / W) + 0.6 * torch.cos(2.0 * math.pi * 3.0 * x / W + 1.15)
    masks_odd = torch.stack([m1, m2], dim=0)  # (2, 32, 32)

    A_odd = mask_to_spectrum(masks_odd)
    # Verify |A1(k)| == |A2(k)| everywhere and A(even) == 0
    amp_diff = float((A_odd[0].abs() - A_odd[1].abs()).abs().max().item())
    assert amp_diff < 1e-6, f"Odd-harmonic masks must have identical |A(k)|, got max diff={amp_diff}"
    even_slice = A_odd[:, ::2, ::2]  # includes ky=0, kx=even (since H//2=16 is even)
    assert float(even_slice.abs().max().item()) < 1e-6, "Expected A(even) == 0 identically"

    with torch.no_grad():
        I_odd, aux_odd = model(masks_odd, return_aux=True)

    tau0 = aux_odd["tau_per_layer"][0]  # (2, P, d_q)
    tau_mag = float(tau0.abs().max().item())
    tau_rel_diff = float(
        (torch.linalg.vector_norm(tau0[0] - tau0[1]) / torch.linalg.vector_norm(tau0[0]).clamp_min(1e-12)).item()
    )
    b_odd = aux_odd["modes"]
    b_rel_diff = float(
        (torch.linalg.vector_norm(b_odd[0] - b_odd[1]) / torch.linalg.vector_norm(b_odd[0]).clamp_min(1e-12)).item()
    )
    I_rel_diff = float(
        (torch.linalg.vector_norm(I_odd[0] - I_odd[1]) / torch.linalg.vector_norm(I_odd[0]).clamp_min(1e-12)).item()
    )
    assert tau_mag > 1e-4, f"Expected strictly nonzero tau_kl on odd-harmonic mask, got {tau_mag}"
    assert tau_rel_diff > 1e-3, f"Expected tau_kl sensitive to odd-harmonic relative phase, got {tau_rel_diff}"
    assert b_rel_diff > 1e-4, f"Expected modes b sensitive to odd-harmonic relative phase, got {b_rel_diff}"
    assert I_rel_diff > 1e-4, f"Expected intensity I sensitive to odd-harmonic relative phase, got {I_rel_diff}"

    # (b) Random per-frequency phase-scrambled identical-|A| spectra
    m_base = _make_synthetic_masks(batch_size=1, grid_size=32, seed=303)
    A_base = mask_to_spectrum(m_base)  # (1, 32, 32)
    g = torch.Generator().manual_seed(404)
    rand_phase = torch.rand(1, H, W, generator=g) * (2.0 * math.pi)
    A_scram = A_base * torch.complex(torch.cos(rand_phase), torch.sin(rand_phase))
    assert float((A_base.abs() - A_scram.abs()).abs().max().item()) < 1e-6

    A_pair = torch.cat([A_base, A_scram], dim=0)
    with torch.no_grad():
        I_sc, aux_sc = model.forward_from_spectrum(A_pair, return_aux=True)
    tau_sc = aux_sc["tau_per_layer"][0]
    tau_sc_diff = float(
        (torch.linalg.vector_norm(tau_sc[0] - tau_sc[1]) / torch.linalg.vector_norm(tau_sc[0]).clamp_min(1e-12)).item()
    )
    b_sc = aux_sc["modes"]
    b_sc_diff = float(
        (torch.linalg.vector_norm(b_sc[0] - b_sc[1]) / torch.linalg.vector_norm(b_sc[0]).clamp_min(1e-12)).item()
    )
    assert tau_sc_diff > 1e-3, f"Expected tau_kl sensitive to phase scrambling, got {tau_sc_diff}"
    assert b_sc_diff > 1e-4, f"Expected modes b sensitive to phase scrambling, got {b_sc_diff}"
    assert float((I_sc[0] - I_sc[1]).abs().max().item()) > 1e-4


def test_4_alt4_socs_fft_validity_and_check_m5_counterexample() -> None:
    """Test 4: Alt 4 SOCS-FFT physical validity (Hermitian, real, I >= 0, pad_factor=1 vs 2)
    + exact reproduction of Check M5 N=4 negative-intensity Hadamard counterexample."""
    torch.manual_seed(29)
    graph = PupilFrequencyGraph(grid_size=32, k_cut=6)  # k_cut=6 < 32/4=8 => strictly bandlimited!
    masks = _make_synthetic_masks(batch_size=3, grid_size=32, seed=505)
    A_full = mask_to_spectrum(masks)
    A_active = graph.extract_active_spectrum(A_full)
    b = torch.complex(torch.randn(3, graph.num_nodes, 8), torch.randn(3, graph.num_nodes, 8))

    r_p2 = SOCSFFTRenderer(32, graph.coords_yx, pad_factor=2)
    r_p1 = SOCSFFTRenderer(32, graph.coords_yx, pad_factor=1)
    I_p2, I_pad2 = r_p2(b, A_active, return_padded=True)
    I_p1 = r_p1(b, A_active)

    assert not I_p2.is_complex(), "SOCSFFTRenderer output must be strictly real"
    assert float(I_p2.min().item()) >= 0.0, f"Negative intensity in SOCS-FFT: {I_p2.min().item()}"
    assert float(I_pad2.min().item()) >= 0.0, f"Negative intensity in padded SOCS-FFT: {I_pad2.min().item()}"

    I_hat = spectrum_from_intensity(I_p2)
    herm_res = float(hermitian_residual(I_hat).item())
    assert herm_res < 1e-6, f"Hermitian residual too large: {herm_res}"

    # Reconstruct via IFFT to confirm zero imaginary leakage
    I_recon = torch.fft.ifft2(torch.fft.ifftshift(I_hat, dim=(-2, -1)), norm="forward")
    imag_leak = float(I_recon.imag.abs().max().item())
    assert imag_leak < 1e-6, f"Imaginary leakage too large: {imag_leak}"

    # Exact amplitude consistency between pad_factor=2 and pad_factor=1
    pad_diff = float((I_p2 - I_p1).abs().max().item())
    assert pad_diff < 1e-5, f"pad_factor=2 vs pad_factor=1 mismatch: {pad_diff}"

    # Exact match against dense all-pairs SparsePairRenderer when bandlimited
    n_small = 12
    sub_coords = graph.coords_yx[:n_small]
    all_k = torch.arange(n_small).repeat_interleave(n_small)
    all_l = torch.arange(n_small).repeat(n_small)
    r_socs_small = SOCSFFTRenderer(32, sub_coords, pad_factor=2)
    r_dense_small = SparsePairRenderer(
        32, sub_coords, all_k, all_l, pad_factor=1, include_diagonal=False, ifft_norm="forward"
    )
    I_socs_s = r_socs_small(b[:, :n_small, :], A_active[:, :n_small])
    I_dense_s = r_dense_small(b[:, :n_small, :], A_active[:, :n_small])
    assert float(I_dense_s.imag.abs().max().item()) < 1e-5
    assert float((I_socs_s - I_dense_s.real).abs().max().item()) < 1e-5

    # Exact reproduction of Check M5 (W3) N=4 negative-intensity Hadamard counterexample
    m5 = reproduce_check_m5_counterexample()
    assert abs(m5["I_full_at_2"] - 0.25) < 1e-6, f"Expected I_full(2)=+0.25, got {m5['I_full_at_2']}"
    assert m5["min_full"] >= -1e-6, f"Full PSD intensity should be >= 0, got {m5['min_full']}"
    assert abs(m5["I_sparse_at_2"] - (-0.25)) < 1e-6, f"Expected I_P(2)=-0.25, got {m5['I_sparse_at_2']}"
    assert m5["min_sparse"] < -0.24, f"Expected strictly negative intensity, got {m5['min_sparse']}"
    assert m5["hermitian_residual_sparse"] < 1e-6, f"Sparse Check M5 should remain Hermitian: {m5}"
    assert m5["imag_leakage_sparse"] < 1e-6, f"Sparse Check M5 should remain real: {m5}"


def test_5_guarded_edge_cases_and_wirtinger_gradients() -> None:
    """Test 5: Isolated node (d_k=0), |A(k)|=0, |p_{k,l}|=0, tied-modulus soft-modulus
    smoothness, edge-order permutation invariance, and finite non-zero gradients for ALL
    trainable parameters across B0, B2, C2-L0/G1/G2, and DirectCNN."""
    torch.manual_seed(37)

    # (a) Isolated node (d_k = 0) + zero spectrum entries |A(k)| = 0 & |p_{k,l}| = 0
    coords_edge = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (3, 3)]  # node 5 = (3,3) is isolated!
    pairs_edge = [
        (0, 1), (1, 0), (0, 2), (2, 0),
        (0, 3), (3, 0), (0, 4), (4, 0),
        (1, 2), (2, 1), (3, 4), (4, 3),
    ]
    g_edge = PupilFrequencyGraph.from_custom(grid_size=16, coords_yx=coords_edge, pairs_kl=pairs_edge, k_cut=4.0)
    assert float(g_edge.node_deg[5].item()) == 0.0, "Node 5 must be isolated (d_k == 0)"

    model_edge = FDGNNModel(g_edge, rank=4, num_layers=2, d_inv=16, d_eq=8, d_q=8, d_g=16, global_context="g2")
    # Build spectrum with explicit zeros at some nodes (|A(k)| = 0 -> |p_{k,l}| = 0)
    A_zero = torch.zeros(2, 16, 16, dtype=torch.complex64)
    A_zero[0, 8, 8] = 0.5 + 0.0j
    A_zero[0, 8, 9] = 0.25 + 0.1j
    A_zero[0, 8, 7] = 0.25 - 0.1j
    # Leave nodes (1,0), (-1,0), (3,3) strictly 0+0j!
    A_zero[1] = A_zero[0] * 0.0  # Completely zero spectrum edge case!

    I_edge = model_edge.forward_from_spectrum(A_zero)
    assert torch.isfinite(I_edge).all(), "Non-finite output on isolated-node / zero-spectrum edge case"
    assert float(I_edge.min().item()) >= 0.0
    loss_edge = I_edge.square().mean()
    loss_edge.backward()
    for name, p in model_edge.named_parameters():
        assert p.grad is not None, f"Missing grad on edge-case test for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on edge-case test for {name}"

    # (b) Conjugate-symmetric tied-modulus soft-modulus smoothness & edge-permutation invariance
    coords_sym = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    pairs_ord1 = [(0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0), (0, 4), (4, 0)]
    pairs_ord2 = list(reversed(pairs_ord1))
    g_ord1 = PupilFrequencyGraph.from_custom(16, coords_sym, pairs_ord1, k_cut=2.0)
    g_ord2 = PupilFrequencyGraph.from_custom(16, coords_sym, pairs_ord2, k_cut=2.0)

    torch.manual_seed(41)
    m_ord1 = FDGNNModel(g_ord1, rank=4, num_layers=2, d_inv=16, d_eq=8, d_q=8, global_context="l0").eval()
    m_ord2 = FDGNNModel(g_ord2, rank=4, num_layers=2, d_inv=16, d_eq=8, d_q=8, global_context="l0").eval()
    # Load identical neural weights (keep each model's own graph edge ordering buffers)
    sd = {k: v for k, v in m_ord1.state_dict().items() if not k.startswith(("pair_",))}
    m_ord2.load_state_dict(sd, strict=False)

    # Real symmetric mask => exact tied moduli |A(0,1)| == |A(0,-1)| and |A(1,0)| == |A(-1,0)|
    yy, xx = torch.meshgrid(torch.arange(16, dtype=torch.float32), torch.arange(16, dtype=torch.float32), indexing="ij")
    m_sym = (torch.cos(2 * math.pi * xx / 16.0) + torch.cos(2 * math.pi * yy / 16.0)).unsqueeze(0)
    with torch.no_grad():
        y1 = m_ord1(m_sym)
        y2 = m_ord2(m_sym)
        # Smoothness under tiny 1e-5 perturbation breaking exact modulus tie
        y_pert = m_ord1(m_sym + 1e-5 * torch.sin(2 * math.pi * xx / 16.0).unsqueeze(0))
    assert float((y1 - y2).abs().max().item()) < 1e-5, "Violated edge-order permutation invariance under tied moduli"
    pert_jump = float((y_pert - y1).abs().max().item())
    assert pert_jump < 1e-3, f"Non-smooth jump under tied-modulus tie-breaking: {pert_jump}"

    # (c) Finite, strictly non-zero Wirtinger gradients for EVERY trainable parameter across ALL models
    g_full = PupilFrequencyGraph(grid_size=32, k_cut=5)
    masks = _make_synthetic_masks(batch_size=2, grid_size=32, seed=606)
    targets = torch.rand_like(masks) * 0.4

    models_to_audit = [
        ("b0", StaticSOCSBaseline(g_full, rank=6, pad_factor=2)),
        ("b2", NaiveAttnMaxFDGNN(g_full, rank=6, num_layers=2, d_hidden=32, pad_factor=2)),
        ("c2_l0", FDGNNModel(g_full, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, global_context="l0")),
        ("c2_g1", FDGNNModel(g_full, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32, global_context="g1")),
        ("c2_g2", FDGNNModel(g_full, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32, global_context="g2")),
        (
            "c2_g2_inv_only",
            FDGNNModel(
                g_full, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32,
                global_context="g2", use_equivariant_stream=False,
            ),
        ),
        (
            "c2_g2_resist",
            FDGNNModel(
                g_full, rank=6, num_layers=2, d_inv=32, d_eq=8, d_q=8, d_g=32,
                global_context="g2", resist_sigmoid_head=True,
            ),
        ),
        ("direct_cnn", DirectCNNBaseline(base_channels=24)),
    ]

    for name, mdl in models_to_audit:
        mdl.train()
        mdl.zero_grad(set_to_none=True)
        pred = mdl(masks)
        loss = mse(pred, targets)
        assert torch.isfinite(loss), f"Non-finite loss for {name}"
        loss.backward()
        for pname, param in mdl.named_parameters():
            if not param.requires_grad:
                continue
            assert param.grad is not None, f"[{name}] None gradient for {pname}"
            assert torch.isfinite(param.grad).all(), f"[{name}] Non-finite gradient for {pname}"
            assert float(param.grad.abs().sum().item()) > 0.0, f"[{name}] Zero (dead) gradient for {pname}"


def test_6_real_metalset_2sample_dry_run() -> None:
    """Test 6: End-to-end 2-sample real MetalSet dry run (litho + resist) + YAML config check."""
    # Verify all 3 YAML configs load cleanly (with or without PyYAML installed)
    cfg_128 = load_config(REPO_ROOT / "configs" / "exp0004_pilot_128.yaml")
    cfg_256 = load_config(REPO_ROOT / "configs" / "exp0004_pilot_256.yaml")
    cfg_w5 = load_config(REPO_ROOT / "configs" / "exp0004_w5_resist_probe.yaml")
    assert cfg_128["data"]["image_size"] == 128 and cfg_128["graph"]["k_cut"] == 16
    assert cfg_256["data"]["image_size"] == 256 and cfg_256["graph"]["k_cut"] == 24
    assert cfg_w5["data"]["target_channel"] == "resist" and cfg_w5["model"]["resist_sigmoid_head"] is True

    root = os.environ.get("METALSET_ROOT")
    if not root:
        raise SkipTest("Set METALSET_ROOT to enable the real-PNG dry run.")
    data_root = Path(root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"METALSET_ROOT does not exist: {data_root}")

    manifest_csv = REPO_ROOT / "06_Experiments" / "EXP-0004" / "manifests" / "pilot_train.csv"
    ds_litho = MetalSetDataset(manifest_csv, data_root, target_channel="litho", image_size=128, max_samples=2)
    ds_resist = MetalSetDataset(manifest_csv, data_root, target_channel="resist", image_size=128, max_samples=2)
    source_used = str(manifest_csv.relative_to(REPO_ROOT))

    masks_l, tgts_l, stems_l = zip(*[ds_litho[i] for i in range(2)])
    masks_r, tgts_r, stems_r = zip(*[ds_resist[i] for i in range(2)])
    m_batch = torch.stack(masks_l, dim=0)  # (2, 128, 128)
    y_litho = torch.stack(tgts_l, dim=0)
    y_resist = torch.stack(tgts_r, dim=0)

    assert m_batch.shape == (2, 128, 128) and y_litho.shape == (2, 128, 128) and y_resist.shape == (2, 128, 128)
    assert stems_l == stems_r
    assert torch.isfinite(m_batch).all() and torch.isfinite(y_litho).all() and torch.isfinite(y_resist).all()

    graph = PupilFrequencyGraph(grid_size=128, k_cut=16)
    A_full = mask_to_spectrum(m_batch)
    c2 = graph.compute_c2_diagnostics(A_active=graph.extract_active_spectrum(A_full), A_full=A_full)
    assert c2["num_nodes"] > 700 and c2["min_q_multiplicity"] > 100
    assert 0.0 < c2["C2_no_dc"] <= 1.0 and 0.0 < c2["C2_energy"] <= 1.0

    # Dry-run 1 optimizer step across core ablation ladder on real MetalSet litho
    for model_key in ("b0", "b2", "c2_g2", "direct_cnn"):
        mdl = build_model(model_key, graph, cfg_128)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
        opt.zero_grad(set_to_none=True)
        pred = mdl(m_batch)
        assert pred.shape == y_litho.shape and torch.isfinite(pred).all()
        if model_key != "direct_cnn":
            assert float(pred.min().item()) >= 0.0
        loss = mse(pred, y_litho)
        assert torch.isfinite(loss)
        # Verify pure-PyTorch metrics on real data
        _ = nmse(pred, y_litho)
        s_val = float(ssim(pred, y_litho).item())
        ec_val = edge_contour_error(pred, y_litho)
        df_val = diff_freq_error(pred, y_litho)
        assert -1.0 <= s_val <= 1.0 + 1e-5
        assert math.isfinite(ec_val["sobel_grad_l1"]) and math.isfinite(df_val["spectral_rel_l2"])
        loss.backward()
        opt.step()
        for p in mdl.parameters():
            assert torch.isfinite(p).all(), f"NaN/Inf weight after AdamW step in {model_key}"

    # Dry-run W5 resist probe with learnable scalar shift-equivariant sigmoid head
    mdl_res = build_model("c2_g2", graph, cfg_w5)
    opt_res = torch.optim.AdamW(mdl_res.parameters(), lr=1e-3)
    opt_res.zero_grad(set_to_none=True)
    pred_r = mdl_res(m_batch)
    assert float(pred_r.min().item()) >= 0.0 and float(pred_r.max().item()) <= 1.0
    loss_r = mse(pred_r, y_resist)
    loss_r.backward()
    opt_res.step()
    assert torch.isfinite(loss_r)
    for p in mdl_res.parameters():
        assert torch.isfinite(p).all()

    print(
        f"  [OK] Real MetalSet 2-sample dry run ({source_used}, stems={stems_l}): "
        f"N={c2['num_nodes']}, P={c2['num_pairs']}, Q={c2['num_diff_nodes']}, "
        f"C2_full={c2['C2_full']:.4f}, C2_no_dc={c2['C2_no_dc']:.4f}, C2_energy={c2['C2_energy']:.4f}"
    )


@torch.no_grad()
def test_7_amp_fp32_symmetry() -> None:
    """Exercise a real outer autocast region, including its restoration after protected ops."""
    for backend in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        torch.manual_seed(7)
        device = train.resolve_device(backend)
        low = torch.float16 if backend == "cuda" else torch.bfloat16
        graph = PupilFrequencyGraph(grid_size=32, k_cut=5)
        model = FDGNNModel(graph, rank=4, d_inv=16, d_eq=4, d_q=4, d_g=16).to(device).eval()
        masks = _make_synthetic_masks(seed=101).to(device)
        reference = model(masks)
        probe = torch.eye(4, device=device)
        with torch.amp.autocast(backend, dtype=low):
            assert (probe @ probe).dtype == low
            with disable_autocast(device):
                assert (probe @ probe).dtype == torch.float32
            assert mask_to_spectrum(masks.to(low)).dtype == torch.complex64
            assert mask_to_spectrum(masks.double()).dtype == torch.complex128
            pred, aux = model(masks.to(low), return_aux=True)
            assert pred.dtype == aux["h_inv"].dtype == aux["g_m"].dtype == torch.float32
            assert aux["modes"].dtype == aux["A_active"].dtype == aux["u_k"].dtype == torch.complex64
            assert len(aux["tau_per_layer"]) == 2 and all(t.dtype == torch.complex64 for t in aux["tau_per_layer"])
            torch.testing.assert_close(pred, reference, rtol=1e-5, atol=1e-7)
            shifts = shift_equivariance_error(model, masks)
            phases = global_phase_invariance_error(model, masks)
            assert max(shifts[k] for k in ("max_mode_rel_l2", "max_spatial_rel_l2", "max_spectral_rel_l2")) < 1e-5, shifts
            assert max(phases[k] for k in ("max_phase_linf", "max_phase_rel_l2", "max_mode_phase_rel_l2")) < 1e-5, phases
            assert (probe @ probe).dtype == low
        assert (probe @ probe).dtype == torch.float32


_SYNTHETIC_SPLITS = {"train": 2, "val": 1, "test": 4}


def _synthetic_pilot(base: Path) -> Tuple[Path, Path, Path]:
    """Tiny disjoint CSV splits and asymmetric images for archive and CLI tests."""
    root, manifests = base / "source", base / "manifests"
    manifests.mkdir()
    for channel in pack.CHANNELS.values():
        (root / channel).mkdir(parents=True)
    config = {
        "data": {"image_size": 16, "target_channel": "resist"},
        "graph": {"k_cut": 3},
        "model": {"rank": 4, "d_inv": 16, "d_eq": 4, "d_q": 4, "d_g": 16, "resist_sigmoid_head": True},
        "train": {"num_workers": 0},
    }
    index = 0
    for split, count in _SYNTHETIC_SPLITS.items():
        path = manifests / f"pilot_{split}.csv"
        config["data"][f"{split}_manifest"] = str(path)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["stem", *pack.CHANNELS, "family_id"])
            for _ in range(count):
                stem = f"cell{index}"
                paths = [f"{channel}/{stem}.png" for channel in pack.CHANNELS.values()]
                writer.writerow([stem, *paths, f"family{index}"])
                for j, name in enumerate(paths):
                    img = Image.new("L", (16, 16), 0)
                    img.paste(255 - 12 * j * index, (index, j, 10 + index, 8 + index))
                    img.save(root / name)
                index += 1
    config_path = base / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return root, manifests, config_path


def test_8_early_stopping_and_smoke() -> None:
    """Epoch 10 is warm-up. Only a strict NMSE improvement resets consecutive misses."""
    stop = train.EarlyStopping()
    assert stop.update(1, 1.0)
    for epoch in range(2, 25):
        assert not stop.update(epoch, 1.0)
        assert stop.bad_epochs == max(0, epoch - 10) and not stop.early_stopped
    assert not stop.update(25, 1.0) and stop.early_stopped and stop.best_epoch == 1
    stop = train.EarlyStopping(patience=2)
    assert stop.update(10, 1.0)
    assert not stop.update(11, 1.2) and not stop.early_stopped
    assert stop.update(12, 0.9) and stop.bad_epochs == 0
    assert not stop.update(13, 0.9) and not stop.early_stopped
    assert not stop.update(14, 1.1) and stop.early_stopped and stop.best_epoch == 12
    with TestCase().assertRaises(FloatingPointError):
        stop.update(15, float("nan"))

    # A zero learning rate guarantees a tied second validation NMSE, even with patience=1.
    with tempfile.TemporaryDirectory() as tmp:
        root, _, cfg = _synthetic_pilot(Path(tmp))
        args = train.build_argparser().parse_args([
            "--config", str(cfg), "--data-root", str(root), "--model", "b0", "--device", "cpu",
            "--output-dir", tmp, "--smoke-test", "--lr", "0", "--no-resist-sigmoid-head",
            "--early-stop-min-epoch", "0", "--early-stop-patience", "1",
        ])
        result = train.train_from_args(args)
        assert result["smoke_test"] and not result["early_stop_enabled"] and not result["early_stopped"]
        assert result["epochs_completed"] == 2 and result["best_epoch"] == 1
        assert result["resist_sigmoid_head"] is False
        saved = torch.load(Path(tmp) / "b0_best.pt", map_location="cpu", weights_only=True)
        assert saved["epoch"] == 1 and saved["model_cfg"]["resist_sigmoid_head"] is False


def _check_sample_statistics(metrics: dict, pred: torch.Tensor, target: torch.Tensor) -> None:
    """Reference each image separately, independent of loader batch boundaries."""
    errors = (pred - target).square()
    reference = {
        "mse": errors.mean(dim=(-2, -1)).tolist(),
        "nmse": (errors.sum(dim=(-2, -1)) / (target.square().sum(dim=(-2, -1)) + 1e-12)).tolist(),
        "ssim": [ssim(p, t).item() for p, t in zip(pred, target)],
    }
    for key, values in reference.items():
        assert math.isclose(metrics[key], statistics.mean(values), rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(metrics[key + "_std"], statistics.pstdev(values), rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(metrics["nmse_median"], statistics.median(reference["nmse"]), rel_tol=1e-5)


@torch.no_grad()
def test_9_weights_only_and_evaluation() -> None:
    """Round-trip a safe checkpoint and evaluate four samples in uneven 3+1 batches."""
    torch.manual_seed(31)
    with tempfile.TemporaryDirectory() as tmp:
        root, manifests, cfg_path = _synthetic_pilot(Path(tmp))
        cfg = load_config(cfg_path)
        graph = PupilFrequencyGraph(grid_size=16, k_cut=3)
        model = build_model("c2_g2", graph, cfg).eval()
        checkpoint = Path(tmp) / "c2_g2_best.pt"
        train.save_checkpoint(
            checkpoint, model, model_name="c2_g2", model_cfg=cfg["model"],
            provenance={"version": torch.__version__, "path": cfg_path},
        )
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["provenance"] == {"version": str(torch.__version__), "path": str(cfg_path)}
        restored = build_model(saved["model_name"], graph, saved["model_cfg"]).eval()
        restored.load_state_dict(saved["model_state_dict"])

        ds = MetalSetDataset(manifests / "pilot_test.csv", root, target_channel="resist", image_size=16)
        masks, targets, _ = zip(*ds)
        masks, targets = torch.stack(masks), torch.stack(targets)
        preds = model(masks)
        torch.testing.assert_close(restored(masks), preds, rtol=0, atol=0)
        out = Path(tmp) / "c2_g2_test_eval.json"
        args = evaluate.build_argparser().parse_args([
            "--config", str(cfg_path), "--data-root", str(root), "--device", "cpu",
            "--checkpoint", str(checkpoint), "--split", "test", "--batch-size", "3",
            "--w3-sparse-diagnostic", "--resist-sigmoid-head", "--out-json", str(out),
        ])
        result = evaluate.evaluate_from_args(args)
        assert json.loads(out.read_text(encoding="utf-8")) == result
        assert result["checkpoint_sha256"] == train.sha256_file(checkpoint)
        assert result["model"] == "c2_g2" and result["resist_sigmoid_head"] is True
        shifted = result["shifted_test_metrics"]
        assert shifted["shift_yx"] == [5, -7] and shifted["num_samples"] == result["num_samples"] == 4
        _check_sample_statistics(result["metrics"], preds, targets)
        _check_sample_statistics(
            shifted, model(masks.roll((5, -7), (-2, -1))), targets.roll((5, -7), (-2, -1))
        )
        # The singleton tail participates in per-mask metrics, never a self-shuffle.
        shuffle = result["cross_mask_gm_shuffle_diag"]
        assert shuffle["num_samples"] == 3 and shuffle["num_batches"] == 1
        base, aux = model(masks[:3], return_aux=True)
        delta = (model.render_with_shuffled_context(aux) - base).abs()
        assert 0 < shuffle["mean_abs_diff"] <= shuffle["max_abs_diff"] and shuffle["mean_rel_l2"] > 0
        assert math.isclose(shuffle["mean_abs_diff"], delta.mean().item(), rel_tol=1e-5)
        assert math.isclose(shuffle["max_abs_diff"], delta.max().item(), rel_tol=1e-5)
        assert 0 <= result["w3_sparse_diagnostic"]["sparse_neg_fraction"] <= 1
        assert result["metrics"]["latency_ms_per_img_by_batch"]["1"] > 0


def test_10_pack_and_extract_pilot() -> None:
    """Verify the frozen CSV inventory and round-trip a miniature, uncompressed pilot."""
    frozen, names = pack.read_pilot_manifests()
    assert frozen["split_counts"] == {"train": 1000, "val": 200, "test": 200}
    assert frozen["cross_split_family_overlap"] == frozen["cross_split_stem_overlap"] == 0
    assert len(names) == len(set(names)) == 5600
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pack, "SPLIT_SIZES", _SYNTHETIC_SPLITS):
        root, manifests, _ = _synthetic_pilot(Path(tmp))
        archive = Path(tmp) / "pilot.tar"
        with mock.patch.object(Image, "open", side_effect=AssertionError("Unexpected full decode")):
            dry = pack.pack_pilot(root, manifest_dir=manifests)
            assert not archive.exists() and "payload_sha256" not in dry
            packed = pack.pack_pilot(root, archive, manifests)
        assert dry["image_size_wh"] == [16, 16] and dry["total_png_files"] == 28
        assert all(packed[k] == v for k, v in dry.items())
        decoded = pack.pack_pilot(root, manifest_dir=manifests, verify_decode=True)
        assert decoded["verify_decode"] and decoded["payload_sha256"] == packed["payload_sha256"]
        paths = {p.relative_to(root).as_posix() for p in root.rglob("*.png")}
        assert sum((root / p).stat().st_size for p in paths) == packed["total_png_bytes"]
        with tarfile.open(archive, "r:") as tar:
            assert len(tar.getmembers()) == 29 and all(m.isfile() for m in tar)
            assert set(tar.getnames()) == paths | {"pilot_pack_manifest.json"}
            assert json.load(tar.extractfile("pilot_pack_manifest.json")) == packed
        local = Path(tmp) / "local"
        assert pack.extract_pilot(archive, local, manifests) == packed
        assert all((local / p).read_bytes() == (root / p).read_bytes() for p in paths)
        with TestCase().assertRaises(FileExistsError):
            pack.extract_pilot(archive, local, manifests)


def test_11_pilot_rejects_invalid_inputs() -> None:
    """Check split leakage, path safety, corrupt files and fail-closed publication."""
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pack, "SPLIT_SIZES", _SYNTHETIC_SPLITS):
        root, manifests, _ = _synthetic_pilot(Path(tmp))
        val = manifests / "pilot_val.csv"
        original = val.read_text(encoding="utf-8")
        for old, new, message in (
            ("family2", "family0", "cross-split family_id"),
            ("cell2", "cell0", "cross-split stem"),
            ("pixelILT/", "../", "unsafe"),
        ):
            val.write_text(original.replace(old, new), encoding="utf-8")
            with TestCase().assertRaisesRegex(ValueError, message):
                pack.read_pilot_manifests(manifests)
        val.write_text(original, encoding="utf-8")
        archive = Path(tmp) / "pilot.tar"
        pack.pack_pilot(root, archive, manifests)
        good = archive.read_bytes()
        png = root / "printed" / "cell6.png"
        raw = png.read_bytes()
        for invalid in (b"", b"not a PNG", raw[:24], b"X" + raw[1:], raw[:12] + b"IDAT" + raw[16:],
                        raw[:16] + bytes(4) + raw[20:], raw[:29] + bytes(4) + raw[33:]):
            png.write_bytes(invalid)
            with TestCase().assertRaises(ValueError):
                pack.pack_pilot(root, manifest_dir=manifests)
        # A valid IHDR alone cannot vouch for the body. Corrupt the IDAT without altering the header.
        offset = raw.index(b"IDAT") + 4
        corrupt = raw[:offset] + bytes([raw[offset] ^ 1]) + raw[offset + 1:]
        png.write_bytes(corrupt)
        pack.pack_pilot(root, manifest_dir=manifests)
        with TestCase().assertRaisesRegex(ValueError, "Unreadable PNG"):
            pack.pack_pilot(root, archive, manifests, verify_decode=True)
        assert archive.read_bytes() == good
        png.unlink()
        with TestCase().assertRaises(FileNotFoundError):
            pack.pack_pilot(root, manifest_dir=manifests)

        local = Path(tmp) / "local"
        archive.write_bytes(good.replace(raw, corrupt, 1))
        with TestCase().assertRaisesRegex(ValueError, "payload_sha256"):
            pack.extract_pilot(archive, local, manifests)
        with tarfile.open(archive, "w") as tar:
            pack._add_bytes(tar, "../outside.png", raw)
        with TestCase().assertRaises(ValueError):
            pack.extract_pilot(archive, local, manifests)
        assert not local.exists() and not (Path(tmp) / "outside.png").exists()


_NOTEBOOK = REPO_ROOT / "notebooks" / "exp0004_colab_runner.ipynb"


def test_12_colab_notebook_structure() -> None:
    """Validate nbformat 4.5 and compile every cell without executing cloud setup."""
    notebook = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    cells = notebook["cells"]
    assert len(cells) == len({c["id"] for c in cells}) == 7
    code = []
    for cell in cells:
        assert cell["cell_type"] == "code" and isinstance(cell["metadata"], dict)
        assert cell["execution_count"] is None and cell["outputs"] == []
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cell["id"])
        source = "".join(cell["source"])
        assert not re.search(r"\b[A-Za-z]:[\\/]|/Users/|/home/", source)
        compile(source, cell["id"], "exec")
        code.append(source)
    try:
        import nbformat
    except ImportError:
        pass  # Keep standalone Gate 0 usable with the project's runtime dependencies alone.
    else:
        nbformat.validate(notebook, version=4, version_minor=5)
    required = [
        ("torch.cuda", "get_device_name", "total_memory", "torch.__version__", "torch.version.cuda"),
        ("feat/fd-gnn-alt1-alt4-g2-exp0004", "clone", "fetch", "rev-parse", "HEAD", '"pip", "install", "-q", "-e", "."'),
        ("drive.mount", "/content/drive/MyDrive/litho_exp0004/metalset_pilot_1400.tar", "/content/MetalSet",
         "/content/drive/MyDrive/litho_exp0004/outputs", "extract_pilot", "is_dir()", "colab_env_meta.json"),
        ("tests/test_fd_gnn_physics.py", "METALSET_ROOT", "returncode", "raise"),
        ("INCLUDE_C2_G1 = False", "FORCE_RERUN = False", "fd_gnn.train", "fd_gnn.evaluate", "Plan.md"),
        ("exp0004_w5_resist_probe.yaml", "--no-resist-sigmoid-head", "--resist-sigmoid-head", "direct_cnn"),
        ("gate1_reports", "gate2_reports", "exp0004_colab_summary.json"),
    ]
    for source, tokens in zip(code, required):
        assert all(token in source for token in tokens), tokens


@contextmanager
def _colab_fixture():
    """Execute runner cells against temporary files and mock both Phase C commands."""
    cells = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    gate0, gate1, gate2, summary = ["".join(c["source"]) for c in cells[3:]]
    commands = []

    def simulate(argv, *, check, env):
        assert check and argv[1] == "-m"
        module = {"fd_gnn.train": train, "fd_gnn.evaluate": evaluate}[argv[2]]
        args = module.build_argparser().parse_args(argv[3:])
        commands.append(args)
        config = Path(args.config)
        cfg = load_config(config)
        splits = train.configured_manifests(config, cfg["data"])
        with mock.patch.dict(os.environ, {metadata.COLAB_CONTEXT: env[metadata.COLAB_CONTEXT]}):
            provenance = metadata.run_metadata(config, splits, torch.device("cpu"))
        model_cfg = dict(cfg["model"])
        if args.resist_sigmoid_head is not None:
            model_cfg["resist_sigmoid_head"] = args.resist_sigmoid_head
        common = {
            **provenance, "model": args.model, "amp_enabled": args.amp,
            "target_channel": cfg["data"]["target_channel"], "image_size": cfg["data"]["image_size"],
            "k_cut": cfg["graph"]["k_cut"], "resist_sigmoid_head": model_cfg["resist_sigmoid_head"],
            "num_parameters": 123,
        }
        if module is train:
            ckpt = Path(args.output_dir) / f"{args.model}_best.pt"
            train.save_checkpoint(ckpt, torch.nn.Linear(1, 1), model_name=args.model, config=cfg,
                                  model_cfg=model_cfg, provenance=provenance, epoch=1)
            metrics = {**common, "seed": cfg["train"]["seed"], "smoke_test": args.smoke_test,
                       "checkpoint_sha256": metadata.sha256_file(ckpt), "best_epoch": 1}
            ckpt.with_name(f"{args.model}_train_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        else:
            report = {
                **common, "split": args.split, "num_samples": _SYNTHETIC_SPLITS["test"],
                "checkpoint_sha256": metadata.sha256_file(Path(args.checkpoint)),
                "metrics": {"mse": 0.1, "nmse": 0.2, "nmse_std": 0.03, "nmse_median": 0.19,
                            "ssim": 0.9, "peak_vram_mb": 701, "latency_ms_per_img": 7.2},
                "shifted_test_metrics": {"nmse": 0.21, "num_samples": _SYNTHETIC_SPLITS["test"]},
                "shift_equivariance_diag": {"max_spatial_rel_l2": 1e-6},
                "global_phase_invariance_diag": {"max_phase_rel_l2": 2e-6},
            }
            if args.model != "direct_cnn":
                report["w3_sparse_diagnostic"] = {"sparse_neg_fraction": 0.125}
            if args.model in ("c2_g1", "c2_g2"):
                report["cross_mask_gm_shuffle_diag"] = {"mean_abs_diff": 0.015}
            Path(args.out_json).write_text(json.dumps(report), encoding="utf-8")

    sha = "a" * 40

    def fake_git(*args):
        return {
            ("rev-parse", "HEAD"): sha,
            ("status", "--porcelain", "--untracked-files=all"): "?? src/fd_gnn_litho.egg-info/PKG-INFO",
        }[args]

    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as output, \
            mock.patch.object(pack, "SPLIT_SIZES", _SYNTHETIC_SPLITS), \
            mock.patch.object(metadata, "_git", side_effect=fake_git):
        base = Path(tmp)
        root, manifests, _ = _synthetic_pilot(base)
        archive = base / "pilot.tar"
        pack.pack_pilot(root, archive, manifests)
        pack.extract_pilot(archive, base / "data", manifests)
        (base / "configs").mkdir()
        for name in ("exp0004_pilot_128.yaml", "exp0004_w5_resist_probe.yaml"):
            cfg = load_config(REPO_ROOT / "configs" / name)
            for split in _SYNTHETIC_SPLITS:
                cfg["data"][f"{split}_manifest"] = str(manifests / f"pilot_{split}.csv")
            (base / "configs" / name).write_text(json.dumps(cfg), encoding="utf-8")
        shell = mock.Mock()
        plan = base / "06_Experiments/EXP-0004/Plan.md"
        plan.parent.mkdir(parents=True)
        ns = {
            "sys": sys, "os": os, "json": json, "subprocess": shell, "Path": Path, "GIT_SHA": sha,
            "REPO_DIR": base, "DATA_ROOT": base / "data", "OUT_ROOT": base,
            "env_meta": {"git_sha": sha, "git_dirty": False, "pilot": pack.verify_local_pilot(base / "data", manifests)},
            "write_json": lambda path, data: path.write_text(json.dumps(data), encoding="utf-8"),
        }
        shell.run.return_value.returncode = 1
        with TestCase().assertRaisesRegex(RuntimeError, "Gate 0"):
            exec(gate0, ns)
        assert not ns["GATE0_PASSED"]
        shell.run.return_value.returncode = 0
        exec(gate0, ns)
        assert ns["GATE0_PASSED"] and shell.run.call_args.kwargs["env"]["METALSET_ROOT"] == str(ns["DATA_ROOT"])
        shell.run.side_effect = simulate
        with mock.patch.dict(sys.modules, {"yaml": SimpleNamespace(safe_load=json.loads)}), \
                mock.patch.object(pack, "MANIFEST_DIR", manifests):
            plan.write_text('---\n{"experiment_state":"draft"}\n---\n', encoding="utf-8")
            with TestCase().assertRaisesRegex(RuntimeError, "Phase C"):
                exec(gate1, ns)
            with TestCase().assertRaisesRegex(RuntimeError, "Gate 1"):
                exec(gate2, ns)
            assert not commands
            plan.write_text("---\n" + json.dumps({
                "id": "EXP-0004",
                "experiment_state": "preregistered", "approval_status": "approved",
                "approved_by": "fixture", "approval_ref": "fixture", "plan_frozen_at": "fixture",
            }) + "\n---\n", encoding="utf-8")
            exec(gate1, ns)
            exec(gate2, ns)
            yield ns, commands, plan, gate1, gate2, summary, output


def test_13_colab_gate_control_and_summary() -> None:
    """Simulate cells 4–7. No shell, Drive, network access or Phase C process is involved."""
    with _colab_fixture() as (ns, commands, _, gate1, gate2, summary, output):
        shell = ns["subprocess"]
        assert len(commands) == 20
        assert [a.model for a in commands[:10:2]] == ["b0", "b2", "c2_l0", "c2_g2", "direct_cnn"]
        assert [(a.model, a.resist_sigmoid_head) for a in commands[10::2]] == [
            ("b0", False), ("b0", True), ("c2_g2", False), ("c2_g2", True), ("direct_cnn", None),
        ]
        assert len({a.out_json for a in commands[1::2]}) == 10
        for tr, ev in zip(commands[::2], commands[1::2]):
            assert tr.model == ev.model and tr.config == ev.config and tr.data_root == ev.data_root
            assert tr.resist_sigmoid_head == ev.resist_sigmoid_head and ev.split == "test"
            assert ev.w3_sparse_diagnostic and Path(ev.checkpoint) == Path(tr.output_dir) / f"{tr.model}_best.pt"
            assert Path(ev.out_json) == Path(tr.output_dir) / f"{tr.model}_test_eval.json"
        exec(gate1, ns)
        exec(gate2, ns)
        assert len(commands) == 20  # All ten reports are resumable.
        exec(summary, ns)
        aggregate = json.loads((ns["OUT_ROOT"] / "exp0004_colab_summary.json").read_text(encoding="utf-8"))
        assert len(aggregate["gate1"]) == len(aggregate["gate2"]) == 5
        row = ns["comparison_row"](aggregate["gate2"][2])
        assert row["W3 Sparse Neg%"] == 12.5 and row["gM Shuffle Diff"] == 0.015
        assert ns["comparison_row"](aggregate["gate2"][-1])["W3 Sparse Neg%"] is None
        for column in ("MSE", "NMSE mean", "NMSE std", "NMSE median", "SSIM", "Shifted NMSE", "ShiftErr",
                       "PhaseErr", "W3 Sparse Neg%", "gM Shuffle Diff", "VRAM", "ms/img", "Params"):
            assert column in output.getvalue()
        exec(gate1.replace("INCLUDE_C2_G1 = False", "INCLUDE_C2_G1 = True"), ns)
        assert len(commands) == 22 and commands[-1].model == "c2_g1"
        ns["FORCE_RERUN"] = True
        exec(gate2, ns)
        assert len(commands) == 32
        # A failed repeat must invalidate the previous success flag and block a partial export.
        shell.run.side_effect = [None, None, RuntimeError("interrupted run")]
        with TestCase().assertRaisesRegex(RuntimeError, "interrupted run"):
            exec(gate2, ns)
        assert len(ns["gate2_reports"]) == 1 and not ns["GATE2_COMPLETE"]
        with TestCase().assertRaisesRegex(RuntimeError, "Both gates"):
            exec(summary, ns)


def test_14_frozen_text_hashes() -> None:
    """Only a reversible change of all line endings can preserve a frozen digest."""
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pack, "SPLIT_SIZES", _SYNTHETIC_SPLITS):
        base = Path(tmp)
        root, manifests, config = _synthetic_pilot(base)
        paths = {s: manifests / f"pilot_{s}.csv" for s in _SYNTHETIC_SPLITS}
        lf = {s: p.read_bytes().replace(b"\r\n", b"\n") for s, p in paths.items()}
        frozen = {s: hashlib.sha256(data).hexdigest() for s, data in lf.items()}
        audit = {"manifests": {p.name: {"sha256": frozen[s]} for s, p in paths.items()}}
        (manifests / "manifest_audit.json").write_text(json.dumps(audit), encoding="utf-8")
        config_lf = config.read_bytes() + b"\n\n"
        for eol in (b"\r\n", b"\n"):
            for split, path in paths.items():
                path.write_bytes(lf[split].replace(b"\n", eol))
            config.write_bytes(config_lf.replace(b"\n", eol))
            raw = {s: metadata.sha256_file(p) for s, p in paths.items()}
            assert (raw == frozen) == (eol == b"\n")
            assert metadata.manifest_hashes(paths) == frozen
            inputs = metadata.input_hashes(config, paths)
            assert inputs["config_raw_sha256"] == metadata.sha256_file(config)
            assert inputs["config_sha256"] == hashlib.sha256(config_lf).hexdigest()
            assert inputs["manifest_raw_sha256"] == raw and inputs["manifest_sha256"] == frozen
            report, _ = pack.read_pilot_manifests(manifests)
            assert report["manifest_sha256"] == {p.name: frozen[s] for s, p in paths.items()}
            assert report["manifest_raw_sha256"] == {p.name: raw[s] for s, p in paths.items()}
            archive = base / "pilot.tar"
            if eol == b"\r\n":
                packed = pack.pack_pilot(root, archive, manifests)
            else:
                # An archive made on Windows must verify on a Colab LF checkout.
                assert pack.extract_pilot(archive, base / "local", manifests) == packed
                assert pack.verify_local_pilot(base / "local", manifests)["payload_sha256"] == packed["payload_sha256"]

        original = lf["train"]
        changed = original.replace(b"family0", b"family9")
        assert sum(a != b for a, b in zip(original, changed)) == 1
        for invalid in (changed, changed.replace(b"\n", b"\r\n"), original[:-1],
                        original.replace(b"\n", b"\r\n", 1), original.replace(b"\n", b"\r", 1),
                        original.replace(b"\n", b"\r\r\n"), b"\xef\xbb\xbf" + original):
            paths["train"].write_bytes(invalid)
            with TestCase().assertRaisesRegex(ValueError, "SHA-256"):
                pack.read_pilot_manifests(manifests)
            with TestCase().assertRaisesRegex(ValueError, "SHA-256"):
                metadata.manifest_hashes(paths)


def test_15_colab_rejects_stale_artifacts() -> None:
    """Neither a resume nor an export can confer missing provenance on a stale report."""
    with _colab_fixture() as (ns, commands, plan, _, _, summary, _):
        report = ns["gate2_reports"][0]
        original = report.read_bytes()
        checkpoint = report.with_name("b0_best.pt")
        weights = checkpoint.read_bytes()
        training = report.with_name("b0_train_metrics.json")
        metrics = training.read_bytes()
        export = ns["OUT_ROOT"] / "exp0004_colab_summary.json"
        case = ns["gate2_cases"]()[0]

        def rejected(error=ValueError):
            with TestCase().assertRaises(error):
                ns["run_case"](*case)
            with TestCase().assertRaises(error):
                exec(summary, ns)
            assert not export.exists() and len(commands) == 20

        approved = plan.read_bytes()
        plan.write_bytes(approved.replace(b"preregistered", b"draft"))
        rejected(RuntimeError)
        plan.write_bytes(approved + b"changed")
        rejected()
        plan.write_bytes(approved)
        for status in (" M src/fd_gnn/train.py", " M src/fd_gnn_litho.egg-info/PKG-INFO",
                       "?? src/fd_gnn_litho.egg-info/other.py", None):
            with mock.patch.object(metadata, "_git", side_effect=lambda *a: ns["GIT_SHA"] if a[0] == "rev-parse" else status):
                rejected(RuntimeError)
        with mock.patch.object(metadata, "_git", return_value="b" * 40):
            rejected(RuntimeError)

        for key, wrong in {
            "git_sha": "b" * 40, "git_dirty": True, "experiment_id": "EXP-0001", "model": "c2_g2",
            "target_channel": "litho", "resist_sigmoid_head": True, "split": "val", "seed": 43,
            "config_sha256": "0" * 64, "effective_config_sha256": "0" * 64, "manifest_sha256": {},
            "payload_sha256": "1" * 64, "checkpoint_sha256": "2" * 64, "num_samples": 1,
            "metrics": {}, "w3_sparse_diagnostic": {},
        }.items():
            report.write_text(json.dumps({**json.loads(original), key: wrong}), encoding="utf-8")
            rejected()
        legacy = json.loads(original)
        del legacy["payload_sha256"]
        report.write_text(json.dumps(legacy), encoding="utf-8")
        rejected()
        report.write_bytes(original)
        checkpoint.unlink()
        rejected()
        checkpoint.write_bytes(weights + b"x")
        rejected()
        checkpoint.write_bytes(weights)
        training.write_text(json.dumps({**json.loads(metrics), "seed": 99}), encoding="utf-8")
        rejected()
        training.write_bytes(metrics)

        # Even updating both reported digests cannot make a swapped W5 checkpoint valid.
        checkpoint.write_bytes(ns["gate2_reports"][1].with_name("b0_best.pt").read_bytes())
        for path, data in ((training, metrics), (report, original)):
            path.write_text(json.dumps({**json.loads(data), "checkpoint_sha256": metadata.sha256_file(checkpoint)}),
                            encoding="utf-8")
        rejected()
        checkpoint.write_bytes(weights)
        report.write_bytes(original)
        training.write_bytes(metrics)
        png = ns["DATA_ROOT"] / "litho/cell0.png"
        body = png.read_bytes()
        png.write_bytes(body[:-1] + bytes([body[-1] ^ 1]))
        rejected()
        png.write_bytes(body)

        cases = ns["gate2_reports"]
        for bad in (cases[:-1], [cases[1], *cases[1:]], [ns["gate1_reports"][0], *cases[1:]]):
            ns["gate2_reports"] = bad
            with TestCase().assertRaisesRegex(ValueError, "matrix"):
                exec(summary, ns)
            assert not export.exists()
        ns["gate2_reports"] = cases
        assert ns["run_case"](*case) == report and len(commands) == 20
        exec(summary, ns)
        assert export.is_file()


def _run_all() -> int:
    tests: List[Tuple[str, Callable[[], None]]] = [
        ("Test 1: Shift Equivariance (C2 0*Delta/1*Delta & B2 W1 Violation)", test_1_shift_equivariance_c2_and_b2_violation),
        ("Test 2: Global-Phase & Polarity-Flip Invariance", test_2_global_phase_and_polarity_invariance),
        ("Test 3: Anti-Holonomy-Collapse Relative-Phase Sensitivity (Odd-Harmonic & Scrambled)", test_3_anti_holonomy_collapse_relative_phase_sensitivity),
        ("Test 4: Alt 4 SOCS-FFT Validity & Check M5 N=4 Counterexample", test_4_alt4_socs_fft_validity_and_check_m5_counterexample),
        ("Test 5: Guarded Edge Cases & Full Wirtinger Gradient Audit", test_5_guarded_edge_cases_and_wirtinger_gradients),
        ("Test 6: Real MetalSet 2-Sample Dry Run (litho + resist) & Config Audit", test_6_real_metalset_2sample_dry_run),
        ("Test 7: AMP/fp32 Protection & Symmetry", test_7_amp_fp32_symmetry),
        ("Test 8: Early Stopping Boundaries & Smoke Override", test_8_early_stopping_and_smoke),
        ("Test 9: Weights-only Checkpoint & Per-mask Evaluation", test_9_weights_only_and_evaluation),
        ("Test 10: Pilot Packaging & Extraction", test_10_pack_and_extract_pilot),
        ("Test 11: Pilot Corruption, Split & Path Checks", test_11_pilot_rejects_invalid_inputs),
        ("Test 12: Colab Notebook Format & Cell Structure", test_12_colab_notebook_structure),
        ("Test 13: Colab Gate Control, Resume & Summary", test_13_colab_gate_control_and_summary),
        ("Test 14: Frozen LF/CRLF Digests & Byte Tampering", test_14_frozen_text_hashes),
        ("Test 15: Colab Report, Checkpoint, Payload & Matrix Rejection", test_15_colab_rejects_stale_artifacts),
    ]
    passed = 0
    failed = 0
    skipped = 0
    for title, fn in tests:
        try:
            fn()
            print(f"[PASS] {title}")
            passed += 1
        except SkipTest as exc:
            print(f"[SKIP] {title} ({exc})")
            skipped += 1
        except Exception:
            print(f"[FAIL] {title}")
            traceback.print_exc()
            failed += 1

    # Print canonical 128x128 (k_cut=16, R=12) parameter counts & graph summary
    g128 = PupilFrequencyGraph(grid_size=128, k_cut=16)
    cfg128 = load_config(REPO_ROOT / "configs" / "exp0004_pilot_128.yaml")
    print("\n--- EXP-0004 Pilot (128x128, k_cut=16, R=12) Model Parameter Counts ---")
    for key in ("b0", "b2", "c2_l0", "c2_g1", "c2_g2", "direct_cnn"):
        mdl = build_model(key, g128, cfg128)
        print(f"  {key:12s}: {count_parameters(mdl):>9,d} trainable params")
    c2_128 = g128.compute_c2_diagnostics()
    print(
        f"  Graph (128, k_cut=16): N={c2_128['num_nodes']}, P={c2_128['num_pairs']}, "
        f"Q={c2_128['num_diff_nodes']}, min_q_mult={c2_128['min_q_multiplicity']}, "
        f"mean_deg={c2_128['mean_degree']:.2f}, C2_full={c2_128['C2_full']:.4f}, "
        f"C2_no_dc={c2_128['C2_no_dc']:.4f}"
    )

    print(f"\nSummary: {passed}/{len(tests)} tests passed, {failed} failed, {skipped} skipped.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_run_all())
