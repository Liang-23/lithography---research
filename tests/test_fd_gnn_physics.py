"""Gate 0 Physics, Symmetry, Anti-Holonomy-Collapse, Check M5 & Dry-Run Test Suite.

Runnable both with pytest (`pytest tests/test_fd_gnn_physics.py`) and standalone
(`python tests/test_fd_gnn_physics.py`) without requiring pytest to be installed.
"""

from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path
from typing import Callable, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fd_gnn.dataset import MetalSetDataset
from fd_gnn.fft_ops import (
    SOCSFFTRenderer,
    SparsePairRenderer,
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

    data_root = Path(r"D:\project\lithobench-main\work\lithodata.tar\lithodata\MetalSet")
    if not data_root.is_dir():
        print(f"  [SKIP] MetalSet directory not found at {data_root}; skipping real-PNG dry run.")
        return

    manifest_csv = REPO_ROOT / "06_Experiments" / "EXP-0004" / "manifests" / "pilot_train.csv"
    if manifest_csv.is_file():
        ds_litho = MetalSetDataset(manifest_csv, data_root, target_channel="litho", image_size=128, max_samples=2)
        ds_resist = MetalSetDataset(manifest_csv, data_root, target_channel="resist", image_size=128, max_samples=2)
        source_used = str(manifest_csv.relative_to(REPO_ROOT))
    else:
        ds_litho = MetalSetDataset.from_directory(data_root, target_channel="litho", image_size=128, max_samples=2)
        ds_resist = MetalSetDataset.from_directory(data_root, target_channel="resist", image_size=128, max_samples=2)
        source_used = "direct_directory_fallback"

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


def _run_all() -> int:
    tests: List[Tuple[str, Callable[[], None]]] = [
        ("Test 1: Shift Equivariance (C2 0*Delta/1*Delta & B2 W1 Violation)", test_1_shift_equivariance_c2_and_b2_violation),
        ("Test 2: Global-Phase & Polarity-Flip Invariance", test_2_global_phase_and_polarity_invariance),
        ("Test 3: Anti-Holonomy-Collapse Relative-Phase Sensitivity (Odd-Harmonic & Scrambled)", test_3_anti_holonomy_collapse_relative_phase_sensitivity),
        ("Test 4: Alt 4 SOCS-FFT Validity & Check M5 N=4 Counterexample", test_4_alt4_socs_fft_validity_and_check_m5_counterexample),
        ("Test 5: Guarded Edge Cases & Full Wirtinger Gradient Audit", test_5_guarded_edge_cases_and_wirtinger_gradients),
        ("Test 6: Real MetalSet 2-Sample Dry Run (litho + resist) & Config Audit", test_6_real_metalset_2sample_dry_run),
    ]
    passed = 0
    failed = 0
    for title, fn in tests:
        try:
            fn()
            print(f"[PASS] {title}")
            passed += 1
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

    print(f"\nSummary: {passed}/{len(tests)} tests passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_run_all())
