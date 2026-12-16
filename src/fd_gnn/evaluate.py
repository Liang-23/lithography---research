"""Evaluation & W3/Symmetry Diagnostic CLI for METHOD-0003 / EXP-0004.

Usage example:
    python -m fd_gnn.evaluate \\
        --config configs/exp0004_pilot_128.yaml \\
        --data-root /path/to/MetalSet \\
        --model c2_g2 \\
        --checkpoint output/exp0004_runs/c2_g2_best.pt \\
        --split test \\
        --w3-sparse-diagnostic
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from .dataset import MetalSetDataset
from .fft_ops import SparsePairRenderer, mask_to_spectrum
from .graph_builder import PupilFrequencyGraph
from .metrics import (
    diff_freq_error,
    edge_contour_error,
    global_phase_invariance_error,
    mse,
    nmse,
    physical_validity_diagnostics,
    shift_equivariance_error,
    ssim,
)
from .models import build_model, count_parameters
from .train import load_config, resolve_device, resolve_manifest_path


@torch.no_grad()
def run_w3_sparse_diagnostic(
    model: torch.nn.Module,
    graph: PupilFrequencyGraph,
    masks: torch.Tensor,
) -> Dict[str, float]:
    """Compare Alt 4 SOCS-FFT vs SparsePairRenderer on identical predicted modes b(k; M)."""
    if not hasattr(model, "predict_modes"):
        return {"skipped": 1.0}

    dev = masks.device
    A_full = mask_to_spectrum(masks)
    A_active = graph.extract_active_spectrum(A_full)
    b = model.predict_modes(masks)

    I_socs = model.renderer(b, A_active)  # (B, H, W) real >= 0
    sparse_renderer = SparsePairRenderer(
        grid_size=graph.grid_size,
        pupil_coords_yx=graph.coords_yx,
        pair_k_idx=graph.pair_k_idx,
        pair_l_idx=graph.pair_l_idx,
        pad_factor=1,
        include_diagonal=True,
        ifft_norm="forward",
    ).to(dev)
    I_sparse_c = sparse_renderer(b, A_active)
    I_sparse_real = I_sparse_c.real

    return {
        "socs_min_intensity": float(I_socs.min().item()),
        "socs_neg_fraction": float((I_socs < 0.0).float().mean().item()),
        "sparse_min_intensity": float(I_sparse_real.min().item()),
        "sparse_neg_fraction": float((I_sparse_real < 0.0).float().mean().item()),
        "sparse_imag_leakage": float(I_sparse_c.imag.abs().max().item()),
        "socs_vs_sparse_mse": float(mse(I_sparse_real, I_socs).item()),
        "socs_vs_sparse_nmse": float(nmse(I_sparse_real, I_socs).item()),
    }


def evaluate_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    data_cfg = cfg.get("data", {})
    graph_cfg = cfg.get("graph", {})
    model_cfg = dict(cfg.get("model", {}))

    if args.resist_sigmoid_head is not None:
        model_cfg["resist_sigmoid_head"] = bool(args.resist_sigmoid_head)
    if args.target_channel is not None:
        data_cfg["target_channel"] = args.target_channel

    device = resolve_device(args.device)
    image_size = int(data_cfg.get("image_size", 128))
    resize_mode = str(data_cfg.get("resize_mode", "area"))
    target_channel = str(data_cfg.get("target_channel", "litho"))
    k_cut = int(graph_cfg.get("k_cut", 16))
    graph = PupilFrequencyGraph(grid_size=image_size, k_cut=k_cut)

    ckpt_data = None
    model_name = args.model
    if args.checkpoint is not None:
        try:
            ckpt_data = torch.load(args.checkpoint, map_location=device, weights_only=True)
        except TypeError:
            ckpt_data = torch.load(args.checkpoint, map_location=device)
        if model_name is None and isinstance(ckpt_data, dict) and "model_name" in ckpt_data:
            model_name = str(ckpt_data["model_name"])
        if isinstance(ckpt_data, dict) and "model_cfg" in ckpt_data and args.resist_sigmoid_head is None:
            model_cfg.update(ckpt_data["model_cfg"])
    if model_name is None:
        raise ValueError("Must specify --model or provide a --checkpoint containing 'model_name'.")

    model = build_model(model_name, graph, {"model": model_cfg}).to(device)
    if ckpt_data is not None:
        state = ckpt_data["model_state_dict"] if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data else ckpt_data
        model.load_state_dict(state)
    model.eval()

    split_key = f"{args.split}_manifest"
    manifest_rel = str(data_cfg.get(split_key, ""))
    manifest_path = resolve_manifest_path(cfg_path, manifest_rel) if manifest_rel else Path("__missing__")
    if manifest_path.is_file():
        ds = MetalSetDataset(
            manifest_csv=manifest_path,
            data_root=args.data_root,
            target_channel=target_channel,
            image_size=image_size,
            resize_mode=resize_mode,
            random_shift=False,
            max_samples=args.max_samples,
        )
    else:
        ds = MetalSetDataset.from_directory(
            data_root=args.data_root,
            target_channel=target_channel,
            image_size=image_size,
            resize_mode=resize_mode,
            random_shift=False,
            max_samples=args.max_samples or 4,
        )

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_mse = 0.0
    total_nmse = 0.0
    total_ssim = 0.0
    total_sobel = 0.0
    total_contour_mae = 0.0
    total_contour_err = 0.0
    total_spec_l2 = 0.0
    min_intensity = float("inf")
    neg_pixels = 0
    total_pixels = 0
    max_hermitian = 0.0
    n_samples = 0

    first_batch_masks = None
    t0 = time.perf_counter()
    with torch.no_grad():
        for masks, targets, _ in loader:
            masks = masks.to(device)
            targets = targets.to(device)
            if first_batch_masks is None:
                first_batch_masks = masks[: min(4, masks.shape[0])].clone()
            preds = model(masks)
            bsz = masks.shape[0]
            total_mse += float(mse(preds, targets).item()) * bsz
            total_nmse += float(nmse(preds, targets).item()) * bsz
            total_ssim += float(ssim(preds, targets).item()) * bsz
            ec = edge_contour_error(preds, targets)
            total_sobel += ec["sobel_grad_l1"] * bsz
            total_contour_mae += ec["contour_mae"] * bsz
            total_contour_err += ec["contour_err"] * bsz
            df = diff_freq_error(preds, targets)
            total_spec_l2 += df["spectral_rel_l2"] * bsz
            pv = physical_validity_diagnostics(preds)
            min_intensity = min(min_intensity, pv["min_intensity"])
            neg_pixels += int((preds < 0.0).sum().item())
            total_pixels += int(preds.numel())
            max_hermitian = max(max_hermitian, pv["hermitian_residual"])
            n_samples += bsz

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    denom = max(n_samples, 1)

    assert first_batch_masks is not None
    shift_diag = shift_equivariance_error(model, first_batch_masks)
    phase_diag = global_phase_invariance_error(model, first_batch_masks)
    A_first = mask_to_spectrum(first_batch_masks)
    c2_diag = graph.compute_c2_diagnostics(
        A_active=graph.extract_active_spectrum(A_first), A_full=A_first
    )

    result: Dict[str, Any] = {
        "model": model_name,
        "split": args.split,
        "target_channel": target_channel,
        "image_size": image_size,
        "k_cut": k_cut,
        "num_parameters": count_parameters(model),
        "num_samples": n_samples,
        "metrics": {
            "mse": total_mse / denom,
            "nmse": total_nmse / denom,
            "ssim": total_ssim / denom,
            "sobel_grad_l1": total_sobel / denom,
            "contour_mae": total_contour_mae / denom,
            "contour_err": total_contour_err / denom,
            "spectral_rel_l2": total_spec_l2 / denom,
            "min_intensity": min_intensity,
            "neg_fraction": float(neg_pixels) / float(max(total_pixels, 1)),
            "max_hermitian_residual": max_hermitian,
            "latency_ms_per_img": elapsed_ms / denom,
            "peak_vram_mb": (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if device.type == "cuda"
                else 0.0
            ),
        },
        "graph_diagnostics": c2_diag,
        "shift_equivariance_diag": shift_diag,
        "global_phase_invariance_diag": phase_diag,
    }

    if args.w3_sparse_diagnostic:
        result["w3_sparse_diagnostic"] = run_w3_sparse_diagnostic(model, graph, first_batch_masks)

    if args.out_json is not None:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved evaluation report to {out_path}")
    else:
        print(json.dumps(result, indent=2))
    return result


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate METHOD-0003 / EXP-0004 models & physics diagnostics.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["b0", "b2", "c2_l0", "c2_g1", "c2_g2", "direct_cnn"],
        help="Model key (optional if --checkpoint contains 'model_name').",
    )
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--target-channel", type=str, default=None, choices=["litho", "resist", "printed"])
    p.add_argument("--resist-sigmoid-head", dest="resist_sigmoid_head", action="store_true", default=None)
    p.add_argument("--no-resist-sigmoid-head", dest="resist_sigmoid_head", action="store_false")
    p.add_argument("--w3-sparse-diagnostic", action="store_true")
    p.add_argument("--out-json", type=str, default=None)
    return p


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    evaluate_from_args(args)


if __name__ == "__main__":
    main()
