"""Evaluation, spectral attribution and symmetry diagnostics for METHOD-0003.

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
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .dataset import MetalSetDataset, build_ram_cache
from .fft_ops import SparsePairRenderer, mask_to_spectrum
from .graph_builder import PupilFrequencyGraph
from .metrics import (
    contour_iou_per_mask,
    cross_family_donors,
    diff_freq_error,
    difference_set_mask,
    edge_contour_error,
    global_phase_invariance_error,
    gm_collapse_metrics,
    mse,
    nmse,
    physical_validity_diagnostics,
    require_same_shape,
    shift_equivariance_error,
    spectral_mse_decomposition,
    ssim,
    validate_batch,
)
from .models import (
    DIRECT_CNN_ACTIVATIONS, MODEL_NAMES, RESIST_HEAD_TYPES, FDGNNModel, build_model, count_parameters,
    resolve_model_config, resolve_resist_head_type,
)
from .run_metadata import _check_fields, effective_config_hash, run_metadata, sha256_file
from .train import configured_manifests, effective_training_config, load_config, resolve_device


TEST_SHIFT_YX = (5, -7)


def _per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [metric(pred, target, per_sample=True) for metric in (mse, nmse, ssim)], dim=1
    )


def _summarize(samples: List[torch.Tensor]) -> Dict[str, float]:
    """Population dispersion over masks, including the last incomplete batch."""
    values = torch.cat(samples).cpu().double()
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite evaluation metric")
    summary = {}
    for column, name in enumerate(("mse", "nmse", "ssim")):
        v = values[:, column]
        summary[name] = v.mean().item()
        summary[f"{name}_std"] = v.std(unbiased=False).item()
    # For even N, torch.median returns only the lower of the two central values.
    summary["nmse_median"] = values[:, 1].quantile(0.5).item()
    return summary


def _sync_time(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.no_grad()
def _latency(model: torch.nn.Module, masks: torch.Tensor, use_amp: bool) -> float:
    """Median steady-state forward latency in ms/image, excluding I/O and diagnostics."""
    times = []
    with torch.amp.autocast(masks.device.type, enabled=use_amp):
        require_same_shape(model(masks), masks, "latency prediction/mask")
        for _ in range(3):
            t0 = _sync_time(masks.device)
            preds = model(masks)
            times.append((_sync_time(masks.device) - t0) * 1000.0 / len(masks))
            require_same_shape(preds, masks, "latency prediction/mask")
    return statistics.median(times)


def _sparse_renderer(graph: PupilFrequencyGraph, device: torch.device) -> SparsePairRenderer:
    return SparsePairRenderer(
        grid_size=graph.grid_size,
        pupil_coords_yx=graph.coords_yx,
        pair_k_idx=graph.pair_k_idx,
        pair_l_idx=graph.pair_l_idx,
        pad_factor=1,
        include_diagonal=True,
        ifft_norm="forward",
    ).to(device)


@torch.no_grad()
def run_w3_sparse_diagnostic(
    model: torch.nn.Module,
    graph: PupilFrequencyGraph,
    masks: torch.Tensor,
    sparse_renderer: Optional[SparsePairRenderer] = None,
) -> Dict[str, float]:
    """Compare Alt 4 SOCS-FFT vs SparsePairRenderer on identical predicted modes b(k; M)."""
    if not hasattr(model, "predict_modes"):
        return {"skipped": 1.0}

    A_active = graph.extract_active_spectrum(getattr(model, "mask_spectrum", mask_to_spectrum)(masks))
    b = model.predict_modes(masks)
    if b.shape[:2] != A_active.shape:
        raise ValueError("W3 modes/mask shape mismatch")
    I_socs = model.renderer(b, A_active)
    if sparse_renderer is None:
        sparse_renderer = _sparse_renderer(graph, masks.device)
    I_sparse_c = sparse_renderer(b, A_active)
    require_same_shape(I_socs, masks, "W3 SOCS/mask")
    require_same_shape(I_sparse_c, masks, "W3 sparse/mask")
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


class _DiagnosticSummary:
    """Stream per-mask extrema and means. Break worst-case ties by stem."""

    def __init__(self, primary: str, *, means: Tuple[str, ...] = (), minima: Tuple[str, ...] = ()):
        self.primary = primary
        self.means = means
        self.minima = minima
        self.values: Dict[str, float] = {}
        self.count = 0
        self.worst_stem = ""
        self.worst_value = 0.0

    def update(self, stem: str, row: Dict[str, float]) -> None:
        for key, value in row.items():
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {key} for {stem}")
            if key in self.means:
                self.values[key] = self.values.get(key, 0.0) + value
            else:
                reduce = min if key in self.minima else max
                self.values[key] = reduce(self.values.get(key, value), value)
        value = row[self.primary]
        worse = value < self.worst_value if self.primary in self.minima else value > self.worst_value
        if not self.count or worse or (value == self.worst_value and stem < self.worst_stem):
            self.worst_value, self.worst_stem = value, stem
        self.count += 1

    def result(self) -> Dict[str, Any]:
        return {
            **{k: v / self.count if k in self.means else v for k, v in self.values.items()},
            "num_samples": self.count, "worst_stem": self.worst_stem,
            "worst_metric": self.primary, "worst_value": self.worst_value,
        }


def _two_hop_reach(graph: PupilFrequencyGraph, device: torch.device) -> torch.Tensor:
    # Same R2 as compute_c2_diagnostics. Cache it once because that API
    # returns only a batch mean and rebuilds both dense graphs on every call.
    step = torch.eye(graph.num_nodes)
    step[graph.pair_k_idx, graph.pair_l_idx] = 1.0
    return ((step @ step) > 0).to(device=device, dtype=torch.float32)


def _c2_energy(graph: PupilFrequencyGraph, reach: torch.Tensor, mask: torch.Tensor) -> float:
    spectrum = mask_to_spectrum(mask)
    active = graph.extract_active_spectrum(spectrum)
    power = active.real.square() + active.imag.square()
    total = (spectrum.real.square() + spectrum.imag.square()).sum()
    return ((power * (power @ reach.T)).sum() / total.square().clamp_min(1e-24)).item()


def _donor_bank(model: FDGNNModel, ds: MetalSetDataset, device: torch.device):
    """One descriptor per recipient, in manifest order. Never retain full-set MP states."""
    stems = [r["stem"] for r in ds.records]
    families = [r.get("family_id") for r in ds.records]
    donors = cross_family_donors(stems, families)
    descriptors = []
    # A fixed per-mask shape makes the actual scores independent of loader batching.
    for mask, _, _ in ds:
        spectrum = model.mask_spectrum(mask.unsqueeze(0).to(device))
        if model.global_context == "g1":
            _, aux = model.predict_modes_from_spectrum(spectrum, return_aux=True)
            descriptors.append(aux["g_m"])
        else:
            descriptors.append(model.global_encoder(spectrum))
    g = torch.cat(descriptors)
    bank = {s: g[j:j + 1] for s, j in zip(stems, donors)}
    donor_stems = {s: stems[j] for s, j in zip(stems, donors)}
    return bank, donor_stems, gm_collapse_metrics(g)


def _shuffle_scores(
    predictions: torch.Tensor, shuffled: torch.Tensor, targets: torch.Tensor,
) -> torch.Tensor:
    require_same_shape(shuffled, predictions, "shuffled prediction")
    delta = (shuffled - predictions).flatten(1)
    relative = delta.norm(dim=1) / predictions.flatten(1).norm(dim=1).clamp_min(1e-12)
    return torch.stack([
        delta.abs().mean(1), delta.abs().amax(1), relative,
        (shuffled.double() - targets.double()).square().mean((-2, -1)),
        nmse(shuffled, targets, per_sample=True),
    ], dim=1)


def _family_shuffle_report(diffs: torch.Tensor, metrics: dict, donors: Dict[str, str]) -> dict:
    delta = diffs[:, 4].mean().item() - metrics["nmse"]
    return {
        "permutation": "whole split sorted by (family_id, stem), rotated by largest family size",
        "num_samples": len(diffs), "donor_by_stem": donors,
        "mean_abs_diff": diffs[:, 0].mean().item(), "max_abs_diff": diffs[:, 1].max().item(),
        "mean_rel_l2": diffs[:, 2].mean().item(),
        "unshuffled_mse": metrics["mse"], "shuffled_mse": diffs[:, 3].mean().item(),
        "unshuffled_nmse": metrics["nmse"], "shuffled_nmse": diffs[:, 4].mean().item(),
        "delta_nmse_on_shuffle": delta, "rel_nmse_degradation": delta / (metrics["nmse"] + 1e-12),
    }


@torch.no_grad()
def evaluate_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    data_cfg = cfg.get("data", {})
    graph_cfg = cfg.get("graph", {})
    model_cfg = dict(cfg.get("model", {}))

    if args.target_channel is not None:
        data_cfg["target_channel"] = args.target_channel

    device = resolve_device(args.device)
    use_amp = bool(getattr(args, "amp", False) and device.type == "cuda")
    manifests = configured_manifests(cfg_path, data_cfg)
    provenance = run_metadata(cfg_path, manifests, device)
    exp5 = cfg.get("experiment_id") == "EXP-0005"
    if exp5:
        from .exp0005 import require_dispatch

        case = require_dispatch(cfg_path, provenance)
        if (args.split != "test" or args.max_samples is not None or not args.checkpoint
                or use_amp or not args.w3_sparse_diagnostic or device.type != "cuda"
                or Path(args.checkpoint).name != f"{case.model}_best.pt"
                or Path(args.checkpoint).parent.name != case.context["variant"]):
            raise ValueError("EXP-0005 requires the full dispatched test set and best checkpoint")
    image_size = int(data_cfg.get("image_size", 128))
    resize_mode = str(data_cfg.get("resize_mode", "area"))
    target_channel = str(data_cfg.get("target_channel", "litho"))
    k_cut = int(graph_cfg.get("k_cut", 16))
    graph = PupilFrequencyGraph(grid_size=image_size, k_cut=k_cut)

    ckpt_data = None
    model_name = args.model
    checkpoint_sha256 = None
    if args.checkpoint is not None:
        checkpoint_sha256 = sha256_file(Path(args.checkpoint))
        ckpt_data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if exp5:
            _check_fields(ckpt_data, {"model_name": case.model, "model_cfg": case.model_cfg,
                                     "config": case.config}, "EXP-0005 checkpoint")
            _check_fields(ckpt_data.get("provenance"), case.provenance, "EXP-0005 checkpoint")
        if "model_name" in ckpt_data:
            if model_name is not None and model_name != ckpt_data["model_name"]:
                raise ValueError("--model conflicts with checkpoint model_name")
            model_name = str(ckpt_data["model_name"])
    if model_name is None:
        raise ValueError("Must specify --model or provide a --checkpoint containing 'model_name'.")

    activation = getattr(args, "direct_cnn_activation", None)
    head_type = getattr(args, "resist_head_type", None)
    if ckpt_data is not None:
        # A bare state_dict carries no activation. For packaged checkpoints
        # migrate the saved settings before merging any new YAML defaults.
        saved = ckpt_data.get("model_cfg", ckpt_data.get("config", {}).get("model", {}))
        if {"direct_cnn_activation", "resist_sigmoid_head", "resist_head_type"}.intersection(saved):
            saved = resolve_model_config(model_name, saved)
            if model_name == "direct_cnn":
                for requested in (activation, model_cfg.get("direct_cnn_activation")):
                    if requested is not None and requested != saved["direct_cnn_activation"]:
                        raise ValueError("direct_cnn_activation conflicts with checkpoint")
            else:
                saved_type = resolve_resist_head_type(saved.get("resist_head_type"), saved.get("resist_sigmoid_head"))
                if head_type is not None and head_type != saved_type:
                    raise ValueError("resist_head_type conflicts with checkpoint")
                if args.resist_sigmoid_head is not None and resolve_resist_head_type(None, args.resist_sigmoid_head) != saved_type:
                    raise ValueError("resist_sigmoid_head conflicts with checkpoint")
                # A legacy scalar head has the same state_dict keys as an anchored one.
                # Do not let a new YAML default silently reinterpret a saved calibration.
                model_cfg.pop("resist_head_type", None)
        model_cfg.update(saved)
    model_cfg = resolve_model_config(
        model_name, model_cfg, resist_sigmoid_head=args.resist_sigmoid_head, direct_cnn_activation=activation,
        resist_head_type=head_type,
    )
    model = build_model(model_name, graph, {"model": model_cfg}).to(device)
    if ckpt_data is not None:
        state = ckpt_data["model_state_dict"] if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data else ckpt_data
        model.load_state_dict(state)
    model.eval()
    if exp5:
        effective = effective_training_config(cfg, model_cfg, model_name=model_name)
        digest = effective_config_hash(effective)
        if case.context["effective_config_sha256"] != digest:
            raise ValueError("EXP-0005 evaluation config does not match the dispatched case")
        if ckpt_data.get("effective_config") != effective:
            raise ValueError("EXP-0005 training config conflicts with evaluation")
        provenance.update(experiment_id="EXP-0005", stage=cfg["stage"], effective_config_sha256=digest,
                          seed=cfg["train"]["seed"], rng_protocol=cfg["train"]["rng_protocol"])

    if args.split in manifests:
        ds = MetalSetDataset(
            manifest_csv=manifests[args.split],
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
            max_samples=args.max_samples,
        )

    cache = bool(cfg.get("train", {}).get("cache_resized_in_ram", False))
    if cache:
        build_ram_cache((ds,), 1024.0)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0 if cache else args.num_workers)

    eval_start = _sync_time(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    original = []
    shifted = []
    shuffle_diffs = []
    per_mask_metrics = []
    families = {r["stem"]: r.get("family_id") for r in getattr(ds, "records", ())}
    support = difference_set_mask(graph.coords_yx, graph.grid_size).to(device)
    spectral_parts = []
    has_context = isinstance(model, FDGNNModel) and model.global_encoder is not None
    upgraded = (exp5 or model_name in ("c2_g0", "c2_g2_film") or "resist_head_type" in model_cfg
                or getattr(args, "cross_family_shuffle", False))
    bank = None
    if upgraded and has_context:
        bank, donor_stems, collapse = _donor_bank(model, ds, device)
    latency_masks = []
    latency_count = 0
    latency_times = []
    radial = {}
    total_sobel = 0.0
    total_contour_mae = 0.0
    total_contour_err = 0.0
    total_spec_l2 = 0.0
    min_intensity = float("inf")
    neg_pixels = 0
    total_pixels = 0
    max_hermitian = 0.0
    n_samples = 0

    shift = _DiagnosticSummary("max_spatial_rel_l2", means=(
        "mean_spatial_rel_l2", "mean_spectral_rel_l2", "mean_mode_rel_l2",
    ))
    phase = _DiagnosticSummary("max_phase_rel_l2")
    energy = _DiagnosticSummary("C2_energy", means=("C2_energy",), minima=("C2_energy",))
    reach = _two_hop_reach(graph, device)
    sparse = None
    if args.w3_sparse_diagnostic and hasattr(model, "predict_modes"):
        sparse = _sparse_renderer(graph, device)
        w3 = _DiagnosticSummary(
            "sparse_neg_fraction",
            means=("socs_neg_fraction", "sparse_neg_fraction", "socs_vs_sparse_mse", "socs_vs_sparse_nmse"),
            minima=("socs_min_intensity", "sparse_min_intensity"),
        )

    for masks, targets, stems in loader:
        validate_batch(masks, targets, stems)
        masks = masks.to(device)
        targets = targets.to(device)
        bsz = masks.shape[0]
        if latency_count < 16:
            latency_masks.append(masks[: 16 - latency_count])
            latency_count += len(latency_masks[-1])
        legacy_shuffle = has_context and not upgraded and bsz >= 2
        t0 = _sync_time(device)
        with torch.amp.autocast(device.type, enabled=use_amp):
            if bank is not None:
                # Match the descriptor pass, even when the loader has a singleton tail.
                pairs = [model(mask, return_aux=True) for mask in masks.split(1)]
                preds = torch.cat([y for y, _ in pairs])
            elif legacy_shuffle:
                preds, aux = model(masks, return_aux=True)
            else:
                preds = model(masks)
        latency_times.append((_sync_time(device) - t0) * 1000.0 / bsz)
        require_same_shape(preds, masks, "evaluation prediction/mask")
        preds = preds.float()
        parts = spectral_mse_decomposition(preds, targets, support, per_sample=True)
        spectral_parts.append(parts)
        scores = _per_sample(preds, targets)
        if upgraded:
            scores = scores.double()
            scores[:, 0] = parts["mse"]
        original.append(scores)
        rows = torch.stack([parts["mse"], scores[:, 1], parts["dc_mse"], parts["ac_mse"],
                            contour_iou_per_mask(preds, targets)], dim=1).tolist()
        for stem, values in zip(stems, rows):
            per_mask_metrics.append({
                "stem": stem, "family_id": families.get(stem),
                **dict(zip(("mse", "nmse", "dc_mse", "ac_mse", "contour_iou"), values)),
            })
        if bank is not None:
            shuffled = torch.cat([
                model.render_with_shuffled_context(aux, bank[stem])
                for stem, (_, aux) in zip(stems, pairs)
            ])
            shuffle_diffs.append(_shuffle_scores(preds, shuffled, targets))
            del pairs
        elif legacy_shuffle:
            # Only the descriptor is permuted. No hooks or persistent changes to the model.
            shuffled = model.render_with_shuffled_context(aux)
            require_same_shape(shuffled, masks, "shuffled prediction/mask")
            delta = (shuffled - preds).flatten(1)
            rel = delta.norm(dim=1) / preds.flatten(1).norm(dim=1).clamp_min(1e-12)
            shuffle_diffs.append(torch.stack([delta.abs().mean(1), delta.abs().amax(1), rel], dim=1))
            del aux

        shifted_masks = torch.roll(masks, shifts=TEST_SHIFT_YX, dims=(-2, -1))
        shifted_targets = torch.roll(targets, shifts=TEST_SHIFT_YX, dims=(-2, -1))
        with torch.amp.autocast(device.type, enabled=use_amp):
            # Match the unshifted forward shape, including the last partial batch.
            shifted_preds = (torch.cat([model(x) for x in shifted_masks.split(1)])
                             if bank is not None else model(shifted_masks))
        require_same_shape(shifted_preds, shifted_masks, "shifted prediction/mask")
        shifted.append(_per_sample(shifted_preds.float(), shifted_targets))
        ec = edge_contour_error(preds, targets)
        total_sobel += ec["sobel_grad_l1"] * bsz
        total_contour_mae += ec["contour_mae"] * bsz
        total_contour_err += ec["contour_err"] * bsz
        df = diff_freq_error(preds, targets)
        total_spec_l2 += df["spectral_rel_l2"] * bsz
        for radius, value in df["radial_eq"].items():
            radial[radius] = radial.get(radius, 0.0) + value * bsz
        pv = physical_validity_diagnostics(preds)
        min_intensity = min(min_intensity, pv["min_intensity"])
        neg_pixels += int((preds < 0.0).sum().item())
        total_pixels += int(preds.numel())
        max_hermitian = max(max_hermitian, pv["hermitian_residual"])
        # A fixed one-mask diagnostic shape keeps even the tail independent
        # of loader batch size. Only the timing probe retains example images.
        for stem, mask in zip(stems, masks.split(1)):
            shift.update(stem, shift_equivariance_error(model, mask))
            phase.update(stem, global_phase_invariance_error(model, mask))
            energy.update(stem, {"C2_energy": _c2_energy(graph, reach, mask)})
            if sparse is not None:
                w3.update(stem, run_w3_sparse_diagnostic(model, graph, mask, sparse))
        n_samples += bsz

    if not n_samples:
        raise ValueError("Empty evaluation set")
    denom = n_samples
    timing_batch = torch.cat(latency_masks)
    latency_by_batch = {
        str(size): _latency(model, timing_batch[:size], use_amp)
        for size in (1, 16) if size <= len(timing_batch)
    }

    energies = {key: torch.cat([p[key] for p in spectral_parts]).mean().item()
                for key in ("mse", "dc_mse", "ac_mse", "in_band_mse", "out_of_band_mse")}
    spatial = energies.pop("mse")
    energies["dc_mse_fraction"] = energies["dc_mse"] / spatial if spatial else 0.0
    energies["parseval_error"] = torch.cat([p["parseval_error"] for p in spectral_parts]).max().item()
    if upgraded:
        # Reduce the same per-mask values used for the paired comparison.
        total_contour_err = denom - math.fsum(row["contour_iou"] for row in per_mask_metrics)
    result: Dict[str, Any] = {
        **provenance,
        "checkpoint_sha256": checkpoint_sha256,
        "model": model_name,
        "resist_head_type": getattr(model, "resist_head_type", "none"),
        "cache_resized_in_ram": cache,
        "resist_sigmoid_head": bool(model_cfg.get("resist_sigmoid_head", False)),
        "direct_cnn_activation": model_cfg.get("direct_cnn_activation"),
        "amp_enabled": use_amp,
        "evaluation_precision": "amp" if use_amp else "fp32",
        "split": args.split,
        "target_channel": target_channel,
        "image_size": image_size,
        "k_cut": k_cut,
        "num_parameters": count_parameters(model),
        "num_samples": n_samples,
        "per_mask_metrics": per_mask_metrics,
        "shifted_test_metrics": {
            "shift_yx": list(TEST_SHIFT_YX),
            "num_samples": sum(len(batch) for batch in shifted),
            **_summarize(shifted),
        },
        "metrics": {
            **_summarize(original),
            **energies,
            "sobel_grad_l1": total_sobel / denom,
            "contour_mae": total_contour_mae / denom,
            "contour_err": total_contour_err / denom,
            "contour_iou": 1.0 - total_contour_err / denom,
            "spectral_rel_l2": total_spec_l2 / denom,
            "radial_eq": {str(r): val / denom for r, val in radial.items()},
            "min_intensity": min_intensity,
            "neg_fraction": float(neg_pixels) / float(max(total_pixels, 1)),
            "max_hermitian_residual": max_hermitian,
            "latency_ms_per_img": latency_by_batch["1"] if exp5 else statistics.median(latency_times),
            "latency_ms_per_img_by_batch": latency_by_batch,
            "peak_vram_mb": (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if device.type == "cuda"
                else 0.0
            ),
        },
        "graph_diagnostics": {**graph.compute_c2_diagnostics(), **energy.result()},
        "shift_equivariance_diag": shift.result(),
        "global_phase_invariance_diag": phase.result(),
    }

    if bank is not None:
        result["cross_mask_gm_shuffle_diag"] = _family_shuffle_report(
            torch.cat(shuffle_diffs).cpu().double(), result["metrics"], donor_stems,
        )
        result["gm_collapse_diag"] = collapse
    elif shuffle_diffs:
        diffs = torch.cat(shuffle_diffs).cpu().double()
        result["cross_mask_gm_shuffle_diag"] = {
            "permutation": "roll(+1) within each batch",
            "num_samples": len(diffs),
            "num_batches": len(shuffle_diffs),
            "mean_abs_diff": diffs[:, 0].mean().item(),
            "max_abs_diff": diffs[:, 1].max().item(),
            "mean_rel_l2": diffs[:, 2].mean().item(),
        }

    if args.w3_sparse_diagnostic:
        result["w3_sparse_diagnostic"] = (
            w3.result() if sparse is not None else {"skipped": 1.0, "num_samples": 0, "worst_stem": None}
        )

    if upgraded:
        result.update(cache_build_sec=ds.cache_build_sec, cache_mb=ds.cache_bytes / 2**20,
                      total_wall_sec=_sync_time(device) - eval_start)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.out_json is not None:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Saved evaluation report to {out_path}")
    else:
        print(report)
    return result


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate METHOD-0003 models & physics diagnostics.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument(
        "--model",
        type=str,
        default=None,
        choices=MODEL_NAMES,
        help="Model key (optional if --checkpoint contains 'model_name').",
    )
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--amp", action="store_true", help="Enable CUDA AMP outside protected physics paths.")
    p.add_argument("--target-channel", type=str, default=None, choices=["litho", "resist", "printed"])
    p.add_argument("--direct-cnn-activation", choices=DIRECT_CNN_ACTIVATIONS, help="Spatial DirectCNN output activation.")
    p.add_argument("--resist-head-type", choices=RESIST_HEAD_TYPES)
    p.add_argument("--cross-family-shuffle", action="store_true", help="Also opt legacy models into whole-split attribution.")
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
