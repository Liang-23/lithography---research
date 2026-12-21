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
import copy
import hashlib
import json
import math
import statistics
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .audit_invariants import (
    AuditSpec, BASE, BANDS, EvidenceError, SHUFFLE_BASE, _checked, add_hex, audit_report, canonical_scores,
    input_digests, prefixed, shuffle_summary,
)
from .dataset import MetalSetDataset, build_ram_cache
from .fft_ops import SparsePairRenderer, mask_to_spectrum
from .graph_builder import PupilFrequencyGraph
from .metrics import (
    _ensure_bhw,
    _error_evidence,
    _require_finite,
    _spectral_mse_parts,
    contour_counts_per_mask,
    cross_family_donors,
    difference_set_mask,
    edge_contour_error,
    global_phase_invariance_error,
    per_mask_error_evidence,
    spectral_rel_l2,
    spectral_ring_evidence,
    physical_validity_diagnostics,
    require_same_shape,
    shift_equivariance_error,
    ssim,
    validate_batch,
)
from .models import (
    DIRECT_CNN_ACTIVATIONS, MODEL_NAMES, RESIST_HEAD_TYPES, FDGNNModel, build_model, count_parameters,
    resolve_exp0006_model_config, resolve_model_config, resolve_resist_head_type,
)
from .run_metadata import (
    colab_context,
    _check_fields, artifact_bytes, audit_evaluation, audit_training, effective_config_hash,
    expected_training_config, frozen_stems, load_verified_checkpoint, publish_evaluation, read_manifest,
    run_metadata, strict_json,
)
from .train import (
    _audit_inference, _single_prediction, configured_manifests, effective_training_config, load_config, resolve_device,
)


TEST_SHIFT_YX = (5, -7)


def _per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    evidence = per_mask_error_evidence(pred, target)
    return torch.stack([evidence["mse"], evidence["nmse"], ssim(pred, target, per_sample=True)], dim=1)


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
        warmup = model(masks)
        require_same_shape(warmup, masks, "latency prediction/mask")
        _require_finite(warmup, "latency warmup")
        for _ in range(3):
            t0 = _sync_time(masks.device)
            preds = model(masks)
            times.append((_sync_time(masks.device) - t0) * 1000.0 / len(masks))
            require_same_shape(preds, masks, "latency prediction/mask")
            _require_finite(preds, "latency prediction")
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
    if sparse_renderer is None:
        sparse_renderer = _sparse_renderer(graph, masks.device)
    return _socs_diagnostics(model, graph, masks, sparse_renderer)[1]


def _socs_diagnostics(model, graph, masks, sparse_renderer, aux=None):
    """Share one SOCS observation with W3 and reuse the actual recipient modes when available."""
    if aux is None:
        A_active = graph.extract_active_spectrum(getattr(model, "mask_spectrum", mask_to_spectrum)(masks))
        b = model.predict_modes(masks)
    else:
        A_active, b = aux["A_active"], aux["modes"]
    if b.shape[:2] != A_active.shape:
        raise ValueError("W3 modes/mask shape mismatch")
    I_socs = model.renderer(b, A_active)
    require_same_shape(I_socs, masks, "W3 SOCS/mask")
    socs = physical_validity_diagnostics(I_socs)
    if sparse_renderer is None:
        return socs, None
    I_sparse_c = sparse_renderer(b, A_active)
    require_same_shape(I_sparse_c, masks, "W3 sparse/mask")
    _require_finite(I_sparse_c, "W3 sparse")
    I_sparse_real = I_sparse_c.real
    errors = per_mask_error_evidence(I_sparse_real, I_socs)

    return socs, {
        "socs_min_intensity": socs["min_intensity"],
        "socs_neg_fraction": socs["neg_fraction"],
        "sparse_min_intensity": float(I_sparse_real.min().item()),
        "sparse_neg_fraction": float((I_sparse_real < 0.0).double().mean().item()),
        "sparse_imag_leakage": float(I_sparse_c.imag.abs().max().item()),
        "socs_vs_sparse_mse": errors["mse"].mean().item(),
        "socs_vs_sparse_nmse": errors["nmse"].mean().item(),
    }


class _DiagnosticSummary:
    """Stream per-mask extrema and means. Break worst-case ties by stem."""

    def __init__(self, primary: str, *, means: Tuple[str, ...] = (), minima: Tuple[str, ...] = ()):
        self.primary = primary
        self.means = means
        self.minima = minima
        self.values: Dict[str, float] = {}
        self.samples: Dict[str, List[float]] = {}
        self.count = 0
        self.worst_stem = ""
        self.worst_value = 0.0

    def update(self, stem: str, row: Dict[str, float]) -> None:
        for key, value in row.items():
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {key} for {stem}")
            if key in self.means:
                self.samples.setdefault(key, []).append(value)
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
            **self.values,
            **{k: math.fsum(v) / self.count for k, v in self.samples.items()},
            "num_samples": self.count, "worst_stem": self.worst_stem,
            "worst_metric": self.primary, "worst_value": self.worst_value,
        }


def _two_hop_reach(graph: PupilFrequencyGraph, device: torch.device) -> torch.Tensor:
    # Same R2 as compute_c2_diagnostics. Cache it once because that API
    # returns only a batch mean and rebuilds both dense graphs on every call.
    step = torch.eye(graph.num_nodes)
    step[graph.pair_k_idx, graph.pair_l_idx] = 1.0
    return ((step @ step) > 0).to(device=device, dtype=torch.float64)


def _c2_energy(graph: PupilFrequencyGraph, reach: torch.Tensor, mask: torch.Tensor) -> float:
    spectrum = mask_to_spectrum(mask.double())
    active = graph.extract_active_spectrum(spectrum)
    power = active.real.square() + active.imag.square()
    total = (spectrum.real.square() + spectrum.imag.square()).sum()
    num, den = (power * (power @ reach.T)).sum(), total.square().clamp_min(1e-24)
    _require_finite(torch.stack((num, den, num/den)), "C2 energy")
    return (num/den).item()


def tensor_sha256(tensor: torch.Tensor, role: str) -> str:
    """Hash the exact decoded 2-D input, with no device or native-endian dependence."""
    if tensor.ndim != 2 or tensor.is_complex() or not tensor.is_floating_point():
        raise ValueError("Expected a real, floating-point input image")
    _require_finite(tensor, role)
    x = tensor.detach().cpu()
    canonical = x.float().contiguous()
    if not torch.equal(canonical.to(x.dtype), x):
        raise ValueError("Input cannot be represented losslessly as FP32")
    data = canonical.numpy().astype("<f4", copy=False).tobytes()
    header = prefixed(b"fdgnn-tensor-v1") + prefixed(role.encode("utf-8")) + struct.pack("<II", *x.shape)
    return hashlib.sha256(header + prefixed(data)).hexdigest()


def _input(mask, target, stem, family_id, split, target_channel):
    require_same_shape(mask, target, "mask/target")
    if not all(isinstance(s, str) and s.strip() for s in (stem, family_id, split, target_channel)):
        raise ValueError("Missing sample identity")
    mask_hash = tensor_sha256(mask, "mask")
    target_hash = tensor_sha256(target, "target")
    t = target.detach().cpu().double().contiguous()
    lo, hi = t.min().item(), t.max().item()
    if not 0 <= lo <= hi <= 1:
        raise ValueError("Target outside [0,1]")
    return dict(stem=stem, family_id=family_id, split=split, target_channel=target_channel,
                height=t.size(0), width=t.size(1), mask_sha256=mask_hash, target_sha256=target_hash,
                target_energy_fp64=t.unsqueeze(0).square().sum((-2, -1)).item(), target_min=lo, target_max=hi)


def split_inputs(ds, keys, split, target_channel):
    """Decode independently in frozen order, before evaluating any model."""
    if tuple((r["stem"], r.get("family_id")) for r in ds.records) != keys or len(keys) != len(ds):
        raise ValueError("Dataset does not match frozen split")
    rows = []
    for index, (stem, family) in enumerate(keys):
        mask, target, actual = ds[index]
        if actual != stem:
            raise ValueError("Unexpected dataset order")
        rows.append(_input(mask, target, stem, family, split, target_channel))
    return tuple(rows)


def build_mask_evidence(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    *, stem: str, family_id: str, split: str, target_channel: str, support: torch.Tensor,
) -> dict:
    """Single prediction. The caller adds the actual shifted and model-dependent observations."""
    require_same_shape(pred, target, "prediction/target")
    require_same_shape(mask, target, "mask/target")
    if pred.ndim == 4 and pred.shape[:2] == (1, 1):
        pred, target, mask = pred[0], target[0], mask[0]
    if pred.ndim == 3 and len(pred) == 1:
        pred, target, mask = pred[0], target[0], mask[0]
    if pred.ndim != 2:
        raise ValueError("Expected one image")
    pred, target, mask = (x.detach().cpu().contiguous() for x in (pred, target, mask))
    support = support.cpu()
    identity = _input(mask, target, stem, family_id, split, target_channel)
    residual, errors = _error_evidence(pred, target, target_energy_fp64=identity["target_energy_fp64"])
    counts = contour_counts_per_mask(pred, target)
    parts = _spectral_mse_parts(residual, support, errors["mse"], per_sample=True)
    rings = {k: v[0].tolist() for k, v in spectral_ring_evidence(pred, target, support).items()}
    bins = [dict(radius=i, **{k: values[i] for k, values in rings.items()})
            for i in range(len(rings["count"]))]
    row = {**identity, **{k: v.item() for k, v in counts.items()},
           **{k: parts[k].item() for k in (*BANDS, "parseval_error")},
           **physical_validity_diagnostics(pred), "radial_bins": bins,
           "squared_error_sum_fp64": errors["squared_error_sum_fp64"].item(),
           "mse": errors["mse"].item(), "nmse": errors["nmse"].item(),
           "ssim": ssim(pred, target).item(), "spectral_rel_l2": spectral_rel_l2(pred, target),
           "sobel_grad_l1": edge_contour_error(pred, target)["sobel_grad_l1"]}
    add_hex(row, (*BASE[:2], *BANDS))
    return row


def _donor_bank(model: FDGNNModel, ds: MetalSetDataset, device: torch.device):
    stems = [r["stem"] for r in ds.records]
    families = [r.get("family_id") for r in ds.records]
    donors = cross_family_donors(stems, families)
    descriptors = {}
    for i, stem in enumerate(stems):
        mask, _, actual = ds[i]
        if actual != stem:
            raise ValueError("Unexpected donor order")
        spectrum = model.mask_spectrum(mask.unsqueeze(0).to(device))
        # G0 expands a shared parameter. Keep an independent snapshot for the
        # exact descriptor comparison and the real cross-family replay.
        descriptors[stem] = model.encode_context(spectrum).detach().clone()
        _require_finite(descriptors[stem], "descriptor")
    return descriptors, {s: stems[j] for s, j in zip(stems, donors)}


def _shuffle_scores(predictions, shuffled, targets, *, target_energy_fp64=None):
    require_same_shape(shuffled, predictions, "shuffled prediction")
    _, errors = _error_evidence(shuffled, targets, target_energy_fp64=target_energy_fp64)
    if predictions.is_complex():
        raise ValueError("Expected real predictions")
    _require_finite(predictions, "unshuffled prediction")
    pred = _ensure_bhw(predictions).double().flatten(1)
    delta = _ensure_bhw(shuffled).double().flatten(1) - pred
    # Independent norm and sum kernels can disagree even on CPU. Record the
    # very same squared sum used for the relative error replayed by the audit.
    delta_sq_sum = delta.square().sum(1)
    norm = pred.square().sum(1).sqrt()
    relative = delta_sq_sum.sqrt() / norm.clamp_min(1e-12)
    absolute = delta.abs()
    low, peak = torch.aminmax(absolute, dim=1)
    # Center on the minimum so a uniform image has mean == peak exactly.
    mean_abs = low + (absolute - low[:, None]).mean(1)
    values = torch.stack([mean_abs, peak, relative, errors["mse"], errors["nmse"],
                          delta_sq_sum, errors["squared_error_sum_fp64"], norm], dim=1)
    _require_finite(values, "shuffle observations")
    return values


def _record_shuffle(model, row, prediction, target, aux, bank, donor_stems):
    """Replay one real donor even for G0. A nonzero response must reach the audit."""
    stem = row["stem"]
    if len(prediction) != 1 or not torch.equal(aux["g_m"], bank[stem]):
        raise ValueError("Expected one recipient with its original descriptor")
    donor = donor_stems[stem]
    shuffled = model.render_with_shuffled_context(aux, bank[donor])
    diff = _shuffle_scores(prediction.cpu().contiguous(), shuffled.cpu().contiguous(),
                           target.cpu().contiguous(), target_energy_fp64=row["target_energy_fp64"])[0]
    fields = ("mean_abs_diff", "max_abs_diff", "mean_rel_l2", "shuffled_mse",
              "shuffled_nmse", *SHUFFLE_BASE, "prediction_norm_fp64")
    row.update(donor_stem=donor, gm_descriptor_fp64=bank[stem][0].double().tolist(),
               shuffle=dict(zip(fields, diff.tolist())))
    add_hex(row["shuffle"], SHUFFLE_BASE)


@torch.no_grad()
def closure_diagnostics(features, confidence):
    """Report phase-feature energy and coverage without masking the learned branch."""
    _require_finite(features, "closure features")
    _require_finite(confidence, "closure confidence")
    high = confidence >= 100 / 101
    real, imag = features.double().reshape(*confidence.shape[:2], -1).chunk(2, dim=-1)
    energy = real.square() + imag.square()
    _require_finite(energy, "closure energy")
    return dict(coverage=high.double().mean().item(), rejection=(~high).double().mean().item(),
                rms=energy.mean().sqrt().item(),
                high_rms=energy[high].mean().sqrt().item() if high.any() else None)


@torch.no_grad()
def gauge_band_diagnostics(active, input_grad, contraction, reference):
    """Stratify a paired probe in physical coordinates, outside the optimizer graph."""
    if (active.shape != input_grad.shape or contraction.shape != reference.shape
            or contraction.shape[:-1] != active.shape):
        raise ValueError("Expected aligned active nodes, gradients and physical contractions")
    amplitude = active.abs()
    _require_finite(amplitude, "node magnitude")
    _require_finite(input_grad, "input gradient")
    _require_finite(contraction, "contraction")
    _require_finite(reference, "reference contraction")
    bands = {"zero": amplitude == 0, "tiny": (amplitude > 0) & (amplitude <= 1e-8),
             "weak": (amplitude > 1e-8) & (amplitude <= 1e-6), "ordinary": amplitude > 1e-6}
    report = {}
    for name, mask in bands.items():
        target = reference[mask].to(torch.complex128)
        delta = contraction[mask].to(torch.complex128) - target
        error = delta.norm()
        norms = torch.stack((input_grad[mask].to(torch.complex128).norm(), error,
                             error / target.norm().clamp_min(1e-12)))
        _require_finite(norms, "gauge diagnostics")
        report[name] = dict(count=int(mask.sum()), input_grad_norm=float(norms[0]),
                            contraction_error=float(norms[1]), contraction_relative=float(norms[2]))
    return report


def _gauge_counterpart(model):
    """Independent diagnostic replica using the opposite transport and identical buffers."""
    other = copy.deepcopy(model)
    mode = "legacy" if model.complex_transport_mode == "smooth_gauge" else "smooth_gauge"
    other.complex_transport_mode = mode
    for layer in other.layers:
        layer.complex_transport_mode = mode
    return other.requires_grad_(False)


@torch.no_grad()
def _gauge_probe(model, counterpart, spectrum, target):
    """Measure MSE input VJP separately from timed inference and the training graph."""
    with torch.enable_grad():
        x = spectrum.detach().requires_grad_()
        pred, aux = model.forward_from_spectrum(x, return_aux=True)
        require_same_shape(pred, target, "transport probe")
        grad, = torch.autograd.grad((pred - target).square().mean(), x)
    _, other = counterpart.predict_modes_from_spectrum(spectrum, return_aux=True)
    return gauge_band_diagnostics(aux["A_active"], model._extract_active(grad), aux["u_k"], other["u_k"])


def _standalone_micro(cfg_path, cfg, args):
    """Bound the historical P0 CPU fixtures to local synthetic inputs, never pilot paths."""
    data = cfg.get("data", {})
    if ("stage" in cfg or args.device != "cpu" or data.get("image_size", 128) > 48
            or cfg.get("graph", {}).get("k_cut") != 3 or args.split != "test"):
        return False
    if not cfg_path.exists():
        return str(cfg_path) == args.data_root == "synthetic" and not args.checkpoint
    root = cfg_path.resolve().parent
    if (cfg_path.name != "synthetic.json" or Path(args.data_root).resolve() != root
            or not args.checkpoint or not args.out_json or args.model != "b0"
            or any(Path(p).resolve().parent != root for p in (args.checkpoint, args.out_json))):
        return False
    for split in ("train", "val", "test"):
        if Path(data.get(split + "_manifest", "")).resolve() != root / (split + ".csv"):
            return False
    rows = read_manifest(root / "test.csv")[0]
    if not 0 < len(rows) <= 8:
        return False
    for i, row in enumerate(rows):
        if row.get("stem") != f"test{i}":
            return False
        for j, name in enumerate(("mask", "litho", "resist")):
            path = root / f"test{i}_{j}.png"
            if row.get(name + "_relpath") != path.name or path.is_symlink():
                return False
    return True


@torch.no_grad()
def evaluate_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    context = colab_context()
    exp6 = cfg.get("experiment_id") == "EXP-0006"
    # Keep standalone, unversioned CPU micro-fixtures on the P0 report schema.
    micro = exp6 and not context and _standalone_micro(cfg_path, cfg, args)
    scheduled = (exp6 and not micro) or context.get("experiment_id") == "EXP-0006"
    case = None
    if scheduled:
        from .exp0006 import dispatch_args
        case = dispatch_args(cfg_path, context, args, "evaluate")
        cfg = case.config
    device = resolve_device(args.device, exp6=scheduled)
    with _audit_inference(device, enabled=scheduled):
        return _evaluate(args, cfg_path, cfg, device, case)


def _evaluate(args, cfg_path, cfg, device, case):
    scheduled = case is not None
    exp6 = cfg.get("experiment_id") == "EXP-0006"
    if scheduled:
        from .exp0006 import build_case_model
    data_cfg = cfg.get("data", {})
    graph_cfg = cfg.get("graph", {})
    model_cfg = dict(case.model_cfg if scheduled else cfg.get("model", {}))

    if args.target_channel is not None:
        data_cfg["target_channel"] = args.target_channel

    use_amp = bool(getattr(args, "amp", False) and device.type == "cuda")
    manifests = case.manifests if scheduled else configured_manifests(cfg_path, data_cfg)
    provenance = run_metadata(cfg_path, manifests, device)
    exp5 = cfg.get("experiment_id") == "EXP-0005"
    dispatched = exp5 or "variant" in provenance or (exp6 and (args.checkpoint is not None or "train" in cfg))
    training_hashes = None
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
    if dispatched:
        split = case.eval_split if scheduled else "test"
        if not args.checkpoint or not args.out_json or args.split != split or args.max_samples is not None or use_amp:
            raise EvidenceError("Formal evaluation requires the complete FP32 split and selected weights")
        checkpoint = Path(args.checkpoint)
        model_name = model_name or checkpoint.stem[:-5]
        if (checkpoint.name != f"{model_name}_best.pt"
                or Path(args.out_json) != checkpoint.with_name(f"{model_name}_{split}_eval.json")
                or ("variant" in provenance and checkpoint.parent.name !=
                    (case.run_id if scheduled else provenance["variant"]))):
            raise EvidenceError("Formal checkpoint or report path mismatch")
        resolved = resolve_model_config(
            model_name, model_cfg, resist_sigmoid_head=args.resist_sigmoid_head,
            direct_cnn_activation=getattr(args, "direct_cnn_activation", None),
            resist_head_type=getattr(args, "resist_head_type", None),
        )
        if exp6:
            resolved = resolve_exp0006_model_config(model_name, resolved)
        cache = None
        if cfg.get("experiment_id") == "EXP-0004":
            cache = strict_json(artifact_bytes(checkpoint.with_name(f"{model_name}_train_metrics.json")))[
                "cache_resized_in_ram"]
        expected = expected_training_config(cfg, resolved, model_name, cache=cache)
        if exp5:
            _check_fields(provenance, case.context, "dispatched evaluation")
            provenance["rng_protocol"] = cfg["train"]["rng_protocol"]
        if exp6:
            provenance.update(experiment_id="EXP-0006", seed=expected["train"]["seed"],
                              effective_config_sha256=effective_config_hash(expected))
        if scheduled:
            provenance.update(rng_protocol=cfg["train"]["rng_protocol"], resist_head_type=case.spec.head)
            _check_fields(provenance, case.provenance, "EXP-0006 evaluation")
        log, saved, training_hashes = audit_training(
            checkpoint.parent, model_name, provenance, cfg, resolved, expected,
            _checked(frozen_stems)(manifests, provenance))
        ckpt_data = saved["best"]
        checkpoint_sha256 = training_hashes[checkpoint.name]
        provenance.update(training_identity_sha256=log["training_identity_sha256"], checkpoint_epoch=log["best_epoch"],
                          training_cache_resized_in_ram=log["cache_resized_in_ram"])
    elif args.checkpoint is not None:
        ckpt_data, checkpoint_sha256 = load_verified_checkpoint(Path(args.checkpoint), expected_sha256=None)
    if ckpt_data is not None and "model_name" in ckpt_data:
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
    if exp6:
        model_cfg = resolve_exp0006_model_config(model_name, model_cfg)
    if dispatched and model_cfg != resolved:
        raise EvidenceError("Resolved model differs from dispatched checkpoint")
    model = (build_case_model(model_name, graph, model_cfg) if scheduled else
             build_model(model_name, graph, {"model": model_cfg})).to(device)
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

    experiment = cfg.get("experiment_id", "synthetic")
    if scheduled:
        keys = case.split_keys
    elif exp6:
        if args.split not in manifests:
            raise ValueError("Formal evaluation requires a frozen manifest")
        records = read_manifest(manifests[args.split])[0]
        keys = tuple((r["stem"], r["family_id"]) for r in records)
    elif exp5:
        keys = case.test_keys
    else:
        keys = tuple((r["stem"], r.get("family_id")) for r in ds.records)
    families = dict(keys)
    if len(keys) != len(families):
        raise ValueError("Duplicate stem")
    frozen = split_inputs(ds, keys, args.split, target_channel)
    cache = bool(cfg.get("train", {}).get("cache_resized_in_ram", False))
    if cache:
        build_ram_cache((ds,), 1024.0)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0 if cache else args.num_workers)

    eval_start = _sync_time(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows = []
    has_modes = hasattr(model, "predict_modes")
    has_context = isinstance(model, FDGNNModel) and model.global_encoder is not None
    upgraded = (exp5 or exp6 or model_name in ("c2_g0", "c2_g2_film") or "resist_head_type" in model_cfg
                or getattr(args, "cross_family_shuffle", False))
    # EXP-0004's historical within-batch diagnostic is display-only, never schema 2.
    legacy = has_context and not upgraded
    legacy_diffs = []
    spec = AuditSpec(experiment, args.split, target_channel, keys, graph.grid_size, has_modes,
                     has_context, getattr(model, "global_context", None) == "g0", frozen, k_cut,
                     bool(args.w3_sparse_diagnostic and has_modes))
    support = difference_set_mask(graph.coords_yx, graph.grid_size)
    if has_context and not legacy:
        bank, donor_stems = _donor_bank(model, ds, device)
    closure_rows, gauge_rows = {}, {}
    probe_sec = 0.
    counterpart = None
    if (exp6 and (scheduled or cfg.get("train", {}).get("stability_telemetry") is True)
            and model_name == "c2_g0" and model.use_equivariant_stream and model.hex_proj is None
            and model.film_policy.graph_film and model.film_policy.mode_film and model.film_policy.readout_film
            and model_cfg.get("resist_norm_type") == "groupnorm"):
        counterpart = _gauge_counterpart(model)
    latency_masks = []
    latency_count = 0
    latency_times = []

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
        t0 = _sync_time(device)
        with torch.amp.autocast(device.type, enabled=use_amp):
            if upgraded:
                outputs = [_single_prediction(model, x) for x in masks.split(1)]
                preds = torch.cat([y for y, _ in outputs])
            elif legacy and bsz >= 2:
                preds, aux = model(masks, return_aux=True)
            else:
                preds = model(masks)
        latency_times.append((_sync_time(device) - t0) * 1000.0 / bsz)
        require_same_shape(preds, masks, "evaluation prediction/mask")
        if legacy and bsz >= 2:
            shuffled = model.render_with_shuffled_context(aux)
            legacy_diffs.append(_shuffle_scores(preds, shuffled, targets)[:, :3])
        shifted_masks = torch.roll(masks, shifts=TEST_SHIFT_YX, dims=(-2, -1))
        shifted_targets = torch.roll(targets, shifts=TEST_SHIFT_YX, dims=(-2, -1))
        with torch.amp.autocast(device.type, enabled=use_amp):
            shifted_preds = (torch.cat([model(x) for x in shifted_masks.split(1)])
                             if upgraded else model(shifted_masks))
        require_same_shape(shifted_preds, shifted_masks, "shifted prediction/mask")
        for i, (stem, mask) in enumerate(zip(stems, masks.split(1))):
            row = build_mask_evidence(preds[i], targets[i], mask[0], stem=stem, family_id=families.get(stem),
                                      split=args.split, target_channel=target_channel, support=support)
            sp, st = shifted_preds[i].cpu(), shifted_targets[i].cpu()
            _, shifted = _error_evidence(sp, st, target_energy_fp64=row["target_energy_fp64"])
            shifted_sum = shifted["squared_error_sum_fp64"].item()
            row.update(shifted_squared_error_sum_fp64=shifted_sum, shifted_mse=shifted["mse"].item(),
                       shifted_nmse=shifted["nmse"].item(), shifted_ssim=ssim(sp, st).item())
            add_hex(row, (BASE[2],))
            aux = outputs[i][1] if upgraded and has_context else None
            if aux is not None:
                probe = scheduled and ("hex_confidence" in aux or counterpart is not None)
                if probe:
                    start_probe = _sync_time(device)
                if exp6 and "hex_confidence" in aux:
                    closure_rows[stem] = closure_diagnostics(aux["hex_features"], aux["hex_confidence"])
                if counterpart is not None:
                    gauge_rows[stem] = _gauge_probe(model, counterpart, aux["A_full"], targets[i:i+1])
                if probe:
                    probe_sec += _sync_time(device) - start_probe
                _record_shuffle(model, row, preds[i:i+1], targets[i:i+1], aux, bank, donor_stems)
            sd = shift_equivariance_error(model, mask, return_observations=True)
            pd = global_phase_invariance_error(model, mask, return_observations=True)
            row["shift_observations"] = sd.pop("shift_observations")[0]
            row["phase_observations"] = pd.pop("phase_observations")[0]
            row.update(shift_equivariance_diag=sd, global_phase_invariance_diag=pd,
                       C2_energy=_c2_energy(graph, reach, mask))
            shift.update(stem, sd)
            phase.update(stem, pd)
            energy.update(stem, {"C2_energy": row["C2_energy"]})
            if has_modes:
                row["socs"], comparison = _socs_diagnostics(model, graph, mask, sparse, aux)
                if comparison is not None:
                    row["w3_sparse_diagnostic"] = comparison
                    w3.update(stem, comparison)
            rows.append(row)

    if not rows:
        raise ValueError("Empty evaluation set")
    scores = canonical_scores(rows, spec)
    timing_batch = torch.cat(latency_masks)
    latency_by_batch = {
        str(size): _latency(model, timing_batch[:size], use_amp)
        for size in (1, 16) if size <= len(timing_batch)
    }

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
        "experiment_id": experiment,
        "metric_precision": "fp64",
        "phase_diagnostic_scope": "polarity_and_rotations" if has_modes else "polarity_only",
        "tensor_hash_protocol": "fdgnn-tensor-v1",
        "num_samples": len(rows),
        "per_mask_metrics": rows,
        **input_digests(rows),
        "shifted_test_metrics": scores["shifted_test_metrics"],
        "metrics": {
            **scores["metrics"],
            "latency_ms_per_img": latency_by_batch["1"] if exp5 or exp6 else statistics.median(latency_times),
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

    if closure_rows:
        result["hex_closure_diagnostics"] = closure_rows
    if gauge_rows:
        result["transport_diagnostics"] = gauge_rows
    if not dispatched and args.checkpoint is not None:
        result["audit_status"] = "legacy_unverified"
    if not legacy:
        result["evidence_schema_version"] = 2
        result["cross_mask_gm_shuffle_diag"], result["gm_collapse_diag"] = shuffle_summary(rows, spec)
    elif legacy_diffs:
        diffs = torch.cat(legacy_diffs).cpu()
        result["cross_mask_gm_shuffle_diag"] = {
            "permutation": "roll(+1) within each batch",
            "num_samples": len(diffs), "num_batches": len(legacy_diffs),
            "mean_abs_diff": diffs[:, 0].mean().item(), "max_abs_diff": diffs[:, 1].max().item(),
            "mean_rel_l2": diffs[:, 2].mean().item(),
        }

    if args.w3_sparse_diagnostic:
        result["w3_sparse_diagnostic"] = (
            w3.result() if sparse is not None else {"skipped": 1.0, "num_samples": 0, "worst_stem": None}
        )

    if upgraded:
        result.update(cache_build_sec=ds.cache_build_sec, cache_mb=ds.cache_bytes / 2**20,
                      total_wall_sec=_sync_time(device) - eval_start)
    if not legacy:
        if exp5:
            result["data_root"] = str(Path(args.data_root).resolve())
        audit_report(result, spec)
    if scheduled:
        result["shifted_metrics"] = result.pop("shifted_test_metrics")
        result["g5_probe_sec"] = probe_sec
        result["evaluation_images_per_sec"] = len(rows) / result["total_wall_sec"]
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.out_json is not None:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if training_hashes is None:
            out_path.write_text(report, encoding="utf-8")
        else:
            hashes = publish_evaluation(out_path, result, training_hashes)
            if audit_evaluation(out_path, result, training_hashes) != hashes:
                raise EvidenceError("Artifacts changed during publication")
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
