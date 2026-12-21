"""Training CLI for the METHOD-0003 ablation suites.

Usage example:
    python -m fd_gnn.train \\
        --config configs/exp0004_pilot_128.yaml \\
        --data-root /path/to/MetalSet \\
        --model c2_g2

Features:
- Portable across Windows RTX 4060, Google Colab GPU, and Linux GPU servers.
- Zero hardcoded paths; PyYAML with clean built-in fallback if PyYAML is absent.
- Automatic CUDA/CPU selection, fp32-safe complex ops under optional CUDA AMP.
- Logs epoch MSE/NMSE/SSIM/Sobel-contour, peak VRAM, latency (ms/img), C2 graph
  diagnostics, symmetry verification, and saves JSON metrics + best/last checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from .audit_invariants import (
    BASE, EvidenceError, add_hex, epoch_scores, require_epoch_coverage, selection_key,
)
from .dataset import MetalSetDataset, build_ram_cache
from .fft_ops import mask_to_spectrum
from .graph_builder import PupilFrequencyGraph
from .metrics import (
    edge_contour_error,
    global_phase_invariance_error,
    mse,
    per_mask_error_evidence,
    physical_validity_diagnostics,
    require_same_shape,
    shift_equivariance_error,
    spectral_rel_l2,
    ssim,
    validate_batch,
)
from .models import (
    DIRECT_CNN_ACTIVATIONS, MODEL_NAMES, RESIST_HEAD_TYPES, FDGNNModel, ResistSigmoidHead,
    build_model, count_parameters, resolve_exp0006_model_config, resolve_model_config, resolve_resist_head_type,
)
from .run_metadata import (
    colab_context,
    effective_config_hash, load_verified_checkpoint, publish_checkpoint, run_metadata, sha256_file,
    artifact_path, audit_training, frozen_stems, publish_training_index, start_ledger, training_identity, write_artifact,
)


class StabilityRecorder:
    """Opt-in EXP-0006 telemetry. The sink receives only JSON-safe scalar records."""

    def __init__(self, model=None, emit=None):
        self.model = model
        self.events = []
        self.emit = self.events.append if emit is None else emit
        self.last_valid = self.failure = self.location = None
        self.aggregate = {}
        self.previous = None
        self.peaks = dict(epoch_11=None, window=None, overall=None)
        self.epoch = 0

    def begin_step(self, epoch, batch_index, stems):
        if self.failure or self.location is not None:
            raise RuntimeError("Recorder failed or step still open")
        if self.epoch != epoch and self.aggregate:
            raise RuntimeError("Finish the current telemetry epoch first")
        self.epoch = epoch
        self.location = dict(epoch=epoch, batch=batch_index, stems=list(stems))
        self.values = {}
        if self.model is not None and hasattr(self.model, "observer"):
            self.model.observer = self.observe

    def _detach(self):
        if self.model is not None and getattr(self.model, "observer", None) == self.observe:
            self.model.observer = None

    def fail(self, field):
        if self.failure is None:
            self._detach()
            self.failure = dict(kind="failure", field=field, location=self.location or dict(epoch=self.epoch),
                                last_valid=self.last_valid)
            self.emit(self.failure)
        raise FloatingPointError(f"Non-finite stability observation: {self.failure}")

    def _finite(self, name, value):
        if not math.isfinite(value):
            self.fail(name)
        return value

    @torch.no_grad()
    def observe(self, name, tensor):
        if self.location is None:
            raise RuntimeError("Call begin_step before observing")
        if torch.is_tensor(tensor):
            x = tensor.detach()
            value = x.abs().amax().item() if x.numel() else 0.0
        else:
            value = float(tensor)
        self.values[name] = self._finite(name, value)

    @torch.no_grad()
    def observe_gradients(self, model, phase):
        groups = {}
        for name, p in model.named_parameters():
            if p.grad is not None:
                module = ".".join(name.split(".")[:2]) if name.startswith("layers.") else name.split(".")[0]
                groups.setdefault(module, []).append(p.grad.detach().norm())
        norms = []
        for module, tensors in groups.items():
            norm = torch.stack(tensors).norm()
            self.observe(f"grad.{phase}.{module}", norm)
            norms.append(norm)
        self.observe(f"grad.{phase}.global", torch.stack(norms).norm() if norms else 0.)

    def end_step(self):
        self._detach()
        if self.failure or self.location is None:
            raise RuntimeError("No valid step to finish")
        for name, value in self.values.items():
            stat = self.aggregate.setdefault(name, dict(count=0, mean=0., max=-math.inf))
            stat["count"] += 1
            stat["mean"] += (value - stat["mean"]) / stat["count"]
            if value > stat["max"]:
                stat.update(max=value, batch=self.location["batch"], stems=self.location["stems"])
        self.last_valid = dict(**self.location, values=self.values)
        if 8 <= self.epoch <= 15:
            self.emit(dict(kind="batch", **self.last_valid))
        self.location = None

    def end_epoch(self, val_nmse=None):
        if self.failure or self.location is not None:
            raise RuntimeError("Cannot finish a failed or active step")
        row = dict(kind="epoch", epoch=self.epoch, metrics=self.aggregate)
        if val_nmse is not None:
            value = self._finite("val_nmse", float(val_nmse))
            row.update(val_nmse=value)
            if self.previous is not None and self.previous[0] == self.epoch - 1:
                ratio = self._finite("Q_e", value / max(self.previous[1], 1e-12))
                row.update(Q_e=ratio, spike=ratio >= 10, severe=ratio >= 80)
                for key, relevant in (("epoch_11", self.epoch == 11), ("window", 8 <= self.epoch <= 15),
                                      ("overall", True)):
                    if relevant and (self.peaks[key] is None or self.peaks[key]["Q_e"] < ratio):
                        self.peaks[key] = dict(epoch=self.epoch, Q_e=ratio)
            self.previous = self.epoch, value
        self.emit(row)
        self.aggregate = {}
        return row

    def close(self):
        self._detach()
        return dict(peaks=self.peaks, failure=self.failure)


def _parse_scalar(raw: str) -> Any:
    """Parse a scalar YAML value without external dependencies."""
    s = raw.strip()
    if s == "" or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(tok) for tok in inner.split(",")]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:i]
    return line


def _fallback_yaml_load(text: str) -> Dict[str, Any]:
    """Minimal indentation-based YAML subset loader (used only when PyYAML is absent)."""
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)

    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(-1, root)]
    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        content = cleaned.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            val_str = content[2:].strip()
            if not isinstance(parent, list):
                raise ValueError(f"YAML list item without list container at line {idx + 1}")
            parent.append(_parse_scalar(val_str))
            continue

        if ":" not in content:
            raise ValueError(f"Unsupported YAML syntax at line {idx + 1}: {raw_line!r}")
        key, val_part = content.split(":", 1)
        key = key.strip()
        val_str = val_part.strip()

        if val_str == "":
            # Peek ahead to determine whether nested container is a list or dict
            next_is_list = False
            for nxt in lines[idx + 1 :]:
                nc = _strip_yaml_comment(nxt).strip()
                if nc:
                    next_is_list = nc.startswith("- ")
                    break
            container: Any = [] if next_is_list else {}
            parent[key] = container
            stack.append((indent, container))
        else:
            parent[key] = _parse_scalar(val_str)
    return root


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load YAML or JSON config using PyYAML if available, else built-in fallback."""
    cfg_path = Path(path)
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        return _fallback_yaml_load(text)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str, *, exp6: bool = False) -> torch.device:
    if device_arg == "auto":
        device_arg = "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg.startswith("cuda"):
        if exp6:
            # cuBLAS reads this when creating its first handle, before the first
            # validation pass. Respect an explicitly configured workspace.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # Disabling autocast alone does not prevent TF32 in the G2 convolutions.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    return torch.device(device_arg)


@contextmanager
def _audit_inference(device, *, enabled):
    """Replay CUDA index_add and convolutions consistently, including on donor swaps."""
    if not enabled or device.type != "cuda":
        yield
        return
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=False,
                                        deterministic=True, allow_tf32=False):
            yield
    finally:
        torch.set_deterministic_debug_mode(previous)


def _single_prediction(model, mask):
    """Use identical forward shapes and auxiliary outputs for selection and replay."""
    if len(mask) != 1:
        raise ValueError("Expected one evaluation mask")
    if isinstance(model, FDGNNModel) and model.global_encoder is not None:
        return model(mask, return_aux=True)
    return model(mask), None


def resolve_manifest_path(cfg_path: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute() or p.exists():
        return p
    # Resolve relative to repository root (parent of configs/) or cwd
    candidate = cfg_path.resolve().parent.parent / p
    if candidate.exists():
        return candidate
    return p


def configured_manifests(cfg_path: Path, data_cfg: Dict[str, Any]) -> Dict[str, Path]:
    """A named split must exist. Only unconfigured splits may use directory fallback."""
    return {
        split: resolve_manifest_path(cfg_path, str(data_cfg[f"{split}_manifest"]))
        for split in ("train", "val", "test")
        if data_cfg.get(f"{split}_manifest")
    }


@dataclass
class EarlyStopping:
    """Select by validation NMSE from epoch 1. Count misses strictly after warm-up."""

    patience: int = 15
    min_epoch: int = 10
    enabled: bool = True
    best_val_nmse: float = float("inf")
    best_epoch: int = 0
    bad_epochs: int = 0
    early_stopped: bool = False
    best_fraction: Optional[Fraction] = None

    def __post_init__(self) -> None:
        if self.patience < 1 or self.min_epoch < 0:
            raise ValueError("early-stop patience must be positive and min-epoch nonnegative")

    def update(self, epoch: int, val_nmse: float, *, selection_fraction: Optional[Fraction] = None) -> bool:
        """Return whether this epoch should replace the checkpoint."""
        if not math.isfinite(val_nmse):
            raise FloatingPointError(f"Non-finite validation NMSE at epoch {epoch}")
        if val_nmse < 0 or (selection_fraction is not None and
                            (not isinstance(selection_fraction, Fraction) or selection_fraction < 0)):
            raise EvidenceError("Invalid validation NMSE")
        improved = val_nmse < self.best_val_nmse
        if selection_fraction is not None:
            previous = self.best_fraction if self.best_fraction is not None else self.best_val_nmse
            improved = selection_fraction < previous
        if improved:
            self.best_fraction = selection_fraction
            self.best_val_nmse = val_nmse
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True
        if self.enabled and epoch > self.min_epoch:
            self.bad_epochs += 1
            self.early_stopped = self.bad_epochs >= self.patience
        return False


def save_checkpoint(path: Path, model: torch.nn.Module, **metadata: Any) -> str:
    """Restrict the checkpoint to plain JSON values and a flat tensor dictionary."""
    # Normalize e.g. TorchVersion (str subclass), pathlib paths and YAML dates.
    payload = json.loads(json.dumps(metadata, default=str, allow_nan=False))
    payload["model_state_dict"] = dict(model.state_dict())
    return publish_checkpoint(path, payload)


@torch.no_grad()
def _error_rows(predictions, targets, stems):
    errors = per_mask_error_evidence(predictions, targets)
    values = torch.stack([errors[k] for k in BASE[:2]], dim=1).tolist()
    rows = []
    for stem, (squared, energy) in zip(stems, values):
        row = dict(stem=stem, squared_error_sum_fp64=squared, target_energy_fp64=energy)
        add_hex(row, BASE[:2])
        rows.append(row)
    return rows


@torch.no_grad()
def validation_rows(model, loader, device, *, use_amp=False, cpu_scores=False) -> list[dict]:
    """One FP32 graph per image. Loader partitioning never selects a kernel shape."""
    model.eval()
    rows = []
    with _audit_inference(device, enabled=cpu_scores), torch.amp.autocast(device.type, enabled=False):
        for masks, targets, stems in loader:
            validate_batch(masks, targets, stems)
            masks = masks.to(device, dtype=torch.float32, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            for i, stem in enumerate(stems):
                mask, target = masks[i:i+1], targets[i:i+1]
                pred = _single_prediction(model, mask)[0] if cpu_scores else model(mask)
                require_same_shape(pred, mask, "validation prediction/mask")
                if not torch.isfinite(pred).all():
                    raise FloatingPointError("Non-finite validation prediction")
                # EXP-0006 must reproduce the exact FP64 reduction in build_mask_evidence.
                if cpu_scores:
                    row, = _error_rows(pred.cpu().contiguous(), target.cpu().contiguous(), [stem])
                else:
                    row, = _error_rows(pred, target, [stem])
                pv = physical_validity_diagnostics(pred)
                row.update(pixels=pred.numel(), ssim=ssim(pred, target).item(),
                           spectral_rel_l2=spectral_rel_l2(pred, target),
                           min_intensity=pv["min_intensity"], hermitian_residual=pv["hermitian_residual"],
                           negative_pixels=int((pred < 0).sum().item()), **edge_contour_error(pred, target))
                rows.append(row)
    if not rows:
        raise EvidenceError("Empty validation set")
    dataset = getattr(loader, "dataset", None)
    if hasattr(dataset, "records"):
        require_epoch_coverage([r["stem"] for r in rows], _stems(dataset), split="val")
    return rows


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    cpu_scores: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rows = validation_rows(model, loader, device, use_amp=use_amp, cpu_scores=cpu_scores)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    pixels = rows[0]["pixels"]
    if any(r["pixels"] != pixels for r in rows):
        raise EvidenceError("Inconsistent validation shape")
    scores = epoch_scores(rows, pixels, "val")
    return {
        **{k[4:]: v for k, v in scores.items()},
        **{k: math.fsum(r[k] for r in rows) / len(rows)
           for k in ("ssim", "sobel_grad_l1", "contour_err", "spectral_rel_l2")},
        "min_intensity": min(r["min_intensity"] for r in rows),
        "neg_fraction": sum(r["negative_pixels"] for r in rows) / (len(rows) * pixels),
        "max_hermitian_residual": max(r["hermitian_residual"] for r in rows),
        "latency_ms_per_img": (time.perf_counter() - t0) * 1000.0 / len(rows),
        "num_samples": len(rows),
        "validation_rows": rows,
    }


def _stems(dataset):
    if hasattr(dataset, "records"):
        return tuple(r["stem"] for r in dataset.records)
    return tuple(item[2] for item in dataset)


def _data_loaders(
    train_ds: MetalSetDataset, val_ds: MetalSetDataset, batch_size: int,
    num_workers: int, device: torch.device, seed: int,
) -> Tuple[DataLoader, DataLoader]:
    # Model initialization, worker seeding and sampler permutations consume
    # independent streams. Continue each stream across epoch boundaries.
    sampler = RandomSampler(train_ds, generator=torch.Generator().manual_seed(seed))
    options = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(
        train_ds, sampler=sampler, generator=torch.Generator().manual_seed(seed + 1), **options,
    )
    val_loader = DataLoader(val_ds, generator=torch.Generator().manual_seed(seed + 2), **options)
    return train_loader, val_loader


def effective_training_config(
    cfg: Dict[str, Any], model_cfg: Dict[str, Any], *, model_name: str, **overrides: Any,
) -> Dict[str, Any]:
    """Resolve head-specific AdamW defaults identically for the runner and trainer."""
    if cfg.get("experiment_id") == "EXP-0006":
        model_cfg = resolve_exp0006_model_config(model_name, model_cfg)
    train_cfg = {**cfg.get("train", {}), **overrides}
    head = resolve_resist_head_type(model_cfg.get("resist_head_type"), model_cfg.get("resist_sigmoid_head", False))
    if head != "none":
        # The boolean-only EXP-0004 path keeps the original joint optimizer.
        scalar = head in ("anchored_sigmoid", "legacy_sigmoid") and "resist_head_type" in model_cfg
        mult = float(train_cfg.get("resist_head_lr_mult", 10.0 if scalar else 1.0))
        decay = float(train_cfg.get("resist_head_weight_decay", 0.0 if scalar else train_cfg.get("weight_decay", 1e-4)))
        if not (math.isfinite(mult) and mult > 0 and math.isfinite(decay) and decay >= 0):
            raise ValueError("Invalid resist head learning rate multiplier or weight decay")
        train_cfg.update(resist_head_lr_mult=mult, resist_head_weight_decay=decay)
    return {**cfg, "model_name": model_name, "model": model_cfg, "train": train_cfg}


def build_optimizer(
    model: torch.nn.Module, lr: float, weight_decay: float,
    resist_head_lr_mult: Optional[float] = None, resist_head_weight_decay: Optional[float] = None,
) -> torch.optim.AdamW:
    """Keep a single base group for legacy training. Cosine decay applies to both groups."""
    head = getattr(model, "resist_head", None)
    if head is None:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scalar = isinstance(head, ResistSigmoidHead)
    mult = (10.0 if scalar else 1.0) if resist_head_lr_mult is None else resist_head_lr_mult
    decay = (0.0 if scalar else weight_decay) if resist_head_weight_decay is None else resist_head_weight_decay
    head_params = list(head.parameters())
    head_ids = {id(p) for p in head_params}
    base = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW([
        {"params": base, "name": "base"},
        {"params": head_params, "name": "resist_head", "lr": lr * mult, "weight_decay": decay},
    ], lr=lr, weight_decay=weight_decay)


@torch.no_grad()
def _scalar_head_metrics(head: ResistSigmoidHead) -> Dict[str, float]:
    return {
        "scale": head.scale.item(), "bias": head.bias.item(),
        "zero_response": head(head.bias.new_zeros(1)).item(),
    }


def train_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    context = colab_context()
    exp6 = cfg.get("experiment_id") == "EXP-0006"
    if exp6 or context.get("experiment_id") == "EXP-0006":
        from .exp0006 import dispatch_args, build_case_model
        case = dispatch_args(cfg_path, context, args, "train")
        cfg = case.config
    data_cfg = cfg.get("data", {})
    graph_cfg = cfg.get("graph", {})
    model_cfg = case.model_cfg if exp6 else resolve_model_config(
        args.model, cfg.get("model", {}), resist_sigmoid_head=args.resist_sigmoid_head,
        resist_head_type=getattr(args, "resist_head_type", None),
        direct_cnn_activation=getattr(args, "direct_cnn_activation", None),
    )
    train_cfg = cfg.get("train", {})
    exp5 = cfg.get("experiment_id") == "EXP-0005"
    telemetry = exp6 and train_cfg.get("stability_telemetry", False)
    if not isinstance(telemetry, bool):
        raise ValueError("stability_telemetry must be boolean")

    if args.target_channel is not None:
        data_cfg["target_channel"] = args.target_channel

    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(args.device, exp6=exp6)
    use_amp = bool(args.amp and device.type == "cuda")
    manifests = case.manifests if exp6 else configured_manifests(cfg_path, data_cfg)
    provenance = run_metadata(cfg_path, manifests, device)
    if exp5:
        from .exp0005 import require_dispatch

        case = require_dispatch(cfg_path, provenance)
        if (args.smoke_test or args.max_train_samples is not None or args.max_val_samples is not None
                or not use_amp or args.model != case.model or model_cfg != case.model_cfg
                or Path(args.output_dir).name != case.context["variant"]):
            raise ValueError("EXP-0005 requires the full dispatched training case")
    stopping = EarlyStopping(
        patience=getattr(args, "early_stop_patience", 15),
        min_epoch=getattr(args, "early_stop_min_epoch", 10),
        enabled=bool(train_cfg.get("early_stop", True)) and not (args.smoke_test or getattr(args, "no_early_stop", False)),
    )

    image_size = int(data_cfg.get("image_size", 128))
    resize_mode = str(data_cfg.get("resize_mode", "area"))
    target_channel = str(data_cfg.get("target_channel", "litho"))
    random_shift = bool(data_cfg.get("train_random_shift", False))

    k_cut = int(graph_cfg.get("k_cut", 16))
    graph = PupilFrequencyGraph(grid_size=image_size, k_cut=k_cut)

    model = (build_case_model(args.model, graph, model_cfg) if exp6 else
             build_model(args.model, graph, {"model": model_cfg})).to(device)
    n_params = count_parameters(model)

    max_train = args.max_train_samples if args.max_train_samples is not None else (4 if args.smoke_test else None)
    max_val = args.max_val_samples if args.max_val_samples is not None else (2 if args.smoke_test else None)
    epochs = int(args.epochs if args.epochs is not None else (2 if args.smoke_test else train_cfg.get("epochs", 50)))
    batch_size = int(args.batch_size if args.batch_size is not None else (2 if args.smoke_test else train_cfg.get("batch_size", 8)))
    lr = float(args.lr if args.lr is not None else train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    ssim_weight = float(train_cfg.get("ssim_weight", 0.0))
    num_workers = int(args.num_workers if args.num_workers is not None else train_cfg.get("num_workers", 0))

    if epochs <= 0:
        raise ValueError("--epochs must be positive")

    cache_resized_in_ram = bool(
        getattr(args, "cache_resized_in_ram", False) or train_cfg.get("cache_resized_in_ram", False)
    )
    if getattr(args, "no_cache_resized_in_ram", False):
        cache_resized_in_ram = False
    if cache_resized_in_ram:
        num_workers = 0
    head_overrides = {
        key: getattr(args, key) for key in ("resist_head_lr_mult", "resist_head_weight_decay")
        if getattr(args, key, None) is not None
    }
    effective = effective_training_config(
        cfg, model_cfg, model_name=args.model, seed=seed, epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
        grad_clip=grad_clip, ssim_weight=ssim_weight, num_workers=num_workers, early_stop=stopping.enabled,
        cache_resized_in_ram=cache_resized_in_ram, **head_overrides,
    )
    head_options = {key: effective["train"][key] for key in ("resist_head_lr_mult", "resist_head_weight_decay")
                    if key in effective["train"]}
    head_type = getattr(model, "resist_head_type", "none")
    if exp5:
        effective_hash = effective_config_hash(effective)
        if case.context["effective_config_sha256"] != effective_hash:
            raise ValueError("EXP-0005 effective config does not match the dispatched case")
        provenance.update(experiment_id="EXP-0005", stage=cfg["stage"], effective_config_sha256=effective_hash,
                          seed=seed, rng_protocol=train_cfg["rng_protocol"])
    if exp6:
        if not use_amp or effective_config_hash(effective) != case.context["effective_config_sha256"]:
            raise EvidenceError("EXP-0006 training precision or settings mismatch")
        from .run_metadata import _check_fields
        provenance.update(rng_protocol=train_cfg["rng_protocol"], resist_head_type=head_type)
        _check_fields(provenance, case.provenance, "EXP-0006 training")
    provenance.update(resist_head_type=head_type, **head_options)
    formal = exp5 or exp6 or "variant" in provenance

    if "train" in manifests:
        train_ds = MetalSetDataset(
            manifest_csv=manifests["train"],
            data_root=args.data_root,
            target_channel=target_channel,
            image_size=image_size,
            resize_mode=resize_mode,
            random_shift=random_shift,
            max_samples=max_train,
        )
    else:
        train_ds = MetalSetDataset.from_directory(
            data_root=args.data_root,
            target_channel=target_channel,
            image_size=image_size,
            resize_mode=resize_mode,
            random_shift=random_shift,
            max_samples=max_train or 4,
        )

    if "val" in manifests:
        val_ds = MetalSetDataset(
            manifest_csv=manifests["val"],
            data_root=args.data_root,
            target_channel=target_channel,
            image_size=image_size,
            resize_mode=resize_mode,
            random_shift=False,
            max_samples=max_val,
        )
    else:
        val_ds = MetalSetDataset.from_directory(
            data_root=args.data_root,
            target_channel=target_channel,
            image_size=image_size,
            resize_mode=resize_mode,
            random_shift=False,
            max_samples=max_val or 2,
        )

    train_stems, val_stems = _stems(train_ds), _stems(val_ds)
    if formal:
        if not {"train", "val"} <= manifests.keys() or (train_stems, val_stems) != frozen_stems(manifests, provenance):
            raise EvidenceError("Training dataset differs from frozen manifests")
        if (exp5 or exp6) and (len(train_stems), len(val_stems)) != (1000, 200):
            raise EvidenceError("Formal training requires frozen 1000/200 splits")
    cache_build_sec = cache_mb = 0.0
    if cache_resized_in_ram:
        build_ram_cache((train_ds, val_ds), getattr(args, "max_cache_mb", 1024.0))
        cache_build_sec = train_ds.cache_build_sec + val_ds.cache_build_sec
        cache_mb = (train_ds.cache_bytes + val_ds.cache_bytes) / 2**20
    train_loader, val_loader = _data_loaders(train_ds, val_ds, batch_size, num_workers, device, seed)

    if "resist_head_type" not in model_cfg and not (head_overrides or train_cfg.keys() & head_options.keys()):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = build_optimizer(model, lr, weight_decay, **head_options)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_amp)
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / f"{args.model}_best.pt"
    last_ckpt = out_dir / f"{args.model}_last.pt"
    identity = training_identity(args.model, provenance, effective)
    evidence_path = artifact_path(out_dir, args.model, provenance, "epoch_evidence.jsonl")
    if out_dir.is_symlink() or evidence_path.is_symlink():
        raise EvidenceError("Unsafe training output")
    if exp5 or exp6:
        reserved = (best_ckpt, last_ckpt, evidence_path, out_dir / f"{args.model}_train_metrics.json",
                    out_dir / "training_artifacts.json", out_dir / "artifact_index.json",
                    out_dir / f"{args.model}_test_eval.json", out_dir / "diagnostics.json")
        if telemetry:
            reserved += (out_dir / "stability_telemetry.jsonl",)
        if any(p.exists() or p.is_symlink() for p in reserved):
            raise EvidenceError("Refusing to overwrite existing run artifacts")
    if formal:
        start_ledger(out_dir, args.model, provenance, identity)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_mse = float("inf")
    history: List[Dict[str, Any]] = []
    recorder = None
    if telemetry:
        telemetry_path = out_dir / "stability_telemetry.jsonl"
        with telemetry_path.open("x", encoding="utf-8"):
            pass

        def emit(record):
            with telemetry_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")

        recorder = StabilityRecorder(model, emit)
    train_start = time.perf_counter()
    # Keep the original FP32 validation call contract for earlier experiments.
    validation_options = {"cpu_scores": True} if exp6 else {}

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_tr = 0
        ep_t0 = time.perf_counter()
        lr_used = float(optimizer.param_groups[0]["lr"])
        head_lr_used = float(optimizer.param_groups[-1]["lr"])
        train_rows = []
        for batch_index, (masks, targets, stems) in enumerate(train_loader):
            validate_batch(masks, targets, stems)
            masks = masks.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if recorder:
                recorder.begin_step(epoch, batch_index, stems)
                recorder.observe("lr", lr_used)
                recorder.observe("amp_scale", scaler.get_scale())

            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(masks)
            if recorder:
                recorder.observe("prediction", preds)
            require_same_shape(preds, masks, "training prediction/mask")
            train_rows.extend(_error_rows(preds, targets, stems))
            loss = mse(preds, targets)
            if ssim_weight > 0.0:
                loss = loss + ssim_weight * (1.0 - ssim(preds, targets))
            if recorder:
                recorder.observe("loss", loss)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if recorder:
                recorder.observe_gradients(model, "pre_clip")
            try:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip if grad_clip > 0.0 else float("inf"), error_if_nonfinite=True
                )
            except RuntimeError as exc:
                if recorder and "non-finite" in str(exc):
                    recorder.fail("clip_grad_norm")
                raise
            if recorder:
                recorder.observe_gradients(model, "post_clip")
                before = [p.detach().clone() for p in model.parameters()]
            scaler.step(optimizer)
            scaler.update()
            if recorder:
                updates = [(p.detach() - old).norm() for p, old in zip(model.parameters(), before)]
                recorder.observe("update_norm", torch.stack(updates).norm())
                del before
                recorder.end_step()
            bsz = masks.shape[0]
            ep_loss += float(loss.item()) * bsz
            n_tr += bsz

        order = [r["stem"] for r in train_rows]
        coverage = require_epoch_coverage(order, train_stems, split="train")
        scheduler.step()
        try:
            val_metrics = evaluate_epoch(model, val_loader, device, use_amp=False, **validation_options)
        except (FloatingPointError, EvidenceError) as exc:
            if recorder:
                recorder.fail(f"validation: {exc}")
            raise
        if recorder:
            recorder.end_epoch(val_metrics["nmse"])
        val_rows = val_metrics.pop("validation_rows")
        coverage.update(require_epoch_coverage([r["stem"] for r in val_rows], val_stems, split="val"))
        key = selection_key(val_rows)
        ep_sec = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "train_loss": ep_loss / max(n_tr, 1),
            "lr": lr_used,
            "lr_used": lr_used,
            "resist_head_lr": head_lr_used,
            **epoch_scores(train_rows, image_size * image_size, "train"),
            **coverage,
            "epoch_sec": ep_sec,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        if isinstance(getattr(model, "resist_head", None), ResistSigmoidHead):
            row["resist_head"] = _scalar_head_metrics(model.resist_head)
        history.append(row)

        best_val_mse = min(best_val_mse, val_metrics["mse"])
        checkpoint_meta = dict(
            model_name=args.model, config=cfg, model_cfg=model_cfg, epoch=epoch,
            val_metrics=val_metrics, provenance=provenance, effective_config=effective,
        )
        evidence = dict(epoch=epoch, train_order=order, train_rows=train_rows, val_rows=val_rows)
        if stopping.update(epoch, val_metrics["nmse"], selection_fraction=key):
            best_hash = save_checkpoint(best_ckpt, model, checkpoint_role="best", **checkpoint_meta)
            load_verified_checkpoint(best_ckpt, expected_sha256=best_hash)
            best_size = best_ckpt.stat().st_size
            evidence["best_update"] = dict(
                epoch=epoch, numerator=row["val_selection_numerator"], denominator=row["val_selection_denominator"],
                sha256=best_hash, size=best_size, identity_sha256=identity,
            )
            if exp6:
                with (out_dir / "checkpoint_events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(evidence["best_update"], allow_nan=False) + "\n")
        with evidence_path.open("wb" if epoch == 1 else "ab") as stream:
            stream.write((json.dumps(evidence, allow_nan=False, ensure_ascii=False) + "\n").encode("utf-8"))

        print(
            f"[Epoch {epoch:03d}/{epochs:03d}] train_loss={row['train_loss']:.6f} "
            f"val_mse={val_metrics['mse']:.6f} val_nmse={val_metrics['nmse']:.4f} "
            f"val_ssim={val_metrics['ssim']:.4f} ({ep_sec:.1f}s)"
        )
        if stopping.early_stopped:
            print(f"Early stop at epoch {epoch}, best validation NMSE at epoch {stopping.best_epoch}.")
            break

    # Preserve the final epoch before restoring the actual selected weights.
    last_hash = save_checkpoint(last_ckpt, model, checkpoint_role="last", **checkpoint_meta)
    load_verified_checkpoint(last_ckpt, expected_sha256=last_hash)
    best, _ = load_verified_checkpoint(best_ckpt, expected_sha256=best_hash)
    if best["epoch"] != stopping.best_epoch or best["checkpoint_role"] != "best":
        raise EvidenceError("Selected checkpoint mismatch")
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    sample_masks, sample_targets, sample_stems = next(iter(val_loader))
    validate_batch(sample_masks, sample_targets, sample_stems)
    sample_masks = sample_masks[: min(2, sample_masks.shape[0])].to(device)
    shift_diag = shift_equivariance_error(model, sample_masks, shifts=((3, -5), (-7, 4)))
    phase_diag = global_phase_invariance_error(model, sample_masks)
    spectrum = mask_to_spectrum(sample_masks)
    c2_diag = graph.compute_c2_diagnostics(graph.extract_active_spectrum(spectrum), spectrum)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    summary = {
        **provenance,
        "effective_config": effective,
        "num_train_samples": len(train_ds),
        "num_val_samples": len(val_ds),
        "checkpoint_sha256": best_hash,
        "checkpoint_size": best_size,
        "last_checkpoint_sha256": last_hash,
        "last_checkpoint_size": last_ckpt.stat().st_size,
        "epoch_evidence_sha256": sha256_file(evidence_path),
        "training_identity_sha256": identity,
        "metric_precision": "fp64",
        "selected_epoch_val_mse": history[stopping.best_epoch - 1]["val_mse"],
        "diagnostic_checkpoint": best_ckpt.name,
        "diagnostic_epoch": best["epoch"],
        "model": args.model,
        "target_channel": target_channel,
        "image_size": image_size,
        "k_cut": k_cut,
        "resist_sigmoid_head": bool(model_cfg.get("resist_sigmoid_head", False)),
        "direct_cnn_activation": model_cfg.get("direct_cnn_activation"),
        "num_parameters": n_params,
        "device": str(device),
        "amp_enabled": use_amp,
        "train_amp": use_amp,
        "selection_precision": "fp32",
        "evaluation_precision": "fp32",
        "seed": seed,
        "smoke_test": args.smoke_test,
        "cache_resized_in_ram": cache_resized_in_ram,
        "cache_build_sec": cache_build_sec,
        "cache_mb": cache_mb,
        "effective_num_workers": num_workers,
        "epochs_completed": len(history),
        "early_stop_enabled": stopping.enabled,
        "early_stop_patience": stopping.patience,
        "early_stop_min_epoch": stopping.min_epoch,
        "early_stopped": stopping.early_stopped,
        "best_epoch": stopping.best_epoch,
        "best_val_nmse": stopping.best_val_nmse,
        "total_wall_sec": time.perf_counter() - train_start,
        "peak_vram_mb": peak_vram_mb,
        "best_val_mse": best_val_mse,
        "final_val_metrics": history[-1] if history else {},
        "graph_diagnostics": c2_diag,
        "shift_equivariance_diag": shift_diag,
        "global_phase_invariance_diag": phase_diag,
        "history": history,
    }
    if recorder:
        summary["stability"] = dict(**recorder.close(), sha256=sha256_file(telemetry_path))
    if exp6 and hasattr(model, "shared_init_summary"):
        summary["shared_init"] = model.shared_init_summary
    metrics_path = out_dir / f"{args.model}_train_metrics.json"
    write_artifact(metrics_path, summary)
    publish_training_index(out_dir, args.model, provenance, summary)
    if formal:
        audit_training(out_dir, args.model, provenance, cfg, model_cfg, effective, (train_stems, val_stems))
    print(f"Saved metrics to {metrics_path} | best checkpoint: {best_ckpt} | params={n_params:,}")
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train METHOD-0003 FD-GNN & baselines.")
    p.add_argument("--config", type=str, required=True, help="Path to YAML/JSON config file.")
    p.add_argument("--data-root", type=str, required=True, help="Path to MetalSet root directory.")
    p.add_argument(
        "--model",
        type=str,
        required=True,
        choices=MODEL_NAMES,
        help="Model key from the ablation ladder.",
    )
    p.add_argument("--output-dir", type=str, default="output/exp0004_runs", help="Output directory for logs/ckpts.")
    p.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    p.add_argument("--early-stop-patience", type=int, default=15, help="Consecutive validation NMSE misses.")
    p.add_argument("--early-stop-min-epoch", type=int, default=10, help="Warm-up epochs before counting misses.")
    p.add_argument("--no-early-stop", action="store_true", help="Disable early stopping (automatic in smoke tests).")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    p.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    p.add_argument("--seed", type=int, default=None, help="Override random seed.")
    p.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, cuda:0.")
    p.add_argument("--amp", action="store_true", help="Enable CUDA AMP (complex/FFT remain fp32-safe).")
    p.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers.")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument(
        "--cache-resized-in-ram", action="store_true",
        help="Cache resized train/val pairs in RAM and use zero DataLoader workers.",
    )
    cache.add_argument("--no-cache-resized-in-ram", action="store_true", help="Override a cached YAML default.")
    p.add_argument(
        "--max-cache-mb", type=float, default=1024.0,
        help="Combined train/val cache limit in MiB (default: 1024).",
    )
    p.add_argument("--target-channel", type=str, default=None, choices=["litho", "resist", "printed"])
    p.add_argument("--direct-cnn-activation", choices=DIRECT_CNN_ACTIVATIONS, help="Spatial DirectCNN output activation.")
    p.add_argument("--resist-head-type", choices=RESIST_HEAD_TYPES)
    p.add_argument("--resist-head-lr-mult", type=float)
    p.add_argument("--resist-head-weight-decay", type=float)
    p.add_argument(
        "--resist-sigmoid-head",
        dest="resist_sigmoid_head",
        action="store_true",
        default=None,
        help="Enable pointwise learnable sigmoid(a*I+c) calibration (W5 resist probe).",
    )
    p.add_argument(
        "--no-resist-sigmoid-head",
        dest="resist_sigmoid_head",
        action="store_false",
        help="Disable resist sigmoid head.",
    )
    p.add_argument("--smoke-test", action="store_true", help="Fast 2-epoch / 4-sample dry run.")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    return p


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    train_from_args(args)


if __name__ == "__main__":
    main()
