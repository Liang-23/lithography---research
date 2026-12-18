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
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from .dataset import MetalSetDataset, build_ram_cache
from .fft_ops import mask_to_spectrum
from .graph_builder import PupilFrequencyGraph
from .metrics import (
    edge_contour_error,
    global_phase_invariance_error,
    mse,
    nmse,
    physical_validity_diagnostics,
    require_same_shape,
    shift_equivariance_error,
    spectral_rel_l2,
    ssim,
    validate_batch,
)
from .models import (
    DIRECT_CNN_ACTIVATIONS, MODEL_NAMES, RESIST_HEAD_TYPES, ResistSigmoidHead,
    build_model, count_parameters, resolve_model_config, resolve_resist_head_type,
)
from .run_metadata import effective_config_hash, run_metadata, sha256_file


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


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        device_arg = "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg.startswith("cuda"):
        # Disabling autocast alone does not prevent TF32 in the G2 convolutions.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    return torch.device(device_arg)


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

    def __post_init__(self) -> None:
        if self.patience < 1 or self.min_epoch < 0:
            raise ValueError("early-stop patience must be positive and min-epoch nonnegative")

    def update(self, epoch: int, val_nmse: float) -> bool:
        """Return whether this epoch should replace the checkpoint."""
        if not math.isfinite(val_nmse):
            raise FloatingPointError(f"Non-finite validation NMSE at epoch {epoch}")
        if val_nmse < self.best_val_nmse:
            self.best_val_nmse = val_nmse
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True
        if self.enabled and epoch > self.min_epoch:
            self.bad_epochs += 1
            self.early_stopped = self.bad_epochs >= self.patience
        return False


def save_checkpoint(path: Path, model: torch.nn.Module, **metadata: Any) -> None:
    """Restrict the checkpoint to plain JSON values and a flat tensor dictionary."""
    # Normalize e.g. TorchVersion (str subclass), pathlib paths and YAML dates.
    payload = json.loads(json.dumps(metadata, default=str, allow_nan=False))
    payload["model_state_dict"] = dict(model.state_dict())
    torch.save(payload, path)


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, Any]:
    model.eval()
    total_mse = 0.0
    total_nmse = 0.0
    total_ssim = 0.0
    total_sobel = 0.0
    total_contour_err = 0.0
    total_spec_l2 = 0.0
    min_intensity = float("inf")
    neg_pixels = 0
    total_pixels = 0
    max_hermitian = 0.0
    n_samples = 0

    t0 = time.perf_counter()
    for masks, targets, stems in loader:
        validate_batch(masks, targets, stems)
        masks = masks.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bsz = masks.shape[0]
        with torch.amp.autocast(device.type, enabled=use_amp and device.type == "cuda"):
            preds = model(masks)
        require_same_shape(preds, masks, "validation prediction/mask")
        preds = preds.float()
        if not torch.isfinite(preds).all():
            raise FloatingPointError("Non-finite validation prediction")

        total_mse += float(mse(preds, targets).item()) * bsz
        total_nmse += float(nmse(preds, targets).item()) * bsz
        total_ssim += float(ssim(preds, targets).item()) * bsz
        ec = edge_contour_error(preds, targets)
        total_sobel += ec["sobel_grad_l1"] * bsz
        total_contour_err += ec["contour_err"] * bsz
        total_spec_l2 += spectral_rel_l2(preds, targets) * bsz
        pv = physical_validity_diagnostics(preds)
        min_intensity = min(min_intensity, pv["min_intensity"])
        neg_pixels += int((preds < 0.0).sum().item())
        total_pixels += int(preds.numel())
        max_hermitian = max(max_hermitian, pv["hermitian_residual"])
        n_samples += bsz

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not n_samples:
        raise ValueError("Empty validation set")
    denom = n_samples
    return {
        "mse": total_mse / denom,
        "nmse": total_nmse / denom,
        "ssim": total_ssim / denom,
        "sobel_grad_l1": total_sobel / denom,
        "contour_err": total_contour_err / denom,
        "spectral_rel_l2": total_spec_l2 / denom,
        "min_intensity": min_intensity,
        "neg_fraction": float(neg_pixels) / float(max(total_pixels, 1)),
        "max_hermitian_residual": max_hermitian,
        "latency_ms_per_img": elapsed_ms / denom,
        "num_samples": n_samples,
    }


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
    data_cfg = cfg.get("data", {})
    graph_cfg = cfg.get("graph", {})
    model_cfg = resolve_model_config(
        args.model, cfg.get("model", {}), resist_sigmoid_head=args.resist_sigmoid_head,
        resist_head_type=getattr(args, "resist_head_type", None),
        direct_cnn_activation=getattr(args, "direct_cnn_activation", None),
    )
    train_cfg = cfg.get("train", {})
    exp5 = cfg.get("experiment_id") == "EXP-0005"

    if args.target_channel is not None:
        data_cfg["target_channel"] = args.target_channel

    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    manifests = configured_manifests(cfg_path, data_cfg)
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

    model = build_model(args.model, graph, {"model": model_cfg}).to(device)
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
    provenance.update(resist_head_type=head_type, **head_options)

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

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_mse = float("inf")
    history: List[Dict[str, Any]] = []
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_tr = 0
        ep_t0 = time.perf_counter()
        lr_used = float(optimizer.param_groups[0]["lr"])
        head_lr_used = float(optimizer.param_groups[-1]["lr"])
        order = hashlib.sha256()
        for masks, targets, stems in train_loader:
            validate_batch(masks, targets, stems)
            # One JSON string per line, independent of batch boundaries.
            for stem in stems:
                order.update((json.dumps(stem, ensure_ascii=False) + "\n").encode("utf-8"))
            masks = masks.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(masks)
            require_same_shape(preds, masks, "training prediction/mask")
            loss = mse(preds, targets)
            if ssim_weight > 0.0:
                loss = loss + ssim_weight * (1.0 - ssim(preds, targets))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip if grad_clip > 0.0 else float("inf"), error_if_nonfinite=True
            )
            scaler.step(optimizer)
            scaler.update()
            bsz = masks.shape[0]
            ep_loss += float(loss.item()) * bsz
            n_tr += bsz

        scheduler.step()
        val_metrics = evaluate_epoch(model, val_loader, device, use_amp=False)
        ep_sec = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "train_loss": ep_loss / max(n_tr, 1),
            "lr": lr_used,
            "lr_used": lr_used,
            "epoch_order_sha256": order.hexdigest(),
            "epoch_sec": ep_sec,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        if getattr(model, "resist_head", None) is not None:
            row["resist_head_lr"] = head_lr_used
            if isinstance(model.resist_head, ResistSigmoidHead):
                row["resist_head"] = _scalar_head_metrics(model.resist_head)
        history.append(row)

        best_val_mse = min(best_val_mse, val_metrics["mse"])
        checkpoint_meta = dict(
            model_name=args.model, config=cfg, model_cfg=model_cfg, epoch=epoch,
            val_metrics=val_metrics, provenance=provenance, effective_config=effective,
        )
        if stopping.update(epoch, val_metrics["nmse"]):
            save_checkpoint(best_ckpt, model, **checkpoint_meta)

        print(
            f"[Epoch {epoch:03d}/{epochs:03d}] train_loss={row['train_loss']:.6f} "
            f"val_mse={val_metrics['mse']:.6f} val_nmse={val_metrics['nmse']:.4f} "
            f"val_ssim={val_metrics['ssim']:.4f} ({ep_sec:.1f}s)"
        )
        if stopping.early_stopped:
            print(f"Early stop at epoch {epoch}, best validation NMSE at epoch {stopping.best_epoch}.")
            break

    # Preserve the final epoch before restoring the actual selected weights.
    save_checkpoint(last_ckpt, model, **checkpoint_meta)
    best = torch.load(best_ckpt, map_location="cpu", weights_only=True)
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
        "checkpoint_sha256": sha256_file(best_ckpt),
        "last_checkpoint_sha256": sha256_file(last_ckpt),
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
    metrics_path = out_dir / f"{args.model}_train_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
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
