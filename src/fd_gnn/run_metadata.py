"""Read-only provenance and split checks shared by the two CLIs and Colab."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def effective_config_hash(cfg: dict) -> str:
    encoded = json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def frozen_text_hashes(raw: bytes, expected: Optional[str] = None) -> Tuple[str, str]:
    """Return (raw, frozen LF) SHA-256. Never normalize arbitrary whitespace or lone CR."""
    lf = raw.replace(b"\r\n", b"\n")
    if (raw.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff"))
            or b"\r" in lf or (raw != lf and lf.replace(b"\n", b"\r\n") != raw)):
        raise ValueError("Frozen UTF-8 text requires LF or uniform CRLF and no BOM")
    canonical = hashlib.sha256(lf).hexdigest()
    if expected is not None and canonical != expected:
        raise ValueError("Frozen text SHA-256 mismatch")
    original = hashlib.sha256(raw).hexdigest() if raw != lf else canonical
    return original, canonical


def read_manifest(path: Path) -> Tuple[List[dict], str, str]:
    """Hash and parse the same bytes. Standalone legacy CSVs may have no audit."""
    raw = path.read_bytes()
    audit_path = path.with_name("manifest_audit.json")
    expected = None
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        expected = audit.get("manifests", {}).get(path.name, {}).get("sha256")
        if not expected:
            raise ValueError(f"Missing frozen manifest SHA-256: {path}")
    elif path.parent.parts[-2:] == ("EXP-0004", "manifests"):
        raise ValueError(f"Missing frozen manifest audit: {audit_path}")
    try:
        raw_hash, lf_hash = frozen_text_hashes(raw, expected)
    except ValueError as exc:
        raise ValueError(f"Frozen manifest SHA-256 mismatch: {path} ({exc})") from exc
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))
    return rows, raw_hash, lf_hash


def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _manifest_hashes(manifests: Dict[str, Path]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Check the complete split membership before applying any sample caps."""
    hashes = {}
    raw_hashes = {}
    seen = {"family_id": set(), "stem": set()}
    for split, path in manifests.items():
        rows, raw_hashes[split], hashes[split] = read_manifest(path)
        if not rows:
            raise ValueError(f"Empty {split} manifest: {path}")
        for field, previous in seen.items():
            if field not in rows[0] and field == "family_id":
                continue  # Legacy directory/CSV datasets can lack geometry IDs.
            values = {(row.get(field) or "").strip() for row in rows}
            if "" in values or previous.intersection(values):
                raise ValueError(f"Empty or cross-split {field} in {split} manifest: {path}")
            previous.update(values)
    return raw_hashes, hashes


def manifest_hashes(manifests: Dict[str, Path]) -> Dict[str, str]:
    """Return portable LF digests keyed by split."""
    return _manifest_hashes(manifests)[1]


def input_hashes(config: Path, manifests: Dict[str, Path]) -> Dict[str, Any]:
    config_raw, config_lf = frozen_text_hashes(config.read_bytes())
    manifest_raw, manifest_lf = _manifest_hashes(manifests)
    return {
        "config_sha256": config_lf,
        "config_raw_sha256": config_raw,
        "manifest_sha256": manifest_lf,
        "manifest_raw_sha256": manifest_raw,
    }


# Only the runner knows the verified SSD payload, Plan and CLI overrides. Carry
# these through both subprocesses into the original artifacts, never retrofit
# identity onto a previously written evaluation.
COLAB_CONTEXT = "EXP0004_COLAB_CONTEXT"
EXP0005_COLAB_CONTEXT = "EXP0005_COLAB_CONTEXT"
_CONTEXT_FIELDS = (
    "experiment_id", "stage", "variant", "plan_sha256", "payload_sha256", "effective_config_sha256", "seed",
)


def colab_git_dirty() -> Optional[bool]:
    """The editable install creates untracked setuptools metadata in the Colab checkout."""
    status = _git("status", "--porcelain", "--untracked-files=all")
    if status is None:
        return None
    # Never exempt tracked edits, code, or other files inside the generated directory.
    generated = {
        f"?? src/fd_gnn_litho.egg-info/{name}"
        for name in ("PKG-INFO", "SOURCES.txt", "dependency_links.txt", "requires.txt", "top_level.txt")
    }
    return any(line not in generated for line in status.splitlines())


def run_metadata(config: Path, manifests: Dict[str, Path], device: torch.device) -> Dict[str, Any]:
    import torch

    context = {}
    keys = [key for key in (COLAB_CONTEXT, EXP0005_COLAB_CONTEXT) if key in os.environ]
    if keys:
        if len(keys) != 1:
            raise ValueError("Conflicting Colab experiments")
        context = json.loads(os.environ[keys[0]])
        if not isinstance(context, dict) or context.keys() != set(_CONTEXT_FIELDS):
            raise ValueError("Invalid Colab provenance fields")
        if context["experiment_id"] != ("EXP-0005" if keys[0] == EXP0005_COLAB_CONTEXT else "EXP-0004"):
            raise ValueError("Mismatched Colab experiment")
        dirty = colab_git_dirty()
    else:
        status = _git("status", "--porcelain")
        dirty = None if status is None else bool(status)
    return {
        **context,
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": dirty,
        **input_hashes(config, manifests),
        "python_version": platform.python_version(),
        # torch.__version__ can be a TorchVersion object, unsafe for weights_only.
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def require_phase_c(plan_path: Path, git_sha: str, *, experiment_id: str = "EXP-0004") -> str:
    """Recheck live authorization and repository state before running, resuming or exporting."""
    raw = plan_path.read_bytes()
    _, plan_hash = frozen_text_hashes(raw)
    lines = raw.decode("utf-8").splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise RuntimeError("Phase C requires Plan frontmatter")
    frontmatter = "\n".join(lines[1:lines.index("---", 1)])
    try:
        import yaml
    except ImportError:
        # A missing parser must never turn an unsigned Plan into permission.
        raise RuntimeError("Phase C requires PyYAML to verify the frozen Plan") from None
    plan = yaml.safe_load(frontmatter)
    if (not isinstance(plan, dict)
            or experiment_id not in ("EXP-0004", "EXP-0005")
            or plan.get("experiment_id", plan.get("id")) != experiment_id
            or plan.get("experiment_state") not in ("preregistered", "running")
            or plan.get("approval_status") != "approved"
            or not all(plan.get(k) and str(plan[k]).strip() for k in ("approved_by", "approval_ref", "plan_frozen_at"))):
        raise RuntimeError(f"Phase C requires an approved, frozen {experiment_id}/Plan.md")
    if experiment_id == "EXP-0005":
        if (plan.get("id") != experiment_id or plan.get("type") != "experiment-plan"
                or plan.get("lifecycle_status") != "active" or plan.get("review_status") != "approved"
                or plan.get("approved_by") != "project-lead"
                or plan.get("method_ids") != ["METHOD-0003"] or plan.get("data_ids") != ["DATA-0001"]
                or any(not isinstance(plan.get(k), str) or not plan[k].strip()
                       for k in ("reviewed_by", "approval_ref"))):
            raise RuntimeError("Phase C requires EXP-0005 project-lead sign-off")
        frozen = str(plan["plan_frozen_at"])
        try:
            if date.fromisoformat(frozen).isoformat() != frozen:
                raise ValueError
        except ValueError:
            raise RuntimeError("Phase C requires an ISO freeze date (YYYY-MM-DD)") from None
    if (not git_sha or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", git_sha)
            or _git("rev-parse", "HEAD") != git_sha or colab_git_dirty() is not False):
        raise RuntimeError("Phase C requires the original clean Git checkout")
    return plan_hash


@dataclass(frozen=True)
class ColabCase:
    context: Dict[str, Any]
    provenance: Dict[str, Any]
    config: Dict[str, Any]
    model_cfg: Dict[str, Any]
    model: str
    test_samples: int


def colab_case_identity(
    config: Path, variant: str, model: str, head_flag: Optional[str],
    git_sha: str, plan_sha256: str, pilot: dict,
) -> ColabCase:
    """Derive expectations from current inputs, independently of any saved report."""
    from .models import resolve_model_config
    from .train import configured_manifests, load_config

    cfg = load_config(config)
    stage, target, flag = {
        "pilot_128": ("gate1_pilot_128", "litho", None),
        "w5_resist_pure": ("gate2_w5_resist_probe", "resist", "--no-resist-sigmoid-head"),
        "w5_resist_sigmoid": ("gate2_w5_resist_probe", "resist", "--resist-sigmoid-head"),
        "w5_resist_direct": ("gate2_w5_resist_probe", "resist", None),
    }[variant]
    if (cfg.get("experiment_id") != "EXP-0004" or cfg.get("stage") != stage
            or cfg["data"]["target_channel"] != target or head_flag != flag
            or pilot.get("experiment_id") != "EXP-0004" or pilot.get("data_id") != "DATA-0001"):
        raise ValueError(f"Colab experiment/config mismatch: {variant}")
    for digest in (plan_sha256, pilot.get("payload_sha256")):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Missing or invalid Plan/payload SHA-256")
    manifests = configured_manifests(config, cfg["data"])
    hashes = input_hashes(config, manifests)
    if (set(manifests) != {"train", "val", "test"}
            or {f"pilot_{s}.csv": h for s, h in hashes["manifest_sha256"].items()} != pilot["manifest_sha256"]):
        raise ValueError("Colab pilot manifest_sha256 mismatch")
    activation = None
    if model == "direct_cnn":
        activation = {"pilot_128": "softplus", "w5_resist_direct": "sigmoid"}.get(variant)
        if activation is None:
            raise ValueError(f"Invalid direct_cnn variant: {variant}")
    elif variant == "w5_resist_direct":
        raise ValueError("w5_resist_direct requires direct_cnn")
    model_cfg = resolve_model_config(
        model, cfg["model"], direct_cnn_activation=activation,
        resist_sigmoid_head=None if head_flag is None else head_flag == "--resist-sigmoid-head",
    )
    context = {
        "experiment_id": "EXP-0004", "stage": stage, "variant": variant,
        "plan_sha256": plan_sha256, "payload_sha256": pilot["payload_sha256"],
        "effective_config_sha256": effective_config_hash({**cfg, "model": model_cfg}),
        "seed": int(cfg["train"].get("seed", 42)),
    }
    provenance = {**context, "git_sha": git_sha, "git_dirty": False, **hashes}
    return ColabCase(context, provenance, cfg, model_cfg, model, pilot["split_counts"]["test"])


def _check_fields(actual: dict, expected: dict, label: str) -> None:
    for key, value in expected.items():
        # JSON comparison also distinguishes false from 0 and true from 1.
        if (not isinstance(actual, dict) or key not in actual
                or json.dumps(actual[key], sort_keys=True, allow_nan=False) != json.dumps(value, sort_keys=True)):
            raise ValueError(f"{label} mismatch: {key}")


def validate_colab_report(path: Path, case: ColabCase) -> dict:
    """Require a complete test report tied to this training run and actual best checkpoint."""
    import torch

    model = case.model
    if path.name != f"{model}_test_eval.json" or path.parent.name != case.context["variant"]:
        raise ValueError(f"Unexpected Colab report path: {path}")
    checkpoint = path.with_name(f"{model}_best.pt")
    training = path.with_name(f"{model}_train_metrics.json")
    for artifact in (path, training, checkpoint):
        if not artifact.is_file() or artifact.is_symlink():
            raise ValueError(f"Missing or invalid Colab artifact: {artifact}")
    result = json.loads(path.read_text(encoding="utf-8"))
    train_result = json.loads(training.read_text(encoding="utf-8"))
    common = {
        **case.provenance, "checkpoint_sha256": sha256_file(checkpoint), "model": model,
        "target_channel": case.config["data"]["target_channel"],
        "image_size": case.config["data"]["image_size"], "k_cut": case.config["graph"]["k_cut"],
        "resist_sigmoid_head": case.model_cfg["resist_sigmoid_head"],
        "direct_cnn_activation": case.model_cfg.get("direct_cnn_activation"),
        "evaluation_precision": "fp32",
    }
    _check_fields(result, {**common, "split": "test", "num_samples": case.test_samples,
                           "amp_enabled": False}, path.name)
    _check_fields(train_result, {**common, "smoke_test": False, "amp_enabled": True,
                                 "train_amp": True, "selection_precision": "fp32",
                                 "num_parameters": result["num_parameters"]}, training.name)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _check_fields(saved, {"model_name": model, "config": case.config, "model_cfg": case.model_cfg,
                          "epoch": train_result["best_epoch"]}, checkpoint.name)
    _check_fields(saved.get("provenance"), case.provenance, checkpoint.name)
    if not saved.get("model_state_dict"):
        raise ValueError(f"Missing weights: {checkpoint}")

    _check_fields(result.get("shifted_test_metrics"), {"num_samples": case.test_samples}, path.name)
    required_metrics = {
        "metrics": ("mse", "nmse", "nmse_std", "nmse_median", "ssim", "peak_vram_mb", "latency_ms_per_img"),
        "shifted_test_metrics": ("nmse",),
        "shift_equivariance_diag": ("max_spatial_rel_l2",),
        "global_phase_invariance_diag": ("max_phase_rel_l2",),
    }
    if model != "direct_cnn":
        required_metrics["w3_sparse_diagnostic"] = ("sparse_neg_fraction",)
    for section in ("graph_diagnostics", "shift_equivariance_diag", "global_phase_invariance_diag",
                    "w3_sparse_diagnostic"):
        if section == "w3_sparse_diagnostic" and model == "direct_cnn":
            continue
        diag = result.get(section, {})
        _check_fields(diag, {"num_samples": case.test_samples}, section)
        if not isinstance(diag.get("worst_stem"), str) or not diag["worst_stem"]:
            raise ValueError(f"Missing {section}.worst_stem: {path}")
    if model in ("c2_g1", "c2_g2"):
        required_metrics["cross_mask_gm_shuffle_diag"] = ("mean_abs_diff",)
    for section, fields in required_metrics.items():
        for name in fields:
            value = result.get(section, {}).get(name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid {section}.{name}: {path}")
    return result
