"""Provenance, atomic artifact publication and replay checks for both CLIs and Colab."""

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
import tempfile
from types import SimpleNamespace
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


def _regular(path):
    from .audit_invariants import EvidenceError

    if (path.is_symlink() or path.parent.is_symlink() or not path.is_file()
            or not path.stat().st_size):
        raise EvidenceError(f"Missing, empty or unsafe artifact: {path.name}")


def artifact_bytes(path, expected=None):
    from .audit_invariants import EvidenceError

    try:
        _regular(path)
        data = path.read_bytes()
    except OSError as exc:
        raise EvidenceError(f"Cannot read {path.name}: {exc}") from exc
    if not data or (expected is not None and hashlib.sha256(data).hexdigest() != expected):
        raise EvidenceError(f"Artifact changed: {path.name}")
    return data


def load_verified_checkpoint(
    path: Path, *, expected_sha256: str | None, map_location: str = "cpu",
) -> tuple[dict, str]:
    """Hash exactly the bytes handed to the restricted deserializer."""
    import torch
    from .audit_invariants import EvidenceError

    raw = artifact_bytes(Path(path))
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise EvidenceError(f"Checkpoint SHA-256 mismatch: {path}")
    try:
        payload = torch.load(io.BytesIO(raw), map_location=map_location, weights_only=True)
    except Exception as exc:
        raise EvidenceError(f"Invalid checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvidenceError("Expected checkpoint dictionary")
    return payload, digest


def _publish(path, writer):
    from .audit_invariants import EvidenceError

    if path.is_symlink() or path.parent.is_symlink() or (path.exists() and not path.is_file()):
        raise EvidenceError(f"Unsafe artifact destination: {path}")
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".publish-", delete=False)
    pending = Path(temp.name)
    try:
        with temp:
            writer(temp)
            temp.flush()
            os.fsync(temp.fileno())
        digest = sha256_file(pending)
        os.replace(pending, path)
        return digest
    finally:
        pending.unlink(missing_ok=True)


def publish_checkpoint(path: Path, payload: dict) -> str:
    import torch

    return _publish(Path(path), lambda stream: torch.save(payload, stream))


def write_artifact(path, value):
    raw = json.dumps(value, indent=2, allow_nan=False).encode("utf-8")
    return _publish(path, lambda stream: stream.write(raw))


def strict_json(raw):
    from .audit_invariants import EvidenceError

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise EvidenceError(f"Duplicate JSON key {key}")
            obj[key] = value
        return obj

    def finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise EvidenceError(f"Non-finite JSON number {text}")
        return value

    try:
        return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
    except ValueError as exc:
        raise EvidenceError(f"Invalid JSON evidence: {exc}") from exc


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
EXP0006_COLAB_CONTEXT = "EXP0006_COLAB_CONTEXT"
COLAB_KEYS = (COLAB_CONTEXT, EXP0005_COLAB_CONTEXT, EXP0006_COLAB_CONTEXT)
_CONTEXT_FIELDS = (
    "experiment_id", "stage", "variant", "plan_sha256", "payload_sha256", "effective_config_sha256", "seed",
)
_CONTEXT6 = (*_CONTEXT_FIELDS, "track", "run_id", "eval_split", "matrix_sha256",
             "selection_sha256", "evidence_schema_version", "manifest_dir")


def colab_context():
    keys = [key for key in COLAB_KEYS if key in os.environ]
    if not keys:
        return {}
    if len(keys) != 1:
        raise ValueError("Conflicting Colab experiments")
    key = keys[0]
    context = strict_json(os.environ[key])
    expected = _CONTEXT6 if key == EXP0006_COLAB_CONTEXT else _CONTEXT_FIELDS
    if not isinstance(context, dict) or context.keys() != set(expected):
        raise ValueError("Invalid Colab provenance fields")
    if context["experiment_id"] != ("EXP-0004", "EXP-0005", "EXP-0006")[COLAB_KEYS.index(key)]:
        raise ValueError("Mismatched Colab experiment")
    return context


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

    context = colab_context()
    if context:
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


def require_phase_c(plan_path: Path, git_sha: str, *, experiment_id: str = "EXP-0004",
                    authorization=None, scope=None) -> str:
    """Recheck live authorization and repository state before running, resuming or exporting."""
    raw = plan_path.read_bytes()
    _, plan_hash = frozen_text_hashes(raw)
    lines = raw.decode("utf-8").splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise RuntimeError("Phase C requires Plan frontmatter")
    frontmatter = "\n".join(lines[1:lines.index("---", 1)])
    if experiment_id == "EXP-0006" and re.search(r"(?m)^(?:lifecycle_status|experiment_state):\s*draft\s*$",
                                                   frontmatter):
        raise RuntimeError("Phase C requires an approved, frozen EXP-0006/Plan.md")
    try:
        import yaml
    except ImportError:
        # A missing parser must never turn an unsigned Plan into permission.
        raise RuntimeError("Phase C requires PyYAML to verify the frozen Plan") from None
    plan = yaml.safe_load(frontmatter)
    if (not isinstance(plan, dict)
            or experiment_id not in ("EXP-0004", "EXP-0005", "EXP-0006")
            or plan.get("experiment_id", plan.get("id")) != experiment_id
            or plan.get("experiment_state") not in ("preregistered", "running")
            or plan.get("approval_status") != "approved"
            or not all(plan.get(k) and str(plan[k]).strip() for k in ("approved_by", "approval_ref", "plan_frozen_at"))):
        raise RuntimeError(f"Phase C requires an approved, frozen {experiment_id}/Plan.md")
    if experiment_id in ("EXP-0005", "EXP-0006"):
        if (plan.get("id") != experiment_id or plan.get("type") != "experiment-plan"
                or plan.get("lifecycle_status") != "active" or plan.get("review_status") != "approved"
                or plan.get("approved_by") != "project-lead"
                or plan.get("method_ids") != ["METHOD-0003"] or plan.get("data_ids") != ["DATA-0001"]
                or any(not isinstance(plan.get(k), str) or not plan[k].strip()
                       for k in ("reviewed_by", "approval_ref"))):
            raise RuntimeError(f"Phase C requires {experiment_id} project-lead sign-off")
        frozen = str(plan["plan_frozen_at"])
        try:
            if date.fromisoformat(frozen).isoformat() != frozen:
                raise ValueError
        except ValueError:
            raise RuntimeError("Phase C requires an ISO freeze date (YYYY-MM-DD)") from None
        if experiment_id == "EXP-0006":
            if (plan.get("owner") != "project-lead" or plan.get("authority_scope") != "EXP-0006-only"
                    or plan.get("experiment_ids") != [experiment_id] or frozen > date.today().isoformat()
                    or not plan.get("created_at") or str(plan["created_at"]) > frozen
                    or scope not in ("stage1", "stage2") or not isinstance(plan.get("run_scopes"), list)
                    or scope not in plan["run_scopes"] or not authorization):
                raise RuntimeError("Missing EXP-0006 frozen execution scope or authorization")
            from .exp0006 import check_authorization
            check_authorization(authorization, scope, plan_hash, plan["approval_ref"], frozen, git_sha)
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
            from .audit_invariants import EvidenceError
            raise EvidenceError(f"{label} mismatch: {key}")


ENVIRONMENT = ("python_version", "torch_version", "cuda_version", "gpu_name")


def artifact_path(folder, model, provenance, name):
    # The historical pilot puts several models in the same variant directory.
    prefix = model + "_" if provenance.get("experiment_id") == "EXP-0004" else ""
    return folder / (prefix + name)


def training_identity(model, provenance, effective):
    return effective_config_hash(dict(model=model, provenance=provenance, effective_config=effective))


def _training_paths(folder, model, provenance):
    return [folder / f"{model}_{suffix}" for suffix in ("best.pt", "last.pt", "train_metrics.json")] + [
        artifact_path(folder, model, provenance, "epoch_evidence.jsonl")]


def file_hashes(paths):
    hashes = {}
    for path in paths:
        _regular(path)
        hashes[path.name] = sha256_file(path)
    return hashes


def publish_training_index(folder, model, provenance, summary):
    paths = _training_paths(folder, model, provenance)
    hashes = file_hashes(paths)
    _check_fields(hashes, {paths[i].name: summary[k] for i, k in (
        (0, "checkpoint_sha256"), (1, "last_checkpoint_sha256"), (3, "epoch_evidence_sha256"))}, "published training")
    index = artifact_path(folder, model, provenance, "training_artifacts.json")
    return write_artifact(index, dict(identity_sha256=summary["training_identity_sha256"], sha256=hashes))


def replay_orders(stems, settings, epochs):
    import torch
    from .audit_invariants import stem_digest

    generator = torch.Generator().manual_seed(settings["seed"])
    sampler = torch.utils.data.RandomSampler(stems, generator=generator)
    return [stem_digest(stems[i] for i in sampler) for _ in range(epochs)]


def frozen_stems(manifests, provenance):
    from .audit_invariants import EvidenceError

    splits = []
    for split in ("train", "val"):
        rows, raw, lf = read_manifest(manifests[split])
        if lf != provenance["manifest_sha256"][split] or raw != provenance["manifest_raw_sha256"][split]:
            raise EvidenceError(f"Changed {split} manifest")
        splits.append(tuple(r["stem"] for r in rows))
    return tuple(splits)


def audit_training(folder, model, provenance, config, model_cfg, effective, stems):
    from .audit_invariants import _checked

    return _checked(_audit_training)(folder, model, provenance, config, model_cfg, effective, stems)


def _audit_training(folder, model, provenance, config, model_cfg, effective, stems):
    """Reopen all training artifacts against independently resolved inputs and settings."""
    import torch
    from .audit_invariants import EvidenceError, validate_history

    paths = _training_paths(folder, model, provenance)
    index = artifact_path(folder, model, provenance, "training_artifacts.json")
    raw_index = artifact_bytes(index)
    manifest = strict_json(raw_index)
    hashes = manifest["sha256"]
    if not isinstance(hashes, dict) or set(hashes) != {p.name for p in paths} or not all(hashes.values()):
        raise EvidenceError("Incomplete training artifact index")
    log = strict_json(artifact_bytes(paths[2], hashes[paths[2].name]))
    evidence = artifact_bytes(paths[3], hashes[paths[3].name])
    _check_fields(log, {**provenance, "model": model, "effective_config": effective,
                        "seed": effective["train"]["seed"], "training_identity_sha256": manifest["identity_sha256"],
                        "epoch_evidence_sha256": hashes[paths[3].name], "diagnostic_checkpoint": paths[0].name,
                        "checkpoint_sha256": hashes[paths[0].name], "last_checkpoint_sha256": hashes[paths[1].name],
                        "checkpoint_size": paths[0].stat().st_size, "last_checkpoint_size": paths[1].stat().st_size},
                  "training log")
    train, val = stems
    if config.get("experiment_id") in ("EXP-0005", "EXP-0006") and (len(train), len(val)) != (1000, 200):
        raise EvidenceError("Invalid formal split sizes")
    settings = effective["train"]
    _check_fields(log, {"cache_resized_in_ram": settings["cache_resized_in_ram"],
                        "early_stop_enabled": settings["early_stop"]}, "training settings")
    if config.get("experiment_id") in ("EXP-0005", "EXP-0006"):
        _check_fields(log, {"effective_config_sha256": effective_config_hash(effective),
                            "smoke_test": False}, "formal training")
    epochs = log["epochs_completed"]
    if type(epochs) is not int or not 0 < epochs <= settings["epochs"]:
        raise EvidenceError("Invalid training duration")
    if (not settings["early_stop"] or not log["early_stopped"]) and epochs != settings["epochs"]:
        raise EvidenceError("Incomplete fixed-length training")
    validate_history(log, SimpleNamespace(
        train_stems=train, val_stems=val, pixels=config["data"]["image_size"] ** 2, settings=settings,
        epoch_evidence=[strict_json(line) for line in evidence.splitlines()],
        epoch_order_sha256=replay_orders(train, settings, epochs), identity_sha256=manifest["identity_sha256"],
    ))
    saved = {}
    for path, role, epoch in ((paths[0], "best", log["best_epoch"]), (paths[1], "last", epochs)):
        payload, _ = load_verified_checkpoint(path, expected_sha256=hashes[path.name])
        _check_fields(payload, dict(model_name=model, config=config, model_cfg=model_cfg, effective_config=effective,
                                    epoch=epoch, checkpoint_role=role), path.name)
        _check_fields(payload["provenance"], provenance, path.name)
        _check_fields(log, payload["provenance"], "training provenance")
        if training_identity(model, payload["provenance"], effective) != manifest["identity_sha256"]:
            raise EvidenceError("Checkpoint identity mismatch")
        row = log["history"][epoch - 1]
        _check_fields(payload["val_metrics"], {k: row["val_" + k] for k in
                      ("mse", "nmse", "selection_numerator", "selection_denominator")}, path.name)
        state = payload["model_state_dict"]
        if not state or not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()):
            raise EvidenceError(f"Missing or non-finite weights in {path.name}")
        saved[role] = payload
    return log, saved, {**hashes, index.name: hashlib.sha256(raw_index).hexdigest()}


def _diagnostics(report):
    return {k: v for k, v in report.items() if k.endswith(("_diag", "_diagnostics", "_diagnostic"))}


def start_ledger(folder, model, provenance, identity):
    """The EXP-0005 notebook already creates its ledger before invoking the CLI."""
    if not _runner_ledger(provenance):
        ledger = artifact_path(folder, model, provenance, "events.jsonl")
        event = dict(state="running", identity=identity)
        _publish(ledger, lambda stream: stream.write((json.dumps(event) + "\n").encode()))


def _runner_ledger(record):
    return (record.get("experiment_id") == "EXP-0005" or
            (record.get("experiment_id") == "EXP-0006" and "run_id" in record))


def publish_evaluation(path, report, training_hashes):
    """Finish the acyclic artifact index. EXP-0005's runner owns its event ledger."""
    model = report["model"]
    telemetry = artifact_path(path.parent, model, report, "diagnostics.json")
    index = artifact_path(path.parent, model, report, "artifact_index.json")
    from .audit_invariants import EvidenceError

    if not _runner_ledger(report):
        ledger = artifact_path(path.parent, model, report, "events.jsonl")
        identity = report["training_identity_sha256"]
        events = [strict_json(line) for line in artifact_bytes(ledger).splitlines()]
        if events != [dict(state="running", identity=identity)]:
            raise EvidenceError("Missing or stale running event")
    elif path.exists() or telemetry.exists() or index.exists():
        raise EvidenceError("Refusing to overwrite evaluation artifacts")
    actual = file_hashes([path.parent / name for name in training_hashes])
    _check_fields(actual, training_hashes, "training artifacts at publication")
    hashes = {**training_hashes, path.name: write_artifact(path, report),
              telemetry.name: write_artifact(telemetry, _diagnostics(report))}
    hashes[index.name] = write_artifact(index, dict(sha256=hashes))
    if not _runner_ledger(report):
        completed = dict(state="completed", identity=identity, sha256=hashes)
        with ledger.open("ab") as stream:
            stream.write((json.dumps(completed) + "\n").encode())
    return hashes


def audit_evaluation(path, report, training_hashes):
    from .audit_invariants import EvidenceError

    model = report["model"]
    telemetry = artifact_path(path.parent, model, report, "diagnostics.json")
    index = artifact_path(path.parent, model, report, "artifact_index.json")
    raw = artifact_bytes(index)
    hashes = strict_json(raw)["sha256"]
    actual = file_hashes([path.parent / name for name in training_hashes] + [path, telemetry])
    _check_fields(actual, training_hashes, "training artifacts")
    if actual != hashes:
        raise EvidenceError("Evaluation artifact index mismatch")
    if (strict_json(artifact_bytes(telemetry, hashes[telemetry.name])) != _diagnostics(report)
            or strict_json(artifact_bytes(path, hashes[path.name])) != report):
        raise EvidenceError("Report or diagnostic telemetry mismatch")
    hashes[index.name] = hashlib.sha256(raw).hexdigest()
    if not _runner_ledger(report):
        ledger = artifact_path(path.parent, model, report, "events.jsonl")
        events = [strict_json(line) for line in artifact_bytes(ledger).splitlines()]
        identity = report["training_identity_sha256"]
        if events != [dict(state="running", identity=identity),
                      dict(state="completed", identity=identity, sha256=hashes)]:
            raise EvidenceError("Invalid completion event")
    return hashes


def expected_training_config(config, model_cfg, model, *, cache=None):
    from .train import effective_training_config

    settings = config["train"]
    overrides = dict(seed=int(settings.get("seed", 42)), epochs=int(settings.get("epochs", 50)),
                     batch_size=int(settings.get("batch_size", 8)), lr=float(settings.get("lr", 1e-3)),
                     weight_decay=float(settings.get("weight_decay", 1e-4)),
                     grad_clip=float(settings.get("grad_clip", 1.)), ssim_weight=float(settings.get("ssim_weight", 0.)),
                     early_stop=bool(settings.get("early_stop", True)))
    if config.get("experiment_id") == "EXP-0004":
        # The legacy runner exposes cache as a separate CLI toggle.
        if type(cache) is not bool:
            raise ValueError("Missing training cache setting")
    else:
        cache = bool(settings.get("cache_resized_in_ram", False))
    overrides.update(cache_resized_in_ram=cache, num_workers=0 if cache else int(settings.get("num_workers", 0)))
    return effective_training_config(config, model_cfg, model_name=model, **overrides)


def validate_colab_report(path: Path, case: ColabCase, *, return_bundle=False) -> dict:
    from .audit_invariants import _checked

    if not return_bundle and case.context.get("experiment_id") == "EXP-0005":
        from .exp0005 import validate_report
        return validate_report(path, case, require_completed=True)["result"]
    if case.context.get("experiment_id") == "EXP-0006":
        from .exp0006 import validate_report
        if not return_bundle:
            return validate_report(path, case)["result"]
        return _checked(_colab_bundle)(path, case, True, case.eval_split, len(case.split_keys))
    return _checked(_colab_bundle)(path, case, return_bundle, "test", case.test_samples)


def _colab_bundle(path, case, return_bundle, split, samples):
    """Require a complete split report tied to this training run and actual best checkpoint."""
    from .audit_invariants import EvidenceError

    model = case.model
    exp6 = case.context.get("experiment_id") == "EXP-0006"
    shifted = "shifted_metrics" if exp6 else "shifted_test_metrics"
    folder = case.run_id if exp6 else case.context["variant"]
    if path.name != f"{model}_{split}_eval.json" or path.parent.name != folder:
        raise EvidenceError(f"Unexpected Colab report path: {path}")
    training = path.with_name(f"{model}_train_metrics.json")
    result = strict_json(artifact_bytes(path))
    if "training_identity_sha256" not in result:
        raise EvidenceError("legacy_unverified: missing training identity")
    _check_fields(result, {**case.provenance, "model": model, "split": split}, "evaluation identity")
    root = Path(__file__).resolve().parents[2]
    manifests = case.manifests if exp6 else {s: root / case.config["data"][s + "_manifest"] for s in ("train", "val")}
    effective = expected_training_config(case.config, case.model_cfg, model,
                                         cache=result.get("training_cache_resized_in_ram"))
    train_result, saved, training_hashes = audit_training(
        path.parent, model, case.provenance, case.config, case.model_cfg, effective,
        frozen_stems(manifests, case.provenance))
    hashes = audit_evaluation(path, result, training_hashes)
    _check_fields(result, {k: train_result[k] for k in ENVIRONMENT}, "evaluation environment")
    _check_fields(result, {"training_identity_sha256": train_result["training_identity_sha256"],
                           "checkpoint_epoch": train_result["best_epoch"],
                           "training_cache_resized_in_ram": effective["train"]["cache_resized_in_ram"]}, "selection")
    common = {
        **case.provenance, "checkpoint_sha256": training_hashes[f"{model}_best.pt"], "model": model,
        "target_channel": case.config["data"]["target_channel"],
        "image_size": case.config["data"]["image_size"], "k_cut": case.config["graph"]["k_cut"],
        "resist_sigmoid_head": case.model_cfg["resist_sigmoid_head"],
        "direct_cnn_activation": case.model_cfg.get("direct_cnn_activation"),
        "evaluation_precision": "fp32",
    }
    _check_fields(result, {**common, "split": split, "num_samples": samples,
                           "amp_enabled": False}, path.name)
    _check_fields(train_result, {**common, "smoke_test": False, "amp_enabled": True,
                                 "train_amp": True, "selection_precision": "fp32",
                                 "num_parameters": result["num_parameters"]}, training.name)
    _check_fields(result.get(shifted), {"num_samples": samples}, path.name)
    required_metrics = {
        "metrics": ("mse", "nmse", "nmse_std", "nmse_median", "ssim", "peak_vram_mb", "latency_ms_per_img"),
        shifted: ("nmse",),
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
        _check_fields(diag, {"num_samples": samples}, section)
        if not isinstance(diag.get("worst_stem"), str) or not diag["worst_stem"]:
            raise ValueError(f"Missing {section}.worst_stem: {path}")
    if model in ("c2_g1", "c2_g2"):
        required_metrics["cross_mask_gm_shuffle_diag"] = ("mean_abs_diff",)
    for section, fields in required_metrics.items():
        for name in fields:
            value = result.get(section, {}).get(name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid {section}.{name}: {path}")
    return (result, train_result, saved, hashes) if return_bundle else result
