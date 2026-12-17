"""Read-only EXP-0004 provenance and split checks shared by the two CLIs."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def manifest_hashes(manifests: Dict[str, Path]) -> Dict[str, str]:
    """Check the complete split membership before applying any sample caps."""
    hashes = {}
    seen = {"family_id": set(), "stem": set()}
    for split, path in manifests.items():
        hashes[split] = sha256_file(path)
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Empty {split} manifest: {path}")
        for field, previous in seen.items():
            if field not in rows[0] and field == "family_id":
                continue  # Legacy directory/CSV datasets can lack geometry IDs.
            values = {(row.get(field) or "").strip() for row in rows}
            if "" in values or previous.intersection(values):
                raise ValueError(f"Empty or cross-split {field} in {split} manifest: {path}")
            previous.update(values)
        audit_path = path.with_name("manifest_audit.json")
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            frozen = audit.get("manifests", {}).get(path.name)
            if frozen and hashes[split] != frozen["sha256"]:
                raise ValueError(f"Frozen manifest SHA-256 mismatch: {path}")
    return hashes


def run_metadata(config: Path, manifests: Dict[str, Path], device: torch.device) -> Dict[str, Any]:
    dirty = _git("status", "--porcelain")
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": None if dirty is None else bool(dirty),
        "config_sha256": sha256_file(config),
        "manifest_sha256": manifest_hashes(manifests),
        "python_version": platform.python_version(),
        # torch.__version__ can be a TorchVersion object, unsafe for weights_only.
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
