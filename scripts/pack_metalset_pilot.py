"""Validate and optionally pack the frozen EXP-0004 MetalSet pilot without compression.

    python -B scripts/pack_metalset_pilot.py --data-root <MetalSet> --dry-run
    python -B scripts/pack_metalset_pilot.py --data-root <MetalSet> --dry-run --verify-decode
    python -B scripts/pack_metalset_pilot.py --data-root <MetalSet> --output <pilot.tar>

Only the four named PNGs of each CSV row are read. No directory discovery, layout
files, machine-specific paths, user names or timestamps enter the archive.
The default dry run reads just the signature and IHDR. Use --verify-decode for
Pillow chunk verification and full pixel decoding in either mode.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import stat
import struct
import sys
import tarfile
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# The standalone packing CLI must also work before installing PyTorch/the package.
if "fd_gnn.run_metadata" in sys.modules:
    from fd_gnn.run_metadata import read_manifest
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fd_gnn"))
    try:
        from run_metadata import read_manifest
    finally:
        sys.path.pop(0)


MANIFEST_DIR = Path(__file__).resolve().parents[1] / "06_Experiments" / "EXP-0004" / "manifests"
SPLIT_SIZES = {"train": 1000, "val": 200, "test": 200}
CHANNELS = {
    "mask_relpath": "pixelILT",
    "litho_relpath": "litho",
    "resist_relpath": "resist",
    "printed_relpath": "printed",
}
PACK_MANIFEST = "pilot_pack_manifest.json"
PNG_PREFIX = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


def read_pilot_manifests(manifest_dir: Path = MANIFEST_DIR) -> Tuple[Dict[str, Any], List[str]]:
    """Return the audited split summary and the exact ordered list of permitted members."""
    names = []
    hashes = {}
    raw_hashes = {}
    counts = {}
    seen = {"family_id": set(), "stem": set()}
    for split, expected in SPLIT_SIZES.items():
        path = manifest_dir / f"pilot_{split}.csv"
        rows, raw_hashes[path.name], hashes[path.name] = read_manifest(path)
        counts[split] = len(rows)
        if len(rows) != expected:
            raise ValueError(f"{path.name}: expected {expected} samples, found {len(rows)}")
        for field, previous in seen.items():
            values = {(row.get(field) or "").strip() for row in rows}
            if "" in values or len(values) != expected:
                raise ValueError(f"{path.name}: missing or duplicate {field}")
            overlap = previous & values
            if overlap:
                raise ValueError(f"{path.name}: cross-split {field} overlap ({len(overlap)})")
            previous.update(values)
        for row in rows:
            stem = row["stem"]
            if not re.fullmatch(r"cell[0-9]+", stem):
                raise ValueError(f"{path.name}: invalid MetalSet stem {stem!r}")
            for column, channel in CHANNELS.items():
                name = row.get(column)
                if name != f"{channel}/{stem}.png":
                    raise ValueError(f"{path.name}: unsafe or mismatched {column} for {stem}: {name!r}")
                names.append(name)
    return {
        "experiment_id": "EXP-0004",
        "data_id": "DATA-0001",
        "split_counts": counts,
        "total_samples": sum(counts.values()),
        "total_png_files": len(names),
        "unique_families": len(seen["family_id"]),
        "cross_split_family_overlap": 0,
        "cross_split_stem_overlap": 0,
        "manifest_sha256": hashes,
        "manifest_raw_sha256": raw_hashes,
    }, names


def _checked_png(
    path: Path, *, read_payload: bool, verify_decode: bool
) -> Tuple[int, Tuple[int, int], Optional[bytes]]:
    # Resolve before reading so a symlink/junction cannot redirect a CSV member.
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0 or path.resolve(strict=True) != path:
        raise ValueError(f"Expected a nonempty regular PNG at {path}")
    raw = None
    if read_payload or verify_decode:
        raw = path.read_bytes()
        if len(raw) != info.st_size:
            raise ValueError(f"PNG size changed while reading {path}")
        header = raw[:33]
    else:
        with path.open("rb", buffering=0) as f:
            header = f.read(33)
    if len(header) != 33 or not header.startswith(PNG_PREFIX):
        raise ValueError(f"Invalid PNG signature or IHDR: {path}")
    width, height = struct.unpack_from(">II", header, 16)
    if not (0 < width < 2**31 and 0 < height < 2**31):
        raise ValueError(f"Invalid PNG dimensions {width}x{height}: {path}")
    if zlib.crc32(header[12:29]) != struct.unpack_from(">I", header, 29)[0]:
        raise ValueError(f"Invalid IHDR CRC: {path}")
    if verify_decode:
        from PIL import Image

        try:
            with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
                image.verify()
            with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
                image.load()
        except (OSError, SyntaxError, ValueError, zlib.error) as exc:
            raise ValueError(f"Unreadable PNG: {path}") from exc
    return info.st_size, (width, height), raw


def _add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    member = tarfile.TarInfo(name=name)
    member.size = len(data)
    archive.addfile(member, io.BytesIO(data))


def _process(
    root: Path, manifest_dir: Path, archive: Optional[tarfile.TarFile], verify_decode: bool,
    *, verify_payload: bool = False,
) -> Dict[str, Any]:
    report, names = read_pilot_manifests(manifest_dir)
    payload = hashlib.sha256()
    size = 0
    dimensions = None
    read_payload = archive is not None or verify_payload
    check = partial(_checked_png, read_payload=read_payload, verify_decode=verify_decode)
    # Bound submitted work as well as worker count on Python versions before 3.14.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(names), 64):
            batch = names[start : start + 64]
            for name, (nbytes, wh, raw) in zip(batch, pool.map(check, (root / n for n in batch))):
                if dimensions is None:
                    dimensions = wh
                elif dimensions != wh:
                    raise ValueError(f"Inconsistent PNG dimensions for {name}: {wh} vs {dimensions}")
                size += nbytes
                if raw is not None:
                    payload.update(hashlib.sha256(raw).digest())
                if archive is not None:
                    _add_bytes(archive, name, raw)
    report.update(total_png_bytes=size, image_size_wh=list(dimensions), verify_decode=verify_decode)
    if read_payload or verify_decode:
        report["payload_sha256"] = payload.hexdigest()
    if archive is not None:
        _add_bytes(archive, PACK_MANIFEST, json.dumps(report, indent=2).encode("utf-8"))
    return report


def pack_pilot(
    data_root: Path,
    output: Optional[Path] = None,
    manifest_dir: Path = MANIFEST_DIR,
    *,
    verify_decode: bool = False,
) -> Dict[str, Any]:
    root = data_root.resolve(strict=True)
    if output is None:
        return _process(root, manifest_dir, None, verify_decode)
    if output.suffix.lower() != ".tar":
        raise ValueError("--output must be an uncompressed .tar file")
    destination = output.resolve()
    if root in destination.parents or manifest_dir.resolve() in destination.parents or output.is_symlink():
        raise ValueError("The output must be outside the read-only source and manifest directories")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # A corrupt or missing PNG must not leave a partial archive or replace a good one.
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "pilot.tar"
        with tarfile.open(staged, mode="w") as archive:
            report = _process(root, manifest_dir, archive, verify_decode)
        staged.replace(destination)
    return report


def _check_pack_report(report: dict, expected: dict, manifest_dir: Path) -> None:
    for key, value in expected.items():
        if key == "manifest_raw_sha256":
            # The producer may have a different checkout. Legacy LF packs omit this field.
            producer = report.get(key, report.get("manifest_sha256"))
            if not isinstance(producer, dict) or producer.keys() != value.keys():
                raise ValueError(f"Pilot pack manifest mismatch: {key}")
            for name, canonical in expected["manifest_sha256"].items():
                lf = (manifest_dir / name).read_bytes().replace(b"\r\n", b"\n")
                if producer[name] not in (canonical, hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()):
                    raise ValueError(f"Pilot pack manifest mismatch: {key} / {name}")
        elif report.get(key) != value:
            raise ValueError(f"Pilot pack manifest mismatch: {key}")


def verify_local_pilot(data_root: Path, manifest_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Rehash the actual SSD payload in frozen CSV order, including on a mount reuse."""
    root = data_root.resolve(strict=True)
    manifest_dir = manifest_dir or MANIFEST_DIR
    report = json.loads((root / PACK_MANIFEST).read_text(encoding="utf-8"))
    local = _process(root, manifest_dir, None, False, verify_payload=True)
    _check_pack_report(report, {k: v for k, v in local.items() if k != "verify_decode"}, manifest_dir)
    return local


def extract_pilot(archive_path: Path, destination: Path, manifest_dir: Path = MANIFEST_DIR) -> Dict[str, Any]:
    """Stream from Drive once. Publish a fresh SSD directory only after checking the entire pack."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    expected, names = read_pilot_manifests(manifest_dir)
    remaining = set(names) | {PACK_MANIFEST}
    digests = {}
    size = 0
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "MetalSet"
        for channel in CHANNELS.values():
            (staged / channel).mkdir(parents=True)
        with tarfile.open(archive_path, mode="r|", bufsize=1024 * 1024) as archive:
            for member in archive:
                # Only regular, unique, exact CSV paths and the root manifest are permitted.
                name = member.name
                if name not in remaining or not member.isfile() or member.size <= 0:
                    raise ValueError(f"Unexpected, duplicate or invalid pilot member: {name!r}")
                remaining.remove(name)
                digest = hashlib.sha256()
                with archive.extractfile(member) as src, (staged / name).open("xb") as dst:
                    for chunk in iter(lambda: src.read(1024 * 1024), b""):
                        digest.update(chunk)
                        dst.write(chunk)
                if name != PACK_MANIFEST:
                    digests[name] = digest.digest()
                    size += member.size
        if remaining:
            raise ValueError(f"Incomplete pilot archive: {len(remaining)} missing members")
        report = json.loads((staged / PACK_MANIFEST).read_text(encoding="utf-8"))
        expected["total_png_bytes"] = size
        expected["payload_sha256"] = hashlib.sha256(b"".join(digests[name] for name in names)).hexdigest()
        _check_pack_report(report, expected, manifest_dir)
        staged.rename(destination)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--verify-decode", action="store_true", help="Also verify and fully decode all PNGs with Pillow.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Check file sizes, PNG signatures and IHDR without packing.")
    mode.add_argument("--output", type=Path, help="Write an uncompressed .tar with payload and manifest hashes.")
    args = parser.parse_args()
    report = pack_pilot(args.data_root, args.output, verify_decode=args.verify_decode)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
