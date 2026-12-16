#!/usr/bin/env python3
"""Read-only MetalSet dataset auditor and portable manifest generator for DATA-0001 / EXP-0004.

Strictly read-only with respect to ``--data-root``. Scans ``pixelILT/``, ``litho/``,
``resist/``, and ``printed/`` PNG stems, performs stem-naming and layout-geometry
family analysis (canonical D4 + 2D-translation invariance over ``glp/`` when available,
with exact ``pixelILT`` content-hash fallback), generates deterministic family-grouped
80%/10%/10% full splits and zero-leakage pilot subsets using portable forward-slash
relative paths, audits 100 sampled matched quadruples, and writes ``manifest_audit.json``
with exact SHA-256 hashes of all six CSV manifests.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import numpy as np
from PIL import Image


CHANNELS = ("pixelILT", "litho", "resist", "printed")
CSV_HEADER = (
    "stem",
    "mask_relpath",
    "litho_relpath",
    "resist_relpath",
    "printed_relpath",
    "family_id",
)
CELL_INT_RE = re.compile(r"^cell(\d+)$")
D4_TRANSFORMS = (
    lambda x, y: (x, y),
    lambda x, y: (-y, x),
    lambda x, y: (-x, -y),
    lambda x, y: (y, -x),
    lambda x, y: (-x, y),
    lambda x, y: (x, -y),
    lambda x, y: (y, x),
    lambda x, y: (-y, -x),
)
GLP_IGNORED_PREFIXES = ("BEGIN", "EQUV", "CNAME", "LEVEL", "CELL", "ENDMSG")


def stem_sort_key(stem: str) -> tuple[int, str, int, str]:
    """Natural sort key that orders cell<N> numerically and falls back lexicographically."""
    match = CELL_INT_RE.match(stem)
    if match:
        return (0, "cell", int(match.group(1)), stem)
    return (1, stem, -1, stem)


def scan_png_directory(directory: Path) -> tuple[set[str], int, list[str]]:
    """Return (unique_png_stems, total_entries, non_png_filenames) for a direct directory."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Required dataset subdirectory not found: {directory}")
    stems: set[str] = set()
    non_png: list[str] = []
    total_entries = 0
    for entry in directory.iterdir():
        total_entries += 1
        if entry.is_file() and entry.suffix.lower() == ".png":
            stems.add(entry.stem)
        else:
            non_png.append(entry.name)
    non_png.sort()
    return stems, total_entries, non_png


def _canonicalize_polygon_ring(
    pts: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    """Canonicalize cyclic vertex order and orientation of a closed polygon ring."""
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if not pts:
        return ()
    best: tuple[tuple[int, int], ...] | None = None
    for seq in (pts, pts[::-1]):
        min_pt = min(seq)
        for idx, pt in enumerate(seq):
            if pt == min_pt:
                cand = seq[idx:] + seq[:idx]
                if best is None or cand < best:
                    best = cand
    assert best is not None
    return best


def canonical_glp_d4_translation_signature(
    raw_bytes: bytes,
) -> tuple[str, str, int, list[str]]:
    """Compute exact GLP SHA-256 and canonical D4+translation geometry SHA-256.

    Returns ``(exact_sha256, d4t_sha256, shape_count, unknown_directives)``.
    """
    exact_sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")

    polygons: list[tuple[str, str, tuple[tuple[int, int], ...]]] = []
    unknown_directives: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "RECT" and len(parts) >= 7:
            polarity, layer = parts[1], parts[2]
            x, y, w, h = int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6])
            pts = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
            polygons.append((polarity, layer, pts))
        elif cmd == "PGON" and len(parts) >= 5:
            polarity, layer = parts[1], parts[2]
            coords = [int(tok) for tok in parts[3:]]
            if len(coords) % 2 != 0:
                unknown_directives.append(f"ODD_PGON_COORDS:{len(coords)}")
                continue
            pts = tuple(
                (coords[i], coords[i + 1]) for i in range(0, len(coords), 2)
            )
            polygons.append((polarity, layer, pts))
        elif cmd in GLP_IGNORED_PREFIXES:
            continue
        else:
            unknown_directives.append(cmd)

    if not polygons:
        d4t_payload = f"EMPTY_GLP:{exact_sha}"
    else:
        best_repr: tuple[tuple[str, str, tuple[tuple[int, int], ...]], ...] | None = None
        for tf in D4_TRANSFORMS:
            transformed = [
                (pol, lay, tuple(tf(x, y) for x, y in pts))
                for pol, lay, pts in polygons
            ]
            min_x = min(x for _, _, pts in transformed for x, _ in pts)
            min_y = min(y for _, _, pts in transformed for _, y in pts)
            normalized = tuple(
                sorted(
                    (
                        pol,
                        lay,
                        _canonicalize_polygon_ring(
                            tuple((x - min_x, y - min_y) for x, y in pts)
                        ),
                    )
                    for pol, lay, pts in transformed
                )
            )
            if best_repr is None or normalized < best_repr:
                best_repr = normalized
        assert best_repr is not None
        d4t_payload = json.dumps(best_repr, separators=(",", ":"))

    d4t_sha = hashlib.sha256(d4t_payload.encode("ascii")).hexdigest()
    return exact_sha, d4t_sha, len(polygons), unknown_directives


def analyze_stem_naming(stems: list[str]) -> dict[str, Any]:
    """Inspect stem naming structure to verify whether filenames carry family prefixes."""
    pattern_counts: Counter[str] = Counter()
    cell_ints: list[int] = []
    non_cell_stems: list[str] = []

    for stem in stems:
        sig = re.sub(r"\d+", "#", stem)
        pattern_counts[sig] += 1
        match = CELL_INT_RE.match(stem)
        if match:
            cell_ints.append(int(match.group(1)))
        else:
            non_cell_stems.append(stem)

    info: dict[str, Any] = {
        "total_matched_stems": len(stems),
        "signature_counts": dict(pattern_counts.most_common()),
        "all_match_flat_cell_int": len(non_cell_stems) == 0 and len(cell_ints) > 0,
        "non_cell_int_count": len(non_cell_stems),
        "filename_contains_family_delimiter": any(
            ("_" in s or "-" in s) for s in stems
        ),
    }
    if cell_ints:
        cell_ints.sort()
        min_idx, max_idx = cell_ints[0], cell_ints[-1]
        expected_span = max_idx - min_idx + 1
        info["cell_int_min"] = min_idx
        info["cell_int_max"] = max_idx
        info["cell_int_missing_gaps_in_span"] = expected_span - len(cell_ints)
    return info


def extract_families(
    data_root: Path,
    matched_stems: list[str],
    workers: int = 16,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign a leakage-resistant ``family_id`` to every matched stem.

    Uses canonical D4 + 2D-translation-invariant polygon signatures from ``glp/<stem>.glp``
    when ``glp/`` covers all matched stems. Falls back to filename prefix (if structured)
    or exact ``pixelILT/<stem>.png`` SHA-256 content hash when ``glp/`` is unavailable.
    """
    glp_dir = data_root / "glp"
    glp_available = glp_dir.is_dir() and all(
        (glp_dir / f"{stem}.glp").is_file() for stem in matched_stems[: min(32, len(matched_stems))]
    )

    if glp_available:
        missing_glp = [s for s in matched_stems if not (glp_dir / f"{s}.glp").is_file()]
        if missing_glp:
            glp_available = False

    if glp_available:
        def _process_glp(stem: str) -> tuple[str, str, str, int, list[str]]:
            raw = (glp_dir / f"{stem}.glp").read_bytes()
            exact_sha, d4t_sha, shape_cnt, unknown = canonical_glp_d4_translation_signature(raw)
            return stem, exact_sha, d4t_sha, shape_cnt, unknown

        results: dict[str, tuple[str, str, int, list[str]]] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for stem, exact_sha, d4t_sha, shape_cnt, unknown in pool.map(
                _process_glp, matched_stems
            ):
                results[stem] = (exact_sha, d4t_sha, shape_cnt, unknown)

        exact_groups: dict[str, list[str]] = defaultdict(list)
        d4t_groups: dict[str, list[str]] = defaultdict(list)
        prefix_to_full_sha: dict[str, str] = {}
        unknown_counter: Counter[str] = Counter()
        stem_to_family: dict[str, str] = {}

        for stem in matched_stems:
            exact_sha, d4t_sha, _, unknown = results[stem]
            for token in unknown:
                unknown_counter[token] += 1
            fam_id = f"glp_d4t_{d4t_sha[:16]}"
            if fam_id in prefix_to_full_sha and prefix_to_full_sha[fam_id] != d4t_sha:
                raise RuntimeError(f"16-hex SHA prefix collision detected for {fam_id}")
            prefix_to_full_sha[fam_id] = d4t_sha
            stem_to_family[stem] = fam_id
            exact_groups[exact_sha].append(stem)
            d4t_groups[fam_id].append(stem)

        # Find groups where multiple distinct exact GLP files collapse under D4+translation
        d4t_merged_examples: list[dict[str, Any]] = []
        d4t_merged_group_count = 0
        d4t_merged_sample_count = 0
        for fam_id in sorted(d4t_groups.keys()):
            members = d4t_groups[fam_id]
            distinct_exact = sorted({results[m][0][:12] for m in members})
            if len(distinct_exact) > 1:
                d4t_merged_group_count += 1
                d4t_merged_sample_count += len(members)
                if len(d4t_merged_examples) < 10:
                    d4t_merged_examples.append(
                        {
                            "family_id": fam_id,
                            "member_count": len(members),
                            "distinct_exact_glp_count": len(distinct_exact),
                            "sample_members": members[:8],
                        }
                    )

        exact_multi = [m for m in exact_groups.values() if len(m) > 1]
        d4t_multi = [m for m in d4t_groups.values() if len(m) > 1]
        size_hist = Counter(len(m) for m in d4t_groups.values())
        largest_families = sorted(
            ((len(members), fam_id, members[:10]) for fam_id, members in d4t_groups.items()),
            key=lambda item: (-item[0], item[1]),
        )[:10]

        summary: dict[str, Any] = {
            "rule_name": "glp_d4_translation_canonical_sha256",
            "rationale": (
                "All 16,422 MetalSet stems use flat opaque sequential names (cell0..cell16753) "
                "with no layout/cell prefix delimiter and uniform GLP header (CNAME Temp_Top, LEVEL M1). "
                "Content inspection reveals extensive exact layout duplicates and exact translated/dihedral "
                "copies scattered across non-adjacent cell indices. Grouping by canonical D4 (8 rotations/reflections) "
                "+ 2D-translation-normalized GLP polygon geometry prevents both exact-duplicate leakage and "
                "translation/symmetry leakage into shift-equivariant models."
            ),
            "family_id_format": "glp_d4t_<first_16_hex_of_canonical_sha256>",
            "unknown_glp_directives_count": sum(unknown_counter.values()),
            "unknown_glp_directives": dict(unknown_counter),
            "unique_exact_glp_count": len(exact_groups),
            "exact_glp_multi_member_group_count": len(exact_multi),
            "exact_glp_samples_in_multi_member_groups": sum(len(m) for m in exact_multi),
            "unique_family_count": len(d4t_groups),
            "family_multi_member_group_count": len(d4t_multi),
            "family_samples_in_multi_member_groups": sum(len(m) for m in d4t_multi),
            "d4_or_translation_merged_group_count": d4t_merged_group_count,
            "d4_or_translation_merged_sample_count": d4t_merged_sample_count,
            "d4_or_translation_merged_examples": d4t_merged_examples,
            "max_family_size": max(size_hist.keys()) if size_hist else 0,
            "family_size_histogram": {str(k): size_hist[k] for k in sorted(size_hist.keys())},
            "largest_families": [
                {"family_id": fid, "member_count": cnt, "sample_members": mems}
                for cnt, fid, mems in largest_families
            ],
        }
        return stem_to_family, summary

    # Fallback when glp/ is absent: structured filename prefix if present, else exact pixelILT SHA-256.
    has_delim = any(("_" in s or "-" in s) for s in matched_stems)
    if has_delim:
        stem_to_family = {
            s: re.split(r"[_-]", s, maxsplit=1)[0] for s in matched_stems
        }
        fam_groups: dict[str, list[str]] = defaultdict(list)
        for s, f in stem_to_family.items():
            fam_groups[f].append(s)
        summary = {
            "rule_name": "filename_prefix_fallback",
            "rationale": "glp/ directory unavailable; grouped by filename prefix before first delimiter.",
            "unique_family_count": len(fam_groups),
            "max_family_size": max(len(v) for v in fam_groups.values()) if fam_groups else 0,
        }
        return stem_to_family, summary

    px_dir = data_root / "pixelILT"

    def _hash_px(stem: str) -> tuple[str, str]:
        digest = hashlib.sha256((px_dir / f"{stem}.png").read_bytes()).hexdigest()
        return stem, f"pxilt_sha_{digest[:16]}"

    stem_to_family = {}
    fam_groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for stem, fam_id in pool.map(_hash_px, matched_stems):
            stem_to_family[stem] = fam_id
            fam_groups[fam_id].append(stem)

    summary = {
        "rule_name": "pixelILT_content_sha256_fallback",
        "rationale": (
            "glp/ directory unavailable and stems lack delimiters; grouped by exact "
            "pixelILT PNG SHA-256 content hash to eliminate exact-duplicate leakage."
        ),
        "unique_family_count": len(fam_groups),
        "max_family_size": max(len(v) for v in fam_groups.values()) if fam_groups else 0,
    }
    return stem_to_family, summary


def make_grouped_splits(
    matched_stems: list[str],
    stem_to_family: dict[str, str],
    seed: int = 42,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
) -> tuple[list[str], list[str], list[str]]:
    """Deterministically partition stems into train/val/test with zero family overlap."""
    family_to_stems: dict[str, list[str]] = defaultdict(list)
    for stem in matched_stems:
        family_to_stems[stem_to_family[stem]].append(stem)
    for fam in family_to_stems:
        family_to_stems[fam].sort(key=stem_sort_key)

    families = sorted(family_to_stems.keys())
    rng = random.Random(seed)
    rng.shuffle(families)

    total = len(matched_stems)
    target_train = round(total * train_frac)
    target_val = round(total * val_frac)

    train_stems: list[str] = []
    val_stems: list[str] = []
    test_stems: list[str] = []

    idx = 0
    # Fill train until adding the next family moves further from target_train
    while idx < len(families):
        fam_stems = family_to_stems[families[idx]]
        if len(train_stems) >= target_train:
            break
        if len(train_stems) > 0 and abs((len(train_stems) + len(fam_stems)) - target_train) > abs(
            len(train_stems) - target_train
        ):
            break
        train_stems.extend(fam_stems)
        idx += 1

    # Fill val until adding the next family moves further from target_val
    while idx < len(families):
        fam_stems = family_to_stems[families[idx]]
        if len(val_stems) >= target_val:
            break
        if len(val_stems) > 0 and abs((len(val_stems) + len(fam_stems)) - target_val) > abs(
            len(val_stems) - target_val
        ):
            break
        val_stems.extend(fam_stems)
        idx += 1

    # Remaining families go to test
    while idx < len(families):
        test_stems.extend(family_to_stems[families[idx]])
        idx += 1

    train_stems.sort(key=stem_sort_key)
    val_stems.sort(key=stem_sort_key)
    test_stems.sort(key=stem_sort_key)
    return train_stems, val_stems, test_stems


def sample_pilot_subset(
    split_stems: list[str],
    stem_to_family: dict[str, str],
    target_count: int,
    seed: int,
) -> list[str]:
    """Deterministically sample ``target_count`` stems from a split, preferring 1 stem per family."""
    if target_count > len(split_stems):
        raise ValueError(
            f"Requested pilot count {target_count} exceeds split size {len(split_stems)}"
        )

    family_to_stems: dict[str, list[str]] = defaultdict(list)
    for stem in split_stems:
        family_to_stems[stem_to_family[stem]].append(stem)
    for fam in family_to_stems:
        family_to_stems[fam].sort(key=stem_sort_key)

    families = sorted(family_to_stems.keys())
    rng = random.Random(seed)
    rng.shuffle(families)

    selected: list[str] = []
    # First pass: draw at most one deterministic representative per unique layout family
    for fam in families:
        if len(selected) >= target_count:
            break
        selected.append(family_to_stems[fam][0])

    # Fallback pass only if split had fewer unique families than target_count
    if len(selected) < target_count:
        chosen = set(selected)
        remaining = [s for s in split_stems if s not in chosen]
        rng.shuffle(remaining)
        selected.extend(remaining[: target_count - len(selected)])

    selected.sort(key=stem_sort_key)
    return selected


def verify_leakage_and_subsets(
    full_splits: dict[str, list[str]],
    pilot_splits: dict[str, list[str]],
    stem_to_family: dict[str, str],
) -> dict[str, Any]:
    """Verify strict zero cross-split family/stem overlap and pilot subset containment."""
    def _pairwise_overlaps(splits: dict[str, list[str]]) -> tuple[dict[str, int], dict[str, int]]:
        names = ("train", "val", "test")
        fam_sets = {k: {stem_to_family[s] for s in splits[k]} for k in names}
        stem_sets = {k: set(splits[k]) for k in names}
        fam_ov: dict[str, int] = {}
        stem_ov: dict[str, int] = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                key = f"{a}_vs_{b}"
                fam_ov[key] = len(fam_sets[a] & fam_sets[b])
                stem_ov[key] = len(stem_sets[a] & stem_sets[b])
        return fam_ov, stem_ov

    full_fam_ov, full_stem_ov = _pairwise_overlaps(full_splits)
    pilot_fam_ov, pilot_stem_ov = _pairwise_overlaps(pilot_splits)

    total_fam_overlap = sum(full_fam_ov.values()) + sum(pilot_fam_ov.values())
    total_stem_overlap = sum(full_stem_ov.values()) + sum(pilot_stem_ov.values())
    pilot_subset_ok = all(
        set(pilot_splits[k]).issubset(set(full_splits[k])) for k in ("train", "val", "test")
    )

    if total_fam_overlap != 0:
        raise AssertionError(f"Family leakage detected: full={full_fam_ov}, pilot={pilot_fam_ov}")
    if total_stem_overlap != 0:
        raise AssertionError(f"Stem overlap detected: full={full_stem_ov}, pilot={pilot_stem_ov}")
    if not pilot_subset_ok:
        raise AssertionError("Pilot split is not a strict subset of its corresponding full split")

    return {
        "cross_split_family_overlap": total_fam_overlap,
        "cross_split_stem_overlap": total_stem_overlap,
        "full_family_overlap_breakdown": full_fam_ov,
        "pilot_family_overlap_breakdown": pilot_fam_ov,
        "pilot_subset_of_full_verified": pilot_subset_ok,
    }


def write_manifest_csv(
    out_path: Path,
    stems: list[str],
    stem_to_family: dict[str, str],
) -> dict[str, Any]:
    """Write a portable LF-terminated relative-path CSV manifest and return hash metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        for stem in stems:
            mask_rel = f"pixelILT/{stem}.png"
            litho_rel = f"litho/{stem}.png"
            resist_rel = f"resist/{stem}.png"
            printed_rel = f"printed/{stem}.png"
            fam_id = stem_to_family[stem]
            for rel in (mask_rel, litho_rel, resist_rel, printed_rel):
                if "\\" in rel or ":" in rel or rel.startswith("/"):
                    raise ValueError(f"Non-portable path generated: {rel}")
            writer.writerow([stem, mask_rel, litho_rel, resist_rel, printed_rel, fam_id])

    raw = out_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    unique_fams = len({stem_to_family[s] for s in stems})
    return {
        "filename": out_path.name,
        "row_count": len(stems),
        "unique_family_count": unique_fams,
        "size_bytes": len(raw),
        "sha256": sha256,
    }


def audit_sampled_quadruples(
    data_root: Path,
    matched_stems: list[str],
    sample_size: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit ``sample_size`` deterministic matched quadruples for image integrity and pixel stats."""
    n = min(sample_size, len(matched_stems))
    rng = random.Random(seed + 10)
    sampled_stems = sorted(rng.sample(matched_stems, n), key=stem_sort_key)

    stats: dict[str, Any] = {}
    for ch in CHANNELS:
        stats[ch] = {
            "sampled_count": n,
            "corrupt_count": 0,
            "sizes": set(),
            "pil_modes": set(),
            "dtypes": set(),
            "channels": set(),
            "hist": np.zeros(256, dtype=np.int64),
            "pixel_count": 0,
            "sum_val": 0.0,
            "sum_sq": 0.0,
            "per_image_means": [],
            "per_image_unique_counts": [],
        }

    resist_printed_exact = 0
    resist_printed_mad_sum = 0.0
    litho_resist_mad_sum = 0.0

    for stem in sampled_stems:
        arrays: dict[str, np.ndarray] = {}
        for ch in CHANNELS:
            fp = data_root / ch / f"{stem}.png"
            st = stats[ch]
            try:
                with Image.open(fp) as im:
                    im.load()
                    st["sizes"].add((im.width, im.height))
                    st["pil_modes"].add(im.mode)
                    arr = np.asarray(im)
            except Exception:
                st["corrupt_count"] += 1
                continue

            arrays[ch] = arr
            st["dtypes"].add(str(arr.dtype))
            ch_count = 1 if arr.ndim == 2 else int(arr.shape[2])
            st["channels"].add(ch_count)

            flat = arr.ravel()
            if arr.dtype == np.uint8:
                st["hist"] += np.bincount(flat, minlength=256)
            arr_f64 = flat.astype(np.float64)
            st["pixel_count"] += int(arr_f64.size)
            st["sum_val"] += float(arr_f64.sum())
            st["sum_sq"] += float(np.square(arr_f64).sum())
            st["per_image_means"].append(float(arr_f64.mean()))
            st["per_image_unique_counts"].append(int(np.unique(flat).size))

        if "resist" in arrays and "printed" in arrays:
            r_arr = arrays["resist"]
            p_arr = arrays["printed"]
            if np.array_equal(r_arr, p_arr):
                resist_printed_exact += 1
            resist_printed_mad_sum += float(
                np.abs(r_arr.astype(np.float64) - p_arr.astype(np.float64)).mean()
            )
        if "litho" in arrays and "resist" in arrays:
            l_arr = arrays["litho"]
            r_arr = arrays["resist"]
            litho_resist_mad_sum += float(
                np.abs(l_arr.astype(np.float64) - r_arr.astype(np.float64)).mean()
            )

    channel_reports: dict[str, Any] = {}
    for ch in CHANNELS:
        st = stats[ch]
        pix = max(1, st["pixel_count"])
        mean_u8 = st["sum_val"] / pix
        var_u8 = max(0.0, (st["sum_sq"] / pix) - (mean_u8 * mean_u8))
        std_u8 = float(np.sqrt(var_u8))

        nonzero_vals = np.nonzero(st["hist"])[0].tolist()
        u8_min = int(nonzero_vals[0]) if nonzero_vals else None
        u8_max = int(nonzero_vals[-1]) if nonzero_vals else None
        inter_pixels = int(st["hist"][1:255].sum())
        inter_frac = inter_pixels / pix

        if len(nonzero_vals) <= 16:
            vals_summary: Any = nonzero_vals
        else:
            vals_summary = {
                "first_10": nonzero_vals[:10],
                "last_10": nonzero_vals[-10:],
            }

        channel_reports[ch] = {
            "sampled_count": st["sampled_count"],
            "corrupt_count": st["corrupt_count"],
            "image_sizes_wh": [list(sz) for sz in sorted(st["sizes"])],
            "pil_modes": sorted(st["pil_modes"]),
            "dtypes": sorted(st["dtypes"]),
            "channel_counts": sorted(st["channels"]),
            "uint8_min": u8_min,
            "uint8_max": u8_max,
            "uint8_mean": round(mean_u8, 6),
            "uint8_std": round(std_u8, 6),
            "norm01_min": round(u8_min / 255.0, 6) if u8_min is not None else None,
            "norm01_max": round(u8_max / 255.0, 6) if u8_max is not None else None,
            "norm01_mean": round(mean_u8 / 255.0, 6),
            "norm01_std": round(std_u8 / 255.0, 6),
            "per_image_mean_uint8_min": round(min(st["per_image_means"]), 6)
            if st["per_image_means"]
            else None,
            "per_image_mean_uint8_max": round(max(st["per_image_means"]), 6)
            if st["per_image_means"]
            else None,
            "global_unique_value_count": len(nonzero_vals),
            "per_image_unique_count_min": min(st["per_image_unique_counts"])
            if st["per_image_unique_counts"]
            else None,
            "per_image_unique_count_max": max(st["per_image_unique_counts"])
            if st["per_image_unique_counts"]
            else None,
            "per_image_unique_count_mean": round(
                float(np.mean(st["per_image_unique_counts"])), 4
            )
            if st["per_image_unique_counts"]
            else None,
            "is_binary_0_255": set(nonzero_vals).issubset({0, 255}),
            "intermediate_pixel_fraction_1_to_254": round(inter_frac, 6),
            "observed_unique_values": vals_summary,
        }

    return {
        "sample_size": n,
        "sampling_seed": seed + 10,
        "sampled_stems_first_10": sampled_stems[:10],
        "sampled_stems_last_10": sampled_stems[-10:],
        "sampled_stems": sampled_stems,
        "channels": channel_reports,
        "cross_channel_checks": {
            "resist_vs_printed_exact_equal_count": resist_printed_exact,
            "resist_vs_printed_mean_abs_diff_uint8": round(
                resist_printed_mad_sum / max(1, n), 6
            ),
            "litho_vs_resist_mean_abs_diff_uint8": round(
                litho_resist_mad_sum / max(1, n), 6
            ),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only MetalSet auditor and portable CSV manifest generator."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to read-only MetalSet root directory containing pixelILT/, litho/, resist/, printed/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for the 6 CSV manifests and manifest_audit.json.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed (default: 42).")
    parser.add_argument("--pilot-train", type=int, default=1000, help="Pilot train row count (default: 1000).")
    parser.add_argument("--pilot-val", type=int, default=200, help="Pilot val row count (default: 200).")
    parser.add_argument("--pilot-test", type=int, default=200, help="Pilot test row count (default: 200).")
    parser.add_argument(
        "--stats-sample-size",
        type=int,
        default=100,
        help="Number of matched quadruples sampled for image/pixel statistics (default: 100).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Thread pool workers for read-only GLP geometry scanning (default: 16).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root: Path = args.data_root
    out_dir: Path = args.out_dir

    if not data_root.is_dir():
        raise FileNotFoundError(f"--data-root does not exist or is not a directory: {data_root}")

    # 1. Scan all 4 required PNG directories
    channel_stems: dict[str, set[str]] = {}
    directory_counts: dict[str, Any] = {}
    for ch in CHANNELS:
        stems, total_entries, non_png = scan_png_directory(data_root / ch)
        channel_stems[ch] = stems
        directory_counts[ch] = {
            "total_entries": total_entries,
            "png_count": len(stems),
            "non_png_count": len(non_png),
            "non_png_files": non_png[:20],
        }

    # Optional non-image sibling count for GLP if present
    glp_dir = data_root / "glp"
    if glp_dir.is_dir():
        glp_files = [e.name for e in glp_dir.iterdir() if e.is_file() and e.suffix.lower() == ".glp"]
        directory_counts["glp"] = {"glp_count": len(glp_files)}

    matched_set = set.intersection(*(channel_stems[ch] for ch in CHANNELS))
    union_set = set.union(*(channel_stems[ch] for ch in CHANNELS))
    matched_stems = sorted(matched_set, key=stem_sort_key)
    unmatched_stems = sorted(union_set - matched_set, key=stem_sort_key)

    unmatched_by_pattern: dict[str, list[str]] = defaultdict(list)
    for stem in unmatched_stems:
        present = [ch for ch in CHANNELS if stem in channel_stems[ch]]
        key = "+".join(present)
        unmatched_by_pattern[key].append(stem)

    # 2. Stem naming analysis and leakage-resistant family_id extraction
    stem_naming = analyze_stem_naming(matched_stems)
    stem_to_family, family_summary = extract_families(
        data_root=data_root, matched_stems=matched_stems, workers=args.workers
    )

    # 3. Deterministic grouped 80/10/10 split + zero-leakage pilot subsets
    full_train, full_val, full_test = make_grouped_splits(
        matched_stems=matched_stems,
        stem_to_family=stem_to_family,
        seed=args.seed,
        train_frac=0.80,
        val_frac=0.10,
    )
    pilot_train = sample_pilot_subset(full_train, stem_to_family, args.pilot_train, seed=args.seed + 1)
    pilot_val = sample_pilot_subset(full_val, stem_to_family, args.pilot_val, seed=args.seed + 2)
    pilot_test = sample_pilot_subset(full_test, stem_to_family, args.pilot_test, seed=args.seed + 3)

    full_splits = {"train": full_train, "val": full_val, "test": full_test}
    pilot_splits = {"train": pilot_train, "val": pilot_val, "test": pilot_test}
    leakage_report = verify_leakage_and_subsets(full_splits, pilot_splits, stem_to_family)

    # 4. Write all 6 portable CSV manifests and record exact SHA-256 hashes
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_specs = (
        ("full_train.csv", full_train),
        ("full_val.csv", full_val),
        ("full_test.csv", full_test),
        ("pilot_train.csv", pilot_train),
        ("pilot_val.csv", pilot_val),
        ("pilot_test.csv", pilot_test),
    )
    manifests_meta: dict[str, Any] = {}
    for fname, stems_list in manifest_specs:
        meta = write_manifest_csv(out_dir / fname, stems_list, stem_to_family)
        manifests_meta[fname] = meta

    # 5. Sample 100 matched quadruples and compute image/pixel statistics
    pixel_stats = audit_sampled_quadruples(
        data_root=data_root,
        matched_stems=matched_stems,
        sample_size=args.stats_sample_size,
        seed=args.seed,
    )

    # 6. Write manifest_audit.json
    total_matched = len(matched_stems)
    audit_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_id": "DATA-0001",
        "experiment_id": "EXP-0004",
        "dataset_dir_name": data_root.name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script_relpath": "scripts/audit_metalset.py",
        "csv_header": list(CSV_HEADER),
        "portable_relative_paths_verified": True,
        "split_policy": {
            "seed": args.seed,
            "pilot_seeds": {
                "pilot_train": args.seed + 1,
                "pilot_val": args.seed + 2,
                "pilot_test": args.seed + 3,
            },
            "target_fractions": {"train": 0.80, "val": 0.10, "test": 0.10},
            "pilot_sampling_policy": (
                "Deterministic 1-representative-per-unique-family draw strictly inside each "
                "full split (train/val/test), preserving zero cross-split family overlap and "
                "eliminating intra-pilot exact/symmetry duplication."
            ),
            "observed_full_fractions": {
                "train": round(len(full_train) / max(1, total_matched), 6),
                "val": round(len(full_val) / max(1, total_matched), 6),
                "test": round(len(full_test) / max(1, total_matched), 6),
            },
        },
        "inventory": {
            "directory_counts": directory_counts,
            "four_way_matched_count": total_matched,
            "four_way_union_count": len(union_set),
            "unmatched_total_count": len(unmatched_stems),
            "unmatched_by_presence_pattern": {
                k: {"count": len(v), "stems": v}
                for k, v in sorted(unmatched_by_pattern.items())
            },
        },
        "stem_naming_analysis": stem_naming,
        "family_grouping": family_summary,
        "leakage_assertions": leakage_report,
        "manifests": manifests_meta,
        "sampled_pixel_stats": pixel_stats,
        "epistemic_boundary_note": (
            "Audit verifies directory inventory, layout-geometry duplication/symmetry grouping, "
            "portable manifest integrity, and encoded uint8 PNG statistics only. Per EV-0007, "
            "optical conditions alpha remain absent and physical units / simulator provenance of "
            "local PNGs remain unverified."
        ),
    }

    audit_path = out_dir / "manifest_audit.json"
    audit_path.write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Audit complete. Matched 4-way quadruples: {total_matched} (unmatched: {len(unmatched_stems)})")
    print(f"Unique families ({family_summary['rule_name']}): {family_summary['unique_family_count']}")
    print(f"Cross-split family overlap: {leakage_report['cross_split_family_overlap']}")
    for fname, meta in manifests_meta.items():
        print(
            f"  {fname:16s} rows={meta['row_count']:5d}  families={meta['unique_family_count']:5d}  sha256={meta['sha256']}"
        )
    print(f"Wrote audit report: {audit_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
