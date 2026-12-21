"""Rebuild evaluation scores from immutable observations. No runner dependencies."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
import math
import re
import statistics
import struct
import sys
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache, wraps

from .metrics import DIAGNOSTIC_PHASES, DIAGNOSTIC_SHIFTS, cross_family_donors


EPS = Fraction(1, 10**12)
ULP = sys.float_info.epsilon
BANDS = ("dc_mse", "ac_mse", "in_band_mse", "out_of_band_mse")
BASE = ("squared_error_sum_fp64", "target_energy_fp64", "shifted_squared_error_sum_fp64", *BANDS)
SHUFFLE_BASE = ("delta_squared_sum_fp64", "shuffled_squared_error_sum_fp64")
INPUT_FIELDS = ("split", "target_channel", "stem", "family_id", "mask_sha256", "target_sha256",
                "target_energy_fp64", "target_min", "target_max", "height", "width")


@dataclass(frozen=True)
class AuditSpec:
    experiment_id: str
    split: str
    target_channel: str
    keys: tuple[tuple[str, str], ...]
    image_shape: tuple[int, int]
    has_modes: bool
    has_context: bool
    constant_context: bool
    # Supplied by preprocessing, never inferred from a candidate report.
    frozen_inputs: tuple[dict, ...] | None = None
    k_cut: int | None = None
    require_w3: bool = False


class EvidenceError(ValueError):
    """Malformed, incomplete or internally inconsistent evidence."""


def _checked(fn):
    @wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except EvidenceError:
            raise
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError, OSError, RuntimeError) as exc:
            raise EvidenceError(f"{fn.__name__}: {exc}") from exc
    return checked


def _require(condition, message):
    if not condition:
        raise EvidenceError(message)


def _num(x, name, minimum=0):
    _require(type(x) in (int, float) and math.isfinite(x) and (minimum is None or x >= minimum),
             f"Invalid {name}")
    return float(x)


def _int(x, name):
    _require(type(x) is int and x >= 0, f"Invalid integer {name}")
    return x


def _close(a, b, name, *, fft=False):
    tol = (1e-12 if fft else 32 * ULP) * max(abs(a), abs(b), 1e-300)
    _require(math.isfinite(a) and math.isfinite(b) and abs(a - b) <= (min(1e-12, tol) if fft else tol),
             f"Inconsistent {name}: {a} vs {b}")


def _fields(data, expected, *, display=False):
    for name, value in expected.items():
        actual = data[name]
        if isinstance(value, dict):
            _require(type(actual) is dict and actual.keys() == value.keys(), f"Invalid fields in {name}")
            _fields(actual, value)
        elif type(value) is float:
            number = _num(actual, name, None)
            if display and number == round(value, 6):
                continue
            _close(number, value, name)
        else:
            _require(type(actual) is type(value) and actual == value, f"Inconsistent {name}")


def _raw(row, key):
    value = _num(row[key], key)
    _require(row[key + "_hex"] == value.hex(), f"Hex mismatch for {key}")
    return value


def add_hex(row, keys):
    for key in keys:
        row[key + "_hex"] = float(row[key]).hex()


def _fraction(value):
    # Decimal(int) avoids the interpreter's digit limit for a 200-image denominator.
    return dict(numerator=str(Decimal(value.numerator)), denominator=str(Decimal(value.denominator)))


def exact_value(pair):
    return Fraction(int(Decimal(pair["numerator"])), int(Decimal(pair["denominator"])))


def passes_ratio(a: Fraction, b: Fraction, numerator: int, denominator: int) -> bool | None:
    _require(isinstance(a, Fraction) and isinstance(b, Fraction) and a >= 0 and b >= 0,
             "Expected nonnegative exact scores")
    _int(numerator, "numerator")
    _require(_int(denominator, "denominator") > 0, "Zero denominator")
    return a * denominator <= b * numerator if b else None


def _mean(values):
    items = list(values)
    return math.fsum(items) / len(items)


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "Invalid SHA-256")
    return value


def prefixed(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


def input_digests(rows):
    result = {}
    for key, fields in (
        ("sample_set_sha256", INPUT_FIELDS[:6]),
        ("mask_set_sha256", ("split", "stem", "family_id", "mask_sha256")),
        ("target_set_sha256", ("split", "target_channel", "stem", "family_id", "target_sha256")),
    ):
        digest = hashlib.sha256()
        for row in rows:
            for field in fields:
                digest.update(prefixed(row[field].encode("utf-8")))
        result[key] = digest.hexdigest()
    return result


def _coverage(rows, spec):
    _require(len(spec.image_shape) == 2 and all(type(x) is int and x > 0 for x in spec.image_shape),
             "Invalid image shape")
    _require(isinstance(rows, list) and rows and len(rows) == len(spec.keys), "Incomplete split")
    _require(tuple((r["stem"], r["family_id"]) for r in rows) == spec.keys, "Frozen split order mismatch")
    _require(len({s for s, f in spec.keys}) == len(rows), "Duplicate stem")
    _require(all(isinstance(v, str) and v.strip() for pair in spec.keys for v in pair), "Missing identity")
    _require(not spec.constant_context or spec.has_context, "Constant context missing")
    if spec.frozen_inputs is not None:
        _require(len(spec.frozen_inputs) == len(rows), "Missing independent inputs")
        for r, ref in zip(rows, spec.frozen_inputs):
            for key in INPUT_FIELDS:
                _require(r[key] == ref[key], f"Frozen input mismatch: {key}")


@_checked
def require_paired_inputs(reports: list[dict]) -> None:
    _require(bool(reports), "Missing reports")
    masks, targets = {}, {}
    for report in reports:
        rows = report["per_mask_metrics"]
        _require(rows and len({r["stem"] for r in rows}) == len(rows), "Duplicate or missing input")
        split, channel = report["split"], report["target_channel"]
        for r in rows:
            _fields(r, dict(split=split, target_channel=channel))
            _require(all(isinstance(r[k], str) and r[k].strip() for k in ("stem", "family_id")), "Missing ID")
        identity = tuple((r["stem"], r["family_id"], _digest(r["mask_sha256"])) for r in rows)
        labels = tuple((_digest(r["target_sha256"]), _num(r["target_energy_fp64"], "target energy")) for r in rows)
        _require(masks.setdefault(split, identity) == identity, "Unpaired masks")
        _require(targets.setdefault((split, channel), labels) == labels, "Unpaired targets")


@lru_cache(maxsize=16)
def _geometry(h, w, cut):
    support = None
    if cut is not None:
        _require(type(cut) is int and 0 < 2 * cut < min(h, w), "Invalid pupil")
        pupil = [(y, x) for y in range(-cut, cut + 1) for x in range(-cut, cut + 1)
                 if x*x + y*y <= cut*cut]
        support = {((y - a) % h, (x - b) % w) for y, x in pupil for a, b in pupil}
    counts = [[0, 0] for _ in range(round(math.hypot(h // 2, w // 2)) + 1)]
    for i in range(h):
        for j in range(w):
            y, x = i - h // 2, j - w // 2
            bucket = counts[round(math.hypot(y, x))]
            bucket[0] += 1
            if support is not None and (y % h, x % w) in support:
                bucket[1] += 1
    return counts


def _rings(row, spec, mse):
    dc, ac, inside, outside = (_raw(row, k) for k in BANDS)
    _require(dc <= inside and dc <= mse * (1 + 32 * ULP), "DC exceeds band or MSE")
    _close(dc + ac, mse, "DC + AC", fft=True)
    _close(inside + outside, mse, "K-K partition", fft=True)
    residual = max(abs(dc + ac - mse), abs(inside + outside - mse))
    _require(_num(row["parseval_error"], "Parseval error") <= 1e-12, "Parseval limit")
    _close(row["parseval_error"], residual, "Parseval residual")
    bins = row["radial_bins"]
    geometry = _geometry(*spec.image_shape, spec.k_cut)
    _require(len(bins) == len(geometry), "Incomplete rings")
    for radius, (b, (count, in_count)) in enumerate(zip(bins, geometry)):
        _fields(b, dict(radius=radius, count=count))
        ni, no = (_int(b[k], k) for k in ("in_count", "out_count"))
        _require(ni + no == count and (spec.k_cut is None or ni == in_count), "Wrong ring counts")
        amp, energy, ib, ob, radial = (_num(b[k], k) for k in
                                      ("abs_sum", "energy", "in_energy", "out_energy", "radial_eq"))
        _require((ni or ib == 0) and (no or ob == 0), "Nonzero empty sub-band")
        _require((count and mse) or amp == energy == ib == ob == radial == 0, "Nonzero empty ring")
        _require(amp * amp <= count * energy * (1 + 1e-12) and energy <= amp * amp * (1 + 1e-12),
                 "Impossible ring amplitude")
        _close(ib + ob, energy, "ring partition", fft=True)
        _close(radial, amp / max(1, count), "ring mean")
        if radius == 0:
            _require(ni == count == 1, "DC ring missing")
            _close(energy, dc, "DC ring", fft=True)
    for key, ref in (("energy", mse), ("in_energy", inside), ("out_energy", outside)):
        _close(math.fsum(b[key] for b in bins), ref, key, fft=True)
    _close(math.fsum(b["energy"] for b in bins[1:]), ac, "AC rings", fft=True)
    if not mse:
        _require(dc == ac == inside == outside == 0, "Nonzero band at zero MSE")


def _intensity(row, pixels):
    low, high = (_num(row[k], k, None) for k in ("min_intensity", "max_intensity"))
    count = _int(row["negative_pixel_count"], "negative_pixel_count")
    _require(count <= pixels and low <= high and (count > 0) == (low < 0)
             and (count == pixels) == (high < 0), "Inconsistent negative pixels")
    _close(_num(row["neg_fraction"], "neg_fraction"), count / pixels, "neg_fraction")
    _num(row["hermitian_residual"], "hermitian_residual")


def _score(row, spec):
    h, w = spec.image_shape
    p = h * w
    _fields(row, dict(split=spec.split, target_channel=spec.target_channel,
                      height=h, width=w, pixel_count=p, empty_union=False))
    _digest(row["mask_sha256"])
    _digest(row["target_sha256"])
    lo, hi = (_num(row[k], k) for k in ("target_min", "target_max"))
    e, s, shifted = (_raw(row, k) for k in ("target_energy_fp64", "squared_error_sum_fp64", "shifted_squared_error_sum_fp64"))
    _require(0 <= lo <= hi <= 1 and 0 <= e <= p, "Invalid target range or energy")
    _require((lo*lo*(p-1) + hi*hi) * (1 - 32*ULP) <= e <=
             (hi*hi*(p-1) + lo*lo) * (1 + 32*ULP), "Target energy contradicts extrema")
    _close(_num(row["contour_threshold_fp64"], "threshold"), (lo + hi) / 2, "threshold")
    i, u, x = (_int(row[k], k) for k in ("contour_inter", "contour_union", "contour_xor"))
    _require(i <= u <= p and u and x == u - i and (lo != hi or u == p), "Invalid contour counts")
    den = Fraction.from_float(e) + EPS
    exact = dict(mse=Fraction.from_float(s) / p, nmse=Fraction.from_float(s) / den,
                 shifted_mse=Fraction.from_float(shifted) / p, shifted_nmse=Fraction.from_float(shifted) / den,
                 contour_iou=Fraction(i, u), contour_mae=Fraction(x, p))
    _require(exact["contour_iou"] + exact["contour_mae"] <= 1, "Invalid IoU")
    for key, value in exact.items():
        _close(_num(row[key], key), float(value), key)
    _close(row["nmse"] * (e + 1e-12), p * row["mse"], "NMSE energy identity")
    _require(exact["mse"] <= exact["nmse"] * (1 + EPS / p), "MSE exceeds NMSE bound")
    for key in ("ssim", "shifted_ssim"):
        _require(abs(_num(row[key], key, None)) <= 1, "Invalid SSIM")
    _intensity(row, p)
    _rings(row, spec, s / p)
    for key in BANDS:
        exact[key] = Fraction.from_float(row[key])
    return exact


@_checked
def canonical_scores(rows: list[dict], spec: AuditSpec) -> dict:
    _coverage(rows, spec)
    scores = [_score(row, spec) for row in rows]
    means = {k: sum(v[k] for v in scores) / len(rows) for k in scores[0]}
    dc_ratio = means["dc_mse"] / means["mse"] if means["mse"] else Fraction()
    _require(dc_ratio <= 1 + 32 * ULP, "Impossible DC fraction")
    means["dc_mse_fraction"] = min(dc_ratio, Fraction(1))
    m = {k: float(v) for k, v in means.items() if not k.startswith("shifted_")}
    shifted = dict(shift_yx=[5, -7], num_samples=len(rows))
    for dest, prefix in ((m, ""), (shifted, "shifted_")):
        for metric in ("mse", "nmse", "ssim"):
            k = prefix + metric
            values = [float(v[k]) for v in scores] if k in means else [r[k] for r in rows]
            dest[metric] = float(means[k]) if k in means else _mean(values)
            dest[metric + "_std"] = statistics.pstdev(values)
            if metric == "nmse":
                dest["nmse_median"] = statistics.median(values)
    negative = sum(r["negative_pixel_count"] for r in rows)
    pixels = sum(r["pixel_count"] for r in rows)
    m.update(negative_pixel_count=negative, pixel_count=pixels, neg_fraction=negative / pixels,
             min_intensity=min(r["min_intensity"] for r in rows),
             max_intensity=max(r["max_intensity"] for r in rows),
             max_hermitian_residual=max(r["hermitian_residual"] for r in rows),
             contour_err=float(1 - means["contour_iou"]), dc_mse_fraction_raw=float(dc_ratio),
             zero_total_mse=not means["mse"], parseval_error=max(r["parseval_error"] for r in rows))
    for key in ("sobel_grad_l1", "spectral_rel_l2"):
        m[key] = _mean(_num(r[key], key) for r in rows)
    m["radial_eq"] = {str(i): _mean(r["radial_bins"][i]["radial_eq"] for r in rows)
                      for i in range(min(33, len(rows[0]["radial_bins"])))}
    return dict(metrics=m, shifted_test_metrics=shifted, exact={k: _fraction(v) for k, v in means.items()},
                per_mask_metrics=[dict(stem=r["stem"], **{k: float(v) for k, v in score.items()})
                                  for r, score in zip(rows, scores)], errors=[])


def _observation(item, name):
    err, ref, rel = (_num(item[name + k], name + k) for k in ("_error_norm", "_reference_norm", "_rel_l2"))
    computed = err / max(ref, 1e-12)
    _close(rel, computed, name + " relative L2")
    return computed


def _transforms(row, modes):
    shifts, phases = row["shift_observations"], row["phase_observations"]
    _require([v["shift_yx"] for v in shifts] == [list(d) for d in DIAGNOSTIC_SHIFTS], "Missing shift")
    _require(all(type(x) is int for v in shifts for x in v["shift_yx"]), "Invalid shift offsets")
    expected = ["polarity", *DIAGNOSTIC_PHASES] if modes else ["polarity"]
    _require([v["transform"] for v in phases] == expected, "Missing phase or polarity")
    shift = {}
    for name in (("spatial", "spectral", "mode") if modes else ("spatial",)):
        values = [_observation(v, name) for v in shifts]
        shift["max_" + name + "_rel_l2"] = max(values)
        shift["mean_" + name + "_rel_l2"] = _mean(values)
    rel = [_observation(v, "phase") for v in phases]
    linf = [_num(v["linf"], "Linf") for v in phases]
    phase = dict(polarity_flip_rel_l2=rel[0], polarity_flip_linf=linf[0],
                 max_phase_rel_l2=max(rel), max_phase_linf=max(linf))
    if modes:
        phase["max_mode_phase_rel_l2"] = max(_observation(v, "mode") for v in phases[1:])
    else:
        _require(not any(k.startswith(("mode_", "spectral_")) for v in shifts + phases for k in v),
                 "Unexpected DirectCNN mode or spectrum")
    _require(set(row["shift_equivariance_diag"]) == set(shift) and
             set(row["global_phase_invariance_diag"]) == set(phase), "Invalid transform diagnostics")
    _fields(row["shift_equivariance_diag"], shift)
    _fields(row["global_phase_invariance_diag"], phase)
    _polarity(row["global_phase_invariance_diag"])
    return shift, phase


def _polarity(d):
    for key in ("rel_l2", "linf"):
        _require(d["max_phase_" + key] >= d["polarity_flip_" + key], "Phase below polarity")


def _summary(rows, values, primary, means=(), minima=()):
    worst = min(range(len(rows)), key=lambda i: (
        values[i][primary] if primary in minima else -values[i][primary], rows[i]["stem"]))
    result = dict(num_samples=len(rows), worst_metric=primary, worst_value=values[worst][primary],
                  worst_stem=rows[worst]["stem"])
    for key in values[0]:
        reduce = _mean if key in means else min if key in minima else max
        result[key] = reduce(v[key] for v in values)
    return result


@_checked
def validate_diagnostics(report: dict, spec: AuditSpec) -> None:
    rows = report["per_mask_metrics"]
    _coverage(rows, spec)
    shifts, phases, graph, sparse = [], [], [], []
    for row in rows:
        _fields(row, dict(pixel_count=math.prod(spec.image_shape)))
        _intensity(row, row["pixel_count"])
        shift, phase = _transforms(row, spec.has_modes)
        shifts.append(shift)
        phases.append(phase)
        graph.append(dict(C2_energy=_num(row["C2_energy"], "C2_energy")))
        if spec.has_modes:
            socs = row["socs"]
            _fields(socs, dict(pixel_count=row["pixel_count"]))
            _intensity(socs, row["pixel_count"])
            if spec.require_w3 or "w3_sparse_diagnostic" in report or "w3_sparse_diagnostic" in row:
                w = row["w3_sparse_diagnostic"]
                _fields(w, dict(socs_min_intensity=socs["min_intensity"], socs_neg_fraction=socs["neg_fraction"]))
                for k in ("sparse_neg_fraction", "sparse_imag_leakage", "socs_vs_sparse_mse", "socs_vs_sparse_nmse"):
                    _num(w[k], k)
                _require(w["sparse_neg_fraction"] <= 1 and (w["sparse_neg_fraction"] > 0) ==
                         (_num(w["sparse_min_intensity"], "sparse min", None) < 0), "Invalid sparse fraction")
                sparse.append(w)
    summaries = {
        "graph_diagnostics": _summary(rows, graph, "C2_energy", ("C2_energy",), ("C2_energy",)),
        "shift_equivariance_diag": _summary(rows, shifts, "max_spatial_rel_l2",
                                           tuple(k for k in shifts[0] if k.startswith("mean_"))),
        "global_phase_invariance_diag": _summary(rows, phases, "max_phase_rel_l2"),
    }
    if sparse:
        _require(len(sparse) == len(rows), "Missing W3")
        summaries["w3_sparse_diagnostic"] = _summary(
            rows, sparse, "sparse_neg_fraction",
            ("socs_neg_fraction", "sparse_neg_fraction", "socs_vs_sparse_mse", "socs_vs_sparse_nmse"),
            ("socs_min_intensity", "sparse_min_intensity"))
    for key, summary in summaries.items():
        _fields(report[key], summary)
        # No tolerance for a recorded extremum used directly in a strict gate.
        _require(report[key]["worst_value"] == summary["worst_value"], "Wrong worst value")
        if key in ("shift_equivariance_diag", "global_phase_invariance_diag"):
            _require(report[key][summary["worst_metric"]] == summary["worst_value"], "Wrong peak")
    _polarity(report["global_phase_invariance_diag"])
    if not spec.has_modes:
        _require(all("socs" not in r and "w3_sparse_diagnostic" not in r for r in rows), "Unexpected SOCS")
        if "w3_sparse_diagnostic" in report:
            _fields(report["w3_sparse_diagnostic"], dict(skipped=1.0, num_samples=0, worst_stem=None))
    if not spec.has_modes:
        _require("max_mode_phase_rel_l2" not in report["global_phase_invariance_diag"] and
                 not any("mode" in k or "spectral" in k for k in report["shift_equivariance_diag"]),
                 "Invented DirectCNN diagnostics")
    pixels = sum(r["pixel_count"] for r in rows)
    negative = sum(r["negative_pixel_count"] for r in rows)
    _fields(report["metrics"], dict(negative_pixel_count=negative, pixel_count=pixels, neg_fraction=negative/pixels))


def _bounds(a, b, d2, before, after):
    _require(math.isfinite(a*b) and 0 <= a <= b and a*a <= d2 * (1 + 64*ULP) and d2 <= a*b * (1 + 64*ULP),
             "Impossible shuffle moments")
    if not b:
        _require(before == after and d2 == 0, "Zero shuffle changed error")
        return
    x, y, z = math.sqrt(before), math.sqrt(after), math.sqrt(a*b)
    tol = 64 * ULP * max(1., x, y, z)
    _require(abs(x-y) <= z + tol and abs(x-y) <= math.sqrt(d2) + tol
             and math.sqrt(d2) <= x + y + tol, "Shuffle triangle violated")


def descriptor_statistics(vectors):
    _require(vectors and vectors[0] and all(len(v) == len(vectors[0]) for v in vectors),
             "Incomplete descriptors")
    for vector in vectors:
        for x in vector:
            _num(x, "descriptor", None)
    m = _mean(math.hypot(*v) for v in vectors)
    # Center relative to a sample so identical descriptors give exactly zero.
    center = [base + _mean(x - base for x in col) for base, col in zip(vectors[0], zip(*vectors))]
    std = math.sqrt(_mean(math.fsum((x - c)**2 for x, c in zip(v, center)) for v in vectors))
    _require(math.isfinite(m) and math.isfinite(std) and (m or not std) and std*std <= (len(vectors)-1)*m*m * (1 + 64*ULP),
             "Impossible population deviation")
    return dict(gm_mean_l2_norm=m, gm_inter_mask_std_l2=std, gm_collapse_ratio=std / (m + 1e-12))


@_checked
def shuffle_summary(rows, spec):
    _coverage(rows, spec)
    if not spec.has_context:
        _require(all(not {"shuffle", "donor_stem", "gm_descriptor_fp64"}.intersection(r) for r in rows),
                 "Unexpected descriptor")
        return {"status": "not_applicable"}, {"status": "not_applicable"}
    stems, families = zip(*spec.keys)
    donors = {s: stems[j] for s, j in zip(stems, cross_family_donors(stems, families))}
    vectors, diffs = [], []
    before, after = Fraction(), Fraction()
    p = math.prod(spec.image_shape)
    for row in rows:
        _require(row["donor_stem"] == donors[row["stem"]], "Incorrect donor")
        _require(isinstance(row["gm_descriptor_fp64"], list), "Invalid descriptor type")
        vectors.append(row["gm_descriptor_fp64"])
        d = row["shuffle"]
        diffs.append(d)
        a, b, relative = (_num(d[k], k) for k in ("mean_abs_diff", "max_abs_diff", "mean_rel_l2"))
        d2, s2 = (_raw(d, k) for k in SHUFFLE_BASE)
        s1, e = _raw(row, BASE[0]), _raw(row, BASE[1])
        den = Fraction.from_float(e) + EPS
        before += Fraction.from_float(s1) / den
        after += Fraction.from_float(s2) / den
        _close(_num(d["shuffled_mse"], "shuffled MSE"), s2/p, "shuffled MSE")
        _close(_num(d["shuffled_nmse"], "shuffled NMSE"), s2/(e+1e-12), "shuffled NMSE")
        _close(relative, math.sqrt(d2) / max(_num(d["prediction_norm_fp64"], "prediction norm"), 1e-12),
               "relative shuffle error")
        _bounds(a, b, d2/p, s1/p, s2/p)
        _require(not b or d2 > 0, "Nonzero shuffle with zero squared sum")
        _require(b*b <= d2 * (1 + 64*ULP) and b <= p*a * (1 + 64*ULP), "Impossible maximum")
        if b == 0:
            _require(s1 == s2 and row["mse"] == d["shuffled_mse"] and row["nmse"] == d["shuffled_nmse"]
                     and relative == 0, "Zero difference changed score")
    gm = descriptor_statistics(vectors)
    n = len(rows)
    # Round once. Rounding the sum before division can put the mean above
    # every observation, even for identical inputs, violating the strict bound.
    mean_abs = float(statistics.mean(d["mean_abs_diff"] for d in diffs))
    peak = max(d["max_abs_diff"] for d in diffs)
    mse = _mean(r[BASE[0]]/p for r in rows)
    shuffled = _mean(d[SHUFFLE_BASE[1]]/p for d in diffs)
    _bounds(mean_abs, peak, _mean(d[SHUFFLE_BASE[0]]/p for d in diffs), mse, shuffled)
    if spec.constant_context:
        _require(all(g == vectors[0] for g in vectors) and peak == 0, "Constant intervention changed output")
    delta = (after - before) / n
    degradation = delta / (before / n + EPS)
    return dict(permutation="whole split sorted by (family_id, stem), rotated by largest family size",
                donor_by_stem=donors, num_samples=n, mean_abs_diff=mean_abs, max_abs_diff=peak,
                mean_rel_l2=_mean(d["mean_rel_l2"] for d in diffs), unshuffled_mse=mse,
                shuffled_mse=shuffled, unshuffled_nmse=float(before/n), shuffled_nmse=float(after/n),
                delta_nmse_on_shuffle=float(delta), rel_nmse_degradation=float(degradation),
                exact_degradation=_fraction(degradation), compatible_max_diff=peak <= 1e-7), {
                    **gm, "compatible_collapse": gm["gm_collapse_ratio"] <= 1e-12}


@_checked
def validate_shuffle(report: dict, spec: AuditSpec) -> None:
    shuffle, gm = shuffle_summary(report["per_mask_metrics"], spec)
    observed = report["cross_mask_gm_shuffle_diag"]
    descriptors = report["gm_collapse_diag"]
    _fields(observed, shuffle)
    _fields(descriptors, gm)
    if spec.has_context:
        for key in ("gm_mean_l2_norm", "gm_inter_mask_std_l2", "gm_collapse_ratio"):
            _require(gm[key] == descriptors[key], "Inconsistent descriptor statistics")
        if shuffle["max_abs_diff"] == 0:
            _require(all(observed[k] == 0 for k in ("mean_abs_diff", "max_abs_diff", "mean_rel_l2",
                                                     "delta_nmse_on_shuffle", "rel_nmse_degradation")),
                     "Zero intervention with nonzero difference or degradation")
        for key in ("mean_abs_diff", "max_abs_diff", "mean_rel_l2", "shuffled_mse", "shuffled_nmse"):
            _num(observed[key], key)
    else:
        _require(observed == shuffle and descriptors == gm, "Unexpected attribution")


def symmetry_passes(shift, phase):
    return max(_num(shift, "shift"), _num(phase, "phase")) < 1e-6


def _finite_tree(value):
    if isinstance(value, float):
        _require(math.isfinite(value), "Non-finite report value")
    elif isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite_tree(item)


@_checked
def audit_report(report: dict, spec: AuditSpec) -> dict:
    _finite_tree(report)
    _fields(report, dict(evidence_schema_version=2, experiment_id=spec.experiment_id,
                         split=spec.split, target_channel=spec.target_channel, num_samples=len(spec.keys)))
    rows = report["per_mask_metrics"]
    canonical = canonical_scores(rows, spec)
    _fields(report, input_digests(rows))
    if spec.k_cut is not None:
        _fields(report, dict(k_cut=spec.k_cut))
    for section in ("metrics", "shifted_test_metrics"):
        expected = canonical[section]
        _fields(report[section], expected, display=True)
        for k, value in expected.items():
            if type(value) is float and k not in ("ssim", "min_intensity", "max_intensity"):
                _num(report[section][k], k)
    m = report["metrics"]
    _require(0 <= m["dc_mse_fraction"] <= 1 and 0 <= m["parseval_error"] <= 1e-12,
             "Invalid reported DC fraction or Parseval residual")
    _fields(m, dict(dc_mse_fraction_raw=canonical["metrics"]["dc_mse_fraction_raw"]))
    validate_diagnostics(report, spec)
    validate_shuffle(report, spec)
    shift = report["shift_equivariance_diag"]["max_spatial_rel_l2"]
    phase = report["global_phase_invariance_diag"]["max_phase_rel_l2"]
    canonical["symmetry_passed"] = symmetry_passes(shift, phase) if spec.has_modes else None
    canonical["nonnegative"] = (not canonical["metrics"]["negative_pixel_count"] and
                                all(not r["socs"]["negative_pixel_count"] for r in rows if spec.has_modes))
    canonical["inputs_verified"] = spec.frozen_inputs is not None
    return canonical


def stem_digest(stems):
    digest = hashlib.sha256()
    for stem in stems:
        digest.update((json.dumps(stem, ensure_ascii=False) + "\n").encode("utf-8"))
    return digest.hexdigest()


@_checked
def require_epoch_coverage(observed: list[str], expected: tuple[str, ...], *, split: str) -> dict:
    _require(split in ("train", "val") and expected and len(set(expected)) == len(expected)
             and all(isinstance(s, str) and s.strip() for s in expected), f"Invalid frozen {split} split")
    counts = Counter(observed)
    _require(counts == Counter(expected), f"Incomplete or duplicate {split} coverage")
    if split == "val":
        _require(tuple(observed) == expected, "Frozen validation order mismatch")
    return {
        f"{split}_num_samples": len(observed),
        f"{split}_unique_stems": len(counts),
        f"{split}_membership_sha256": stem_digest(sorted(counts)),
        ("epoch" if split == "train" else "val") + "_order_sha256": stem_digest(observed),
    }


@_checked
def selection_key(rows: list[dict]) -> Fraction:
    _require(bool(rows), "Empty validation evidence")
    return sum(Fraction.from_float(_raw(row, BASE[0])) /
               (Fraction.from_float(_raw(row, BASE[1])) + EPS) for row in rows) / len(rows)


def epoch_scores(rows, pixels, split):
    pairs = [(_raw(r, BASE[0]), _raw(r, BASE[1])) for r in rows]
    _require(pairs and all(e <= pixels for _, e in pairs), f"Invalid {split} energy")
    scores = {split + "_mse": _mean(s / pixels for s, _ in pairs)}
    if split == "train":
        scores["train_nmse"] = _mean(s / (e + 1e-12) for s, e in pairs)
    else:
        key = selection_key(rows)
        scores["val_nmse"] = float(key)
        scores.update({"val_selection_" + k: v for k, v in _fraction(key).items()})
    return scores


def _replay_epoch(row, evidence, case):
    _fields(evidence, {"epoch": row["epoch"]})
    for split, stems in (("train", case.train_stems), ("val", case.val_stems)):
        rows = evidence[split + "_rows"]
        observed = [r["stem"] for r in rows]
        _fields(row, require_epoch_coverage(observed, stems, split=split))
        if split == "train":
            _require(observed == evidence["train_order"], "Training evidence/order mismatch")
        _fields(row, epoch_scores(rows, case.pixels, split))
    settings = case.settings
    lr = settings["lr"] * (1 + math.cos(math.pi * (row["epoch"] - 1) / settings["epochs"])) / 2
    for name, value in (("lr_used", lr), ("lr", lr),
                        ("resist_head_lr", lr * settings.get("resist_head_lr_mult", 1.0))):
        _require(math.isclose(_num(row[name], name), value, rel_tol=1e-12, abs_tol=1e-16),
                 f"Inconsistent cosine schedule: {name}")
    return selection_key(evidence["val_rows"])


@_checked
def validate_history(log: dict, case: object) -> dict:
    """Validate existing logs and, where supplied, replay full validation observations."""
    _finite_tree(log)
    history = log["history"]
    epochs = _int(log["epochs_completed"], "epochs_completed")
    _require(epochs and len(history) == epochs, "Incomplete history")
    expected_orders = getattr(case, "epoch_order_sha256", None)
    if expected_orders is not None:
        _require(len(expected_orders) == epochs, "Incomplete sampler replay")
    validation = getattr(case, "validation_spec", None)
    evidence = getattr(case, "epoch_evidence", None)
    if evidence is not None:
        _require(len(evidence) == epochs <= case.settings["epochs"], "Incomplete epoch evidence")
        _fields(log, dict(num_train_samples=len(case.train_stems), num_val_samples=len(case.val_stems),
                          metric_precision="fp64", selection_precision="fp32"))
        _require(expected_orders is not None, "Missing independent sampler replay")
    elif validation is None or "epoch_evidence_sha256" in log:
        raise EvidenceError("legacy_unverified: missing per-epoch evidence")
    ranked = []
    best_key = None
    selected = None
    for epoch, row in enumerate(history, 1):
        _fields(row, dict(epoch=epoch))
        for key in ("train_loss", "val_nmse", "lr_used"):
            _num(row[key], key)
        for key in ("val_mse", "train_mse", "train_nmse", "resist_head_lr"):
            if key in row:
                _num(row[key], key)
        digest = _digest(row["epoch_order_sha256"])
        if expected_orders is not None:
            _require(digest == expected_orders[epoch-1], "Training sample order mismatch")
        for prefix in ("train", "val"):
            count_key = "num_" + prefix + "_samples"
            if count_key in row:
                _fields(row, {count_key: _int(log[count_key], count_key)})
        if evidence is not None:
            item = evidence[epoch-1]
            score = _replay_epoch(row, item, case)
            if best_key is None or score < best_key:
                best_key = score
                selected = item["best_update"]
                _fields(selected, dict(epoch=epoch, identity_sha256=case.identity_sha256,
                                       numerator=row["val_selection_numerator"],
                                       denominator=row["val_selection_denominator"]))
                _digest(selected["sha256"])
                _require(_int(selected["size"], "best size") > 0, "Empty best checkpoint")
            else:
                _require("best_update" not in item, "Spurious best update")
        else:
            # Packet 1 score-only check. Never sufficient for artifact acceptance.
            values = row["validation_rows"]
            _coverage(values, validation)
            pixels = math.prod(validation.image_shape)
            _fields(log, dict(num_val_samples=len(values)))
            pairs = [(_raw(v, BASE[0]), _raw(v, BASE[1])) for v in values]
            _require(all(e <= pixels for s, e in pairs), "Impossible validation energy")
            score = selection_key(values)
            _close(row["val_nmse"], float(score), "validation NMSE")
            _close(row["val_mse"], _mean(s / pixels for s, e in pairs), "validation MSE")
        ranked.append((score, epoch))
    _, epoch = min(ranked)
    best = history[epoch-1]
    _fields(log, dict(best_epoch=epoch, best_val_nmse=best["val_nmse"]))
    if evidence is not None:
        _fields(log, dict(checkpoint_sha256=selected["sha256"], checkpoint_size=selected["size"],
                          diagnostic_epoch=epoch, selected_epoch_val_mse=best["val_mse"],
                          best_val_mse=min(r["val_mse"] for r in history)))
        _require(log["final_val_metrics"] == history[-1], "Final epoch mismatch")
    elif "best_val_mse" in log:
        _fields(log, dict(best_val_mse=min(r["val_mse"] for r in history)))
    return best
