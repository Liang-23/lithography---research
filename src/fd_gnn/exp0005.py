"""EXP-0005 matrix, reproducible case identity and Colab artifact validation.

The pilot was packed for EXP-0004. Its identity is deliberately distinct from
the experiment consuming it. No training is launched by importing this module.
"""

from __future__ import annotations

import os
import math
import re
from fractions import Fraction
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

import torch

from .graph_builder import PupilFrequencyGraph
from .audit_invariants import (
    EPS, AuditSpec, EvidenceError, _checked, audit_report, exact_value, passes_ratio, require_paired_inputs,
)
from .models import build_model, count_parameters, resolve_model_config
from .run_metadata import (
    ColabCase, _check_fields, effective_config_hash, input_hashes, read_manifest,
    ENVIRONMENT, artifact_bytes, file_hashes, replay_orders, require_phase_c, strict_json as _json, validate_colab_report,
)
from .train import configured_manifests, effective_training_config, load_config


class Spec(NamedTuple):
    variant: str
    model: str
    head: str

    @property
    def stage(self) -> str:
        return "track1_resist" if self.variant.startswith("t1_") else "track2_g2"

    @property
    def config(self) -> str:
        return f"configs/exp0005_{self.stage}.yaml"


MATRIX = (
    Spec("t2_c2_g0", "c2_g0", "none"),
    Spec("t2_c2_g2_v2", "c2_g2", "none"),
    Spec("t2_c2_g2_film", "c2_g2_film", "none"),
    Spec("t1_c2_g2_anchored_sigmoid", "c2_g2", "anchored_sigmoid"),
    Spec("t1_c2_g2_circular_cnn", "c2_g2", "circular_cnn"),
    Spec("t1_c2_g0_circular_cnn", "c2_g0", "circular_cnn"),
    Spec("t1_c2_g2_film_circular_cnn_film", "c2_g2_film", "circular_cnn_film"),
)
PLAN_SHA256 = "5e3a41e20e9024943d40024102df8288a040523854185c130ba72e48527f9e1e"
CONFIG_SHA256 = {
    "track1_resist": "be75ac7e522cc7d121b99f25ed3ffb22812d8a6a93b243cb9cfa556695548fd2",
    "track2_g2": "0b6268ca66f1ec8b9f7ad88ad2f46dc324bcf64c78802812953b4fdecc26d484",
}
PAYLOAD_SHA256 = "ef18dc21a54f17583ddfc6072fd5fabd3a15f27653719fc8aa1d4567ccf9110f"
MANIFEST_SHA256 = {
    "train": "bcb60efc17f38ebcbe7660d4b4281415387f62cdbdc4cec925de0cfdead04b76",
    "val": "217944800f7313f53c0e2ca9ac196919242cc134cac0d5f1f5ab44db0d1b66cc",
    "test": "c848820d585f5d08cede485945180e82dc0a2d696f1df4c087ebaaf92ba8fc02",
}


@dataclass(frozen=True)
class Case(ColabCase):
    run_id: str
    test_keys: Tuple[Tuple[str, str], ...]


def case_identity(root: Path, spec: Spec, git_sha: str, plan_sha256: str, pilot: dict) -> Case:
    """Bind every override and the audited split to the live, approved checkout."""
    if spec not in MATRIX or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", git_sha):
        raise ValueError("Invalid EXP-0005 case or revision")
    _check_fields(pilot, {
        "experiment_id": "EXP-0004", "data_id": "DATA-0001", "payload_sha256": PAYLOAD_SHA256,
        "manifest_sha256": {f"pilot_{s}.csv": h for s, h in MANIFEST_SHA256.items()},
        "split_counts": {"train": 1000, "val": 200, "test": 200}, "unique_families": 1400,
        "total_png_files": 5600, "cross_split_family_overlap": 0, "cross_split_stem_overlap": 0,
    }, "pilot")
    return _checkout_case(root, spec, git_sha, plan_sha256)


def require_dispatch(config: Path, provenance: dict) -> Case:
    """Check the live Plan and the runner's exact case before either CLI opens data."""
    root = Path(__file__).resolve().parents[2]
    digest = require_phase_c(root / "06_Experiments/EXP-0005/Plan.md", provenance["git_sha"],
                             experiment_id="EXP-0005")
    spec = next((s for s in MATRIX if s.variant == provenance.get("variant")), None)
    if spec is None or config.resolve() != root / spec.config:
        raise RuntimeError("Phase C requires an EXP-0005 runner case and its frozen config")
    case = _checkout_case(root, spec, provenance["git_sha"], digest)
    _check_fields(provenance, case.context, "EXP-0005 dispatch")
    _check_fields(provenance, {"git_dirty": False, "config_sha256": CONFIG_SHA256[spec.stage],
                               "manifest_sha256": MANIFEST_SHA256}, "EXP-0005 checkout")
    return case


def _checkout_case(root: Path, spec: Spec, git_sha: str, plan_sha256: str) -> Case:
    if plan_sha256 != PLAN_SHA256:
        raise ValueError("EXP-0005 Plan SHA-256 mismatch")
    path = root / spec.config
    cfg = load_config(path)
    manifests = configured_manifests(path, cfg["data"])
    hashes = input_hashes(path, manifests)
    _check_fields(hashes, {"config_sha256": CONFIG_SHA256[spec.stage],
                           "manifest_sha256": MANIFEST_SHA256}, "frozen inputs")
    _check_fields(cfg, {"experiment_id": "EXP-0005", "stage": spec.stage}, path.name)
    model_cfg = resolve_model_config(spec.model, cfg["model"], resist_head_type=spec.head)
    effective = effective_training_config(cfg, model_cfg, model_name=spec.model)
    context = {
        "experiment_id": "EXP-0005", "stage": spec.stage, "variant": spec.variant,
        "plan_sha256": plan_sha256, "payload_sha256": PAYLOAD_SHA256,
        "effective_config_sha256": effective_config_hash(effective), "seed": 42,
    }
    provenance = {
        **context, **hashes, "git_sha": git_sha, "git_dirty": False,
        "rng_protocol": "exp0004-v2", "resist_head_type": spec.head,
    }
    test_keys = tuple((r["stem"], r["family_id"]) for r in read_manifest(manifests["test"])[0])
    run_id = f"RUN-EXP-0005-{MATRIX.index(spec) + 1:03d}"
    return Case(context, provenance, cfg, model_cfg, spec.model, 200, run_id, test_keys)


def artifact_hashes(report: Path, model: str) -> Dict[str, str]:
    return file_hashes([report] + [
        report.with_name(f"{model}_{name}") for name in ("best.pt", "last.pt", "train_metrics.json")
    ] + [report.with_name(name) for name in (
        "epoch_evidence.jsonl", "training_artifacts.json", "diagnostics.json", "artifact_index.json")])


def _finite(row: dict, fields: Tuple[str, ...]) -> None:
    for field in fields:
        value = row.get(field)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Missing or non-finite EXP-0005 metric {field}")


def _verified_bytes(path, hashes):
    return artifact_bytes(path, hashes[path.name])


def _verified_inputs(result, case):
    """A location is only a hint. Rehash the actual pilot before decoding test pairs."""
    from scripts.pack_metalset_pilot import verify_local_pilot
    from .dataset import MetalSetDataset
    from .evaluate import split_inputs

    location = os.environ.get("FDGNN_DATA_ROOT") or result.get("data_root")
    if not location:
        raise EvidenceError("Missing independent EXP-0005 data root")
    root = Path(location)
    data = case.config["data"]
    path = Path(__file__).resolve().parents[2] / data["test_manifest"]
    pilot = verify_local_pilot(root, path.parent)
    _check_fields(pilot, {"payload_sha256": PAYLOAD_SHA256,
                          "manifest_sha256": {f"pilot_{k}.csv": v for k, v in MANIFEST_SHA256.items()}},
                  "current pilot")
    ds = MetalSetDataset(path, root, target_channel=data["target_channel"], image_size=data["image_size"],
                         resize_mode=data["resize_mode"], random_shift=False)
    return split_inputs(ds, case.test_keys, "test", data["target_channel"])


def _validate_scores(result: dict, case: Case) -> dict:
    if result.get("audit_status") == "legacy_unverified" or "evidence_schema_version" not in result:
        raise EvidenceError("legacy_unverified: display only, not reusable")
    if result["evidence_schema_version"] != 2:
        raise EvidenceError("Unknown evidence schema")
    data = case.config["data"]
    size = data["image_size"]
    _check_fields(result, {"model": case.model, "image_size": size, "variant": case.context["variant"],
                           "num_samples": case.test_samples}, "case scores")
    if tuple((r.get("stem"), r.get("family_id")) for r in result["per_mask_metrics"]) != case.test_keys:
        raise EvidenceError("Evaluation masks do not match the frozen test split")
    frozen = _verified_inputs(result, case)
    spec = AuditSpec("EXP-0005", "test", data["target_channel"], case.test_keys, (size, size), True,
                     True, case.model == "c2_g0", frozen, case.config["graph"]["k_cut"], True)
    scores = audit_report(result, spec)
    if not scores["inputs_verified"]:
        raise EvidenceError("Independent inputs required")
    m = result["metrics"]
    timings = m.get("latency_ms_per_img_by_batch", {})
    _finite(timings, ("1", "16"))
    _finite(m, ("latency_ms_per_img", "peak_vram_mb"))
    if min(timings["1"], timings["16"]) <= 0 or timings["1"] != m["latency_ms_per_img"] or m["peak_vram_mb"] < 0:
        raise EvidenceError("Invalid timing or memory")
    _finite(m.get("radial_eq", {}), tuple(str(i) for i in range(33)))
    return scores


def _orders(case):
    """Replay the frozen sampler without opening images or training a model."""
    data, settings = case.config["data"], case.config["train"]
    path = Path(__file__).resolve().parents[2] / data["train_manifest"]
    stems = tuple(r["stem"] for r in read_manifest(path)[0])
    return replay_orders(stems, settings, settings["epochs"])


@_checked
def _check_event(events, case, hashes):
    if [e["state"] for e in events] != ["running", "completed"] or events[-1]["sha256"] != hashes:
        raise EvidenceError("Invalid completion event")
    for event in events:
        _check_fields(event, {"run_id": case.run_id, "identity": case.provenance}, "completion event")


@_checked
def validate_report(path: Path, case: Case, *, require_completed=False) -> dict:
    """A running ledger permits pre-completion validation only. Reuse requires completion."""
    result = _json(artifact_bytes(path))
    _check_fields(result, {"cache_resized_in_ram": True, "cache_mb": 25.0}, path.name)
    _validate_scores(result, case)
    checked, log, saved, hashes = validate_colab_report(path, case, return_bundle=True)
    if checked != result:
        raise EvidenceError("Report changed during validation")
    train_path = path.with_name(f"{case.model}_train_metrics.json")
    effective = effective_training_config(case.config, case.model_cfg, model_name=case.model)
    last = path.with_name(f"{case.model}_last.pt")
    _check_fields(log, {
        "checkpoint_sha256": hashes[f"{case.model}_best.pt"],
        "effective_config": effective, "cache_resized_in_ram": True, "cache_mb": 150.0, "effective_num_workers": 0,
        "num_train_samples": 1000, "num_val_samples": 200, "epochs_completed": 50,
        "early_stop_enabled": False, "early_stopped": False, "last_checkpoint_sha256": hashes[last.name],
        "diagnostic_epoch": log["best_epoch"],
    }, train_path.name)
    for data in (log, result):
        _finite(data, ("cache_build_sec", "total_wall_sec"))
        if data["cache_build_sec"] < 0 or data["total_wall_sec"] <= 0:
            raise ValueError("Invalid cache or run timing")
    environment = ENVIRONMENT
    if any(not result.get(k) for k in environment) or "L4" not in result["gpu_name"].split():
        raise ValueError("Missing EXP-0005 L4 environment")
    _check_fields(log, {k: result[k] for k in environment}, "train/evaluation environment")
    _finite(log, ("peak_vram_mb",))
    if log["peak_vram_mb"] < 0:
        raise EvidenceError("Invalid training memory")
    history = log["history"]
    best = history[log["best_epoch"] - 1]
    if case.model_cfg["resist_head_type"] == "anchored_sigmoid":
        for row in history:
            _finite(row["resist_head"], ("scale", "bias", "zero_response"))
    with torch.random.fork_rng(devices=[]):
        model = build_model(case.model, PupilFrequencyGraph(128, 16), case.model_cfg)
    _check_fields(result, {"num_parameters": count_parameters(model)}, path.name)
    for role, epoch in (("last", 50), ("best", log["best_epoch"])):
        model.load_state_dict(saved[role]["model_state_dict"], strict=True)
        if case.model_cfg["resist_head_type"] == "anchored_sigmoid":
            head = model.resist_head
            _check_fields(history[epoch - 1]["resist_head"], {
                "scale": head.scale.item(), "bias": head.bias.item(), "zero_response": head(torch.zeros(1)).item(),
            }, role)
    ledger = path.with_name("events.jsonl")
    events = [_json(line) for line in artifact_bytes(ledger).splitlines()]
    _check_fields(events[0], {"state": "running", "run_id": case.run_id, "identity": case.provenance}, "run event")
    _check_fields(events[0]["environment"], {k: result[k] for k in environment}, "run environment")
    pending = len(events) == 1
    if require_completed or not pending:
        _check_event(events, case, hashes)
    if artifact_hashes(path, case.model) != hashes:
        raise EvidenceError("Artifacts changed during validation")
    return {
        "audit_status": "pending_completion" if pending else "verified_v2",
        "report_path": str(path.resolve()), "events": events,
        "run_id": case.run_id, "result": result, "sha256": hashes,
        "training": {k: log[k] for k in ("best_epoch", "best_val_nmse", "peak_vram_mb", "cache_mb",
                                         "cache_build_sec", "total_wall_sec", "effective_config")},
        "best_scalar_head": best.get("resist_head"),
        "epoch_order_sha256": [r["epoch_order_sha256"] for r in history],
    }


def _recheck_record(record, case):
    actual = validate_report(Path(record["report_path"]), case, require_completed=True)
    _check_fields(record, actual, "matrix artifact replay")


@_checked
def comparison(records: List[dict]) -> dict:
    """Single-seed screening only. Require a complete, aligned matrix before comparing."""
    results = [r["result"] for r in records]
    if [r["variant"] for r in results] != [s.variant for s in MATRIX]:
        raise ValueError("Missing, duplicate or reordered EXP-0005 run")
    if all("evidence_schema_version" not in r for r in results):
        if any("audit_status" in record or "sample_set_sha256" in record["result"] for record in records):
            raise EvidenceError("Missing schema version in audited evidence")
        return {"audit_status": "legacy_unverified", "rows": [
            {"Case": r["variant"], "metrics": r["metrics"], "Validity": None} for r in results],
            "checks": {"validity": None}, "paired": [], "interpretation": "legacy_unverified"}
    for key in ("git_sha", "plan_sha256", "payload_sha256", "seed", "rng_protocol", "python_version",
                "torch_version", "cuda_version", "gpu_name", "manifest_sha256"):
        if any(r[key] != results[0][key] for r in results):
            raise ValueError(f"Mixed EXP-0005 matrix identity: {key}")
    if any(r["epoch_order_sha256"] != records[0]["epoch_order_sha256"] for r in records):
        raise ValueError("Unequal training sample orders across variants")

    root = Path(__file__).resolve().parents[2]
    canonical = []
    for spec, record, r in zip(MATRIX, records, results):
        case = _checkout_case(root, spec, r["git_sha"], r["plan_sha256"])
        _check_fields(r, case.provenance, "matrix provenance")
        _check_fields(record, {"run_id": case.run_id, "audit_status": "verified_v2"}, "matrix record")
        effective = effective_training_config(case.config, case.model_cfg, model_name=case.model)
        _check_fields(record["training"], {"effective_config": effective}, "matrix configuration")
        _recheck_record(record, case)
        if record["epoch_order_sha256"] != _orders(case):
            raise EvidenceError("Invalid matrix sampler sequence")
        canonical.append(_validate_scores(r, case))
    require_paired_inputs(results)
    exact = [{key: exact_value(v) for key, v in c["exact"].items()} for c in canonical]
    rows = []
    for record, r, c in zip(records, results, canonical):
        m, shuffle = c["metrics"], r["cross_mask_gm_shuffle_diag"]
        timing = r["metrics"]
        shift = r["shift_equivariance_diag"]["max_spatial_rel_l2"]
        phase = r["global_phase_invariance_diag"]["max_phase_rel_l2"]
        rows.append({
            "Case": r["variant"], "Params": r["num_parameters"], "MSE": m["mse"], "NMSE": m["nmse"],
            "Shifted NMSE": c["shifted_test_metrics"]["nmse"], "SSIM": m["ssim"], "IoU": m["contour_iou"],
            "DC/MSE": m["dc_mse_fraction"], "AC": m["ac_mse"], "In": m["in_band_mse"],
            "Out": m["out_of_band_mse"], "ShiftErr": shift, "PhaseErr": phase,
            "Shuffle delta": shuffle["delta_nmse_on_shuffle"], "Shuffle rel": shuffle["rel_nmse_degradation"],
            "GM ratio": r["gm_collapse_diag"]["gm_collapse_ratio"],
            "Train MiB": record["training"]["peak_vram_mb"], "Eval MiB": timing["peak_vram_mb"],
            "B1 ms/img": timing["latency_ms_per_img_by_batch"]["1"],
            "B16 ms/img": timing["latency_ms_per_img_by_batch"]["16"],
            "Train s": record["training"]["total_wall_sec"], "Eval s": r["total_wall_sec"],
            "Validity": c["symmetry_passed"] and c["nonnegative"],
        })

    def active(index):
        gm = results[index]["gm_collapse_diag"]
        m = Fraction.from_float(float(gm["gm_mean_l2_norm"]))
        std = Fraction.from_float(float(gm["gm_inter_mask_std_l2"]))
        degradation = exact_value(results[index]["cross_mask_gm_shuffle_diag"]["exact_degradation"])
        return std * 1000 >= m + EPS and degradation >= Fraction("0.01")

    def paired(treatment, control):
        a, b = results[treatment], results[control]

        def score(row):
            return (Fraction.from_float(row["squared_error_sum_fp64"])
                    / (Fraction.from_float(row["target_energy_fp64"]) + EPS))
        gaps = [score(x) - score(y) for x, y in zip(a["per_mask_metrics"], b["per_mask_metrics"])]
        return {"treatment": a["variant"], "control": b["variant"], "n": len(gaps),
                "mean_delta_nmse": float(sum(gaps) / len(gaps)), "wins": sum(g < 0 for g in gaps)}

    g0, g2, film, anchor, cnn, constant, joint = [r["nmse"] for r in exact]
    iou = Fraction("0.9059")
    baseline = Fraction("0.065560")
    gates = {
        "validity": all(r["Validity"] for r in rows),
        "T2_G2_attribution": passes_ratio(g2, g0, 95, 100) and active(1),
        "T2_FiLM": (passes_ratio(film, min(g2, g0), 95, 100)
                    and film < Fraction("0.000154") and active(2)),
        "T1_A": (passes_ratio(anchor, baseline, 9, 10) and exact[3]["contour_iou"] >= iou
                 and exact[3]["dc_mse_fraction"] <= Fraction("0.2")
                 and records[3]["best_scalar_head"]["zero_response"] == 0),
        "T1_B": (passes_ratio(cnn, min(anchor, baseline), 9, 10)
                 and exact[4]["contour_iou"] >= iou
                 and exact[4]["out_of_band_mse"] < exact[3]["out_of_band_mse"]),
        "T1_B_attribution": passes_ratio(cnn, constant, 95, 100) and active(4),
        "T1_C": (passes_ratio(joint, cnn, 95, 100) and exact[6]["contour_iou"] >= exact[4]["contour_iou"]
                 and active(6)),
    }
    if not gates["validity"]:
        # A failed common gate leaves the accuracy comparisons descriptive only.
        gates = {key: False if key == "validity" else None for key in gates}
    return {
        "rows": rows, "checks": gates,
        "paired": [paired(i, j) for i, j in ((1, 0), (2, 1), (2, 0), (4, 3), (4, 5), (6, 4))],
        "interpretation": "single-seed screening" if gates["validity"] else "invalid or inconclusive",
    }


def summarize(records: List[dict]) -> dict:
    """Reporting boundary. Invalid evidence never becomes a failed benefit test."""
    try:
        return comparison(records)
    except EvidenceError as exc:
        benefits = ("T2_G2_attribution", "T2_FiLM", "T1_A", "T1_B", "T1_B_attribution", "T1_C")
        return {"checks": {"validity": False, **dict.fromkeys(benefits)}, "failure_reason": str(exc),
                "rows": [], "paired": [], "interpretation": "invalid evidence"}
