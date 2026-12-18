"""EXP-0005 matrix, reproducible case identity and Colab artifact validation.

The pilot was packed for EXP-0004. Its identity is deliberately distinct from
the experiment consuming it. No training is launched by importing this module.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

import torch

from .graph_builder import PupilFrequencyGraph
from .metrics import cross_family_donors
from .models import build_model, count_parameters, resolve_model_config
from .run_metadata import (
    ColabCase, _check_fields, effective_config_hash, input_hashes, read_manifest,
    require_phase_c, sha256_file, validate_colab_report,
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
    paths = [report] + [report.with_name(f"{model}_{name}") for name in ("best.pt", "last.pt", "train_metrics.json")]
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError(f"Incomplete EXP-0005 artifacts in {report.parent}")
    return {p.name: sha256_file(p) for p in paths}


def _finite(row: dict, fields: Tuple[str, ...]) -> None:
    for field in fields:
        value = row.get(field)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Missing or non-finite EXP-0005 metric {field}")


def _validate_scores(result: dict, case: Case) -> None:
    rows = result.get("per_mask_metrics", [])
    if tuple((row.get("stem"), row.get("family_id")) for row in rows) != case.test_keys:
        raise ValueError("Evaluation masks do not match the frozen test split")
    keys = ("mse", "nmse", "dc_mse", "ac_mse", "contour_iou")
    for row in rows:
        _finite(row, keys)
        if (any(row[k] < 0 for k in keys) or row["contour_iou"] > 1
                or abs(row["mse"] - row["dc_mse"] - row["ac_mse"]) > 1e-12):
            raise ValueError("Invalid per-mask Parseval partition")
    m = result["metrics"]
    _finite(m, keys + ("in_band_mse", "out_of_band_mse", "dc_mse_fraction", "parseval_error",
                       "neg_fraction", "spectral_rel_l2", "sobel_grad_l1", "contour_mae",
                       "max_hermitian_residual"))
    timings = m.get("latency_ms_per_img_by_batch", {})
    _finite(timings, ("1", "16"))
    if (min(timings["1"], timings["16"]) <= 0 or timings["1"] != m["latency_ms_per_img"]
            or not 0 <= m["neg_fraction"] <= 1 or not 0 <= m["contour_mae"] <= 1
            or min(m["in_band_mse"], m["out_of_band_mse"], m["max_hermitian_residual"],
                   result["shift_equivariance_diag"]["max_spatial_rel_l2"],
                   result["global_phase_invariance_diag"]["max_phase_rel_l2"]) < 0):
        raise ValueError("Invalid timing, symmetry or image diagnostics")
    _finite(m.get("radial_eq", {}), tuple(str(i) for i in range(33)))
    _check_fields(result["shifted_test_metrics"], {"shift_yx": [5, -7]}, "shifted test")
    for key in keys:
        if not math.isclose(m[key], math.fsum(r[key] for r in rows) / len(rows), rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(f"Inconsistent per-mask {key}")
    nmse = [row["nmse"] for row in rows]
    if (not math.isclose(m["nmse_std"], statistics.pstdev(nmse), abs_tol=1e-12)
            or not math.isclose(m["nmse_median"], statistics.median(nmse), abs_tol=1e-12)):
        raise ValueError("Inconsistent NMSE distribution")
    if (abs(m["in_band_mse"] + m["out_of_band_mse"] - m["mse"]) > 1e-12
            or m["dc_mse"] > m["in_band_mse"] + 1e-12
            or (m["mse"] == 0 and m["dc_mse_fraction"] != 0)
            or abs(m["mse"] * m["dc_mse_fraction"] - m["dc_mse"]) > 1e-12
            or not 0 <= m["parseval_error"] <= 1e-12):
        raise ValueError("Invalid spectral MSE partition")
    stems, families = zip(*case.test_keys)
    indices = cross_family_donors(stems, families)
    diag = result["cross_mask_gm_shuffle_diag"]
    _check_fields(diag, {
        "num_samples": case.test_samples, "donor_by_stem": {s: stems[j] for s, j in zip(stems, indices)},
        "unshuffled_nmse": m["nmse"], "unshuffled_mse": m["mse"],
    }, "cross-family attribution")
    _finite(diag, ("mean_abs_diff", "max_abs_diff", "mean_rel_l2", "shuffled_mse", "shuffled_nmse",
                   "delta_nmse_on_shuffle", "rel_nmse_degradation"))
    delta = diag["shuffled_nmse"] - m["nmse"]
    gm = result["gm_collapse_diag"]
    _finite(gm, ("gm_mean_l2_norm", "gm_inter_mask_std_l2", "gm_collapse_ratio"))
    if (not 0 <= diag["mean_abs_diff"] <= diag["max_abs_diff"]
            or min(diag["mean_rel_l2"], diag["shuffled_nmse"], diag["shuffled_mse"],
                   gm["gm_inter_mask_std_l2"], gm["gm_mean_l2_norm"]) < 0
            or not math.isclose(delta, diag["delta_nmse_on_shuffle"], abs_tol=1e-15)
            or not math.isclose(delta / (m["nmse"] + 1e-12), diag["rel_nmse_degradation"], abs_tol=1e-15)
            or not math.isclose(gm["gm_inter_mask_std_l2"] / (gm["gm_mean_l2_norm"] + 1e-12),
                                gm["gm_collapse_ratio"], abs_tol=1e-15)):
        raise ValueError("Inconsistent shuffle or collapse statistics")


def validate_report(path: Path, case: Case) -> dict:
    """Verify actual weights, training history, case identity and full-set scores on every reuse."""
    result = validate_colab_report(path, case)
    hashes = artifact_hashes(path, case.model)
    _check_fields(result, {"cache_resized_in_ram": True, "cache_mb": 25.0}, path.name)
    _validate_scores(result, case)
    train_path = path.with_name(f"{case.model}_train_metrics.json")
    log = json.loads(train_path.read_text(encoding="utf-8"))
    effective = effective_training_config(case.config, case.model_cfg, model_name=case.model)
    last = path.with_name(f"{case.model}_last.pt")
    _check_fields(log, {
        "effective_config": effective, "cache_resized_in_ram": True, "cache_mb": 150.0, "effective_num_workers": 0,
        "num_train_samples": 1000, "num_val_samples": 200, "epochs_completed": 50,
        "early_stop_enabled": False, "early_stopped": False, "last_checkpoint_sha256": hashes[last.name],
        "diagnostic_epoch": log["best_epoch"],
    }, train_path.name)
    for data in (log, result):
        _finite(data, ("cache_build_sec", "total_wall_sec"))
        if data["cache_build_sec"] < 0 or data["total_wall_sec"] <= 0:
            raise ValueError("Invalid cache or run timing")
    environment = ("python_version", "torch_version", "cuda_version", "gpu_name")
    if any(not result.get(k) for k in environment) or "L4" not in result["gpu_name"].split():
        raise ValueError("Missing EXP-0005 L4 environment")
    _check_fields(log, {k: result[k] for k in environment}, "train/evaluation environment")
    _finite(log, ("peak_vram_mb",))
    history = log["history"]
    if [row["epoch"] for row in history] != list(range(1, 51)):
        raise ValueError("Incomplete EXP-0005 epoch history")
    for row in history:
        _finite(row, ("train_loss", "val_nmse", "lr_used"))
        expected_lr = effective["train"]["lr"] * (1 + math.cos(math.pi * (row["epoch"] - 1) / len(history))) / 2
        if not math.isclose(row["lr_used"], expected_lr, abs_tol=1e-15):
            raise ValueError("Inconsistent EXP-0005 cosine schedule")
        if case.model_cfg["resist_head_type"] != "none":
            _finite(row, ("resist_head_lr",))
            if not math.isclose(row["resist_head_lr"], expected_lr * effective["train"]["resist_head_lr_mult"],
                                abs_tol=1e-15):
                raise ValueError("Inconsistent resist head learning rate")
        if not re.fullmatch(r"[0-9a-f]{64}", row["epoch_order_sha256"]):
            raise ValueError("Invalid sample-order hash")
        if case.model_cfg["resist_head_type"] == "anchored_sigmoid":
            _finite(row["resist_head"], ("scale", "bias", "zero_response"))
    best = min(history, key=lambda row: row["val_nmse"])
    _check_fields(log, {"best_epoch": best["epoch"], "best_val_nmse": best["val_nmse"]}, "selection")
    with torch.random.fork_rng(devices=[]):
        model = build_model(case.model, PupilFrequencyGraph(128, 16), case.model_cfg)
    _check_fields(result, {"num_parameters": count_parameters(model)}, path.name)
    for checkpoint, epoch in ((last, 50), (path.with_name(f"{case.model}_best.pt"), log["best_epoch"])):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        _check_fields(saved, {
            "model_name": case.model, "model_cfg": case.model_cfg, "config": case.config,
            "effective_config": effective, "epoch": epoch,
        }, checkpoint.name)
        _check_fields(saved["provenance"], case.provenance, checkpoint.name)
        _check_fields(saved.get("val_metrics"), {"nmse": history[epoch - 1]["val_nmse"]}, checkpoint.name)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError(f"Non-finite weights in {checkpoint.name}")
        if case.model_cfg["resist_head_type"] == "anchored_sigmoid":
            head = model.resist_head
            _check_fields(history[epoch - 1]["resist_head"], {
                "scale": head.scale.item(), "bias": head.bias.item(), "zero_response": head(torch.zeros(1)).item(),
            }, checkpoint.name)
    return {
        "run_id": case.run_id, "result": result, "sha256": hashes,
        "training": {k: log[k] for k in ("best_epoch", "best_val_nmse", "peak_vram_mb", "cache_mb",
                                         "cache_build_sec", "total_wall_sec", "effective_config")},
        "best_scalar_head": best.get("resist_head"),
        "epoch_order_sha256": [r["epoch_order_sha256"] for r in history],
    }


def comparison(records: List[dict]) -> dict:
    """Single-seed screening only. Require a complete, aligned matrix before comparing."""
    results = [r["result"] for r in records]
    if [r["variant"] for r in results] != [s.variant for s in MATRIX]:
        raise ValueError("Missing, duplicate or reordered EXP-0005 run")
    for key in ("git_sha", "plan_sha256", "payload_sha256", "seed", "rng_protocol", "python_version",
                "torch_version", "cuda_version", "gpu_name", "manifest_sha256"):
        if any(r[key] != results[0][key] for r in results):
            raise ValueError(f"Mixed EXP-0005 matrix identity: {key}")
    if any(r["epoch_order_sha256"] != records[0]["epoch_order_sha256"] for r in records):
        raise ValueError("Unequal training sample orders across variants")

    rows = []
    for record, r in zip(records, results):
        m, shuffle = r["metrics"], r["cross_mask_gm_shuffle_diag"]
        shift = r["shift_equivariance_diag"]["max_spatial_rel_l2"]
        phase = r["global_phase_invariance_diag"]["max_phase_rel_l2"]
        rows.append({
            "Case": r["variant"], "Params": r["num_parameters"], "MSE": m["mse"], "NMSE": m["nmse"],
            "Shifted NMSE": r["shifted_test_metrics"]["nmse"], "SSIM": m["ssim"], "IoU": m["contour_iou"],
            "DC/MSE": m["dc_mse_fraction"], "AC": m["ac_mse"], "In": m["in_band_mse"],
            "Out": m["out_of_band_mse"], "ShiftErr": shift, "PhaseErr": phase,
            "Shuffle delta": shuffle["delta_nmse_on_shuffle"], "Shuffle rel": shuffle["rel_nmse_degradation"],
            "GM ratio": r["gm_collapse_diag"]["gm_collapse_ratio"],
            "Train MiB": record["training"]["peak_vram_mb"], "Eval MiB": m["peak_vram_mb"],
            "B1 ms/img": m["latency_ms_per_img_by_batch"]["1"], "B16 ms/img": m["latency_ms_per_img_by_batch"]["16"],
            "Train s": record["training"]["total_wall_sec"], "Eval s": r["total_wall_sec"],
            "Validity": max(shift, phase) < 1e-6 and m["neg_fraction"] == 0 and m["parseval_error"] <= 1e-12,
        })

    def active(row: dict) -> bool:
        return row["GM ratio"] >= 1e-3 and row["Shuffle rel"] >= 0.01

    def paired(treatment: int, control: int) -> dict:
        a, b = results[treatment], results[control]
        pairs = list(zip(a["per_mask_metrics"], b["per_mask_metrics"]))
        if any((x["stem"], x["family_id"]) != (y["stem"], y["family_id"]) for x, y in pairs):
            raise ValueError("Unpaired test masks")
        gaps = [x["nmse"] - y["nmse"] for x, y in pairs]
        return {"treatment": a["variant"], "control": b["variant"], "n": len(gaps),
                "mean_delta_nmse": math.fsum(gaps) / len(gaps), "wins": sum(g < 0 for g in gaps)}

    g0, g2, film, anchor, cnn, constant, joint = rows
    for i in (0, 5):
        rows[i]["Validity"] &= (rows[i]["GM ratio"] <= 1e-12
                                and results[i]["cross_mask_gm_shuffle_diag"]["max_abs_diff"] <= 1e-7)
    gates = {
        "validity": all(r["Validity"] for r in rows),
        "T2_G2_attribution": g2["NMSE"] <= 0.95 * g0["NMSE"] and active(g2),
        "T2_FiLM": (film["NMSE"] <= 0.95 * min(g2["NMSE"], g0["NMSE"])
                    and film["NMSE"] < 0.000154 and active(film)),
        "T1_A": (anchor["NMSE"] <= 0.9 * 0.065560 and anchor["IoU"] >= 0.9059
                 and anchor["DC/MSE"] <= 0.2 and records[3]["best_scalar_head"]["zero_response"] == 0),
        "T1_B": (cnn["NMSE"] <= 0.9 * min(anchor["NMSE"], 0.065560)
                 and cnn["IoU"] >= 0.9059 and cnn["Out"] < anchor["Out"]),
        "T1_B_attribution": cnn["NMSE"] <= 0.95 * constant["NMSE"] and active(cnn),
        "T1_C": (joint["NMSE"] <= 0.95 * cnn["NMSE"] and joint["IoU"] >= cnn["IoU"] and active(joint)),
    }
    if not gates["validity"]:
        # A failed common gate leaves the accuracy comparisons descriptive only.
        gates = {key: False if key == "validity" else None for key in gates}
    return {
        "rows": rows, "checks": gates,
        "paired": [paired(i, j) for i, j in ((1, 0), (2, 1), (2, 0), (4, 3), (4, 5), (6, 4))],
        "interpretation": "single-seed screening" if gates["validity"] else "invalid or inconclusive",
    }
