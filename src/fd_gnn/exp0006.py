"""EXP-0006. Offline checks are independent of the signed, two-stage runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from . import audit_invariants as audit, run_metadata as meta, train
from .audit_invariants import EvidenceError
from .exp0005 import MANIFEST_SHA256, PAYLOAD_SHA256
from .fft_ops import mask_to_spectrum
from .graph_builder import PupilFrequencyGraph
from .models import (CircularResistHead, StaticSOCSBaseline, build_model, count_parameters,
                     resolve_exp0006_model_config)
from .run_metadata import _check_fields, effective_config_hash as digest

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "06_Experiments/EXP-0006/Plan.md"
ID = "EXP-0006"
R, L = "track1_resist", "track2_litho"
SEEDS = (42, 123, 456)
DEFAULT_BUDGETS = {"stage1": 9000, "stage2": 18000}
ENV_FILE = "colab_env_meta.json"
AMENDMENT_FILE = "colab_env_meta_amendment.json"
YAML_SHA256 = {
    R: "d5e2ee882193242cb6826c40352f6f19969aef22e7eed9d6192160c481068986",
    L: "0d5f7dd058e850c5d366b828238af82a0eb833958946b9c87734f663c25d5726",
}
VERSION = "exp0006-ten-v1"
SLOTS = ("s2_r_primary", "s2_r_second", "s2_r_third", "s2_r_direct_cnn",
         "s2_r_b0", "s2_l_001", "s2_l_b0")
PARAMETERS = (444961, 371705, 303065, 362345, 371705, 371513, 419616, 419616, 416761, 371705)
STATS = dict(seeds=SEEDS, families=200, generator="PCG64", bootstrap_seed=20261221,
             draws=10000, quantile="linear", ratio=[95, 100], min_seeds=2, min_families=101,
             resist_iou_margin=0.002)
CONTEXT = ContextVar("exp0006_dispatch", default=None)


@dataclass(frozen=True)
class Spec:
    variant: str
    track: str
    model: str
    head: str
    film_scope: str
    resist_norm_type: str
    context_norm: str = "none"
    film_gamma_bound: float | None = None
    diagnostic: bool = False
    resist_norm_eps: float | None = None
    hex_closure_mode: str = "none"
    complex_transport_mode: str = "legacy"


@dataclass(frozen=True)
class Case:
    spec: Spec
    run_id: str
    stage: int
    seed: int
    eval_split: str
    config: dict
    model_cfg: dict
    effective_config: dict
    context: dict
    provenance: dict
    split_keys: tuple[tuple[str, str], ...]

    data_root: Path | None = None
    environment_sha256: str | None = None
    retry_of: str | None = None
    # Only amended cases use the second record. Keep the original case document unchanged.
    prior_env_sha256: str | None = None

    @property
    def model(self):
        return self.spec.model

    @property
    def manifests(self):
        return {s: Path(self.context["manifest_dir"]) / self.config["data"][s + "_manifest"]
                for s in MANIFEST_SHA256}


def stage1_specs() -> tuple[Spec, ...]:
    r2 = Spec("s1_r2_007_const_g0", R, "c2_g0", "circular_cnn_film", "all",
              "groupnorm", resist_norm_eps=1e-5)
    d1 = Spec("s1_d1_003_diag", L, "c2_g2_film", "none", "graph_mode", "none", diagnostic=True)
    return (
        replace(r2, variant="s1_r1_007_ref", model="c2_g2_film"),
        r2,
        replace(r2, variant="s1_r3_readout_film_only", film_scope="readout_only"),
        replace(r2, variant="s1_r4_graph_film_only", film_scope="graph_mode", head="circular_cnn"),
        replace(r2, variant="s1_r5_pixel_rmsnorm", resist_norm_type="pixel_rmsnorm", resist_norm_eps=1e-4),
        replace(r2, variant="s1_r6_no_norm", resist_norm_type="none", resist_norm_eps=None),
        d1,
        replace(d1, variant="s1_d2_003_bounded_film", context_norm="layernorm", film_gamma_bound=0.5),
        replace(r2, variant="s1_s1_hex_closure", hex_closure_mode="triples_22"),
        replace(r2, variant="s1_s2_smooth_gauge_transport", complex_transport_mode="smooth_gauge"),
    )


MATRIX = stage1_specs()
BASELINES = (
    Spec(SLOTS[3], R, "direct_cnn", "none", "none", "none"),
    Spec(SLOTS[4], R, "b0", "circular_cnn", "none", "groupnorm", resist_norm_eps=1e-5),
    Spec(SLOTS[5], L, "c2_g0", "none", "none", "none"),
    Spec(SLOTS[6], L, "b0", "none", "none", "none"),
)
MATRIX_SHA256 = digest(dict(version=VERSION, matrix=list(map(asdict, MATRIX)), parameters=PARAMETERS,
                            slots=SLOTS, controls=list(map(asdict, BASELINES)), stats=STATS,
                            promotion=[101, 100], configs=YAML_SHA256))


def _require(condition, message):
    if not condition:
        raise EvidenceError(message)


def _path(root, track):
    return root / "configs" / f"exp0006_{track}.yaml"


def _config(root, spec, seed):
    path = _path(root, spec.track)
    meta.frozen_text_hashes(path.read_bytes(), YAML_SHA256[spec.track])
    cfg = train.load_config(path)
    cfg["train"].update(seed=seed, stability_telemetry=spec.diagnostic)
    model = dict(cfg["model"], resist_head_type=spec.head)
    if spec.model.startswith("c2_"):
        model.update(film_scope=spec.film_scope, context_norm=spec.context_norm,
                     film_gamma_bound=spec.film_gamma_bound, resist_norm_type=spec.resist_norm_type,
                     hex_closure_mode=spec.hex_closure_mode, complex_transport_mode=spec.complex_transport_mode)
        if spec.resist_norm_eps is not None:
            model["resist_norm_eps"] = spec.resist_norm_eps
    else:
        model.pop("hex_closure_mode")
        model.pop("complex_transport_mode")
        if spec.model == "direct_cnn":
            model.update(cnn_channels=40, direct_cnn_activation="sigmoid")
        else:
            model.update(b0_input_fft_fp64=True)
    model = resolve_exp0006_model_config(spec.model, model)
    effective = meta.expected_training_config(cfg, model, spec.model)
    if spec.hex_closure_mode != "none" or spec.complex_transport_mode != "legacy":
        anchor = _config(root, MATRIX[1], seed)[2]
        key = "hex_closure_mode" if spec.hex_closure_mode != "none" else "complex_transport_mode"
        expected = dict(anchor, model=dict(anchor["model"], **{key: getattr(spec, key)}))
        _require(digest(expected) == digest(effective) and model[key] != anchor["model"][key],
                 "G5 must differ from r2 by exactly one switch")
    return cfg, model, effective


def _number(spec, stage, seed):
    if stage == 1 and seed == 42:
        return MATRIX.index(spec) + 1
    _require(stage == 2 and seed in SEEDS, "Unregistered stage/seed")
    return 11 + 3 * SLOTS.index(spec.variant) + SEEDS.index(seed)


def _run_id(n):
    return f"RUN-EXP-0006-{n:03d}"


def _pilot(pilot):
    _check_fields(pilot, dict(experiment_id="EXP-0004", data_id="DATA-0001", payload_sha256=PAYLOAD_SHA256,
                  manifest_sha256={f"pilot_{s}.csv": h for s, h in MANIFEST_SHA256.items()},
                  split_counts=dict(train=1000, val=200, test=200), unique_families=1400,
                  total_png_files=5600, cross_split_family_overlap=0, cross_split_stem_overlap=0), "pilot")


def case_identity(root: Path, spec: Spec, *, stage: int, seed: int, git_sha: str, plan_sha256: str,
                  pilot: dict, manifest_dir: Path, selection: dict | None = None) -> Case:
    _require(type(stage) is int and stage in (1, 2) and type(seed) is int and
             (selection is None) == (stage == 1), "Invalid stage, seed or selection")
    specs = MATRIX if stage == 1 else stage2_specs(selection)
    _require(spec in specs and digest(asdict(spec)) == digest(asdict(specs[specs.index(spec)])),
             "Unregistered EXP-0006 variant or override")
    number = _number(spec, stage, seed)
    cfg, model, effective = _config(root, spec, seed)
    _require(re.fullmatch("[0-9a-f]{40}(?:[0-9a-f]{24})?", git_sha) and
             re.fullmatch("[0-9a-f]{64}", plan_sha256), "Missing frozen identity")
    _pilot(pilot)
    paths = {s: manifest_dir / cfg["data"][s + "_manifest"] for s in MANIFEST_SHA256}
    hashes = meta.input_hashes(_path(root, spec.track), paths)
    _check_fields(hashes, dict(manifest_sha256=MANIFEST_SHA256, config_sha256=YAML_SHA256[spec.track]), "data")
    split = "val" if stage == 1 else "test"
    rows, _, lf = meta.read_manifest(paths[split])
    keys = tuple((r["stem"], r["family_id"]) for r in rows)
    _require(lf == MANIFEST_SHA256[split] and len(keys) == 200 and
             all(len(set(x)) == 200 for x in zip(*keys)), "Invalid evaluation split")
    context = dict(experiment_id=ID, stage=stage, track=spec.track, variant=spec.variant,
                   run_id=_run_id(number), seed=seed, eval_split=split, plan_sha256=plan_sha256,
                   payload_sha256=PAYLOAD_SHA256, effective_config_sha256=digest(effective),
                   matrix_sha256=MATRIX_SHA256, manifest_dir=str(manifest_dir.resolve()),
                   selection_sha256=digest(selection) if selection else None, evidence_schema_version=2)
    provenance = dict(**context, **hashes, git_sha=git_sha, git_dirty=False,
                      rng_protocol="exp0004-v2", resist_head_type=spec.head)
    return Case(spec, context["run_id"], stage, seed, split, cfg, model, effective, context, provenance, keys)


class _Static64(StaticSOCSBaseline):
    """Local B0 variant. Keep historical B0 and checkpoint keys untouched."""
    def mask_spectrum(self, mask):
        x = mask.to(torch.complex128 if mask.is_complex() else torch.float64)
        return mask_to_spectrum(x).to(torch.complex128 if self.b_real.dtype == torch.float64 else torch.complex64)

    def predict_modes(self, mask):
        return self.predict_modes_from_spectrum(self.mask_spectrum(mask))

    def forward(self, mask):
        return self.forward_from_spectrum(self.mask_spectrum(mask))


def build_case_model(name, graph, cfg):
    if name == "b0":
        _require(cfg["b0_input_fft_fp64"] is True, "B0 requires FP64 input FFT")
        return _Static64(graph, cfg["rank"], cfg["pad_factor"], resist_head_type=cfg["resist_head_type"])
    if "shared_init_policy" not in cfg:
        return build_model(name, graph, cfg)
    # Replay r2 from the same initial CPU RNG, including its private constant descriptor.
    anchor_cfg = dict(cfg, hex_closure_mode="none", complex_transport_mode="legacy")
    with torch.random.fork_rng(devices=[]):
        anchor = build_model("c2_g0", graph, anchor_cfg) if name == "c2_g0" else None
    model = build_model(name, graph, cfg)
    if anchor is not None:
        common = dict(model.named_parameters())
        h = hashlib.sha256()
        with torch.no_grad():
            for key, value in anchor.named_parameters():
                common[key].copy_(value)
                h.update(key.encode())
                h.update(value.detach().numpy().tobytes())
        model.shared_init_summary["anchor_sha256"] = h.hexdigest()
    return model


def _no_test(data):
    if isinstance(data, dict):
        for key, value in data.items():
            _require("test" not in key.lower(), "Test field in validation selection")
            _no_test(value)
    elif isinstance(data, (tuple, list)):
        for item in data:
            _no_test(item)
    elif isinstance(data, str):
        _require(data.lower() != "test", "Invalid validation split")


def _rank(rows):
    """Use exact means, never rounded JSON display values."""
    _require(len(rows) == 10, "Need all ten terminal records")
    ranking = []
    for j, (row, spec) in enumerate(zip(rows, MATRIX), 1):
        _check_fields(row, dict(variant=spec.variant, ordinal=j, split="val", seed=42,
                                candidate=not spec.diagnostic), "selection")
        _require(row["state"] == "completed" or (spec.diagnostic and row["state"] == "diagnostic_failure"),
                 "Missing terminal evidence")
        _require(isinstance(row["excluded"], list) and
                 all(isinstance(reason, str) and reason.strip() for reason in row["excluded"]),
                 "Missing exclusion evidence")
        if row["excluded"] or spec.diagnostic:
            continue
        v, iou = (audit.exact_value(row[k]) for k in ("nmse", "iou"))
        _require(v >= 0 and 0 <= iou <= 1, "Invalid validation scores")
        ranking.append((v, -iou, j))
    ranking.sort()
    _require(len(ranking) >= 2, "Not enough valid candidates")
    n = 3 if len(ranking) >= 3 and 100 * ranking[2][0] <= 101 * ranking[1][0] else 2
    return [MATRIX[j - 1].variant for _, _, j in ranking], n


def _selection(rows):
    _no_test(rows)
    ranking, n = _rank(rows)
    by_name = {s.variant: s for s in MATRIX}
    promoted = ranking[:n]
    slots = [replace(by_name[k], variant=SLOTS[i]) for i, k in enumerate(promoted)] + list(BASELINES)
    return dict(version=VERSION, matrix_sha256=MATRIX_SHA256, records=rows, ranking=ranking,
                ratio=[101, 100], primary=ranking[0], promoted=promoted,
                slots=[dict(spec=asdict(s), runs=[dict(seed=k, run_id=_run_id(_number(s, 2, k)))
                                                 for k in SEEDS]) for s in slots])


def stage2_specs(selection: dict) -> tuple[Spec, ...]:
    _require(isinstance(selection, dict) and selection.get("version") == VERSION and
             selection.get("matrix_sha256") == MATRIX_SHA256, "Stale or missing ten-case selection")
    _no_test(selection)
    expected = _selection(selection["records"])
    _require(digest(selection) == digest(expected), "Changed promotion or Stage 2 slots")
    specs = tuple(Spec(**row["spec"]) for row in selection["slots"])
    for row, spec in zip(selection["records"], MATRIX):
        _, model, effective = _config(ROOT, spec, 42)
        _require(digest(effective) == row["effective_config_sha256"] and row["model"] == model,
                 "Stage 1 configuration changed")
    return specs


def _read(path, expected=None):
    return meta.strict_json(meta.artifact_bytes(path, expected))


def _lines(path):
    return [meta.strict_json(line) for line in meta.artifact_bytes(path).splitlines()]


def _publish(path, data):
    """Serialize under an exclusive lock. Never replace a divergent prior decision."""
    lock = path.with_name(path.name + ".lock")
    lock.touch(exist_ok=False)
    try:
        if path.exists():
            _require(digest(_read(path)) == digest(data), f"Conflicting {path.name}")
        else:
            meta.write_artifact(path, data)
        return meta.sha256_file(path)
    finally:
        lock.unlink()


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _case_doc(case):
    return dict(provenance=case.provenance, spec=asdict(case.spec), effective_config=case.effective_config,
                environment_sha256=case.environment_sha256, retry_of=case.retry_of,
                producer="EXP-0004", consumer=ID)


def _event(folder, case, state, seconds=0., **details):
    path = folder / "events.jsonl"
    event = dict(state=state, run_id=case.run_id, case_sha256=digest(_case_doc(case)), utc=_utc(),
                 command=sys.argv, seconds=seconds, previous=meta.sha256_file(path) if path.exists() else None,
                 **details)
    with path.open("ab" if path.exists() else "xb") as out:
        out.write((json.dumps(event, allow_nan=False) + "\n").encode())
        out.flush()
        os.fsync(out.fileno())


def _events(folder, case):
    _require(folder.name == case.run_id and not folder.is_symlink() and
             digest(_read(folder / "case.json")) == digest(_case_doc(case)), "Case identity changed")
    events = []
    chain = hashlib.sha256()
    for line in meta.artifact_bytes(folder / "events.jsonl").splitlines(keepends=True):
        event = meta.strict_json(line)
        _check_fields(event, dict(run_id=case.run_id, case_sha256=digest(_case_doc(case)),
                                  previous=chain.hexdigest() if events else None), "event")
        _require(line.endswith(b"\n") and event["seconds"] >= 0 and event["command"] and
                 datetime.fromisoformat(event["utc"]).tzinfo, "Truncated or invalid event")
        events.append(event)
        chain.update(line)
    states = [e["state"] for e in events]
    _require(states in (["running"], ["running", "trained"], ["running", "trained", "completed"],
                        ["running", "diagnostic_failure"]), "Incomplete, failed or reordered run")
    if case.prior_env_sha256 is not None:
        meta.artifact_bytes(folder.parent / ENV_FILE, case.prior_env_sha256)
        _require(case.environment_sha256, "Missing amendment identity")
        amendment = _read(folder.parent / AMENDMENT_FILE, case.environment_sha256)
        _check_fields(amendment, dict(git_sha=case.provenance["git_sha"], prior_env_sha256=case.prior_env_sha256),
                      "budget amendment")
    elif case.environment_sha256:
        meta.artifact_bytes(folder.parent / ENV_FILE, case.environment_sha256)
    return events


def _inventory(folder, names):
    paths = list(folder.iterdir())
    _require({p.name for p in paths} == set(names) and all(p.is_file() and not p.is_symlink() for p in paths),
             "Unexpected, unsafe or missing run artifacts")


def _model_audit(case, log, saved):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(case.seed)
        model = build_case_model(case.model, PupilFrequencyGraph(128, 16), case.model_cfg)
    _check_fields(log, dict(num_parameters=count_parameters(model), cache_mb=150., effective_num_workers=0,
                            epochs_completed=50, early_stopped=False, train_amp=True, amp_enabled=True,
                            diagnostic_epoch=log["best_epoch"]), "training")
    if hasattr(model, "shared_init_summary"):
        _check_fields(log, dict(shared_init=model.shared_init_summary), "shared initialization")
    for payload in saved.values():
        model.load_state_dict(payload["model_state_dict"], strict=True)


def _extra_training(folder, case, log):
    events = folder / "checkpoint_events.jsonl"
    updates = [r["best_update"] for r in _lines(folder / "epoch_evidence.jsonl") if "best_update" in r]
    _require(_lines(events) == updates and updates[-1]["sha256"] == log["checkpoint_sha256"],
             "Checkpoint update chain mismatch")
    extra = [events, folder / "case.json"]
    if case.spec.diagnostic:
        path = folder / "stability_telemetry.jsonl"
        _require(meta.sha256_file(path) == log["stability"]["sha256"], "Changed diagnostic telemetry")
        rows = _lines(path)
        _require([(r["epoch"], r["val_nmse"]) for r in rows if r["kind"] == "epoch"] ==
                 [(r["epoch"], r["val_nmse"]) for r in log["history"]] and
                 [(r["epoch"], r["batch"]) for r in rows if r["kind"] == "batch"] ==
                 [(i, j) for i in range(8, 16) for j in range(125)], "Incomplete stability window")
        extra.append(path)
    return meta.file_hashes(extra)


def _training(folder, case, *, publish=False):
    events = _events(folder, case)
    log, saved, hashes = meta.audit_training(folder, case.model, case.provenance, case.config,
                                             case.model_cfg, case.effective_config,
                                             meta.frozen_stems(case.manifests, case.provenance))
    _model_audit(case, log, saved)
    hashes.update(_extra_training(folder, case, log))
    path = folder / "training_manifest.json"
    if publish:
        _require(len(events) == 1, "Already trained")
        _inventory(folder, [*hashes, "events.jsonl"])
        return _publish(path, hashes)
    _require(len(events) >= 2 and events[1]["state"] == "trained" and
             _read(path) == hashes and meta.sha256_file(path) == events[1]["training_sha256"],
             "Changed training freeze")
    if len(events) == 2:
        _inventory(folder, [*hashes, "events.jsonl", path.name])
    return events[1]["training_sha256"]


def _report(folder, case):
    return folder / f"{case.model}_{case.eval_split}_eval.json"


def _frozen_inputs(case):
    from .dataset import MetalSetDataset
    from .evaluate import split_inputs
    channel = case.config["data"]["target_channel"]
    ds = MetalSetDataset(case.manifests[case.eval_split], case.data_root, target_channel=channel,
                         image_size=128, resize_mode="area", random_shift=False)
    return split_inputs(ds, case.split_keys, case.eval_split, channel)


@audit._checked
def validate_report(path: Path, case: Case) -> dict:
    _require(case.stage in (1, 2) and case.eval_split == ("val" if case.stage == 1 else "test")
             and len(case.split_keys) == len({f for _, f in case.split_keys}) == 200,
             "Wrong evaluation split")
    result, log, saved, hashes = meta.validate_colab_report(path, case, return_bundle=True)
    _require("shifted_test_metrics" not in result, "Ambiguous shifted metrics")
    if case.stage == 1:
        # Manifest identities are allowed. Metrics, nested diagnostics and arbitrary extras are not.
        _no_test({k: v for k, v in result.items() if k not in ("manifest_sha256", "manifest_raw_sha256")})
    _check_fields(result, dict(metric_precision="fp64", cache_mb=25., cache_resized_in_ram=True), "P0")
    modes = case.model != "direct_cnn"
    spec = audit.AuditSpec(ID, case.eval_split, case.config["data"]["target_channel"], case.split_keys,
                           (128, 128), modes, case.model.startswith("c2_"), case.model == "c2_g0",
                           _frozen_inputs(case), 16, modes)
    scores = audit.audit_report(dict(result, shifted_test_metrics=result["shifted_metrics"]), spec)
    _require(scores["inputs_verified"], "Unverified evaluation input")
    if case.stage == 1:
        best = log["history"][log["best_epoch"] - 1]
        _require(scores["exact"]["nmse"] == {k: best["val_selection_" + k] for k in ("numerator", "denominator")},
                 "Best validation score not reproducible")
    _model_audit(case, log, saved)
    for block in (log, result):
        _require(block["total_wall_sec"] > 0 and block["cache_build_sec"] >= 0, "Invalid timing")
    m = result["metrics"]
    latency = m["latency_ms_per_img_by_batch"]
    _require(0 <= result["g5_probe_sec"] <= result["total_wall_sec"] and
             result["evaluation_images_per_sec"] == len(case.split_keys) / result["total_wall_sec"],
             "Inconsistent probe duration or throughput")
    _require(min(latency["1"], latency["16"]) > 0 and latency["1"] == m["latency_ms_per_img"]
             and min(m["peak_vram_mb"], log["peak_vram_mb"]) >= 0, "Invalid performance diagnostics")
    if case.spec.hex_closure_mode != "none":
        _require(set(result["hex_closure_diagnostics"]) == set(dict(case.split_keys)) and
                 all(0 <= r["coverage"] <= 1 for r in result["hex_closure_diagnostics"].values()),
                 "Incomplete closure diagnostics")
    if case.spec.complex_transport_mode == "smooth_gauge" or case.spec.variant == MATRIX[1].variant:
        _require(set(result["transport_diagnostics"]) == set(dict(case.split_keys)), "Missing gauge probe")
    hashes.update(_extra_training(path.parent, case, log))
    trained = path.parent / "training_manifest.json"
    _require(_read(trained) == {k: v for k, v in hashes.items() if k not in
             (path.name, "diagnostics.json", "artifact_index.json")}, "Malformed frozen training index")
    hashes[trained.name] = meta.sha256_file(trained)
    excluded = []
    if modes and not scores["symmetry_passed"]:
        excluded.append("ShiftErr/PhaseErr")
    if not scores["nonnegative"]:
        excluded.append("negative intensity")
    return dict(case=case, folder=path.parent, state="completed", result=result, scores=scores, excluded=excluded,
                training={k: log[k] for k in ("best_epoch", "checkpoint_sha256", "total_wall_sec", "peak_vram_mb",
                                              "num_parameters", "best_val_nmse")},
                stability=log.get("stability"), shared_init=log.get("shared_init"), hashes=hashes)


def _failure_files(folder, case):
    _require(case.spec.diagnostic, "Only d1/d2 may terminate on a diagnosed instability")
    path = folder / "stability_telemetry.jsonl"
    last = _lines(path)[-1]
    _require(last["kind"] == "failure" and last["field"] and 1 <= last["location"]["epoch"] <= 50
             and not last["field"].startswith("validation:"), "Unexpected diagnostic failure")
    permitted = {"case.json", "epoch_evidence.jsonl", "checkpoint_events.jsonl", path.name,
                 case.model + "_best.pt"}
    paths = [p for p in folder.iterdir() if p.name != "events.jsonl"]
    _require(all(p.name in permitted for p in paths), "Unexpected failure artifacts")
    return meta.file_hashes(paths)


def verify_completed(folder: Path, case: Case, *, prior_budget=None) -> dict:
    prior = prior_budget is not None and case.run_id in prior_budget["runs"]
    if prior:
        _require(folder.is_dir() and case.stage == 1 and case.retry_of is None and
                 case.provenance.get("git_sha") == prior_budget["git_sha"] and
                 case.environment_sha256 == prior_budget["colab_env_meta_sha256"] and
                 case.prior_env_sha256 is None, "Missing or mismatched prior budget run")
    events = _events(folder, case)
    last = events[-1]
    if prior:
        _require(last["state"] == "completed" and
                 last.get("artifact_sha256") == prior_budget["runs"][case.run_id],
                 "Prior budget run incomplete or artifact pin changed")
    if last["state"] == "diagnostic_failure":
        hashes = _failure_files(folder, case)
        _require(last["sha256"] == hashes, "Diagnostic evidence changed")
        return dict(case=case, folder=folder, state=last["state"], hashes=hashes, excluded=["instability"])
    _require(last["state"] == "completed", "Incomplete run must not be reused")
    record = validate_report(_report(folder, case), case)
    hashes = record["hashes"]
    path = folder / "artifact_manifest.json"
    _inventory(folder, [*hashes, path.name, "events.jsonl"])
    _require(last.get("artifact_sha256") and hashes == _read(path, last["artifact_sha256"]) and
             hashes["training_manifest.json"] == events[1]["training_sha256"], "Damaged completion record")
    return record


def _replaced_priors(records, prior_budget):
    """A separately authorized retry replaces a result, never the obligation to audit the signed original."""
    for ref in records:
        case = ref["case"]
        if case.retry_of is None:
            continue
        run = _run_id(_number(case.spec, case.stage, case.seed))
        if run in prior_budget["runs"]:
            original = replace(case, run_id=run, retry_of=None, context=dict(case.context, run_id=run),
                               provenance=dict(case.provenance, run_id=run, git_sha=prior_budget["git_sha"]),
                               environment_sha256=prior_budget["colab_env_meta_sha256"], prior_env_sha256=None)
            yield dict(folder=ref["folder"].parent / run, case=original)


def _replay(records, specs, stage, selection=None, *, prior_budget=None):
    seeds = (42,) if stage == 1 else SEEDS
    expected = [(s, k) for s in specs for k in seeds]
    _require(len(records) == len(expected), "Incomplete matrix")
    prior_runs = prior_budget["runs"] if stage == 1 and prior_budget is not None else {}
    checked = []
    for record, (spec, seed) in zip(records, expected):
        _require(set(record) == {"case", "folder"}, "Only raw run references may enter replay")
        case = record["case"]
        if case.retry_of is None:
            _require(case.run_id == _run_id(_number(spec, stage, seed)), "Misnumbered canonical run")
        else:
            _require(re.fullmatch(r"RUN-EXP-0006-\d{3}", case.run_id) and int(case.run_id[-3:]) >= 32,
                     "Invalid retry ID")
        _require((case.stage, case.seed, case.spec) == (stage, seed, spec) and
                 case.eval_split == ("val" if stage == 1 else "test") and
                 case.context["selection_sha256"] == (digest(selection) if selection else None) and
                 case.effective_config == _config(ROOT, spec, seed)[2], "Case/split/seed mismatch")
        _check_fields(case.context, dict(matrix_sha256=MATRIX_SHA256, stage=stage, seed=seed,
                      variant=spec.variant, run_id=case.run_id, eval_split=case.eval_split,
                      effective_config_sha256=digest(case.effective_config)), "run")
        _check_fields(case.provenance, case.context, "context")
        checked.append(verify_completed(record["folder"], case, prior_budget=prior_budget))
    run_ids = {r["case"].run_id for r in checked}
    _require(len(run_ids) == len(expected), "Duplicate run")
    if prior_runs:
        for ref in _replaced_priors(records, prior_budget):
            verify_completed(**ref, prior_budget=prior_budget)
            run_ids.add(ref["case"].run_id)
        _require(prior_runs.keys() <= run_ids, "Missing signed prior budget run")
    for key in ("plan_sha256", "payload_sha256", "manifest_sha256"):
        _require(len({digest(r["case"].provenance[key]) for r in checked}) == 1, "Mixed run identity")
    current = [r["case"] for r in checked if r["case"].run_id not in prior_runs]
    if current:
        _require(len({c.provenance["git_sha"] for c in current}) == 1, "Mixed run identity")
        _require(len({c.environment_sha256 for c in current}) == 1, "Mixed environments")
        if prior_budget is not None:
            prior_env = prior_budget["colab_env_meta_sha256"]
            _require(current[0].provenance["git_sha"] != prior_budget["git_sha"] and
                     current[0].environment_sha256 and current[0].environment_sha256 != prior_env and
                     all(c.prior_env_sha256 == prior_env for c in current),
                     "Unauthorized reuse of prior budget identity")
    audit.require_paired_inputs([r["result"] for r in checked if "result" in r])
    return checked


def _stage1_records(records):
    rows = []
    for j, record in enumerate(records, 1):
        case = record["case"]
        s = case.spec
        cfg = case.effective_config
        row = dict(ordinal=j, variant=s.variant, run_id=case.run_id, seed=42, split="val",
                   candidate=not s.diagnostic, state=record["state"], excluded=record["excluded"],
                   plan_sha256=case.context["plan_sha256"], git_sha=case.provenance["git_sha"],
                   payload_sha256=PAYLOAD_SHA256, effective_config_sha256=digest(cfg),
                   environment_sha256=case.environment_sha256, model=case.model_cfg, train=cfg["train"],
                   graph=cfg["graph"], model_name=case.model, track=s.track,
                   data={k: v for k, v in cfg["data"].items() if k != "test_manifest"},
                   evidence_sha256=digest(record["hashes"]), events_sha256=meta.sha256_file(record["folder"] / "events.jsonl"))
        if "result" in record:
            r, scores = record["result"], record["scores"]
            row.update(nmse=scores["exact"]["nmse"], iou=scores["exact"]["contour_iou"],
                       val_nmse=scores["metrics"]["nmse"], val_iou=scores["metrics"]["contour_iou"],
                       report_sha256=record["hashes"][f"{case.model}_val_eval.json"],
                       sample_set_sha256=r["sample_set_sha256"], shared_init=record["shared_init"],
                       stability=record["stability"], training=record["training"],
                       evaluation={k: r[k] for k in ("g5_probe_sec", "total_wall_sec", "evaluation_images_per_sec")})
        rows.append(row)
    return rows


def select_stage1(records: list[dict], *, prior_budget=None) -> dict:
    return _selection(_stage1_records(_replay(records, MATRIX, 1, prior_budget=prior_budget)))


def _mean(values):
    return sum(values, Fraction()) / len(values)


def _paired(a, b, resist):
    if any(r["excluded"] for r in a + b):
        return dict(gain=None, passed=None, reason="invalid evidence")
    av, bv = [[audit.exact_value(r["scores"]["exact"]["nmse"]) for r in group] for group in (a, b)]
    u, v = _mean(av), _mean(bv)
    seed_delta = [x - y for x, y in zip(av, bv)]
    def nmse(row):
        return Fraction.from_float(row[audit.BASE[0]]) / (Fraction.from_float(row[audit.BASE[1]]) + audit.EPS)

    diffs = [_mean([nmse(x["result"]["per_mask_metrics"][i]) - nmse(y["result"]["per_mask_metrics"][i])
                    for x, y in zip(a, b)]) for i in range(200)]
    _require(_mean(diffs) == u - v == _mean(seed_delta), "Inconsistent paired evidence")
    improved, tied = sum(d < 0 for d in diffs), diffs.count(0)
    wins = sum(d < 0 for d in seed_delta)
    iou = _mean([audit.exact_value(x["scores"]["exact"]["contour_iou"]) -
                 audit.exact_value(y["scores"]["exact"]["contour_iou"]) for x, y in zip(a, b)])
    rng = np.random.Generator(np.random.PCG64(STATS["bootstrap_seed"]))
    family = np.asarray(diffs, dtype=np.float64)
    draws = family[rng.integers(0, 200, (STATS["draws"], 200))].mean(axis=1)
    # NumPy before 1.22 calls the same linear method "interpolation".
    method = {"method" if np.lib.NumpyVersion(np.__version__) >= "1.22.0" else "interpolation": "linear"}
    passed = 100*u <= 95*v and wins >= 2 and improved >= 101 and (not resist or iou >= -Fraction(2, 1000))
    return dict(gain=float(1-u/v) if v else None, passed=passed if v else None, iou_delta=float(iou),
                seed_delta=list(map(float, seed_delta)), improved_seeds=wins,
                family_delta=dict(zip((f for _, f in a[0]["case"].split_keys), family.tolist())),
                mean=float(u-v), quartiles=np.quantile(family, [.25, .5, .75], **method).tolist(),
                improved=improved, tied=tied, worse=200-improved-tied,
                paired_ci95=np.quantile(draws, [.025, .975], **method).tolist())


def compare_stage2(records: list[dict], selection: dict, *, prior_budget=None) -> dict:
    specs = stage2_specs(selection)
    runs = _replay(records, specs, 2, selection, prior_budget=prior_budget)
    groups = {s.variant: runs[3*i:3*i+3] for i, s in enumerate(specs)}
    summary, comparisons = {}, {}
    for name, group in groups.items():
        vals = [r["scores"]["metrics"]["nmse"] for r in group]
        summary[name] = dict(mean=statistics.mean(vals), sample_std=statistics.stdev(vals),
                             runs=[dict(run_id=r["case"].run_id, seed=r["case"].seed, training=r["training"],
                                        excluded=r["excluded"], metrics=r["result"]["metrics"],
                                        shifted_metrics=r["result"]["shifted_metrics"],
                                        seconds=r["result"]["total_wall_sec"], evidence_sha256=digest(r["hashes"]))
                                   for r in group])
        if name in SLOTS[:3]:
            comparisons[name] = {b: _paired(group, groups[b], True) for b in SLOTS[3:5]}
    comparisons[SLOTS[5]] = {SLOTS[6]: _paired(groups[SLOTS[5]], groups[SLOTS[6]], False)}
    primary = [r["passed"] for r in comparisons[SLOTS[0]].values()]
    return dict(protocol=STATS, numpy_version=np.__version__, selection_sha256=digest(selection),
                primary=selection["primary"], primary_passed=None if None in primary else all(primary),
                groups=summary, comparisons=comparisons)


def check_authorization(authorization, scope, plan_hash, approval_ref, frozen, git_sha):
    """The lead supplies a separate file and an independently confirmed byte digest."""
    path, expected = authorization
    _require(path and expected and re.fullmatch("[a-f0-9]{64}", expected), "Missing authorization pin")
    auth = meta.strict_json(meta.artifact_bytes(Path(path), expected))
    _check_fields(auth, dict(experiment_id=ID, approved_by="project-lead", approval_ref=approval_ref,
                  plan_frozen_at=frozen, plan_sha256=plan_hash, git_sha=git_sha, yaml_sha256=YAML_SHA256,
                  matrix_sha256=MATRIX_SHA256, payload_sha256=PAYLOAD_SHA256,
                  manifest_sha256=MANIFEST_SHA256), "execution authorization")
    _require(isinstance(auth["run_scopes"], list) and scope in auth["run_scopes"] and
             set(auth["run_scopes"]) <= {"stage1", "stage2"}, "Unauthorized phase")
    if "stage_budget_sec" in auth:
        budgets = auth["stage_budget_sec"]
        _require(isinstance(budgets, dict) and budgets.keys() == DEFAULT_BUDGETS.keys() and
                 all(type(budgets[k]) is int and minimum <= budgets[k] <= 86400
                     for k, minimum in DEFAULT_BUDGETS.items()), "Invalid stage_budget_sec")
    if "prior_budget_runs" in auth:
        prior = auth["prior_budget_runs"]
        _require(isinstance(prior, dict) and set(prior) == {"git_sha", "colab_env_meta_sha256", "runs"},
                 "Invalid prior_budget_runs")
        _require(isinstance(prior["git_sha"], str) and prior["git_sha"] != git_sha and
                 re.fullmatch("[0-9a-f]{40}(?:[0-9a-f]{24})?", prior["git_sha"]),
                 "Invalid prior budget git_sha")
        runs = prior["runs"]
        _require(isinstance(runs, dict) and runs and
                 runs.keys() <= {_run_id(i) for i in range(1, len(MATRIX) + 1)},
                 "Expected canonical Stage 1 prior budget runs")
        _require(all(isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha)
                     for sha in (prior["colab_env_meta_sha256"], *runs.values())),
                 "Invalid prior budget SHA-256")
    for track, sha in YAML_SHA256.items():
        meta.frozen_text_hashes(_path(ROOT, track).read_bytes(), sha)


def approval(scope, authorization):
    git = meta._git("rev-parse", "HEAD")
    plan = meta.require_phase_c(PLAN, git, experiment_id=ID, authorization=authorization, scope=scope)
    return git, plan


def require_dispatch(config: Path, provenance: dict, *, operation: str) -> Case:
    """An environment string alone cannot unlock either CLI, even with a signed Plan."""
    active = CONTEXT.get()
    scope = "stage1" if provenance.get("stage") == 1 else "stage2"
    git, plan = approval(scope, active[0].authorization if active else None)
    _require(active is not None and operation == active[2], "No active scheduler dispatch")
    runner, case, _ = active
    _require(operation in ("train", "evaluate") and config.resolve() == _path(ROOT, case.spec.track)
             and git == case.provenance["git_sha"] and plan == case.context["plan_sha256"]
             and digest(provenance) == digest(case.context), "Invalid context or revision")
    expected = runner.make_case(case.spec, case.stage, case.seed)
    _require(expected == case, "Unregistered model, split, seed or run")
    if case.stage == 2:
        runner.check_selection()
        if operation == "evaluate":
            runner.check_freeze()
        else:
            _require(not runner.freeze_path.exists(), "Stage 2 already frozen")
    folder = runner.output / case.run_id
    if operation == "train":
        _inventory(folder, ["case.json", "events.jsonl"])
        _require(len(_events(folder, case)) == 1, "Not a new run")
    else:
        _require(len(_events(folder, case)) == 2, "Evaluation requires a trained run")
        _training(folder, case)
    return case


def dispatch_args(config, context, args, operation):
    case = require_dispatch(config, context, operation=operation)
    runner = CONTEXT.get()[0]
    expected = runner.arguments(case, operation)
    _require(vars(args) == vars(expected), "Unregistered CLI overrides, split, checkpoint or destination")
    return case


def _environment(git, plan):
    train.resolve_device("cuda")
    prop = torch.cuda.get_device_properties(0)
    _require("L4" in prop.name.split(), "Formal matrix requires NVIDIA L4")
    deps = subprocess.check_output([sys.executable, "-B", "-m", "pip", "--disable-pip-version-check", "freeze"])
    source = meta._git("remote", "get-url", "origin")
    return dict(git_sha=git, git_dirty=False, source_sha256=digest(source),
                python_version=platform.python_version(), torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda, cudnn=torch.backends.cudnn.version(), numpy=np.__version__,
                platform=platform.platform(), gpu_name=prop.name, memory_bytes=prop.total_memory,
                tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                deterministic=torch.are_deterministic_algorithms_enabled(), benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic, amp_train=True, amp_eval=False,
                dependencies_sha256=hashlib.sha256(deps).hexdigest(), plan_sha256=plan, yaml_sha256=YAML_SHA256,
                matrix_sha256=MATRIX_SHA256, payload_sha256=PAYLOAD_SHA256, manifest_sha256=MANIFEST_SHA256,
                preprocessing_sha256=digest(dict(image_size=128, resize="area", random_shift=False)),
                producer="EXP-0004", consumer=ID)


def _check_environment(path, expected, sha256):
    saved = _read(path, sha256)
    _require(isinstance(saved, dict) and "utc" in saved, f"Invalid {path.name}")
    saved.pop("utc")
    _require(digest(saved) == digest(expected), f"Execution environment changed: {path.name}")


class Runner:
    def __init__(self, args):
        self.authorization = (args.authorization, args.authorization_sha256)
        scope = "stage1" if args.command in ("stage1", "select") else "stage2"
        self.git, self.plan = approval(scope, self.authorization)
        self.auth = meta.strict_json(meta.artifact_bytes(args.authorization, args.authorization_sha256))
        self.budgets = self.auth.get("stage_budget_sec", DEFAULT_BUDGETS).copy()
        self.prior_budget = self.auth.get("prior_budget_runs")
        self.prior_env_hash = None
        _require(not meta.colab_context(), "Nested experiment contexts")
        self.manifest_dir, self.data_root, self.output = (getattr(args, k).resolve() for k in
                                                         ("manifest_dir", "data_root", "output_dir"))
        _require(all(p != self.output and p not in self.output.parents and self.output not in p.parents
                     for p in (ROOT, self.data_root, self.manifest_dir)), "Separate outputs from checkout and data")
        self.environment = _environment(self.git, self.plan)
        self.verify_pilot()
        path = self.output / ENV_FILE
        if self.prior_budget is not None:
            prior_git = self.prior_budget["git_sha"]
            self.prior_env_hash = self.prior_budget["colab_env_meta_sha256"]
            _check_environment(path, dict(self.environment, git_sha=prior_git), self.prior_env_hash)
            path = self.output / AMENDMENT_FILE
            amendment = dict(self.environment, prior_env_sha256=self.prior_env_hash, prior_git_sha=prior_git)
            if not path.exists():
                _publish(path, dict(utc=_utc(), **amendment))
            self.env_hash = meta.sha256_file(path)
            _check_environment(path, amendment, self.env_hash)
        elif path.exists():
            saved = _read(path)
            saved.pop("utc")
            _require(saved == self.environment, "Execution environment changed")
            self.env_hash = meta.sha256_file(path)
        else:
            self.output.mkdir(parents=True, exist_ok=True)
            _require(not any(self.output.iterdir()), "Missing environment evidence")
            self.env_hash = _publish(path, dict(utc=_utc(), **self.environment))
        self.selection_path = self.output / "stage1_selection.json"
        self.freeze_path = self.output / "stage2_training_freeze.json"
        self.selection = None
        self.retries = {}
        for n, retry in enumerate(self.auth.get("retries", []), 32):
            old = retry["retry_of"]
            _require(re.fullmatch("RUN-EXP-0006-[0-9]{3}", old) and 0 < int(old[-3:]) < n
                     and old not in self.retries and retry["run_id"] == _run_id(n), "Invalid retry scope")
            incident = self.output / old
            _require(digest(meta.file_hashes(incident.iterdir())) == retry["incident_sha256"],
                     "Retry incident changed")
            self.retries[old] = _run_id(n)

    def verify_pilot(self):
        from scripts.pack_metalset_pilot import verify_local_pilot
        self.pilot = verify_local_pilot(self.data_root, self.manifest_dir)
        _pilot(self.pilot)

    def make_case(self, spec, stage, seed):
        canonical = _run_id(_number(spec, stage, seed))
        prior = (stage == 1 and self.prior_budget is not None and canonical in self.prior_budget["runs"]
                 and canonical not in self.retries)
        git = self.prior_budget["git_sha"] if prior else self.git
        case = case_identity(ROOT, spec, stage=stage, seed=seed, git_sha=git, plan_sha256=self.plan,
                             pilot=self.pilot, manifest_dir=self.manifest_dir,
                             selection=self.selection if stage == 2 else None)
        while case.run_id in self.retries:
            run = self.retries[case.run_id]
            case = replace(case, run_id=run, retry_of=case.run_id, context=dict(case.context, run_id=run),
                           provenance=dict(case.provenance, run_id=run))
        identity = {k: self.environment[k] for k in meta.ENVIRONMENT}
        return replace(case, data_root=self.data_root, environment_sha256=self.prior_env_hash if prior else self.env_hash,
                       prior_env_sha256=None if prior else self.prior_env_hash,
                       provenance=dict(case.provenance, **identity))

    def refs(self, stage):
        specs = MATRIX if stage == 1 else stage2_specs(self.selection)
        cases = [self.make_case(s, stage, k) for s in specs for k in ((42,) if stage == 1 else SEEDS)]
        return [dict(case=c, folder=self.output / c.run_id) for c in cases]

    def select(self, publish=False):
        self.selection = select_stage1(self.refs(1), prior_budget=self.prior_budget)
        if publish:
            sha = _publish(self.selection_path, self.selection)
            _publish(self.selection_path.with_suffix(".sha256"), sha)
        self.check_selection()

    def check_selection(self):
        sha = _read(self.selection_path.with_suffix(".sha256"))
        raw = meta.artifact_bytes(self.selection_path, sha)
        _require(self.selection and digest(meta.strict_json(raw)) == digest(self.selection), "Stage 1 selection changed")

    def freeze(self, publish=False):
        if self.selection is None or self.prior_budget is not None:
            self.select()
        else:
            self.check_selection()
        refs = self.refs(2)
        frozen = {c["case"].run_id: _training(**c) for c in refs}
        self.frozen = dict(selection_sha256=digest(self.selection), protocol=STATS, training=frozen)
        if publish:
            _publish(self.freeze_path, self.frozen)
        self.check_freeze()

    def check_freeze(self):
        _require(digest(_read(self.freeze_path)) == digest(self.frozen), "Missing or altered freeze")
        for run, sha in self.frozen["training"].items():
            folder = self.output / run
            bound = meta.strict_json(meta.artifact_bytes(folder / "training_manifest.json", sha))
            _require(meta.file_hashes(folder / name for name in bound) == bound, "Frozen weights changed")

    def arguments(self, case, operation):
        from . import evaluate
        folder = self.output / case.run_id
        common = ["--config", str(_path(ROOT, case.spec.track)), "--model", case.model,
                  "--device", "cuda", "--data-root", str(self.data_root)]
        if operation == "train":
            return train.build_argparser().parse_args(common + ["--amp", "--output-dir", str(folder)])
        return evaluate.build_argparser().parse_args(common + [
            "--checkpoint", str(folder / (case.model + "_best.pt")), "--split", case.eval_split,
            "--w3-sparse-diagnostic", "--out-json", str(_report(folder, case))])

    def invoke(self, case, operation):
        from .evaluate import evaluate_from_args
        _require(not meta.colab_context(), "Overlapping experiment contexts")
        token = CONTEXT.set((self, case, operation))
        os.environ[meta.EXP0006_COLAB_CONTEXT] = json.dumps(case.context)
        try:
            invoke = train.train_from_args if operation == "train" else evaluate_from_args
            invoke(self.arguments(case, operation))
        finally:
            os.environ.pop(meta.EXP0006_COLAB_CONTEXT)
            CONTEXT.reset(token)

    def run_case(self, folder, case, operation):
        if self.prior_budget is not None and case.run_id in self.prior_budget["runs"]:
            verify_completed(folder, case, prior_budget=self.prior_budget)
            return 0.
        if folder.exists():
            events = _events(folder, case)
            state = events[-1]["state"]
            if state in ("completed", "diagnostic_failure"):
                if case.stage == 2:
                    self.check_freeze()
                verify_completed(folder, case)
                return 0.
            _require(state == "trained", "Interrupted run retained. Explicit new retry ID required")
            _training(folder, case)
            if operation == "train":
                return 0.
        else:
            _require(operation == "train", "Missing training")
            folder.mkdir(exist_ok=False)
            _publish(folder / "case.json", _case_doc(case))
            _event(folder, case, "running")
        start = time.monotonic()
        try:
            approval(f"stage{case.stage}", self.authorization)
            self.verify_pilot()
            self.invoke(case, operation)
            if operation == "train":
                sha = _training(folder, case, publish=True)
                elapsed = time.monotonic() - start
                _event(folder, case, "trained", elapsed, training_sha256=sha)
            else:
                result = validate_report(_report(folder, case), case)
                sha = _publish(folder / "artifact_manifest.json", result["hashes"])
                elapsed = time.monotonic() - start
                _event(folder, case, "completed", elapsed, artifact_sha256=sha)
                verify_completed(folder, case)
            return elapsed
        except BaseException as exc:
            elapsed = time.monotonic() - start
            if (case.spec.diagnostic and operation == "train" and isinstance(exc, FloatingPointError)
                    and str(exc).startswith("Non-finite stability observation:")):
                try:
                    hashes = _failure_files(folder, case)
                except (OSError, ValueError, KeyError):
                    pass
                else:
                    _event(folder, case, "diagnostic_failure", elapsed, sha256=hashes, error=str(exc))
                    return elapsed
            _event(folder, case, "failed", elapsed, error=repr(exc), operation=operation)
            raise

    def run(self, stage, phase="train"):
        if stage == 2 and phase == "train":
            if self.freeze_path.exists():
                self.freeze()
                return
            if self.selection is None:
                self.select()
        refs = self.refs(stage)
        limit = self.budgets[f"stage{stage}"]
        pinned = []
        if stage == 1 and self.prior_budget is not None:
            # Audit every pinned run before dispatching any new case, even for a non-prefix subset.
            prior_runs = self.prior_budget["runs"]
            pinned = [r for r in refs if r["case"].run_id in prior_runs]
            pinned.extend(_replaced_priors(refs, self.prior_budget))
            for ref in pinned:
                self.run_case(**ref, operation="evaluate")
            refs = [r for r in refs if r["case"].run_id not in prior_runs]
        used = sum(sum(e["seconds"] for e in _events(**r)) for r in pinned + refs if r["folder"].exists())
        completed = []
        for ref in refs:
            folder, case = ref["folder"], ref["case"]
            state = _events(folder, case)[-1]["state"] if folder.exists() else None
            pending = state is None or (state == "trained" and (stage == 1 or phase == "test"))
            forecast = (840 if stage == 1 else (600 if phase == "train" else 60))
            if completed:
                forecast = max(forecast, statistics.mean(completed))
            if pending and used + forecast > limit:
                raise RuntimeError("GPU budget exhausted or insufficient for next case. Matrix incomplete")
            elapsed = 0.
            if phase == "train" and (stage != 1 or state is None):
                elapsed += self.run_case(**ref, operation="train")
            if stage == 1 or phase == "test":
                elapsed += self.run_case(**ref, operation="evaluate")
            used += elapsed
            if elapsed:
                completed.append(elapsed)
            print(case.run_id, "remaining seconds", round(limit - used, 2))

    def summarize(self):
        self.freeze()
        summary = compare_stage2(self.refs(2), self.selection, prior_budget=self.prior_budget)
        rows = self.selection["records"]
        r2 = rows[1]
        anchor = {}
        for j in (0, 2, 3, 4, 5, 8, 9):
            row = rows[j]
            anchor[row["variant"]] = {k: row[k] - r2[k] for k in ("val_nmse", "val_iou")}
        probes = {}
        refs = self.refs(1)
        for j in (1, 8, 9):
            report = verify_completed(**refs[j], prior_budget=self.prior_budget)["result"]
            if j == 8:
                probes["closure_coverage"] = statistics.mean(x["coverage"] for x in
                                                              report["hex_closure_diagnostics"].values())
            else:
                probes[MATRIX[j].variant] = {band: max(x[band]["contraction_relative"] for x in
                                              report["transport_diagnostics"].values())
                                              for band in ("zero", "tiny", "weak", "ordinary")}
        summary.update(anchor_deltas=anchor, diagnostics=probes, synthetic_dark_gradients=_dark_gradients(),
                       synthetic_closure=_closure_probes(),
                       stage1=rows, freeze_sha256=digest(self.frozen))
        _publish(self.output / "exp0006_summary.json", summary)
        print(json.dumps({k: summary[k] for k in ("primary", "primary_passed", "anchor_deltas", "diagnostics",
                                                 "synthetic_dark_gradients")}, indent=2))


def _dark_gradients():
    stats = []
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            for eps in (1e-5, 1e-4):
                torch.random.default_generator.manual_seed(seed)
                head = CircularResistHead(use_film=True, norm_type="pixel_rmsnorm", norm_eps=eps).double()
                dark = torch.zeros(1, 16, 16, dtype=torch.double)
                row = dict(seed=seed, eps=eps)
                for name, x in (("dark", dark), ("mixed", torch.cat((dark, torch.ones_like(dark).expand(7,-1,-1))))):
                    y = head(x, x.new_zeros(len(x), 64))
                    grad = torch.autograd.grad(y.square().mean(), tuple(head.parameters()))
                    row[name] = float(torch.cat([g.flatten() for g in grad]).norm())
                stats.append(row)
    return stats


def _model_tests():
    """Load the checkout's Gate 0 module even when invoked outside the repository."""
    sys.path.insert(0, str(ROOT))
    try:
        # A cached package can take precedence even over the first sys.path entry.
        import tests
        _require(Path(tests.__file__ or "").resolve() == ROOT / "tests/__init__.py",
                 f"Unexpected tests package: {tests.__file__}")
        from tests import test_exp0006_models
        _require(Path(test_exp0006_models.__file__).resolve() == ROOT / "tests/test_exp0006_models.py",
                 f"Unexpected Gate 0 module: {test_exp0006_models.__file__}")
        return test_exp0006_models
    finally:
        sys.path.pop(0)


@torch.no_grad()
def _closure_probes(model_tests=None):
    """Reuse the model gates' analytic spectra. Quantization is a separate observation."""
    if model_tests is None:
        model_tests = _model_tests()
    harmonic, sparse_pair = model_tests.harmonic, model_tests.sparse_pair

    spectra = {"C35": harmonic(4), "C55": sparse_pair([(0, 1), (1, -2), (1, 1)], (1, -2)),
               "negative": harmonic(8)}
    graph = PupilFrequencyGraph()
    rows = []
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            torch.random.default_generator.manual_seed(seed)
            spec = MATRIX[8]
            model = build_case_model(spec.model, graph, _config(ROOT, spec, seed)[1]).double().eval()
            for name, spectrum in spectra.items():
                x = torch.fft.ifft2(torch.fft.ifftshift(spectrum, dim=(-2, -1)), norm="forward").real
                quantized = mask_to_spectrum((x * 255).round() / 255)
                for label, a in (("analytic", spectrum), ("8bit", quantized)):
                    _, aux = model.forward_from_spectrum(a, return_aux=True)
                    high = (aux["hex_confidence"] >= 100 / 101).all(0)
                    real, imag = aux["hex_features"].reshape(2, 22, -1).chunk(2, dim=-1)
                    z = torch.complex(real, imag)
                    delta = (z[0] - z[1]).abs()
                    peak = float(delta[high].max()) if high.any() else None
                    magnitude_delta = float((z[0].abs() - z[1].abs()).abs().max())
                    if label == "analytic":
                        _require(magnitude_delta <= 1e-12 and (float(delta.max()) <= 1e-12 if name == "negative"
                                 else peak is not None and peak > 1e-6), "Analytic closure gate failed")
                    rows.append(dict(seed=seed, probe=name, stratum=label, high_count=int(high.sum()),
                                     phase_peak=peak, magnitude_delta=magnitude_delta))
    return rows


def matrix():
    graph = PupilFrequencyGraph(128, 16)
    anchors = set()
    for j, (spec, count) in enumerate(zip(MATRIX, PARAMETERS), 1):
        torch.manual_seed(42)
        _, cfg, effective = _config(ROOT, spec, 42)
        model = build_case_model(spec.model, graph, cfg)
        _require(count_parameters(model) == count, "Parameter count changed")
        diff = ""
        if j in (2, 9, 10):
            anchors.add(model.shared_init_summary["anchor_sha256"])
            if j != 2:
                key = "hex_closure_mode" if j == 9 else "complex_transport_mode"
                diff = f"r2 delta: {key}={cfg[key]}"
        print(_run_id(j), spec.variant, spec.track, spec.model, spec.film_scope, spec.head,
              spec.resist_norm_type, spec.resist_norm_eps, count, "eligible" if not spec.diagnostic else "diagnostic",
              diff, digest(effective))
    _require(len(anchors) == 1, "G5 common initial values changed")
    print("Stage 1: 10 runs, seed 42, 8 eligible, val only, top 2 + third if 100 V3 <= 101 V2")
    print("Stage 2: 18/21 from scratch, seeds 42/123/456, 011-031; optional 017-019; full freeze before test")
    print(*SLOTS)
    print("matrix_sha256", MATRIX_SHA256)


def gate0():
    matrix()
    model_tests = _model_tests()
    print("Gate 0 tests", Path(model_tests.__file__).resolve())
    print("synthetic closure", json.dumps(_closure_probes(model_tests)))
    suite = unittest.defaultTestLoader.loadTestsFromModule(model_tests)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    _require(result.testsRun and result.wasSuccessful() and not result.skipped, "Synthetic Gate 0 failed")


def _synthetic_rows(third):
    rows = []
    for i, s in enumerate(MATRIX, 1):
        _, model, eff = _config(ROOT, s, 42)
        value = {9: 50, 10: 100, 5: third}.get(i, 200)
        rows.append(dict(variant=s.variant, ordinal=i, seed=42, split="val", state="completed",
                         candidate=not s.diagnostic, excluded=[], model=model, effective_config_sha256=digest(eff),
                         nmse=audit._fraction(Fraction(value, 1000)), iou=audit._fraction(Fraction(1, 2))))
    return rows


def smoke(device="cpu"):
    """Small independent tensors. No manifest, Dataset, Plan or persistent run directory."""
    graph = PupilFrequencyGraph(48, 16)
    with tempfile.TemporaryDirectory() as tmp:
        for j in (4, 8, 9):
            spec = MATRIX[j]
            torch.manual_seed(42)
            cfg = _config(ROOT, spec, 42)[1]
            model = build_case_model(spec.model, graph, cfg).to(device)
            optimizer = train.build_optimizer(model, .001, .0001)
            generator = torch.Generator().manual_seed(500 + j)
            x, y = torch.rand((2, 1, 48, 48), generator=generator).to(device)
            loss = (model(x) - y).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            model.eval()
            with torch.no_grad():
                pred = model(x)
                path = Path(tmp) / (spec.variant + ".pt")
                sha = meta.publish_checkpoint(path, {"model": model.state_dict()})
                new = build_case_model(spec.model, graph, cfg).to(device).eval()
                new.load_state_dict(meta.load_verified_checkpoint(path, expected_sha256=sha)[0]["model"])
                torch.testing.assert_close(new(x), pred)
                print("synthetic", spec.variant, "loss", float(loss), "checkpoint replay OK")
        for third, n in ((102, 18), (101, 21)):
            selection = _selection(_synthetic_rows(third))
            specs = stage2_specs(selection)
            numbers = {_number(s, 2, seed) for s in specs for seed in SEEDS}
            _require(len(numbers) == n and max(numbers) == 31, "Incorrect slot allocation")
            for s in specs:
                build_case_model(s.model, graph, _config(ROOT, s, 42)[1])
            print("synthetic Stage 2", n, "OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("matrix", "gate0", "smoke", "stage1", "select", "stage2", "summarize"):
        sub = commands.add_parser(name)
        if name == "smoke":
            sub.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
        if name in ("stage1", "select", "stage2", "summarize"):
            for key in ("manifest-dir", "data-root", "output-dir", "authorization"):
                sub.add_argument("--" + key, type=Path, required=True)
            sub.add_argument("--authorization-sha256", required=True)
        if name == "stage2":
            sub.add_argument("--phase", required=True, choices=("train", "freeze", "test"))
    args = parser.parse_args()
    if args.command in ("matrix", "gate0", "smoke"):
        torch.set_num_threads(min(2, torch.get_num_threads()))
        return {"matrix": matrix, "gate0": gate0, "smoke": lambda: smoke(args.device)}[args.command]()
    runner = Runner(args)
    if args.command == "stage1":
        runner.run(1)
        return
    if args.command == "select":
        runner.select(publish=True)
        print("promoted", runner.selection["promoted"])
    elif args.command == "summarize":
        runner.summarize()
    elif args.phase == "freeze":
        runner.freeze(publish=True)
    else:
        if args.phase == "test":
            runner.freeze()
        runner.run(2, args.phase)


if __name__ == "__main__":
    # The CLI and the in-process training/evaluation hooks must share one ContextVar.
    from .exp0006 import main as run
    run()
