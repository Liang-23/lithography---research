"""Offline dispatch, exact selection and replay tests. No authorized data required."""
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from fd_gnn import audit_invariants as audit, evaluate, exp0006 as e, run_metadata as meta, train
from fd_gnn.layers import ZeroInitLinear


APPROVAL_REF = ("Project lead explicit chat approval on 2026-12-21 authorizing EXP-0006 Plan freeze "
                "(stage1 + stage2), DATA-0001 pilot reuse, and Colab L4 execution")


def synthetic_authorization(git_sha, **extra):
    return dict(experiment_id="EXP-0006", approved_by="project-lead", approval_ref=APPROVAL_REF,
                plan_frozen_at="2026-12-21", plan_sha256=meta.frozen_text_hashes(e.PLAN.read_bytes())[1],
                git_sha=git_sha, yaml_sha256=e.YAML_SHA256, matrix_sha256=e.MATRIX_SHA256,
                payload_sha256=e.PAYLOAD_SHA256, manifest_sha256=e.MANIFEST_SHA256,
                run_scopes=["stage1", "stage2"], **extra)


def synthetic_pilot():
    return dict(experiment_id="EXP-0004", data_id="DATA-0001", payload_sha256=e.PAYLOAD_SHA256,
                manifest_sha256={f"pilot_{k}.csv": v for k, v in e.MANIFEST_SHA256.items()},
                split_counts=dict(train=1000, val=200, test=200), unique_families=1400, total_png_files=5600,
                cross_split_family_overlap=0, cross_split_stem_overlap=0)


def synthetic_manifest(path):
    split = path.stem.split("_")[1]
    count = synthetic_pilot()["split_counts"][split]
    rows = [dict(stem=f"{split}{i}", family_id=f"{split}f{i}") for i in range(count)]
    return rows, "a"*64, e.MANIFEST_SHA256[split]


def synthetic_case(spec, seed=42, selection=None):
    with mock.patch.object(meta, "read_manifest", new=synthetic_manifest):
        return e.case_identity(e.ROOT, spec, stage=2 if selection else 1, seed=seed, git_sha="a"*40,
                               plan_sha256="b"*64, pilot=synthetic_pilot(), manifest_dir=Path("synthetic"),
                               selection=selection)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        count = torch.get_num_threads()
        torch.set_num_threads(min(count, 2))
        cls.addClassCleanup(torch.set_num_threads, count)

    def test_stage1_exact_matrix(self):
        names = ("s1_r1_007_ref", "s1_r2_007_const_g0", "s1_r3_readout_film_only", "s1_r4_graph_film_only",
                 "s1_r5_pixel_rmsnorm", "s1_r6_no_norm", "s1_d1_003_diag", "s1_d2_003_bounded_film",
                 "s1_s1_hex_closure", "s1_s2_smooth_gauge_transport")
        self.assertEqual(tuple(s.variant for s in e.stage1_specs()), names)
        graph = e.PupilFrequencyGraph()
        flags = ("111", "111", "001", "110", "111", "111", "110", "110", "111", "111")
        counts = (444961, 371705, 303065, 362345, 371705, 371513, 419616, 419616, 416761, 371705)
        for j, s in enumerate(e.stage1_specs()):
            case = synthetic_case(s)
            self.assertEqual((case.run_id, case.eval_split, case.seed), (f"RUN-EXP-0006-{j+1:03d}", "val", 42))
            self.assertIsNone(case.context["selection_sha256"])
            self.assertEqual(s.diagnostic, j in (6, 7))
            self.assertEqual(s.track, "track2_litho" if s.diagnostic else "track1_resist")
            cfg = case.model_cfg
            self.assertEqual("".join(str(int(cfg[k+"_film"])) for k in ("graph", "mode", "readout")), flags[j])
            self.assertEqual(cfg["film_gamma_bound"], .5 if j == 7 else None)
            self.assertEqual(cfg["context_norm"], "layernorm" if j == 7 else "none")
            self.assertEqual(cfg.get("resist_norm_eps"), 1e-4 if j == 4 else None if 5 <= j <= 7 else 1e-5)
            self.assertEqual(e.count_parameters(e.build_case_model(s.model, graph, cfg)), counts[j])
            self.assertEqual(e.digest(case.effective_config), case.context["effective_config_sha256"])
            self.assertEqual(case.config["train"]["stability_telemetry"], s.diagnostic)
            self.assertEqual(case.config["train"]["epochs"], 50)
            self.assertEqual(len(case.split_keys), 200)

    def test_fallback_and_static_fft(self):
        for track in (e.R, e.L):
            path = e._path(e.ROOT, track)
            cfg = train.load_config(path)
            self.assertEqual(train._fallback_yaml_load(path.read_text(encoding="utf-8")), cfg)
            self.assertEqual(cfg["model"]["resist_head_type"], "none")
            self.assertEqual(cfg["data"]["val_manifest"], "pilot_val.csv")
        cfg = e._config(e.ROOT, e.BASELINES[1], 42)[1]
        b0 = e.build_case_model("b0", e.PupilFrequencyGraph(16, 3), cfg)
        x = torch.rand(2, 16, 16)
        self.assertTrue(torch.equal(b0.mask_spectrum(x), e.mask_to_spectrum(x.double()).to(torch.complex64)))
        torch.testing.assert_close(b0(x), b0.forward_from_spectrum(b0.mask_spectrum(x)))

    def test_cuda_inference_settings_are_scoped(self):
        # Exercise flag management without allocating CUDA storage on CPU-only hosts.
        def flags():
            return (torch.get_deterministic_debug_mode(), torch.backends.cudnn.deterministic,
                    torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32)

        original = flags()
        self.addCleanup(torch.set_deterministic_debug_mode, original[0])
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        self.addCleanup(setattr, torch.backends.cudnn, "allow_tf32", original[3])
        with mock.patch.dict(os.environ):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            device = train.resolve_device("cuda", exp6=True)
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            train.resolve_device("cuda", exp6=True)
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":16:8")
        for previous in (0, 1, 2):
            torch.set_deterministic_debug_mode(previous)
            before = flags()
            with train._audit_inference(device, enabled=False):
                self.assertEqual(flags(), before)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with train._audit_inference(device, enabled=True):
                    self.assertEqual(flags(), (2, True, False, False))
                    raise RuntimeError("interrupted")
            self.assertEqual(flags(), before)

    @torch.no_grad()
    def test_validation_and_donor_replay_across_matrix(self):
        class Samples(list):
            records = [dict(stem=s, family_id="family-" + s) for s in ("a", "b")]

        rng = torch.Generator().manual_seed(3601)
        samples = Samples((torch.rand(128, 128, generator=rng), torch.rand(128, 128, generator=rng), s)
                          for s in ("a", "b"))
        keys = tuple((r["stem"], r["family_id"]) for r in samples.records)
        graph = e.PupilFrequencyGraph(128, 16)
        support = evaluate.difference_set_mask(graph.coords_yx, graph.grid_size)
        loader = torch.utils.data.DataLoader(samples, batch_size=2)
        device = train.resolve_device("auto", exp6=True)
        for spec in e.MATRIX + e.BASELINES:
            with self.subTest(variant=spec.variant), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                cfg, model_cfg, _ = e._config(e.ROOT, spec, 42)
                model = e.build_case_model(spec.model, graph, model_cfg).eval()
                has_context, constant = spec.model.startswith("c2_"), spec.model == "c2_g0"
                # Nonzero modulation exercises graph, mode, readout and closure replay.
                for module in model.modules():
                    if isinstance(module, ZeroInitLinear):
                        module.weight.normal_(std=.01)
                if constant:
                    model.global_encoder.g_const.uniform_(-.12, .12)
                model.to(device)
                channel = cfg["data"]["target_channel"]
                contract = audit.AuditSpec(e.ID, "val", channel, keys, graph.grid_size,
                                           spec.model != "direct_cnn", has_context, constant)
                selected = train.validation_rows(model, loader, device, cpu_scores=True)
                rows = []
                with train._audit_inference(device, enabled=True):
                    if has_context:
                        bank, donors = evaluate._donor_bank(model, samples, device)
                    for i, (mask, target, stem) in enumerate(samples):
                        pred, aux = train._single_prediction(model, mask[None].to(device))
                        row = evaluate.build_mask_evidence(pred[0], target, mask, stem=stem, family_id=keys[i][1],
                                                           split="val", target_channel=channel, support=support)
                        for key in audit.BASE[:2]:
                            self.assertEqual(row[key + "_hex"], selected[i][key + "_hex"])
                        rows.append(row)
                        if has_context:
                            with mock.patch.object(evaluate, "_shuffle_scores", wraps=evaluate._shuffle_scores) as score:
                                evaluate._record_shuffle(model, row, pred, target[None], aux, bank, donors)
                            original, intervention, _ = score.call_args.args
                            self.assertEqual(original.shape, (1, 128, 128))
                            if constant:
                                self.assertTrue(torch.equal(original.view(torch.uint8), intervention.view(torch.uint8)))
                                self.assertEqual(row["shuffle"]["shuffled_squared_error_sum_fp64_hex"],
                                                 row["squared_error_sum_fp64_hex"])
                self.assertEqual(audit.selection_key(rows), audit.selection_key(selected))
                shuffle, gm = audit.shuffle_summary(rows, contract)
                if constant:
                    self.assertEqual(gm["gm_inter_mask_std_l2"], 0.)
                    self.assertEqual(shuffle["max_abs_diff"], 0.)
                elif has_context:
                    self.assertGreater(shuffle["max_abs_diff"], 0.)
                else:
                    self.assertEqual(shuffle, {"status": "not_applicable"})

    def test_sota_single_switch(self):
        anchor = synthetic_case(e.MATRIX[1])
        hashes = set()
        graph = e.PupilFrequencyGraph()
        for j, key in ((1, None), (8, "hex_closure_mode"), (9, "complex_transport_mode")):
            case = synthetic_case(e.MATRIX[j])
            cfg = copy.deepcopy(case.effective_config)
            if key:
                self.assertNotEqual(cfg["model"][key], anchor.model_cfg[key])
                cfg["model"][key] = anchor.model_cfg[key]
            self.assertEqual(cfg, anchor.effective_config)
            torch.manual_seed(42)
            model = e.build_case_model(case.model, graph, case.model_cfg)
            hashes.add(model.shared_init_summary["anchor_sha256"])
        self.assertEqual(len(hashes), 1)

    def test_invalid_specs_rejected_before_data(self):
        for override in (dict(variant="old"), dict(hex_closure_mode="triples_22_mag_ctrl"),
                         dict(complex_transport_mode="smooth_gauge"), dict(resist_norm_eps=1e-4),
                         dict(film_scope="readout_only")):
            with self.assertRaises(ValueError):
                synthetic_case(replace(e.MATRIX[8], **override))
        for seed in (123, 42., True):
            with self.assertRaises(ValueError):
                synthetic_case(e.MATRIX[0], seed)

    def test_selection_exact(self):
        rows = e._synthetic_rows(101)
        self.assertEqual(e._selection(rows)["promoted"], [e.MATRIX[j].variant for j in (8, 9, 4)])
        rows[4]["nmse"] = audit._fraction(Fraction(101, 1000) + Fraction(1, 10**40))
        self.assertEqual(len(e._selection(rows)["promoted"]), 2)
        for row in rows:
            row.update(nmse=audit._fraction(Fraction(0)))
        rows[6]["iou"] = rows[9]["iou"] = audit._fraction(Fraction(1))
        self.assertEqual(e._rank(rows), ([e.MATRIX[j].variant for j in (9, 0, 1, 2, 3, 4, 5, 8)], 3))
        for j in (1, 2, 3, 4, 5, 8):
            rows[j]["nmse"] = audit._fraction(Fraction(1, 10**40))
        self.assertEqual(e._rank(rows)[1], 2)
        for r in rows[1:]:
            r["excluded"] = ["symmetry"]
        with self.assertRaises(ValueError):
            e._selection(rows)

    def test_test_isolation_and_stale_selection(self):
        rows = e._synthetic_rows(101)
        selection = e._selection(rows)
        for change in (dict(records=rows[:8]), dict(test_nmse=0), dict(version="eight"), dict(primary="other"),
                       dict(matrix_sha256="0"*64), dict(extra={"nested": [{"shifted_test_metrics": {}}]})):
            with self.assertRaises(ValueError):
                e.stage2_specs(dict(selection, **change))
        for change in (dict(split="test"), dict(seed=456), dict(state="running"),
                       dict(diagnostics={"observations": [{"TestScore": .0}]})):
            with self.assertRaises(ValueError):
                e._selection([dict(rows[0], **change)] + rows[1:])
        with self.assertRaises(ValueError):
            e.select_stage1(rows)
        rows[6]["state"] = "diagnostic_failure"
        self.assertEqual(e._selection(rows)["ranking"], selection["ranking"])

    def test_stage2_seed_matrix(self):
        for third, n in ((102, 18), (101, 21)):
            sel = e._selection(e._synthetic_rows(third))
            specs = e.stage2_specs(sel)
            cases = [synthetic_case(s, k, sel) for s in specs for k in (42, 123, 456)]
            self.assertEqual(len(cases), n)
            self.assertEqual([c.run_id for c in cases], [f"RUN-EXP-0006-{j:03d}" for j in range(11, 32)
                                                        if n == 21 or j not in (17, 18, 19)])
            for c in cases:
                self.assertEqual(c.context["selection_sha256"], e.digest(sel))
                self.assertEqual(c.eval_split, "test")
                self.assertEqual(c.effective_config["train"]["seed"], c.seed)
            self.assertEqual(cases[-12].model_cfg["direct_cnn_activation"], "sigmoid")
            self.assertTrue(cases[-9].model_cfg["b0_input_fft_fp64"])
            self.assertEqual(cases[-6].model_cfg["film_scope"], "none")
            with self.assertRaises(ValueError):
                synthetic_case(specs[0], 43, sel)

    def test_selection_replays_all_runs_and_detects_byte_edits(self):
        rows = e._synthetic_rows(101)
        with tempfile.TemporaryDirectory() as tmp:
            refs = []
            for spec in e.MATRIX:
                case = synthetic_case(spec)
                folder = Path(tmp) / case.run_id
                folder.mkdir()
                (folder / "events.jsonl").write_bytes(b"synthetic")
                refs.append(dict(case=case, folder=folder))

            def evidence(folder, case, *, prior_budget=None):
                self.assertIsNone(prior_budget)
                row = rows[e.MATRIX.index(case.spec)]
                exact = dict(nmse=row["nmse"], contour_iou=row["iou"])
                scores = dict(exact=exact, metrics={k: float(audit.exact_value(v)) for k, v in exact.items()})
                masks = [dict(stem=s, family_id=f, mask_sha256="a"*64, target_sha256="b"*64,
                              target_energy_fp64=1., split="val", target_channel=case.config["data"]["target_channel"])
                         for s, f in case.split_keys]
                result = dict(per_mask_metrics=masks, split="val", target_channel=case.config["data"]["target_channel"],
                              total_wall_sec=1., g5_probe_sec=0., evaluation_images_per_sec=200.,
                              sample_set_sha256="c"*64)
                return dict(case=case, folder=folder, state="completed", excluded=[], scores=scores,
                            hashes={case.model+"_val_eval.json": "d"*64}, result=result,
                            shared_init=None, stability=None, training={})

            runner = object.__new__(e.Runner)
            runner.prior_budget = None
            runner.selection_path = Path(tmp) / "stage1_selection.json"
            runner.refs = lambda stage: refs
            with mock.patch.object(e, "verify_completed", side_effect=evidence) as verify:
                runner.select(publish=True)
                runner.select()
                self.assertEqual(verify.call_count, 20)
                self.assertEqual(len(runner.selection["ranking"]), 8)
                self.assertNotIn("test", json.dumps(runner.selection).lower())
                rows[0]["nmse"] = audit._fraction(Fraction(0))
                with self.assertRaises(ValueError):
                    runner.select()
                rows[0]["nmse"] = audit._fraction(Fraction(1, 5))
                with runner.selection_path.open("ab") as out:
                    out.write(b" ")
                with self.assertRaises(ValueError):
                    runner.select()

    def test_diagnostic_failure_requires_telemetry_and_chain(self):
        case = synthetic_case(e.MATRIX[6])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / case.run_id
            folder.mkdir()
            e._publish(folder / "case.json", e._case_doc(case))
            e._event(folder, case, "running")
            path = folder / "stability_telemetry.jsonl"
            path.write_bytes(b'{"kind":"failure","location":{"epoch":9},"field":"prediction"}\n')
            hashes = e._failure_files(folder, case)
            e._event(folder, case, "diagnostic_failure", sha256=hashes)
            self.assertEqual(e.verify_completed(folder, case)["state"], "diagnostic_failure")
            with self.assertRaises(ValueError):
                e._failure_files(folder, replace(case, spec=e.MATRIX[0]))
            with path.open("ab") as out:
                out.write(b"\n")
            with self.assertRaises(ValueError):
                e.verify_completed(folder, case)
            ledger = folder / "events.jsonl"
            ledger.write_bytes(ledger.read_bytes().replace(b"running", b"stopped"))
            with self.assertRaises(ValueError):
                e.verify_completed(folder, case)

    def test_stage2_preserves_sota(self):
        sel = e._selection(e._synthetic_rows(101))
        for j, spec in zip((8, 9, 4), e.stage2_specs(sel)):
            self.assertEqual(synthetic_case(spec, 456, sel).model_cfg, synthetic_case(e.MATRIX[j]).model_cfg)
        sel["records"][8]["model"]["hex_closure_mode"] = "none"
        with self.assertRaises(ValueError):
            e.stage2_specs(sel)

    def test_draft_before_data_or_weights(self):
        cfg = str(e._path(e.ROOT, e.R))
        args = ["--config", cfg, "--model", "c2_g0", "--data-root", "does-not-exist"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=True), ExitStack() as stack:
            self.assertIsNone(e.CONTEXT.get())
            # Cover both the metadata helpers and the names imported directly by the CLIs.
            guards = [stack.enter_context(mock.patch.object(module, name)) for module, name in (
                (meta, "read_manifest"), (evaluate, "read_manifest"),
                (train, "MetalSetDataset"), (evaluate, "MetalSetDataset"),
                (meta, "load_verified_checkpoint"), (train, "load_verified_checkpoint"),
                (evaluate, "load_verified_checkpoint"))]

            def assert_blocked(reason):
                for module, extra in ((train, []), (evaluate, ["--split", "test", "--checkpoint", "bad"]),
                                      (evaluate, ["--split", "val"])):
                    with self.subTest(plan=e.PLAN, module=module.__name__, extra=extra):
                        fn = train.train_from_args if module is train else evaluate.evaluate_from_args
                        with self.assertRaisesRegex(RuntimeError, reason):
                            fn(module.build_argparser().parse_args(args + extra))
                        for guard in guards:
                            guard.assert_not_called()

            draft = Path(tmp) / "Plan.md"
            draft.write_text("---\nid: EXP-0006\nlifecycle_status: draft\nexperiment_state: draft\n---\n",
                             encoding="utf-8")
            with mock.patch.object(e, "PLAN", draft):
                assert_blocked("approved, frozen")
            assert_blocked(r"(?:requires PyYAML|Missing EXP-0006 frozen execution scope or authorization)")
            # Reach the missing-authorization check even when the local parser dependency is absent.
            with mock.patch.dict("sys.modules", yaml=SimpleNamespace(safe_load=train._fallback_yaml_load)):
                assert_blocked("Missing EXP-0006 frozen execution scope or authorization")

    def test_frozen_plan_accepts_valid_external_authorization(self):
        try:
            import yaml
        except ImportError:
            # Test-only parser for the actual frontmatter. Production still requires PyYAML.
            yaml = SimpleNamespace(safe_load=train._fallback_yaml_load)

        git_sha = "a" * 40
        auth = synthetic_authorization(git_sha)
        plan_sha = auth["plan_sha256"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("sys.modules", yaml=yaml), \
                mock.patch.object(meta, "_git", return_value=git_sha), \
                mock.patch.object(meta, "colab_git_dirty", return_value=False) as dirty:
            auth_path = Path(tmp) / "authorization.json"

            def write_auth(document):
                auth_path.write_bytes(json.dumps(document).encode("utf-8"))
                return meta.sha256_file(auth_path)

            def verify(scope, auth_sha):
                return meta.require_phase_c(e.PLAN, git_sha, experiment_id="EXP-0006",
                                            authorization=(auth_path, auth_sha), scope=scope)

            auth_sha = write_auth(auth)
            for scope in auth["run_scopes"]:
                with self.subTest(scope=scope):
                    self.assertEqual(verify(scope, auth_sha), plan_sha)
            dirty.return_value = True
            with self.assertRaisesRegex(RuntimeError, "original clean Git checkout"):
                verify("stage1", auth_sha)
            dirty.return_value = False

            # A trailing space preserves the JSON value but invalidates the independent byte pin.
            auth_path.write_bytes(auth_path.read_bytes() + b" ")
            with self.assertRaisesRegex(audit.EvidenceError, "Artifact changed"):
                verify("stage1", auth_sha)
            for key in ("git_sha", "plan_sha256"):
                with self.subTest(field=key):
                    # Re-pin the modified file to exercise the field check independently.
                    changed_sha = write_auth(dict(auth, **{key: "0" * len(auth[key])}))
                    with self.assertRaisesRegex(audit.EvidenceError, f"execution authorization mismatch: {key}"):
                        verify("stage1", changed_sha)
            stage1_sha = write_auth(dict(auth, run_scopes=["stage1"]))
            with self.assertRaisesRegex(audit.EvidenceError, "Unauthorized phase"):
                verify("stage2", stage1_sha)

    def test_budget_authorization_schema_and_byte_pin(self):
        git = "a" * 40
        auth = synthetic_authorization(git)
        limits = dict(stage1=18000, stage2=36000)
        pins = {e._run_id(i): "b" * 64 for i in (1, 10)}
        prior = dict(git_sha="c" * 40, colab_env_meta_sha256="d" * 64, runs=pins)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "authorization.json"

            def check(**fields):
                pin = meta.write_artifact(path, dict(auth, **fields))
                e.check_authorization((path, pin), "stage1", auth["plan_sha256"], APPROVAL_REF,
                                      auth["plan_frozen_at"], git)
                return pin

            check(stage_budget_sec=dict(stage1=9000, stage2=18000))
            check(stage_budget_sec=dict(stage1=86400, stage2=86400))
            check(prior_budget_runs=dict(prior, git_sha="f" * 64))
            pin = check(stage_budget_sec=limits, prior_budget_runs=prior)
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Artifact changed"):
                e.check_authorization((path, pin), "stage2", auth["plan_sha256"], APPROVAL_REF,
                                      auth["plan_frozen_at"], git)
            for bad in (None, [], {}, {"stage1": 18000}, dict(limits, other=1),
                        dict(limits, stage1=True), dict(limits, stage2=False),
                        dict(limits, stage1=18000.), dict(limits, stage2="36000"),
                        dict(limits, stage1=8999), dict(limits, stage2=17999),
                        dict(limits, stage1=86401), dict(limits, stage2=86401)):
                with self.subTest(stage_budget_sec=bad), self.assertRaisesRegex(ValueError, "stage_budget_sec"):
                    check(stage_budget_sec=bad)
            for bad in (None, [], {}, {"runs": pins}, dict(prior, extra=1), dict(prior, git_sha=git),
                        dict(prior, git_sha=None), dict(prior, git_sha="A"*40), dict(prior, git_sha="c"*41),
                        dict(prior, colab_env_meta_sha256="d"*63), dict(prior, colab_env_meta_sha256="E"*64),
                        dict(prior, runs=[]), dict(prior, runs={}),
                        *(dict(prior, runs={key: "e"*64}) for key in
                          (e._run_id(0), e._run_id(11), e._run_id(32), "RUN-EXP-0006-01", "RUN-EXP-0005-001")),
                        *(dict(prior, runs={e._run_id(1): value}) for value in (None, True, "0"*63, "F"*64, "g"*64))):
                with self.subTest(prior_budget_runs=bad), self.assertRaises(ValueError):
                    check(prior_budget_runs=bad)

    def test_conflicting_context_and_fake_dispatch(self):
        case = synthetic_case(e.MATRIX[0])
        with mock.patch.dict(os.environ, {meta.EXP0006_COLAB_CONTEXT: json.dumps(case.context)}, clear=True):
            self.assertEqual(meta.colab_context(), case.context)
            for key in meta.COLAB_KEYS[:2]:
                with mock.patch.dict(os.environ, {key: "{}"}), self.assertRaises(ValueError):
                    meta.colab_context()
        with mock.patch.object(e, "approval", return_value=("a"*40, "b"*64)), self.assertRaises(ValueError):
            e.require_dispatch(e._path(e.ROOT, e.R), case.context, operation="evaluate")

    def test_frozen_training_resume_and_corruption(self):
        from tests.test_fd_gnn_physics import _fixture_training
        sel = e._selection(e._synthetic_rows(102))
        case = synthetic_case(e.BASELINES[-1], 123, sel)
        stems = tuple(tuple(f"{s}{i}" for i in range(n)) for s, n in (("train", 1000), ("val", 200)))
        model = e.build_case_model("b0", e.PupilFrequencyGraph(), case.model_cfg)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(meta, "frozen_stems", return_value=stems):
            folder = Path(tmp) / case.run_id
            folder.mkdir()
            e._publish(folder / "case.json", e._case_doc(case))
            e._event(folder, case, "running")
            with self.assertRaises(ValueError):
                e.verify_completed(folder, case)
            _fixture_training(folder, model, case.config, case.model_cfg, case.provenance,
                              dict(case.provenance, model="b0", cache_resized_in_ram=True,
                                   amp_enabled=True, num_parameters=e.count_parameters(model)), stems, True)
            update = e._lines(folder / "epoch_evidence.jsonl")[0]["best_update"]
            (folder / "checkpoint_events.jsonl").write_text(json.dumps(update)+"\n", encoding="utf-8")
            sha = e._training(folder, case, publish=True)
            e._event(folder, case, "trained", training_sha256=sha)
            runner = object.__new__(e.Runner)
            runner.prior_budget = None
            self.assertEqual(runner.run_case(folder, case, "train"), 0)
            with self.assertRaises(ValueError):
                e._training(folder, replace(case, provenance=dict(case.provenance, seed=42)))
            weights = folder / "b0_best.pt"
            weights.write_bytes(weights.read_bytes()+b"x")
            with self.assertRaises(ValueError):
                runner.run_case(folder, case, "train")
            self.assertEqual(weights.read_bytes()[-1:], b"x")

    def test_freeze_all_weights_before_test(self):
        runner = object.__new__(e.Runner)
        with tempfile.TemporaryDirectory() as tmp:
            runner.output = Path(tmp)
            runner.freeze_path = runner.output / "stage2_training_freeze.json"
            training = {}
            for i in range(11, 32):
                folder = runner.output / e._run_id(i)
                folder.mkdir()
                path = folder / "best.pt"
                path.write_bytes(bytes([i]))
                training[folder.name] = e._publish(folder / "training_manifest.json", meta.file_hashes([path]))
            runner.frozen = dict(training=training)
            with self.assertRaises(ValueError):
                runner.check_freeze()
            e._publish(runner.freeze_path, runner.frozen)
            runner.check_freeze()
            path.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                runner.check_freeze()
            with self.assertRaises(ValueError):
                e._publish(runner.freeze_path, {"training": {}})
            self.assertEqual(e._read(runner.freeze_path), runner.frozen)

    def test_paired_statistics(self):
        def group(value):
            fraction = Fraction(value, 1) / (1 + audit.EPS)
            rows = [dict(squared_error_sum_fp64=float(value), target_energy_fp64=1.) for _ in range(200)]
            return [dict(case=mock.Mock(split_keys=[(str(i), str(i)) for i in range(200)]), excluded=[],
                         scores=dict(exact=dict(nmse=audit._fraction(fraction), contour_iou=audit._fraction(Fraction(1)))),
                         result=dict(per_mask_metrics=rows)) for _ in e.SEEDS]
        a, b = group(95), group(100)
        paired = e._paired(a, b, True)
        self.assertTrue(paired["passed"])
        self.assertEqual((paired["improved"], paired["improved_seeds"]), (200, 3))
        self.assertAlmostEqual(paired["gain"], .05)
        self.assertAlmostEqual(paired["paired_ci95"][0], paired["mean"])
        b[-1]["excluded"] = ["symmetry"]
        self.assertIsNone(e._paired(a, b, True)["gain"])

    def test_gate0_resists_site_packages_tests_shadowing(self):
        with tempfile.TemporaryDirectory() as tmp:
            shadow = Path(tmp) / "shadow"
            package = shadow / "tests"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("print('loaded shadow/tests')\n", encoding="utf-8")
            # An unrelated cwd keeps the checkout off sys.path until Gate 0 adds it.
            env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(e.ROOT / "src"), str(shadow))),
                       PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
            result = subprocess.run([sys.executable, "-B", "-m", "fd_gnn.exp0006", "gate0"],
                                    cwd=tmp, env=env, capture_output=True, encoding="utf-8", timeout=300)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("loaded shadow/tests", result.stdout)
        self.assertIn(f"Gate 0 tests {e.ROOT / 'tests/test_exp0006_models.py'}", result.stdout.splitlines())
        self.assertRegex(result.stderr, r"(?m)^Ran 36 tests in ")
        self.assertIn("OK", result.stderr.splitlines())

    def test_notebook_cells(self):
        nb = e._read(e.ROOT / "notebooks/exp0006_colab_runner.ipynb")
        self.assertEqual((nb["nbformat"], nb["nbformat_minor"]), (4, 5))
        names = "settings checkout gate0 approval pilot stage1 selection stage2-train stage2-freeze stage2-test summary"
        self.assertEqual([c["id"] for c in nb["cells"]], ["exp0006-"+name for name in names.split()])
        scope = {}
        for cell in nb["cells"]:
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            source = "".join(cell["source"])
            self.assertFalse(any(s.variant in source for s in e.MATRIX))
            code = compile(source, cell["id"], "exec")
            if cell["id"] == "exp0006-settings":
                exec(code, scope)
        self.assertEqual((scope["COMMIT"], scope["AUTH_SHA256"]), ("", ""))
        for key in ("RUN_STAGE1", "RUN_STAGE2", "RUN_SMOKE"):
            self.assertIs(scope[key], False)

    def test_plan_register(self):
        plan = e.PLAN.read_text(encoding="utf-8")
        log_path = e.PLAN.with_name("Run_Log.md")
        self.assertTrue(log_path.is_file())
        run_log = log_path.read_text(encoding="utf-8")
        result_path = e.PLAN.with_name("Result.md")
        self.assertTrue(result_path.is_file())
        result = result_path.read_text(encoding="utf-8")
        register_path = e.PLAN.parent.parent / "Experiment_Register.md"
        register = register_path.read_text(encoding="utf-8")
        plan_header = plan.split("\n---\n", 1)[0].splitlines()
        log_header = run_log.split("\n---\n", 1)[0].splitlines()
        for line in ("id: EXP-0006", "type: experiment-plan", "lifecycle_status: active",
                     "experiment_state: preregistered", "review_status: approved", "reviewed_by: project-lead",
                     "approval_status: approved", "approved_by: project-lead", f'approval_ref: "{APPROVAL_REF}"',
                     "plan_frozen_at: 2026-12-21", "run_scopes: [stage1, stage2]", "core_alignment: pass"):
            self.assertIn(line, plan_header)
        result_header = result.split("\n---\n", 1)[0].splitlines()
        run_ids = ", ".join(f"RUN-EXP-0006-{n:03d}" for n in (*range(1, 17), *range(20, 32)))
        for header, suffix in ((log_header, "RUN-LOG"), (result_header, "RESULT")):
            for line in (f"id: EXP-0006-{suffix}", "experiment_id: EXP-0006", "experiment_state: completed",
                         "review_status: unreviewed", "updated_at: 2026-12-22", f"run_ids: [{run_ids}]"):
                self.assertIn(line, header)
        self.assertIn(f'approval_ref: "{APPROVAL_REF}"', log_header)
        self.assertIn("type: experiment-result", result_header)
        self.assertIn("authority_scope: EXP-0006-only", result_header)
        plan_sha = "66bae09fec69da334e3b807d04bfd63ebbfabf4a10fe30dfe6cc3995702871dd"
        self.assertEqual(meta.frozen_text_hashes(e.PLAN.read_bytes())[1], plan_sha)
        self.assertIn(plan_sha, run_log)
        for name in [s.variant for s in e.MATRIX] + list(e.SLOTS):
            self.assertIn(name, plan)
        for sha in (*e.YAML_SHA256.values(), *e.MANIFEST_SHA256.values(), e.MATRIX_SHA256, e.PAYLOAD_SHA256):
            self.assertIn(sha, plan)
            self.assertIn(sha, run_log)
        entries = [r for r in register.splitlines() if r.startswith("| EXP-0006 |")]
        self.assertEqual(len(entries), 1)
        self.assertIn("updated_at: 2026-12-22", register.split("\n---\n", 1)[0].splitlines())
        for text in ("EXP-0006/Plan.md", r"completed (Stage 1 + Stage 2 3-seed $128\times128$, not verified)",
                     "Yes (2026-12-21)", "[Run_Log](EXP-0006/Run_Log.md) and [Result](EXP-0006/Result.md)",
                     "method-local ablation approved 2026-12-21", "METHOD-0003", "DATA-0001", "2026-12-22"):
            self.assertIn(text, entries[0])
        for path, doc in ((e.PLAN, plan), (log_path, run_log), (result_path, result), (register_path, register)):
            self.assertNotIn("wiki/", doc.lower())
            self.assertNotRegex(doc, r"\\[()\[\]]")
            self.assertEqual(doc.splitlines().count("$$") % 2, 0)
            for line in doc.splitlines():
                self.assertEqual(line.count("$") % 2, 0)
                if "$$" in line:
                    self.assertEqual(line, "$$")
                for code in line.split("`")[1::2]:
                    self.assertNotIn("$", code)
            for link in re.findall(r"\]\(([^)]+)\)", doc):
                self.assertTrue((path.parent / link).exists(), link)


class BudgetAmendmentTests(unittest.TestCase):
    """Real authorization, dispatch gates, files, event chains, freeze and replay with synthetic jobs."""

    old_git, new_git = "a" * 40, "b" * 40
    limits = {"stage1": 18000, "stage2": 36000}

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.output = self.root / "outputs"
        self.original = self.output / "colab_env_meta.json"
        self.amendment = self.output / "colab_env_meta_amendment.json"
        self.environment = dict(python_version="3.11", torch_version="2.5", cuda_version="12",
                                gpu_name="NVIDIA L4", tf32=False, dependencies_sha256="f"*64,
                                yaml_sha256=e.YAML_SHA256, manifest_sha256=e.MANIFEST_SHA256,
                                payload_sha256=e.PAYLOAD_SHA256, matrix_sha256=e.MATRIX_SHA256)
        self.calls = []
        self.seconds = 0
        self.third = 101
        stack.enter_context(mock.patch.dict("sys.modules", yaml=SimpleNamespace(safe_load=train._fallback_yaml_load)))
        self.git = stack.enter_context(mock.patch.object(meta, "_git"))
        stack.enter_context(mock.patch.object(meta, "colab_git_dirty", return_value=False))
        stack.enter_context(mock.patch.object(e, "_environment",
                            new=lambda git, plan: dict(self.environment, git_sha=git, plan_sha256=plan)))
        stack.enter_context(mock.patch.object(e.Runner, "verify_pilot",
                            new=lambda runner: setattr(runner, "pilot", synthetic_pilot())))
        stack.enter_context(mock.patch.object(meta, "read_manifest", new=synthetic_manifest))
        stack.enter_context(mock.patch.object(e, "time", SimpleNamespace(monotonic=lambda: self.seconds)))
        stack.enter_context(mock.patch.object(train, "train_from_args", new=self.dispatch))
        stack.enter_context(mock.patch.object(evaluate, "evaluate_from_args", new=self.dispatch))
        stack.enter_context(mock.patch.object(meta, "audit_training", new=lambda folder, model, *args:
                            ({}, {}, meta.file_hashes([folder / (model + "_best.pt")]))))
        stack.enter_context(mock.patch.object(e, "_model_audit"))
        stack.enter_context(mock.patch.object(e, "_extra_training",
                            new=lambda folder, case, log: meta.file_hashes([folder / "case.json"])))
        stack.enter_context(mock.patch.object(e, "validate_report", new=self.report))
        stack.enter_context(mock.patch.object(e, "print", create=True))

    def runner(self, git, command="stage1", **fields):
        self.git.return_value = git
        path = self.root / "authorization.json"
        pin = meta.write_artifact(path, synthetic_authorization(git, **fields))
        return e.Runner(SimpleNamespace(authorization=path, authorization_sha256=pin, command=command,
                                        manifest_dir=self.root / "manifests", data_root=self.root / "data",
                                        output_dir=self.output))

    def dispatch(self, args):
        runner, case, operation = e.CONTEXT.get()
        self.assertEqual(e.dispatch_args(Path(args.config), meta.colab_context(), args, operation), case)
        self.calls.append((case.run_id, operation))
        folder = runner.output / case.run_id
        if operation == "train":
            self.seconds += 1200
            e._publish(folder / (case.model + "_best.pt"), {"synthetic": case.run_id})
        else:
            self.seconds += 36
            value = {5: self.third, 9: 50, 10: 100}.get(int(case.run_id[-3:]), 200)
            e._publish(e._report(folder, case), {"sse": value})

    @staticmethod
    def report(path, case):
        folder = path.parent
        hashes = meta.file_hashes([folder / "case.json", folder / (case.model + "_best.pt"),
                                   folder / "training_manifest.json", path])
        value = e._read(path)["sse"]
        exact = dict(nmse=audit._fraction(Fraction(value) / (1 + audit.EPS)),
                     contour_iou=audit._fraction(Fraction(1, 2)))
        scores = dict(exact=exact, metrics={k: float(audit.exact_value(v)) for k, v in exact.items()})
        channel = case.config["data"]["target_channel"]
        masks = [dict(stem=s, family_id=f, mask_sha256="1"*64, target_sha256="2"*64, target_energy_fp64=1.,
                      squared_error_sum_fp64=float(value), split=case.eval_split, target_channel=channel)
                 for s, f in case.split_keys]
        result = dict(per_mask_metrics=masks, split=case.eval_split, target_channel=channel,
                      metrics=scores["metrics"], shifted_metrics={}, total_wall_sec=1., g5_probe_sec=0.,
                      evaluation_images_per_sec=200., sample_set_sha256="3"*64,
                      hex_closure_diagnostics={"sample": {"coverage": 1.}},
                      transport_diagnostics={"sample": {k: {"contraction_relative": 0.}
                                             for k in ("zero", "tiny", "weak", "ordinary")}})
        return dict(case=case, folder=folder, state="completed", excluded=[], scores=scores, hashes=hashes,
                    result=result, shared_init=None, stability=None, training={})

    def interrupted(self):
        initial = self.runner(self.old_git)
        self.assertEqual(initial.budgets, {"stage1": 9000, "stage2": 18000})
        with self.assertRaisesRegex(RuntimeError, "GPU budget exhausted"):
            initial.run(1)
        self.assertEqual(self.seconds, 8652)
        self.assertEqual(self.calls, [(e._run_id(i), op) for i in range(1, 8) for op in ("train", "evaluate")])
        self.calls.clear()
        self.assertFalse((self.output / e._run_id(8)).exists())
        self.assertFalse(self.amendment.exists())
        pins = {e._run_id(i): meta.sha256_file(self.output / e._run_id(i) / "artifact_manifest.json")
                for i in range(1, 8)}
        return dict(git_sha=self.old_git, colab_env_meta_sha256=meta.sha256_file(self.original), runs=pins)

    def snapshot(self, prior):
        return {p.relative_to(self.output): p.read_bytes() for p in self.output.rglob("*") if p.is_file()
                and (p == self.original or p.relative_to(self.output).parts[0] in prior["runs"])}

    def test_budget_only_keeps_single_revision_and_counts_history(self):
        prior = self.interrupted()
        before = self.snapshot(prior)
        with self.assertRaisesRegex(ValueError, "environment changed"):
            self.runner(self.new_git, stage_budget_sec=self.limits)
        with self.assertRaisesRegex(RuntimeError, "GPU budget exhausted"):
            self.runner(self.old_git, stage_budget_sec=dict(self.limits, stage1=9491)).run(1)
        self.assertEqual(self.calls, [])
        resumed = self.runner(self.old_git, stage_budget_sec=self.limits)
        resumed.run(1)
        self.assertEqual(self.calls, [(e._run_id(i), op) for i in (8, 9, 10) for op in ("train", "evaluate")])
        self.assertEqual(self.snapshot(prior), before)
        self.assertFalse(self.amendment.exists())

    def test_amendment_through_18_stage2_runs(self):
        self.third = 102
        self.complete_amendment(18)

    def test_amendment_through_21_stage2_runs(self):
        self.complete_amendment(21)

    def complete_amendment(self, count):
        prior = self.interrupted()
        before = self.snapshot(prior)
        options = dict(stage_budget_sec=self.limits, prior_budget_runs=prior)
        with self.assertRaisesRegex(RuntimeError, "GPU budget exhausted"):
            self.runner(self.new_git, prior_budget_runs=prior).run(1)
        self.assertEqual(self.calls, [])
        amendment_bytes = self.amendment.read_bytes()
        resumed = self.runner(self.new_git, **options)
        self.assertEqual(resumed.budgets, self.limits)
        self.assertEqual(resumed.prior_env_hash, prior["colab_env_meta_sha256"])
        self.assertEqual(resumed.env_hash, meta.sha256_file(self.amendment))
        amendment = e._read(self.amendment)
        self.assertTrue(amendment.pop("utc"))
        self.assertEqual(amendment, dict(resumed.environment, prior_env_sha256=resumed.prior_env_hash,
                                         prior_git_sha=self.old_git))
        resumed.run(1)
        self.assertEqual(self.calls, [(e._run_id(i), op) for i in (8, 9, 10) for op in ("train", "evaluate")])
        self.assertEqual(self.snapshot(prior), before)
        refs = resumed.refs(1)
        with self.assertRaisesRegex(ValueError, "Mixed run identity"):
            e.select_stage1(refs)
        selected = self.runner(self.new_git, "select", **options)
        selected.select(publish=True)
        rows = e._read(selected.selection_path)["records"]
        self.assertEqual([r["git_sha"] for r in rows], [self.old_git]*7 + [self.new_git]*3)
        self.assertEqual([r["environment_sha256"] for r in rows],
                         [resumed.prior_env_hash]*7 + [resumed.env_hash]*3)
        self.assertEqual(self.amendment.read_bytes(), amendment_bytes)

        self.calls.clear()
        if count == 18:
            default = self.runner(self.new_git, "stage2", prior_budget_runs=prior)
            default.select()
            with self.assertRaisesRegex(RuntimeError, "GPU budget exhausted"):
                default.run(2)
            self.assertEqual(len(self.calls), 15)  # 15 synthetic jobs at 1200 seconds each.
        stage2 = self.runner(self.new_git, "stage2", **options)
        stage2.select()
        self.assertEqual(stage2.selection, selected.selection)
        refs = stage2.refs(2)
        ids = [r["case"].run_id for r in refs]
        self.assertEqual(len(ids), count)
        self.assertTrue(all(r["case"].provenance["git_sha"] == self.new_git and
                            r["case"].environment_sha256 == resumed.env_hash for r in refs))
        stage2.run(2)
        self.assertEqual(self.calls, [(run, "train") for run in ids])
        self.runner(self.new_git, "stage2", **options).freeze(publish=True)
        test = self.runner(self.new_git, "stage2", **options)
        test.freeze()
        test.run(2, "test")
        self.assertEqual(self.calls[count:], [(run, "evaluate") for run in ids])
        with mock.patch.object(e, "_dark_gradients", return_value=[]), \
                mock.patch.object(e, "_closure_probes", return_value=[]):
            self.runner(self.new_git, "summarize", **options).summarize()
        summary = e._read(self.output / "exp0006_summary.json")
        self.assertEqual(summary["stage1"], rows)
        self.assertEqual(summary["selection_sha256"], e.digest(selected.selection))
        self.assertEqual(sum(len(group["runs"]) for group in summary["groups"].values()), count)
        self.assertEqual(self.snapshot(prior), before)
        self.assertEqual(self.amendment.read_bytes(), amendment_bytes)

        # Even individually valid reports cannot authorize a mixed Stage 2 matrix.
        case = refs[-1]["case"]
        with mock.patch.object(e, "verify_completed", new=self.individual_report):
            refs[-1]["case"] = replace(case, provenance=dict(case.provenance, git_sha=self.old_git))
            with self.assertRaisesRegex(ValueError, "Mixed run identity"):
                e.compare_stage2(refs, stage2.selection, prior_budget=prior)
            refs[-1]["case"] = replace(case, environment_sha256=stage2.prior_env_hash)
            with self.assertRaisesRegex(ValueError, "Mixed environments"):
                e.compare_stage2(refs, stage2.selection, prior_budget=prior)

    def individual_report(self, folder, case, *, prior_budget=None):
        return self.report(e._report(folder, case), case)

    def test_original_and_amendment_must_match_the_complete_environment(self):
        prior = dict(git_sha=self.old_git, colab_env_meta_sha256="0"*64, runs={e._run_id(1): "1"*64})
        with self.assertRaises(ValueError):
            self.runner(self.new_git, prior_budget_runs=prior)
        self.assertFalse(self.original.exists())
        initial = self.runner(self.old_git)
        original = self.original.read_bytes()
        with self.assertRaisesRegex(ValueError, "Artifact changed"):
            self.runner(self.new_git, prior_budget_runs=prior)
        prior["colab_env_meta_sha256"] = initial.env_hash
        self.original.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "Artifact changed"):
            self.runner(self.new_git, prior_budget_runs=prior)
        self.original.write_bytes(original)
        for change in (dict(plan_sha256="1"*64), dict(git_sha=self.new_git), dict(gpu_name="NVIDIA T4"),
                       dict(torch_version="2.6"), dict(tf32=0), dict(dependencies_sha256="2"*64),
                       dict(extra="unapproved")):
            raw = dict(meta.strict_json(original), **change)
            sha = meta.write_artifact(self.original, raw)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "environment changed"):
                self.runner(self.new_git, prior_budget_runs=dict(prior, colab_env_meta_sha256=sha))
            self.assertEqual(meta.sha256_file(self.original), sha)
            self.assertFalse(self.amendment.exists())
        self.original.write_bytes(original)
        self.runner(self.new_git, prior_budget_runs=prior)
        amendment = e._read(self.amendment)
        for change in (dict(prior_git_sha="f"*40), dict(prior_env_sha256="4"*64),
                       dict(git_sha=self.old_git), dict(torch_version="2.6"), dict(extra=1)):
            sha = meta.write_artifact(self.amendment, dict(amendment, **change))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "environment changed"):
                self.runner(self.new_git, prior_budget_runs=prior)
            self.assertEqual(meta.sha256_file(self.amendment), sha)
        self.assertEqual(self.original.read_bytes(), original)

    def test_pinned_runs_are_read_only_and_must_be_completed(self):
        prior = self.interrupted()
        before = self.snapshot(prior)
        pins = prior["runs"].copy()
        pins[e._run_id(10)] = "1"*64
        missing = self.runner(self.new_git, stage_budget_sec=self.limits, prior_budget_runs=dict(prior, runs=pins))
        with self.assertRaisesRegex(ValueError, "Missing or mismatched"):
            missing.run(1)
        self.assertFalse((self.output / e._run_id(10)).exists())
        runner = self.runner(self.new_git, stage_budget_sec=self.limits, prior_budget_runs=prior)
        refs = runner.refs(1)
        ref = refs[0]
        self.assertEqual(runner.run_case(**ref, operation="train"), 0.)
        self.assertEqual(self.snapshot(prior), before)
        diagnostic = refs[6]
        events = diagnostic["folder"] / "events.jsonl"
        original = events.read_bytes()
        events.write_bytes(original.splitlines(keepends=True)[0])
        e._event(diagnostic["folder"], diagnostic["case"], "diagnostic_failure",
                 artifact_sha256=prior["runs"][e._run_id(7)])
        with self.assertRaisesRegex(ValueError, "Prior budget run"):
            runner.run_case(**diagnostic, operation="train")
        events.write_bytes(original)
        ledger = ref["folder"] / "events.jsonl"
        lines = ledger.read_bytes().splitlines(keepends=True)
        last = meta.strict_json(lines[-1])
        del last["artifact_sha256"]
        for modified in (lines[:1], lines[:2], lines[:2] + [json.dumps(last).encode() + b"\n"],
                         lines[:2] + [json.dumps(dict(last, artifact_sha256="0"*64)).encode() + b"\n"]):
            raw = b"".join(modified)
            ledger.write_bytes(raw)
            with self.subTest(lines=len(modified)), self.assertRaisesRegex(ValueError, "Prior budget run"):
                runner.run_case(**ref, operation="evaluate")
            self.assertEqual(ledger.read_bytes(), raw)
        ledger.write_bytes(b"".join(lines))
        # The terminal pin alone is insufficient if any byte in the manifest changed.
        manifest = ref["folder"] / "artifact_manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Artifact changed: artifact_manifest.json"):
            runner.run(1)
        self.assertEqual(self.calls, [])

    def test_replay_checks_every_pin_and_the_entire_protocol(self):
        prior = self.interrupted()
        runner = self.runner(self.new_git, stage_budget_sec=self.limits, prior_budget_runs=prior)
        runner.run(1)
        runner.select(publish=True)
        refs = runner.refs(1)
        for path in (self.original, self.amendment):
            raw = path.read_bytes()
            path.write_bytes(raw + b" ")
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "Artifact changed"):
                e.verify_completed(**refs[-1])
            path.write_bytes(raw)
        pins = prior["runs"].copy()
        pins[e._run_id(7)] = "0"*64
        with self.assertRaisesRegex(ValueError, "artifact pin changed"):
            e.select_stage1(refs, prior_budget=dict(prior, runs=pins))
        del pins[e._run_id(7)]
        with self.assertRaisesRegex(ValueError, "Mixed run identity"):
            e.select_stage1(refs, prior_budget=dict(prior, runs=pins))
        for change in (dict(git_sha="f"*40), dict(colab_env_meta_sha256="e"*64)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "mismatched prior"):
                e.select_stage1(refs, prior_budget=dict(prior, **change))

        # Isolate the matrix checks from per-case validation, including internally consistent context edits.
        case = refs[-1]["case"]
        with mock.patch.object(e, "verify_completed", new=self.individual_report):
            for key, value in (("git_sha", "d"*40), ("plan_sha256", "1"*64), ("payload_sha256", "2"*64),
                               ("manifest_sha256", dict(e.MANIFEST_SHA256, val="3"*64))):
                edit = {key: value}
                context = dict(case.context, **edit) if key in case.context else case.context
                refs[-1]["case"] = replace(case, context=context, provenance=dict(case.provenance, **edit))
                with self.subTest(field=key), self.assertRaisesRegex(ValueError, "Mixed run identity"):
                    e.select_stage1(refs, prior_budget=prior)
            refs[-1]["case"] = replace(case, environment_sha256="4"*64)
            with self.assertRaisesRegex(ValueError, "Mixed environments"):
                e.select_stage1(refs, prior_budget=prior)
            refs[-1]["case"] = replace(case, prior_env_sha256="5"*64)
            with self.assertRaisesRegex(ValueError, "Unauthorized reuse"):
                e.select_stage1(refs, prior_budget=prior)
            refs[-1]["case"] = case
            for ref in refs[7:]:
                c = ref["case"]
                ref["case"] = replace(c, provenance=dict(c.provenance, git_sha=self.old_git),
                                      environment_sha256=runner.env_hash)
            with self.assertRaisesRegex(ValueError, "Unauthorized reuse"):
                e.select_stage1(refs, prior_budget=prior)

        # A cached selection cannot be used to freeze or summarize after changing a signed event.
        events = refs[0]["folder"] / "events.jsonl"
        events.write_bytes(events.read_bytes().replace(prior["runs"][e._run_id(1)].encode(), b"0"*64))
        for action in (runner.freeze, runner.summarize):
            with self.subTest(action=action.__name__), self.assertRaisesRegex(ValueError, "artifact pin changed"):
                action()
        self.assertFalse(runner.freeze_path.exists())

    def test_retry_uses_amendment_identity(self):
        prior = self.interrupted()
        before = self.snapshot(prior)
        old = e._run_id(1)
        retry = dict(run_id=e._run_id(32), retry_of=old,
                     incident_sha256=e.digest(meta.file_hashes((self.output / old).iterdir())))
        bad = dict(prior, runs={**prior["runs"], old: "0"*64})
        with self.assertRaisesRegex(ValueError, "artifact pin changed"):
            self.runner(self.new_git, prior_budget_runs=bad, retries=[retry], stage_budget_sec=self.limits).run(1)
        with self.assertRaisesRegex(RuntimeError, "GPU budget exhausted"):
            self.runner(self.new_git, prior_budget_runs=prior, retries=[retry]).run(1)
        self.assertEqual(self.calls, [])
        runner = self.runner(self.new_git, prior_budget_runs=prior, retries=[retry], stage_budget_sec=self.limits)
        case = runner.make_case(e.MATRIX[0], 1, 42)
        self.assertEqual((case.run_id, case.retry_of), (e._run_id(32), old))
        self.assertEqual((case.provenance["git_sha"], case.environment_sha256), (self.new_git, runner.env_hash))
        runner.run(1)
        runner.select(publish=True)
        rows = runner.selection["records"]
        self.assertEqual([row["run_id"] for row in rows], [e._run_id(i) for i in (32, *range(2, 11))])
        self.assertEqual(self.snapshot(prior), before)
        with self.assertRaisesRegex(ValueError, "artifact pin changed"):
            e.select_stage1(runner.refs(1), prior_budget=bad)


if __name__ == "__main__":
    unittest.main()
