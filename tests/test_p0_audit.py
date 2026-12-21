"""Packets 1 and 2. Only decoded synthetic inputs are used, including in replay tests."""
from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from fd_gnn import audit_invariants as audit, evaluate, exp0005, metrics, run_metadata as metadata, train
from scripts import pack_metalset_pilot as pack
from tests.test_fd_gnn_physics import _colab_fixture, _synthetic_pilot, _SYNTHETIC_SPLITS


class _Samples(list):
    cache_bytes = 0
    cache_build_sec = 0.0

    @property
    def records(self):
        return [dict(stem=s, family_id="family-" + s) for _, _, s in self]


def _fixture(samples, name, batch):
    size = samples[0][0].shape[0]
    cfg = dict(experiment_id="EXP-0006", data=dict(image_size=size, target_channel="litho"),
               graph=dict(k_cut=3), model=dict(rank=2, d_inv=16, d_eq=4, d_q=4, d_g=8, input_fft_fp64=True))
    cli = ["--device", "cpu", "--model", name, "--config", "synthetic", "--data-root", "synthetic",
           "--batch-size", str(batch), "--w3-sparse-diagnostic"]
    args = evaluate.build_argparser().parse_args(cli)
    with mock.patch.object(evaluate, "load_config", return_value=cfg), \
            mock.patch.object(evaluate, "configured_manifests", return_value={"test": "synthetic"}), \
            mock.patch.object(evaluate, "read_manifest", return_value=(samples.records,)), \
            mock.patch.object(evaluate, "run_metadata", return_value={}), \
            mock.patch.object(evaluate, "MetalSetDataset", return_value=samples), \
            torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()):
        torch.manual_seed(77)
        return evaluate.evaluate_from_args(args)


def _next(value, toward):
    return torch.nextafter(torch.tensor(value, dtype=torch.double), torch.tensor(toward, dtype=torch.double)).item()


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.threads))
        cls.addClassCleanup(torch.set_num_threads, cls.threads)
        rng = torch.Generator().manual_seed(10)
        cls.samples = _Samples((torch.rand(48, 48, generator=rng), torch.rand(48, 48, generator=rng), stem)
                               for stem in ("z", "a", "m"))
        keys = tuple((s, "family-" + s) for _, _, s in cls.samples)
        cls.spec = audit.AuditSpec("EXP-0006", "test", "litho", keys, (48, 48), True, True, False,
                                   evaluate.split_inputs(cls.samples, keys, "test", "litho"), 3, True)
        cls.report = _fixture(cls.samples, "c2_g2", 2)
        cls.constant = _fixture(cls.samples, "c2_g0", 3)

    def reject(self, mutate, *, constant=False):
        bad = deepcopy(self.constant if constant else self.report)
        mutate(bad, bad["per_mask_metrics"][0])
        with self.assertRaises(audit.EvidenceError):
            audit.audit_report(bad, replace(self.spec, constant_context=constant))

    def test_relative_l2_promotes_before_subtraction(self):
        x = torch.full((2, 3), 3e38)
        self.assertEqual(metrics._max_relative_l2(-x, x, 1e-12, "large"), 2)
        a = torch.tensor([[1+2j]], dtype=torch.complex64)
        self.assertAlmostEqual(metrics._max_relative_l2(a.conj(), a, 1e-12, "imag"), 4/math.sqrt(5))
        y = torch.tensor([[1e12, 1]], dtype=torch.float32)
        pred = torch.tensor([[1., 0.]])
        err = metrics.per_mask_error_evidence(pred, y)
        self.assertEqual(err["squared_error_sum_fp64"].item(), (y[0, 0].item()-1)**2 + 1)
        self.assertEqual(metrics.nmse(pred, y).dtype, torch.float64)
        for value in (0, -1., math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                metrics.nmse(pred, y, value)
        for bad in (a, x[:, :0], torch.tensor([[math.inf]])):
            with self.assertRaises(ValueError):
                metrics.per_mask_error_evidence(bad, bad)
        with self.assertRaises(ValueError):
            metrics._max_relative_l2(x.double()*1e200, x.double()*1e200, 1e-12, "norm")

    def test_every_transform_rejects_nonfinite(self):
        class Probe(torch.nn.Module):
            def forward(self, x):
                return x.real.abs()

            forward_from_spectrum = forward

            def predict_modes(self, x):
                return x.cfloat()

            predict_modes_from_spectrum = predict_modes

        model = Probe()
        x = torch.ones(2, 4, 4)
        shift, phase = metrics.shift_equivariance_error, metrics.global_phase_invariance_error
        for fn, attr, n in ((shift, "forward", 6), (shift, "predict_modes", 6), (phase, "forward", 2),
                            (phase, "forward_from_spectrum", 2), (phase, "predict_modes_from_spectrum", 3)):
            for i in range(n):
                for fault in (math.nan, math.inf, -math.inf):
                    clean = x.cfloat() if "modes" in attr else x
                    out = [clean] * n
                    out[i] = clean.clone()
                    out[i][1, 0, 0] = complex(0, fault) if clean.is_complex() else fault
                    with mock.patch.object(model, attr, side_effect=out), self.assertRaises(ValueError):
                        fn(model, x)
                    self.assertTrue(model.training)
        for i in range(3):
            for fault in (math.nan, math.inf):
                gradients = [torch.ones_like(x) for _ in range(3)]
                gradients[i][0, 0, 0] = fault
                with self.assertRaises(ValueError):
                    max(metrics._max_relative_l2(g, x, 1e-12, "gradient") for g in gradients)
        for fn in (shift, phase):
            with self.assertRaises(ValueError):
                fn(model, x, ())
            self.assertTrue(model.training)

    def test_strict_symmetry_boundary(self):
        below = _next(1e-6, 0.)
        self.assertTrue(audit.symmetry_passes(below, below))
        self.assertFalse(audit.symmetry_passes(1e-6, below))
        self.assertFalse(audit.symmetry_passes(below, 1e-6))
        with self.assertRaises(audit.EvidenceError):
            audit.symmetry_passes(0, math.nan)

    def test_contour_midpoint_and_integer_identity(self):
        y = torch.tensor([[0.5, 0.5 + 2**-24]], dtype=torch.float32)
        p = y.flip(-1)
        d = metrics.contour_counts_per_mask(p, y)
        self.assertEqual(d["contour_threshold_fp64"].item(), 0.5 + 2**-25)
        self.assertEqual([d[k].item() for k in ("contour_inter", "contour_union", "contour_xor")], [0, 2, 2])
        self.assertEqual(d["contour_union"].dtype, torch.long)
        self.assertLessEqual(d["contour_iou"].item(), 1 - d["contour_mae"].item())
        zero = torch.zeros(3, 4)
        self.assertEqual(metrics.contour_iou_per_mask(zero, zero).item(), 1)
        self.assertTrue(metrics.contour_counts_per_mask(zero, zero, 1.)["empty_union"].item())
        p = torch.tensor([[[0., 1., 0.]], [[0., 0., 0.]]])
        y = torch.tensor([[[0., 1., 0.]], [[1., 1., 1.]]])
        self.assertEqual(metrics.edge_contour_error(p, y)["contour_iou"], 0.5)
        for value in (True, -1, 1.5):
            self.reject(lambda _, r: r.update(contour_xor=value))

    def test_rings_partition_and_dc_fraction(self):
        coords = torch.tensor([[0, 0], [1, 0], [0, 2]])
        inside = metrics.difference_set_mask(coords, (64, 64))
        expected = {(y-a+32, x-b+32) for y, x in coords.tolist() for a, b in coords.tolist()}
        self.assertEqual(set(map(tuple, inside.nonzero().tolist())), expected)
        y = torch.zeros(64, 64, dtype=torch.double)
        for amplitude in (0., 1e-90, 1.):
            p = y.clone()
            p[0, 0] = amplitude
            rings = metrics.spectral_ring_evidence(p, y, inside)
            self.assertGreater(rings["count"].size(1), 33)
            self.assertEqual(rings["count"].sum(), 4096)
            self.assertEqual(rings["in_count"].sum(), len(expected))
            for k, n in (("energy", 4096), ("in_energy", 7), ("out_energy", 4089)):
                self.assertTrue(math.isclose(rings[k].sum().item(), n * (amplitude/4096)**2, rel_tol=1e-12))
            row = evaluate.build_mask_evidence(p, y, y, stem="x", family_id="f", split="test",
                                              target_channel="litho", support=inside)
            row.update(shifted_squared_error_sum_fp64=amplitude**2, shifted_mse=row["mse"],
                       shifted_nmse=row["nmse"], shifted_ssim=row["ssim"])
            audit.add_hex(row, ("shifted_squared_error_sum_fp64",))
            spec = audit.AuditSpec("synthetic", "test", "litho", (("x", "f"),), (64, 64), False, False, False)
            m = audit.canonical_scores([row], spec)["metrics"]
            self.assertEqual(m["zero_total_mse"], not amplitude)
            self.assertEqual(m["dc_mse_fraction"], 1/4096 if amplitude else 0)
        self.reject(lambda d, r: d["metrics"].update(dc_mse_fraction=2))
        self.reject(lambda d, r: r["radial_bins"][0].update(in_count=0))
        self.reject(lambda d, r: r["radial_bins"][-1].update(abs_sum=100))
        self.reject(lambda d, r: r.update(ac_mse_hex=0.0.hex()))

    def test_parseval_and_shuffle_share_spatial_sums(self):
        rng = torch.Generator().manual_seed(43)
        pred, target = torch.rand(2, 128, 128, generator=rng)
        support = torch.ones_like(pred, dtype=torch.bool)
        residual2 = (pred.double() - target.double()).square()
        energy = target.double().square()
        reductions = []
        real_sum, real_mean = torch.Tensor.sum, torch.Tensor.mean

        def reduce_once(x, *args, **kwargs):
            if x.numel() == target.numel():
                if torch.equal(x.reshape_as(energy), energy):
                    reductions.append("target")
                if torch.equal(x.reshape_as(residual2), residual2):
                    reductions.append("residual")
            return real_sum(x, *args, **kwargs)

        def independent_mean(x, *args, **kwargs):
            if x.numel() == pred.numel() and torch.equal(x.reshape_as(residual2), residual2):
                self.fail("Second spatial reduction in Parseval")
            return real_mean(x, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "sum", reduce_once), mock.patch.object(torch.Tensor, "mean", independent_mean):
            row = evaluate.build_mask_evidence(pred, target, pred, stem="s", family_id="f",
                                               split="val", target_channel="litho", support=support)
            evaluate._shuffle_scores(pred[None], (pred + .01)[None], target[None],
                                     target_energy_fp64=row["target_energy_fp64"])
        self.assertCountEqual(reductions, ["target", "residual"])
        mse = row["squared_error_sum_fp64"] / row["pixel_count"]
        self.assertEqual(row["parseval_error"], max(abs(row["dc_mse"] + row["ac_mse"] - mse),
                                                   abs(row["in_band_mse"] + row["out_of_band_mse"] - mse)))
        self.reject(lambda d, r: r.update(parseval_error=_next(1e-12, math.inf)))

    def test_target_energy_and_tensor_binding(self):
        mask, target, _ = self.samples[0]
        def prefix(blob):
            return struct.pack("<I", len(blob)) + blob

        stream = (prefix(b"fdgnn-tensor-v1") + prefix(b"target") + struct.pack("<II", 48, 48)
                  + prefix(struct.pack("<2304f", *target.flatten().tolist())))
        row = self.report["per_mask_metrics"][0]
        self.assertEqual(row["target_sha256"], hashlib.sha256(stream).hexdigest())
        self.assertAlmostEqual(row["target_energy_fp64"], math.fsum(x*x for x in target.flatten().tolist()), places=11)
        def substitute(d, r):
            r.update(target_sha256=evaluate.tensor_sha256(target.flip(0), "target"))
            d.update(audit.input_digests(d["per_mask_metrics"]))
        self.reject(substitute)
        self.reject(lambda d, r: r.update(mask_sha256="f"*64))
        self.reject(lambda d, r: r.pop("family_id"))
        for value in (1., 2305.):
            self.reject(lambda d, r: r.update(target_energy_fp64=value, target_energy_fp64_hex=value.hex()))
        with self.assertRaises(ValueError):
            evaluate.tensor_sha256(mask.double() + 1e-13, "mask")
        with self.assertRaises(ValueError):
            evaluate.build_mask_evidence(mask, target+1, mask, stem="a", family_id="f", split="test",
                                         target_channel="litho", support=torch.ones_like(mask, dtype=torch.bool))
        other = deepcopy(self.report)
        substitute(other, other["per_mask_metrics"][0])
        with self.assertRaises(audit.EvidenceError):
            audit.require_paired_inputs([self.report, other])
        other["target_channel"] = "resist"
        for r in other["per_mask_metrics"]:
            r.update(target_channel="resist", target_energy_fp64=1.)
        audit.require_paired_inputs([self.report, other])
        other["per_mask_metrics"][0]["mask_sha256"] = "b"*64
        with self.assertRaises(audit.EvidenceError):
            audit.require_paired_inputs([self.report, other])

    def test_exact_ratio_boundary_and_rounded_summary(self):
        self.assertTrue(audit.passes_ratio(Fraction(19), Fraction(20), 95, 100))
        self.assertIsNone(audit.passes_ratio(Fraction(0), Fraction(0), 95, 100))
        rounded = deepcopy(self.report)
        m = rounded["metrics"]
        m["nmse"] = round(m["nmse"], 6)
        scores = audit.audit_report(rounded, self.spec)
        exact = sum(Fraction.from_float(r["squared_error_sum_fp64"]) /
                    (Fraction.from_float(r["target_energy_fp64"]) + Fraction("1e-12"))
                    for r in rounded["per_mask_metrics"]) / 3
        self.assertEqual(audit.exact_value(scores["exact"]["nmse"]), exact)
        display = Fraction(str(m["nmse"]))
        boundary = (exact + display) / 2 * Fraction(100, 95)
        self.assertNotEqual(audit.passes_ratio(exact, boundary, 95, 100),
                            audit.passes_ratio(display, boundary, 95, 100))
        self.reject(lambda d, r: d["metrics"].update(nmse=m["nmse"]+1e-6))
        self.assertEqual(json.loads(json.dumps(scores, allow_nan=False)), scores)

    def test_diagnostic_extrema_and_worst_identity(self):
        for section in ("shift_equivariance_diag", "global_phase_invariance_diag",
                        "graph_diagnostics", "w3_sparse_diagnostic"):
            for field, value in (("worst_value", 100.), ("worst_stem", "absent"),
                                 ("num_samples", True), ("worst_metric", "wrong")):
                self.reject(lambda d, r: d[section].update({field: value}))
        self.reject(lambda d, r: d["graph_diagnostics"].update(
            worst_value=max(v["C2_energy"] for v in d["per_mask_metrics"])))
        self.reject(lambda d, r: d["global_phase_invariance_diag"].update(polarity_flip_rel_l2=1.))
        self.reject(lambda d, r: r["global_phase_invariance_diag"].update(polarity_flip_rel_l2=1.))
        self.reject(lambda d, r: r.update(negative_pixel_count=1))
        self.reject(lambda d, r: r["socs"].update(min_intensity=-1.))
        self.reject(lambda d, r: d["metrics"].update(neg_fraction=0.01))
        self.reject(lambda d, r: r["shift_observations"].pop())
        self.reject(lambda d, r: r["phase_observations"][0].update(phase_error_norm=math.nan))
        tiny = torch.tensor([[-1e-100, 1e-100]], dtype=torch.double)
        observed = metrics.physical_validity_diagnostics(tiny)
        self.assertEqual((observed["negative_pixel_count"], observed["neg_fraction"]), (1, 0.5))
        self.assertEqual(observed["min_intensity"], -1e-100)

    def test_transform_peak_uses_host_ratio_of_recorded_norms(self):
        # One device division step here would change the strict gate and the worst value.
        peak = 1e-6
        num = torch.tensor([peak, peak / 2], dtype=torch.float64)
        norm = torch.ones_like(num)
        device_ratio = torch.nextafter(num, torch.zeros_like(num))
        rows = [{}, {}]
        with mock.patch.object(metrics, "_relative_l2", return_value=(device_ratio, num, norm)):
            observed = metrics._observe(rows, "spatial", num, norm, 1e-12, "shift")
        self.assertEqual(observed, peak)
        self.assertEqual(observed, max(audit._observation(r, "spatial") for r in rows))
        self.assertFalse(audit.symmetry_passes(observed, 0.))

    @torch.no_grad()
    def test_w3_reuses_recipient_modes_and_one_socs_render(self):
        graph = evaluate.PupilFrequencyGraph(48, 3)
        mask = self.samples[0][0][None]
        model = evaluate.build_model("c2_g0", graph, dict(rank=2, d_inv=16, d_eq=4, d_q=4, d_g=8)).eval()
        _, aux = model(mask, return_aux=True)
        sparse = evaluate._sparse_renderer(graph, mask.device)
        with mock.patch.object(model, "predict_modes", side_effect=AssertionError("Duplicate mode prediction")), \
                mock.patch.object(model.renderer, "forward", wraps=model.renderer.forward) as socs_render, \
                mock.patch.object(sparse, "forward", wraps=sparse.forward) as sparse_render:
            socs, w3 = evaluate._socs_diagnostics(model, graph, mask, sparse, aux)
        for render in (socs_render, sparse_render):
            render.assert_called_once()
            self.assertIs(render.call_args.args[0], aux["modes"])
            self.assertIs(render.call_args.args[1], aux["A_active"])
        self.assertEqual(w3["socs_min_intensity"], socs["min_intensity"])
        self.assertEqual(w3["socs_neg_fraction"], socs["neg_fraction"])

    def test_shuffle_scores_replay_at_pilot_resolution(self):
        generator = torch.Generator().manual_seed(42)
        pred = torch.rand(4, 128, 128, generator=generator)
        pred[2].zero_()
        target = torch.rand(pred.shape, generator=generator)
        target[2].zero_()
        shuffled = pred.clone()
        for i, scale in enumerate((1e-7, .2, 1e-14)):
            shuffled[i] += scale * torch.randn(128, 128, generator=generator)
        keys = tuple((str(i), f"family-{i}") for i in range(len(pred)))
        spec = replace(self.spec, image_shape=(128, 128), keys=keys, frozen_inputs=None)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            p, q, t = (v.to(device) for v in (pred, shuffled, target))
            before = metrics.per_mask_error_evidence(p, t)
            after = metrics.per_mask_error_evidence(q, t)
            values = evaluate._shuffle_scores(p, q, t)
            self.assertEqual(values.dtype, torch.float64)
            delta_sums = (q.double() - p.double()).flatten(1).square().sum(1).tolist()
            pred_sums = p.double().flatten(1).square().sum(1).tolist()
            rows = []
            for i, (a, b, rel, mse, nmse, d2, s2, norm) in enumerate(values.tolist()):
                s, energy = (before[k][i].item() for k in audit.BASE[:2])
                self.assertEqual(s2, after["squared_error_sum_fp64"][i].item())
                self.assertEqual(d2, delta_sums[i])
                for actual, expected in ((norm, math.sqrt(pred_sums[i])), (rel, math.sqrt(d2) / max(norm, 1e-12)),
                                         (mse, s2 / 16384), (nmse, s2 / (energy + 1e-12))):
                    self.assertGreaterEqual(actual, _next(_next(expected, 0.), 0.))
                    self.assertLessEqual(actual, _next(_next(expected, math.inf), math.inf))
                diff = dict(mean_abs_diff=a, max_abs_diff=b, mean_rel_l2=rel, shuffled_mse=mse,
                            shuffled_nmse=nmse, delta_squared_sum_fp64=d2,
                            shuffled_squared_error_sum_fp64=s2, prediction_norm_fp64=norm)
                row = dict(stem=keys[i][0], family_id=keys[i][1], donor_stem=keys[(i+1) % len(keys)][0],
                           gm_descriptor_fp64=[float(i)], shuffle=diff, squared_error_sum_fp64=s,
                           target_energy_fp64=energy, mse=before["mse"][i].item(), nmse=before["nmse"][i].item())
                audit.add_hex(diff, audit.SHUFFLE_BASE)
                audit.add_hex(row, audit.BASE[:2])
                rows.append(row)
            summary, gm = audit.shuffle_summary(rows, spec)
            self.assertEqual(summary["mean_rel_l2"], math.fsum(values[:, 2].tolist()) / len(rows))
            self.assertEqual(summary["shuffled_mse"], math.fsum(values[:, 6].tolist()) / (16384 * len(rows)))
            expected_nmse = sum(Fraction(r["shuffle"]["shuffled_squared_error_sum_fp64"]) /
                                (Fraction(r["target_energy_fp64"]) + audit.EPS) for r in rows) / len(rows)
            self.assertEqual(summary["shuffled_nmse"], float(expected_nmse))
            audit.validate_shuffle(dict(per_mask_metrics=rows, cross_mask_gm_shuffle_diag=summary,
                                        gm_collapse_diag=gm), spec)

    def _repeated_intervention(self, pred, changed):
        model = SimpleNamespace(render_with_shuffled_context=lambda aux, donor: changed)
        bank = {s: torch.tensor([[float(i)]]) for i, (s, _) in enumerate(self.spec.keys)}
        donors = self.constant["cross_mask_gm_shuffle_diag"]["donor_by_stem"]
        rows = []
        for stem, family in self.spec.keys:
            row = dict(stem=stem, family_id=family, squared_error_sum_fp64=0.,
                       target_energy_fp64=pred.square().sum().item(), mse=0., nmse=0.)
            audit.add_hex(row, audit.BASE[:2])
            evaluate._record_shuffle(model, row, pred, pred, dict(g_m=bank[stem]), bank, donors)
            rows.append(row)
        return rows, replace(self.spec, image_shape=(128, 128), frozen_inputs=None)

    def test_shuffle_44_ulp_regression_and_tampering(self):
        # Test the reported pair (~44 relative epsilons) and exactly 44 adjacent FP64 steps.
        reported, reference = 0.00012657702211709324, 0.00012657702211709448
        steps = reference
        for _ in range(44):
            steps = _next(steps, 0.)
        pred = torch.zeros(1, 128, 128, dtype=torch.float64)
        pred[0, 0, 0] = 1.
        shuffled = pred.clone()
        shuffled[0, 0, 1] = reference
        delta = (shuffled - pred).flatten(1)
        real_norm = torch.Tensor.norm

        def biased_norm(x, *args, **kwargs):
            if torch.equal(x, delta):
                return x.new_tensor([biased])
            return real_norm(x, *args, **kwargs)

        for biased in (reported, steps):
            with mock.patch.object(torch.Tensor, "norm", biased_norm):
                self.assertEqual(delta.norm(dim=1).item(), biased)
                rows, spec = self._repeated_intervention(pred, shuffled)
            diff = rows[0]["shuffle"]
            self.assertEqual(diff["prediction_norm_fp64"], 1.)
            self.assertEqual(math.sqrt(diff["delta_squared_sum_fp64"]), reference)
            self.assertEqual(diff["mean_rel_l2"], reference)
            audit.shuffle_summary(rows, spec)
            bad = deepcopy(rows)
            bad[0]["shuffle"]["mean_rel_l2"] = biased
            with self.assertRaisesRegex(audit.EvidenceError, "relative shuffle error"):
                audit.shuffle_summary(bad, spec)
        for key in ("mean_rel_l2", "shuffled_mse", "shuffled_nmse"):
            bad = deepcopy(rows)
            bad[0]["shuffle"][key] += 1e-9
            with self.subTest(key=key), self.assertRaises(audit.EvidenceError):
                audit.shuffle_summary(bad, spec)

    def test_uniform_shuffle_preserves_strict_moment_bounds(self):
        # Both a pixel mean and fsum([.1] * 3) / 3 can round above the true maximum.
        pred = torch.zeros(1, 128, 128, dtype=torch.float64)
        rows, spec = self._repeated_intervention(pred, torch.full_like(pred, .1))
        self.assertEqual(rows[0]["shuffle"]["mean_abs_diff"], .1)
        summary, _ = audit.shuffle_summary(rows, spec)
        self.assertEqual(summary["mean_abs_diff"], summary["max_abs_diff"])
        rows[0]["shuffle"]["mean_abs_diff"] = _next(.1, math.inf)
        with self.assertRaisesRegex(audit.EvidenceError, "Impossible shuffle moments"):
            audit.shuffle_summary(rows, spec)

    def test_shuffle_zero_and_reverse_triangle(self):
        def impossible(d, r):
            sh = r["shuffle"]
            s = r["squared_error_sum_fp64"] * 100
            sh.update(shuffled_squared_error_sum_fp64=s, shuffled_squared_error_sum_fp64_hex=s.hex(),
                      shuffled_mse=s/r["pixel_count"], shuffled_nmse=s/(r["target_energy_fp64"]+1e-12))
        self.reject(impossible, constant=True)
        self.reject(impossible)
        self.reject(lambda d, r: r["shuffle"].update(mean_abs_diff=2.))
        self.reject(lambda d, r: r.update(donor_stem=r["stem"]))
        self.reject(lambda d, r: d["cross_mask_gm_shuffle_diag"]["donor_by_stem"].pop(r["stem"]))
        for key in ("mean_abs_diff", "max_abs_diff", "mean_rel_l2", "delta_nmse_on_shuffle", "rel_nmse_degradation"):
            self.reject(lambda d, r: d["cross_mask_gm_shuffle_diag"].update({key: 1e-320}), constant=True)
        self.reject(lambda d, r: d["per_mask_metrics"].pop())
        self.reject(lambda d, r: d["per_mask_metrics"].__setitem__(1, r))
        self.assertEqual(self.constant["cross_mask_gm_shuffle_diag"]["rel_nmse_degradation"], 0)

    def test_constant_replays_each_donor_and_rejects_one_step_drift(self):
        calls = []
        render = evaluate.FDGNNModel.render_with_shuffled_context

        def altered(model, aux, donor):
            calls.append((len(aux["A_full"]), len(donor)))
            out = render(model, aux, donor)
            return torch.nextafter(out, torch.full_like(out, math.inf))

        with mock.patch.object(evaluate.FDGNNModel, "render_with_shuffled_context", altered), \
                self.assertRaisesRegex(audit.EvidenceError, "Constant intervention changed output"):
            _fixture(self.samples, "c2_g0", 2)
        self.assertEqual(calls, [(1, 1)] * len(self.samples))

    def test_descriptor_population_bound(self):
        self.assertEqual(audit.descriptor_statistics([[3., 4.]])["gm_inter_mask_std_l2"], 0)
        self.assertEqual(audit.descriptor_statistics([[0.], [2.]])["gm_inter_mask_std_l2"], 1.)
        self.assertEqual(audit.descriptor_statistics([[0.]])["gm_collapse_ratio"], 0)
        self.reject(lambda d, r: d["gm_collapse_diag"].update(gm_mean_l2_norm=0., gm_inter_mask_std_l2=1.))
        self.reject(lambda d, r: d["gm_collapse_diag"].update(gm_inter_mask_std_l2=1e10))
        self.reject(lambda d, r: d["gm_collapse_diag"].update(gm_collapse_ratio=-1.))
        self.reject(lambda d, r: r.pop("gm_descriptor_fp64"))
        self.reject(lambda d, r: r["gm_descriptor_fp64"].__setitem__(0, 100.), constant=True)
        vectors = [r["gm_descriptor_fp64"] for r in self.report["per_mask_metrics"]]
        g = torch.tensor(vectors, dtype=torch.double)
        diag = self.report["gm_collapse_diag"]
        self.assertAlmostEqual(diag["gm_inter_mask_std_l2"], g.std(0, unbiased=False).norm().item(), places=13)
        self.reject(lambda d, r: d["gm_collapse_diag"].update(gm_inter_mask_std_l2=g.std(0).norm().item()))

    def _history(self):
        history = []
        for i, score in enumerate((2., 1., 1.), 1):
            values = []
            for stem, family in self.spec.keys:
                values.append(dict(stem=stem, family_id=family, squared_error_sum_fp64=score,
                                   squared_error_sum_fp64_hex=score.hex(), target_energy_fp64=1.,
                                   target_energy_fp64_hex=1.0.hex()))
            history.append(dict(epoch=i, val_mse=score/2304, val_nmse=score/(1+1e-12), validation_rows=values,
                                num_train_samples=5, train_loss=1., lr_used=1e-3, epoch_order_sha256=str(i)*64))
        log = dict(history=history, epochs_completed=3, num_train_samples=5, num_val_samples=3,
                   best_epoch=2, best_val_nmse=history[1]["val_nmse"])
        case = SimpleNamespace(epoch_order_sha256=[str(i)*64 for i in (1, 2, 3)],
                               validation_spec=replace(self.spec, frozen_inputs=None))
        return log, case

    def test_validation_partition_and_selection(self):
        other = _fixture(self.samples, "c2_g2", 3)
        self.assertEqual(self.report["per_mask_metrics"], other["per_mask_metrics"])
        log, case = self._history()
        targets = torch.stack([t for _, t, _ in self.samples])
        pred = torch.stack([m for m, _, _ in self.samples])
        # Raw model predictions are frozen before rebatching. Epochs 2 and 3 tie.
        predictions = (pred + 1., pred, pred)
        reference = []
        for outputs in predictions:
            ratios = []
            for p, y in zip(outputs, targets):
                squared = math.fsum((x-z)**2 for x, z in zip(p.flatten().tolist(), y.flatten().tolist()))
                energy = math.fsum(z*z for z in y.flatten().tolist())
                ratios.append(squared / (energy + 1e-12))
            reference.append(math.fsum(ratios)/len(ratios))
        self.assertEqual(reference.index(min(reference)) + 1, 2)
        for batch in (1, 2, 3):
            for row, outputs, ref in zip(log["history"], predictions, reference):
                values = []
                for p, t in zip(outputs.split(batch), targets.split(batch)):
                    errors = metrics.per_mask_error_evidence(p, t)
                    for i in range(len(p)):
                        stem, family = self.spec.keys[len(values)]
                        value = dict(stem=stem, family_id=family)
                        for key in ("squared_error_sum_fp64", "target_energy_fp64"):
                            value[key] = errors[key][i].item()
                            value[key + "_hex"] = value[key].hex()
                        values.append(value)
                row.update(validation_rows=values, val_nmse=ref,
                           val_mse=math.fsum(v["squared_error_sum_fp64"] for v in values)/(3*48*48))
            log["best_val_nmse"] = reference[1]
            self.assertEqual(audit.validate_history(log, case)["epoch"], 2)
        log["best_epoch"] = 3
        with self.assertRaises(audit.EvidenceError):
            audit.validate_history(log, case)

    def test_missing_duplicate_and_negative_history(self):
        for change in (lambda r: r.update(val_mse=-1), lambda r: r.update(val_nmse=-1),
                       lambda r: r.update(epoch_order_sha256="f"*64), lambda r: r.update(num_train_samples=4),
                       lambda r: r["validation_rows"].pop(),
                       lambda r: r["validation_rows"].__setitem__(1, r["validation_rows"][0])):
            log, case = self._history()
            change(log["history"][0])
            with self.assertRaises(audit.EvidenceError):
                audit.validate_history(log, case)

    def test_same_bytes_load_and_completed_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            torch.save({"epoch": 1}, path)
            raw = path.read_bytes()
            hashes = {path.name: hashlib.sha256(raw).hexdigest()}
            verified = exp0005._verified_bytes(path, hashes)
            for altered in (raw+b"x", b"x"+raw[1:]):
                path.write_bytes(altered)
                with self.assertRaises(audit.EvidenceError):
                    exp0005._verified_bytes(path, hashes)
            self.assertEqual(torch.load(io.BytesIO(verified), weights_only=True), {"epoch": 1})
            case = SimpleNamespace(run_id="run", provenance={"effective_config_sha256": "a"*64})
            events = [dict(state=s, run_id="run", identity=dict(case.provenance)) for s in ("running", "completed")]
            events[1]["sha256"] = hashes
            exp0005._check_event(events, case, hashes)
            with self.assertRaises(audit.EvidenceError):
                exp0005._check_event(events, case, {})
            events[0]["identity"]["effective_config_sha256"] = "b"*64
            with self.assertRaises(audit.EvidenceError):
                exp0005._check_event(events, case, hashes)
        for raw in ('{"mse": 1, "mse": 2}', '{"x": NaN}', '{"x": 1e999}'):
            with self.assertRaises(audit.EvidenceError):
                exp0005._json(raw)

    def test_first_acceptance_equals_reuse(self):
        # Isolate the score path from dispatch, protected manifests, training and GPU setup.
        records, cases = [], []
        for item in exp0005.MATRIX:
            report = deepcopy(self.constant if item.model == "c2_g0" else self.report)
            report.update(experiment_id="EXP-0005", variant=item.variant, model=item.model, git_sha="a"*40,
                          plan_sha256="b"*64, payload_sha256="c"*64, manifest_sha256={}, seed=42,
                          python_version="fixture", torch_version="fixture", gpu_name="L4", cuda_version="fixture",
                          rng_protocol="fixture", cache_resized_in_ram=True, cache_mb=25.)
            timing = report["metrics"]
            timing["latency_ms_per_img_by_batch"]["16"] = 1.
            records.append(dict(result=report, audit_status="verified_v2", run_id=item.variant,
                                epoch_order_sha256=[], training=dict(effective_config={}, peak_vram_mb=1., total_wall_sec=1.),
                                best_scalar_head=dict(zero_response=0.)))
            cases.append(SimpleNamespace(model=item.model, context={"variant": item.variant}, model_cfg={},
                                         config=dict(data=dict(image_size=48, target_channel="litho"), graph=dict(k_cut=3)),
                                         run_id=item.variant, provenance={}, test_samples=3, test_keys=self.spec.keys))
        with mock.patch.object(exp0005, "_verified_inputs", return_value=self.spec.frozen_inputs), \
                mock.patch.object(exp0005, "_orders", return_value=[]), \
                mock.patch.object(exp0005, "_recheck_record"), \
                mock.patch.object(exp0005, "_checkout_case", side_effect=lambda root, s, *a: cases[exp0005.MATRIX.index(s)]), \
                mock.patch.object(exp0005, "effective_training_config", return_value={}), tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(len(exp0005.comparison(records)["paired"]), 6)
            records[0]["training"]["effective_config"] = {"wrong": 1}
            with self.assertRaises(ValueError):
                exp0005.comparison(records)
            records[0]["training"]["effective_config"] = {}
            bad = records[0]["result"]
            bad["graph_diagnostics"]["worst_stem"] = "absent"
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(bad), encoding="utf-8")
            for suffix in ("best.pt", "last.pt", "train_metrics.json"):
                (path.parent / ("c2_g0_" + suffix)).write_bytes(b"unused")
            with mock.patch.object(exp0005, "validate_colab_report", return_value=bad):
                for _ in range(2):
                    with self.assertRaisesRegex(audit.EvidenceError, "worst_stem"):
                        exp0005.validate_report(path, cases[0])
            with self.assertRaisesRegex(audit.EvidenceError, "worst_stem"):
                exp0005.comparison(records)
            invalid = exp0005.summarize(records)
            self.assertIn("worst_stem", invalid["failure_reason"])
            self.assertIs(invalid["checks"].pop("validity"), False)
            self.assertTrue(all(v is None for v in invalid["checks"].values()))
            for record in records:
                record.pop("audit_status")
                for key in ("evidence_schema_version", "sample_set_sha256", "per_mask_metrics"):
                    record["result"].pop(key)
            self.assertEqual(exp0005.comparison(records)["audit_status"], "legacy_unverified")
            with self.assertRaisesRegex(audit.EvidenceError, "legacy_unverified"):
                exp0005._validate_scores(records[0]["result"], cases[0])

    def test_real_validation_loader_and_exact_ties(self):
        class Probe(torch.nn.Module):
            def forward(self, x):
                calls.append((self.training, x.shape[0], x.dtype, torch.is_autocast_enabled("cpu")))
                return x

        inputs = [(torch.full((16, 16), float(i)), torch.full((16, 16), y), f"id-{i}")
                  for i, y in enumerate((0.5, 0.25, 0., 0.125, 1.))]
        reference = []
        for offset in (1., 0., 0.):
            ratios = []
            for mask, target, _ in inputs:
                diff = Fraction(mask[0, 0].item() + offset) - Fraction(target[0, 0].item())
                ratios.append(256 * diff**2 / (256 * Fraction(target[0, 0].item())**2 + Fraction(1, 10**12)))
            reference.append(sum(ratios) / len(inputs))
        for batch in (1, 2, 4, 5):
            calls, stop = [], train.EarlyStopping()
            for epoch, offset in enumerate((1., 0., 0.), 1):
                dataset = [(p + offset, t, s) for p, t, s in inputs]
                loader = torch.utils.data.DataLoader(dataset, batch_size=batch)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    output = train.evaluate_epoch(Probe(), loader, torch.device("cpu"), use_amp=True)
                key = train.selection_key(output["validation_rows"])
                self.assertEqual(key, reference[epoch - 1])
                self.assertEqual(output["nmse"], float(key))
                self.assertEqual(output["num_samples"], 5)
                stop.update(epoch, output["nmse"], selection_fraction=key)
            self.assertEqual(calls, [(False, 1, torch.float32, False)] * 15)
            self.assertEqual(stop.best_epoch, 2)
        stop = train.EarlyStopping()
        for epoch, key in enumerate((Fraction(1), Fraction(1) - Fraction(1, 2**60),
                                     Fraction(1) - Fraction(1, 2**60)), 1):
            self.assertEqual(float(key), 1.)
            stop.update(epoch, float(key), selection_fraction=key)
        self.assertEqual(stop.best_epoch, 2)

    def test_epoch_coverage_and_recomputed_history(self):
        from tests.test_exp0005_modules import synthetic_data
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(metadata, "_git", return_value=""), \
                redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            config = synthetic_data(folder)
            cfg = train.load_config(config)
            manifests = train.configured_manifests(config, cfg["data"])
            known = metadata.input_hashes(config, manifests)
            stems = metadata.frozen_stems(manifests, known)
            args = train.build_argparser().parse_args([
                "--config", str(config), "--data-root", tmp, "--model", "b0", "--device", "cpu",
                "--output-dir", tmp, "--smoke-test", "--batch-size", "2"])
            log = train.train_from_args(args)
            path = folder / "epoch_evidence.jsonl"
            self.assertEqual(log["epoch_evidence_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            evidence = [json.loads(line) for line in path.read_bytes().splitlines()]
            settings = log["effective_config"]["train"]
            case = SimpleNamespace(epoch_evidence=evidence, train_stems=stems[0], val_stems=stems[1],
                                   pixels=256, settings=settings, identity_sha256=log["training_identity_sha256"],
                                   epoch_order_sha256=metadata.replay_orders(stems[0], settings, 2))
            self.assertEqual(audit.validate_history(log, case)["epoch"], log["best_epoch"])
            for item, row in zip(evidence, log["history"]):
                for name, expected in zip(("train", "val"), stems):
                    ids = [v["stem"] for v in item[name + "_rows"]]
                    self.assertCountEqual(ids, expected)
                    self.assertEqual(row[name + "_num_samples"], len(expected))
                    self.assertEqual(row[name + "_unique_stems"], len(expected))
                    raw = "".join(json.dumps(s) + "\n" for s in sorted(expected)).encode()
                    self.assertEqual(row[name + "_membership_sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual([r["stem"] for r in item["val_rows"]], list(stems[1]))
            for key, bad in (("train_unique_stems", 2), ("val_num_samples", 1), ("lr_used", 0),
                             ("resist_head_lr", 0), ("train_mse", -1), ("train_nmse", -1),
                             ("val_selection_numerator", "0"), ("val_selection_denominator", "1"),
                             ("train_membership_sha256", "b"*64), ("val_order_sha256", "a"*64)):
                broken = deepcopy(log)
                broken["history"][0][key] = bad
                with self.subTest(key=key), self.assertRaises(audit.EvidenceError):
                    audit.validate_history(broken, case)
            for split in ("train", "val"):
                for mutation in ("duplicate", "tail", "reverse"):
                    broken = deepcopy(case)
                    rows = broken.epoch_evidence[0][split + "_rows"]
                    if mutation == "duplicate":
                        rows[-1] = rows[0]
                    elif mutation == "tail":
                        rows.pop()
                    else:
                        rows.reverse()
                    broken.epoch_evidence[0]["train_order"] = [
                        r["stem"] for r in broken.epoch_evidence[0]["train_rows"]]
                    with self.subTest(split=split, mutation=mutation), self.assertRaises(audit.EvidenceError):
                        audit.validate_history(log, broken)
            for split in ("train", "val"):
                original = train._data_loaders
                def drop(*args):
                    loaders = list(original(*args))
                    index = int(split == "val")
                    loaders[index] = list(loaders[index])[:-1]
                    return loaders
                with mock.patch.object(train, "_data_loaders", side_effect=drop), self.assertRaises(audit.EvidenceError):
                    train.train_from_args(args)

    def test_selected_epoch_mse_is_not_the_historical_minimum(self):
        from tests.test_exp0005_modules import synthetic_data
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(metadata, "_git", return_value=""), \
                redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            config = synthetic_data(folder)
            args = train.build_argparser().parse_args([
                "--config", str(config), "--data-root", tmp, "--model", "b0", "--device", "cpu",
                "--output-dir", tmp, "--smoke-test"])
            targets = torch.stack([torch.full((16, 16), .125), torch.ones(16, 16)])
            # The first error has lower MSE but a much smaller target energy.
            values = []
            for i, delta in enumerate((.125, .25)):
                pred = targets.clone()
                pred[i] += delta
                loader = [(pred, targets, ["val0", "val1"])]
                values.append(train.evaluate_epoch(torch.nn.Identity(), loader, torch.device("cpu")))
            with mock.patch.object(train, "evaluate_epoch", side_effect=values):
                log = train.train_from_args(args)
            self.assertEqual(log["best_epoch"], 2)
            self.assertEqual(log["best_val_mse"], .125**2 / 2)
            self.assertEqual(log["selected_epoch_val_mse"], .25**2 / 2)
            cfg = train.load_config(config)
            manifests = train.configured_manifests(config, cfg["data"])
            known = metadata.input_hashes(config, manifests)
            replay, _, _ = metadata.audit_training(
                folder, "b0", known, cfg, log["effective_config"]["model"], log["effective_config"],
                metadata.frozen_stems(manifests, known))
            self.assertEqual(replay["best_epoch"], 2)

    def test_indexed_evaluation_uses_expected_best(self):
        from tests.test_exp0005_modules import synthetic_data
        from tests.test_fd_gnn_physics import _fixture_training
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(metadata, "_git", return_value=""), \
                redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            config = synthetic_data(folder)
            cfg = train.load_config(config)
            cfg.update(experiment_id="EXP-0006")
            cfg["train"].update(epochs=1, early_stop=False)
            config.write_text(json.dumps(cfg), encoding="utf-8")
            manifests = train.configured_manifests(config, cfg["data"])
            for split, count in (("train", 1000), ("val", 200)):
                manifests[split].write_text("stem,family_id\n" + "".join(
                    f"{split}{i},{split}-family{i}\n" for i in range(count)), encoding="utf-8")
            model_cfg = train.resolve_model_config("b0", cfg["model"])
            effective = metadata.expected_training_config(cfg, model_cfg, "b0")
            model = train.build_model("b0", train.PupilFrequencyGraph(16, 3), model_cfg)
            provenance = metadata.run_metadata(config, manifests, torch.device("cpu"))
            provenance.update(experiment_id="EXP-0006", seed=42,
                              effective_config_sha256=metadata.effective_config_hash(effective))
            common = dict(provenance, model="b0", cache_resized_in_ram=True)
            _fixture_training(folder, model, cfg, model_cfg, provenance, common,
                              metadata.frozen_stems(manifests, provenance), True)
            best = folder / "b0_best.pt"
            report = folder / "b0_test_eval.json"
            args = evaluate.build_argparser().parse_args([
                "--config", str(config), "--data-root", tmp, "--model", "b0", "--device", "cpu",
                "--checkpoint", str(best), "--out-json", str(report), "--split", "test"])
            original = best.read_bytes()
            for changed in (original+b"x", (folder / "b0_last.pt").read_bytes()):
                best.write_bytes(changed)
                with self.assertRaises(audit.EvidenceError):
                    evaluate.evaluate_from_args(args)
                self.assertFalse(report.exists())
            best.write_bytes(original)
            result = evaluate.evaluate_from_args(args)
            self.assertEqual(result["checkpoint_sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(result["checkpoint_epoch"], 1)
            events = [json.loads(line) for line in (folder / "events.jsonl").read_bytes().splitlines()]
            self.assertEqual([e["state"] for e in events], ["running", "completed"])
            bound = events[1]["sha256"]
            self.assertEqual(len(bound), 8)
            for name, digest in bound.items():
                self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest)
            indexed = json.loads((folder / "artifact_index.json").read_bytes())["sha256"]
            self.assertEqual(indexed, {k: v for k, v in bound.items() if k != "artifact_index.json"})

    def test_atomic_checkpoint_and_same_buffer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "real.pt"
            digest = metadata.publish_checkpoint(path, {"epoch": 1, "weight": torch.ones(1)})
            raw = path.read_bytes()
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
            with mock.patch.object(torch, "save", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                metadata.publish_checkpoint(path, {"epoch": 2})
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(path.read_bytes(), raw)
            load = torch.load
            def race(buffer, **kwargs):
                self.assertTrue(kwargs["weights_only"])
                self.assertEqual(buffer.getvalue(), raw)
                path.write_bytes(b"replaced")
                return load(buffer, **kwargs)
            with mock.patch.object(torch, "load", side_effect=race):
                saved, actual = metadata.load_verified_checkpoint(path, expected_sha256=digest)
            self.assertEqual((saved["epoch"], actual), (1, digest))
            for altered in (b"replaced", raw+b"x", b""):
                path.write_bytes(altered)
                with self.assertRaises(audit.EvidenceError), mock.patch.object(torch, "load") as deserialize:
                    metadata.load_verified_checkpoint(path, expected_sha256=digest)
                deserialize.assert_not_called()
            with self.assertRaises(audit.EvidenceError):
                metadata.load_verified_checkpoint(path.parent, expected_sha256=None)
            with mock.patch.object(Path, "is_symlink", return_value=True), self.assertRaises(audit.EvidenceError):
                metadata.load_verified_checkpoint(path, expected_sha256=None)

    def test_a1_001_cross_platform_pack_and_raw_hashes(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pack, "SPLIT_SIZES", _SYNTHETIC_SPLITS):
            base = Path(tmp)
            root, manifests, _ = _synthetic_pilot(base)
            files = {p: p.read_bytes().replace(b"\r\n", b"\n") for p in manifests.glob("*.csv")}
            frozen = {p.name: {"sha256": hashlib.sha256(lf).hexdigest()} for p, lf in files.items()}
            (manifests / "manifest_audit.json").write_text(json.dumps({"manifests": frozen}), encoding="utf-8")
            for name, src, dst in (("windows", b"\r\n", b"\n"), ("linux", b"\n", b"\r\n")):
                archive, local = base / (name + ".tar"), base / name
                for path, lf in files.items():
                    path.write_bytes(lf.replace(b"\n", src))
                report = pack.pack_pilot(root, archive, manifests)
                self.assertEqual(report["manifest_raw_sha256"],
                                 {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
                for path, lf in files.items():
                    path.write_bytes(lf.replace(b"\n", dst))
                self.assertEqual(pack.extract_pilot(archive, local, manifests), report)
                verified = pack.verify_local_pilot(local, manifests)
                self.assertEqual(verified["payload_sha256"], report["payload_sha256"])
                self.assertNotEqual(verified["manifest_raw_sha256"], report["manifest_raw_sha256"])
                report["manifest_raw_sha256"]["pilot_train.csv"] = "0"*64
                (local / pack.PACK_MANIFEST).write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "manifest_raw_sha256"):
                    pack.verify_local_pilot(local, manifests)
            path = manifests / "pilot_train.csv"
            raw = files[path]
            for bad in (raw.replace(b"family0", b"family9"), raw[:-1], raw+b"\n",
                        raw.replace(b"\n", b"\r\n", 1), raw.replace(b"\n", b"\r"), b"\xef\xbb\xbf"+raw):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    pack.read_pilot_manifests(manifests)

    def test_a1_002_real_checkpoint_resume_and_export(self):
        with _colab_fixture() as (ns, commands, _, _, _, summary, _):
            path = ns["gate2_reports"][0]
            config, variant, model, flag = ns["gate2_cases"]()[0]
            case = metadata.colab_case_identity(ns["REPO_DIR"] / config, variant, model, flag, *ns["checked_inputs"]())
            best, last = (path.with_name(model + "_" + role + ".pt") for role in ("best", "last"))
            ledger = path.with_name(model + "_events.jsonl")
            original = {p: p.read_bytes() for p in (best, last, ledger, path)}
            self.assertEqual(metadata.validate_colab_report(path, case), json.loads(original[path]))
            events = [json.loads(line) for line in original[ledger].splitlines()]
            events[1]["sha256"][best.name] = "0" * 64
            wrong_event = b"".join((json.dumps(e) + "\n").encode() for e in events)
            other = metadata.load_verified_checkpoint(best, expected_sha256=None)[0]
            other["provenance"]["seed"] += 1
            altered = io.BytesIO()
            torch.save(other, altered)
            for changes in ({best: original[last], last: original[best]}, {best: original[best] + b"x"},
                            {last: original[last] + b"x"}, {best: altered.getvalue()}, {ledger: wrong_event},
                            {path: json.dumps(dict(json.loads(original[path]), split="val")).encode()}):
                for p, data in changes.items():
                    p.write_bytes(data)
                for action in (lambda: metadata.validate_colab_report(path, case),
                               lambda: ns["run_case"](config, variant, model, flag), lambda: exec(summary, ns)):
                    with self.assertRaises(audit.EvidenceError):
                        action()
                for p in changes:
                    p.write_bytes(original[p])
            for mismatch in (dict(seed=99), dict(manifest_sha256={}), dict(payload_sha256="a"*64),
                             dict(effective_config_sha256="f"*64), dict(gpu_name="other")):
                bad = replace(case, provenance={**case.provenance, **mismatch})
                with self.assertRaises(audit.EvidenceError):
                    metadata.validate_colab_report(path, bad)
            self.assertEqual(len(commands), 20)
            self.assertFalse((ns["OUT_ROOT"] / "exp0004_colab_summary.json").exists())

    def test_direct_and_b0_no_fake_interventions(self):
        for name in ("direct_cnn", "b0"):
            result = _fixture(self.samples, name, 2)
            spec = replace(self.spec, has_context=False, has_modes=name == "b0", require_w3=name == "b0")
            canonical = audit.audit_report(result, spec)
            self.assertEqual(result["cross_mask_gm_shuffle_diag"]["status"], "not_applicable")
            if name == "direct_cnn":
                self.assertIsNone(canonical["symmetry_passed"])
                self.assertEqual(len(result["per_mask_metrics"][0]["phase_observations"]), 1)
            result["per_mask_metrics"][0]["gm_descriptor_fp64"] = [0.]
            with self.assertRaises(audit.EvidenceError):
                audit.validate_shuffle(result, spec)


if __name__ == "__main__":
    unittest.main()
