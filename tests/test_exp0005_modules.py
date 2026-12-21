"""Synthetic EXP-0005 Gate 0. Run directly or via pytest. No MetalSet pixels required."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from fd_gnn import audit_invariants as audit
from fd_gnn import evaluate, exp0005, metrics, run_metadata as metadata, train
from fd_gnn.dataset import MetalSetDataset
from fd_gnn.fft_ops import mask_to_spectrum
from fd_gnn.global_context import (
    ConstantG0Encoder, ShiftInvariantG2Encoder, ShiftInvariantMultiBandG2Encoder, _band_geometry,
)
from fd_gnn.graph_builder import PupilFrequencyGraph
from fd_gnn.layers import ZeroInitLinear
from fd_gnn.models import (
    CircularResistHead, FDGNNModel, ResistAnchoredSigmoidHead, ResistSigmoidHead,
    build_model, count_parameters, resolve_model_config,
)
from scripts.pack_metalset_pilot import read_pilot_manifests


PLAN = ROOT / "06_Experiments/EXP-0005/Plan.md"
NOTEBOOK = ROOT / "notebooks/exp0005_colab_runner.ipynb"
SMALL = dict(rank=4, d_inv=16, d_eq=4, d_q=4, d_g=16)
COUNTS = (277720, 347544, 419616, 347546, 363529, 293705, 444961)


frozen_integration = unittest.skipUnless(
    os.environ.get("FDGNN_FROZEN_INTEGRATION") == "1", "Requires the frozen checkout and manifests")


def pilot_metadata():
    # Synthetic identity fixture only. Never open or stage any external PNG.
    pilot, _ = read_pilot_manifests()
    return {**pilot, "payload_sha256": exp0005.PAYLOAD_SHA256}


def make_masks(n=32):
    grid = torch.arange(n, dtype=torch.float32)
    sine = torch.sin(2 * math.pi * grid / n).expand(n, n)
    mask = torch.zeros(n, n)
    mask[1:n // 2, 3:9] = 1
    mask[n // 3:3 * n // 4, n // 4:3 * n // 4] = 0.8
    random = torch.rand(n, n, generator=torch.Generator().manual_seed(93))
    return torch.stack([mask, random, (random > 0.95).float(), sine])


def max_relative(actual, expected):
    dtype = torch.complex128 if actual.is_complex() or expected.is_complex() else torch.float64
    actual, expected = actual.to(dtype), expected.to(dtype)
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("Non-finite observation")
    delta = (actual - expected).flatten(1).norm(dim=1)
    den = expected.flatten(1).norm(dim=1).clamp_min(1e-12)
    ratio = delta / den
    if not torch.isfinite(torch.stack((delta, den, ratio))).all():
        raise ValueError("Non-finite relative error")
    return ratio.max().item()


def synthetic_data(base):
    """Small disjoint, uneven splits, including siblings on the test side."""
    rng = np.random.RandomState(10)
    data = dict(target_channel="resist", image_size=16, resize_mode="area")
    for split, families in (("train", "abc"), ("val", "de"), ("test", "fgfhg")):
        manifest = base / f"{split}.csv"
        data[f"{split}_manifest"] = str(manifest)
        with manifest.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stem", "mask_relpath", "litho_relpath", "resist_relpath", "family_id"])
            for i, family in enumerate(families):
                stem = f"{split}{i}"
                names = [f"{stem}_{j}.png" for j in range(3)]
                writer.writerow([stem, *names, family])
                for j, name in enumerate(names):
                    array = rng.rand(32, 32) * (0.25 + 0.15 * i)
                    Image.fromarray((255 * array).astype(np.uint8)).save(base / name)
    cfg = {
        "experiment_id": "synthetic", "data": data, "graph": {"k_cut": 3},
        "model": {**SMALL, "input_fft_fp64": True, "resist_head_type": "anchored_sigmoid"},
        "train": {"cache_resized_in_ram": True, "num_workers": 0, "seed": 42, "batch_size": 2},
    }
    path = base / "synthetic.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


class ModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def test_matrix_symmetry_at_pilot_resolution(self):
        graph = PupilFrequencyGraph(128, 16)
        masks = make_masks(128)
        digests = set()
        errors = []
        plan_errors = []
        support = metrics.difference_set_mask(graph.coords_yx, graph.grid_size)
        self.assertEqual(len(exp0005.MATRIX), len(COUNTS))
        for spec, expected_count in zip(exp0005.MATRIX, COUNTS):
            # Keep the identity/dispatch integration separate from this synthetic model test.
            path = ROOT / spec.config
            self.assertEqual(metadata.frozen_text_hashes(path.read_bytes())[1], exp0005.CONFIG_SHA256[spec.stage])
            cfg = train.load_config(path)
            model_cfg = resolve_model_config(spec.model, cfg["model"], resist_head_type=spec.head)
            effective = train.effective_training_config(cfg, model_cfg, model_name=spec.model)
            digests.add(metadata.effective_config_hash(effective))
            self.assertEqual((cfg["data"]["image_size"], cfg["model"]["rank"], cfg["graph"]["k_cut"]), (128, 12, 16))
            self.assertEqual([cfg["train"][k] for k in ("seed", "epochs", "num_workers", "cache_resized_in_ram",
                                                        "rng_protocol")], [42, 50, 0, True, "exp0004-v2"])
            self.assertEqual(cfg, train._fallback_yaml_load((ROOT / spec.config).read_text(encoding="utf-8")))
            torch.manual_seed(42)
            model = build_model(spec.model, graph, model_cfg).eval()
            self.assertEqual(count_parameters(model), expected_count)
            self.assertEqual(model.mode_head[0].normalized_shape, (160,))
            self.assertEqual(model.mode_head[1].weight.shape, (64, 160))
            self.assertTrue(model.input_fft_fp64)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                y = model(masks)
                self.assertEqual(y.dtype, torch.float32)
                shifted = model(masks.roll((5, -7), (-2, -1)))
                spectrum = model.mask_spectrum(masks)
                rotated = model.forward_from_spectrum(spectrum * complex(math.cos(0.73), math.sin(0.73)))
                neg = model(-masks)
                plan_shift = max(max_relative(model(masks.roll(d, (-2, -1))), y.roll(d, (-2, -1)))
                                 for d in ((3, -5), (-7, 4), (11, 9)))
                pi_rotation = model.forward_from_spectrum(spectrum * complex(math.cos(math.pi), math.sin(math.pi)))
            self.assertTrue(torch.isfinite(y).all() and y.min() >= 0)
            shift = max_relative(shifted, y.roll((5, -7), (-2, -1)))
            polarity = max_relative(neg, y)
            phase = max(max_relative(rotated, y), polarity)
            print(f"{spec.variant} params={expected_count} ShiftErr={shift:.8e} PhaseErr={phase:.8e} polarity={polarity:.3e}")
            self.assertLess(max(shift, phase), 1e-6, spec.variant)
            errors.append((shift, phase))
            plan_phase = max(phase, max_relative(pi_rotation, y))
            # Synthetic residuals only. No DATA-0001 targets are loaded at Gate 0.
            parseval = metrics.spectral_mse_decomposition(y, masks, support)["parseval_error"]
            self.assertLess(max(plan_shift, plan_phase), 1e-6, spec.variant)
            self.assertLessEqual(parseval, 1e-12)
            plan_errors.append((plan_shift, plan_phase, parseval))
        self.assertEqual(len(digests), 7)
        print("128x128 maxima ShiftErr=%.9e PhaseErr=%.9e" % tuple(map(max, zip(*errors))))
        print("Plan transforms ShiftErr=%.16e PhaseErr=%.16e Parseval=%.16e" %
              tuple(map(max, zip(*plan_errors))))

    def test_resist_defaults_optimizer_and_legacy(self):
        x = torch.tensor([0.0, 0.001, 0.12, 0.41, 1.0, 200.0])
        anchored = ResistAnchoredSigmoidHead()
        plain = ResistAnchoredSigmoidHead(anchored=False)
        y = anchored(x)
        floor = torch.sigmoid(torch.tensor(-6.0, dtype=torch.double))
        ref = ((15 * x.double() - 6).sigmoid() - floor) / (1 - floor)
        torch.testing.assert_close(y.double(), ref, atol=6e-8, rtol=1e-7)
        self.assertEqual(y[0].item(), 0.0)
        print(f"anchored_sigmoid(0)={y[0].item():.9e}")
        self.assertTrue(((y >= 0) & (y < 1)).all())
        torch.testing.assert_close(plain(x), (15 * x - 6).sigmoid())
        self.assertLess(plain(x)[0].item(), 0.02)
        self.assertTrue(torch.equal(anchored(torch.zeros(7, 13, 15)), torch.zeros(7, 13, 15)))
        graph = PupilFrequencyGraph(16, 3)
        for name in ("b0", "b2", "c2_l0", "c2_g1", "c2_g2"):
            legacy = build_model(name, graph, {**SMALL, "resist_sigmoid_head": True})
            explicit = build_model(name, graph, {**SMALL, "resist_head_type": "legacy_sigmoid"})
            explicit.load_state_dict(legacy.state_dict(), strict=True)
            self.assertIs(type(legacy.resist_head), ResistSigmoidHead)
            torch.testing.assert_close(explicit.resist_head(x), (5 * x - 1).sigmoid(), rtol=0, atol=0)
            mask = torch.rand(1, 16, 16)
            torch.testing.assert_close(legacy(mask), explicit(mask), rtol=0, atol=0)
        for head, mult, wd in (("anchored_sigmoid", 10, 0), ("legacy_sigmoid", 10, 0), ("circular_cnn", 1, 1e-4)):
            model = build_model("c2_g2", graph, {**SMALL, "resist_head_type": head})
            opt = train.build_optimizer(model, 0.001, 1e-4)
            base, readout = opt.param_groups
            self.assertEqual((base["lr"], readout["lr"], readout["weight_decay"]), (0.001, mult * 0.001, wd))
            self.assertEqual(set(readout["params"]), set(model.resist_head.parameters()))
            self.assertTrue(set(base["params"]).isdisjoint(readout["params"]))
            self.assertEqual(set(model.parameters()), set(base["params"] + readout["params"]))
        override = train.build_optimizer(model, 0.001, 1e-4, 3.0, 0.002).param_groups[-1]
        self.assertEqual((override["lr"], override["weight_decay"]), (0.003, 0.002))
        with self.assertRaises(ValueError):
            resolve_model_config("c2_g2", {}, resist_head_type="none", resist_sigmoid_head=True)
        with self.assertRaises(ValueError):
            build_model("c2_l0", graph, {"resist_head_type": "circular_cnn_film"})
        with self.assertRaises(ValueError):
            build_model("direct_cnn", graph, {"resist_head_type": "circular_cnn"})

    def test_circular_readout_structure_precision_and_film(self):
        torch.manual_seed(61)
        plain = CircularResistHead()
        torch.manual_seed(61)
        mod = CircularResistHead(use_film=True)
        intensity = torch.rand(2, 1, 13, 17)
        g = torch.randn(2, 64)
        for head in (plain, mod):
            self.assertTrue(15000 <= count_parameters(head) <= 35000)
            for layer in head.modules():
                if isinstance(layer, nn.Conv2d):
                    self.assertEqual(layer.stride, (1, 1))
                    if layer is head.out_conv:
                        self.assertEqual(layer.kernel_size, (1, 1))
                    else:
                        self.assertEqual((layer.kernel_size, layer.padding, layer.padding_mode), ((3, 3), (1, 1), "circular"))
                self.assertNotIsInstance(layer, (nn.BatchNorm2d, nn.MaxPool2d, nn.AvgPool2d, nn.Upsample))
            self.assertEqual(head.out_conv.bias.item(), -4)
            self.assertLess(head(torch.zeros_like(intensity), g).max().item(), 0.02)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                self.assertEqual(head(intensity.bfloat16(), g).dtype, torch.float32)
                self.assertEqual(head(intensity.double(), g).dtype, torch.float64)
            self.assertEqual(head(intensity, g).shape, intensity.shape)
        torch.testing.assert_close(plain(intensity), mod(intensity, g), rtol=0, atol=0)
        mod(intensity, g).square().mean().backward()
        for block in mod.blocks:
            self.assertGreater(block.film.weight.grad.norm().item(), 0)
            nn.init.normal_(block.film.weight, std=0.02)
        y = mod(intensity, g)
        self.assertGreater((y - plain(intensity)).norm().item(), 1e-5)
        translated = mod(intensity.roll((2, -5), (-2, -1)), g)
        self.assertLess(max_relative(translated, y.roll((2, -5), (-2, -1))), 1e-6)
        altered = intensity.clone()
        altered[1] = 0
        torch.testing.assert_close(y[0], mod(altered, g)[0], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            mod(intensity)

    def test_orientation_rings_and_fft_gradient_drift(self):
        _, _, weights = _band_geometry(128, 128, 16, torch.device("cpu"), torch.float64)
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(26, dtype=torch.float64))
        for ring, r in enumerate((0, 8, 14, 16, 32, 33)):
            self.assertGreater(weights[ring, 64 * 128 + 64 + r].item(), 0)
        for sector, (y, x) in enumerate(((0, 4), (4, 4), (4, 0), (4, -4))):
            for sign in (1, -1):
                j = (64 + sign * y) * 128 + 64 + sign * x
                self.assertEqual((weights[6:, j] > 0).nonzero().item(), sector)
        enc = ShiftInvariantMultiBandG2Encoder()
        empty = torch.zeros(1, 16, 16, dtype=torch.complex64, requires_grad=True)
        enc(empty).sum().backward()
        self.assertTrue(torch.isfinite(empty.grad).all())
        # Use native fp32 FFTs here, independently of the higher-precision model entrance.
        masks = make_masks(32)[-1:].repeat(2, 1, 1)
        def gradient(model, x):
            model.zero_grad(set_to_none=True)
            spectrum = mask_to_spectrum(x)
            self.assertEqual(spectrum.dtype, torch.complex64)
            model(spectrum).square().sum().backward()
            g = torch.cat([p.grad.flatten() for p in model.parameters()]).double()
            self.assertTrue(torch.isfinite(g).all())
            return g
        drifts = []
        for encoder in (ShiftInvariantG2Encoder, ShiftInvariantMultiBandG2Encoder):
            torch.manual_seed(42)
            model = encoder()
            ref = gradient(model, masks)
            self.assertTrue(torch.isfinite(ref).all() and ref.norm() > 0)
            drift = max(max_relative(gradient(model, masks.roll(d, (-2, -1)))[None], ref[None])
                        for d in ((3, -5), (11, 9), (-7, 4)))
            drifts.append(drift)
        print("L2-002 worst parameter gradient drift legacy=%.9e multiband=%.9e" % tuple(drifts))
        self.assertLess(drifts[1], min(1e-4, 0.01 * drifts[0]))

    def test_zero_init_gradients_and_full_intervention(self):
        torch.manual_seed(25)
        graph = PupilFrequencyGraph(32, 6)
        model = FDGNNModel(graph, **SMALL, global_context="g2_film", resist_head_type="circular_cnn_film").double()
        masks = make_masks()[:3].double()
        reference = FDGNNModel(graph, **SMALL, global_context="g2", resist_head_type="circular_cnn").double()
        reference.global_encoder = model.global_encoder
        missing, extras = reference.load_state_dict(model.state_dict(), strict=False)
        self.assertFalse(missing)
        self.assertTrue(extras and all("film" in name for name in extras))
        film = [layer for layer in model.modules() if isinstance(layer, ZeroInitLinear)]
        self.assertEqual(len(film), 2 + 1 + 3)
        self.assertTrue(all(torch.count_nonzero(p) == 0 for layer in film for p in layer.parameters()))
        y = model(masks)
        torch.testing.assert_close(y, reference(masks), rtol=0, atol=0)
        (y - masks).square().mean().backward()
        for layer in [model.global_encoder, *film]:
            for p in layer.parameters():
                self.assertTrue(p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0)
        # Open all FiLM paths so a broken replay cannot pass by initial identity.
        for layer in film:
            nn.init.normal_(layer.weight, std=0.15)
            nn.init.normal_(layer.bias, std=0.03)
        with torch.no_grad():
            base, aux = model(masks, return_aux=True)
            donors = aux["g_m"].roll(1, 0)
            replay = model.render_with_shuffled_context(aux)
            with mock.patch.object(model.global_encoder, "forward", return_value=donors):
                expected = model.forward_from_spectrum(aux["A_full"])
            torch.testing.assert_close(replay, expected, rtol=0, atol=0)
            torch.testing.assert_close(model.render_with_shuffled_context(aux, aux["g_m"]), base, rtol=0, atol=0)
            self.assertGreater((replay - base).norm().item(), 1e-6)
            local = torch.cat([aux["h_inv"], aux["u_k"].real, aux["u_k"].imag], -1)
            stale = model._readout(model._modes_from_features(local, donors), aux["A_active"], donors)
            self.assertGreater((replay - stale).norm().item(), 1e-7)
            self.assertLess(metrics.shift_equivariance_error(model, masks)["max_spatial_rel_l2"], 1e-6)
            self.assertLess(metrics.global_phase_invariance_error(model, masks)["max_phase_rel_l2"], 1e-6)
            _, black = model(torch.zeros_like(masks), return_aux=True)
            self.assertEqual(black["u_k"].abs().max().item(), 0.0)
            for layer in model.layers:
                self.assertEqual(layer.film.out_features, 2 * layer.d_inv + layer.d_eq)
            # Context-dependent modulation must change with orientation at equal radii.
            k = model.k_norm
            basis = torch.cat([torch.ones_like(k[:, :1]), k, k.norm(dim=1, keepdim=True)], dim=1)
            difference = basis @ model.mode_film(donors - aux["g_m"]).reshape(len(masks), 4, -1)
            ix = (graph.coords_yx == torch.tensor([0, 1])).all(1)
            iy = (graph.coords_yx == torch.tensor([1, 0])).all(1)
            self.assertGreater((difference[:, ix] - difference[:, iy]).norm().item(), 0)
        inv = FDGNNModel(graph, **SMALL, use_equivariant_stream=False, global_context="g2_film")
        self.assertTrue(torch.isfinite(inv(masks.float())).all())

    def test_exact_discrete_partition(self):
        pilot = PupilFrequencyGraph(128, 16)
        self.assertEqual(metrics.difference_set_mask(pilot.coords_yx, pilot.grid_size).sum().item(), 3145)
        graph = PupilFrequencyGraph((13, 17), 2)
        band = metrics.difference_set_mask(graph.coords_yx, graph.grid_size)
        expected = torch.zeros_like(band)
        for y1, x1 in graph.coords_yx.tolist():
            for y2, x2 in graph.coords_yx.tolist():
                expected[(y1 - y2 + 6) % 13, (x1 - x2 + 8) % 17] = True
        self.assertTrue(torch.equal(band, expected))
        self.assertFalse(band[6 + 3, 8 + 2])  # Inside radius 2K but absent from K-K.
        y, x = torch.meshgrid(torch.arange(13).double() / 13, torch.arange(17).double() / 17, indexing="ij")
        image = 2 + 3 * (2 * math.pi * x).cos() + 4 * (2 * math.pi * (3 * y + 2 * x)).cos()
        result = metrics.spectral_mse_decomposition(image, torch.zeros_like(image), band)
        with self.assertRaisesRegex(ValueError, "real images"):
            metrics.spectral_mse_decomposition(image.cdouble(), image, band)
        with self.assertRaisesRegex(ValueError, "include DC"):
            metrics.spectral_mse_decomposition(image, image, torch.zeros_like(band))
        for bad in (graph.coords_yx.bool(), graph.coords_yx.cfloat()):
            with self.assertRaisesRegex(ValueError, "integer pupil"):
                metrics.difference_set_mask(bad, graph.grid_size)
        for key, want in dict(dc_mse=4, ac_mse=12.5, mse=16.5, in_band_mse=8.5, out_of_band_mse=8,
                              dc_mse_fraction=4 / 16.5).items():
            self.assertAlmostEqual(result[key], want, places=12)
        zero = metrics.spectral_mse_decomposition(image, image, band)
        self.assertIs(zero.pop("zero_total_mse"), True)
        self.assertTrue(all(v == 0 for v in zero.values()))
        err = result["parseval_error"]
        self.assertLess(err, 1e-12)
        print(f"Parseval max error={err:.9e} in={result['in_band_mse']:.6f} out={result['out_of_band_mse']:.6f}")
        graph = PupilFrequencyGraph(32, 6)
        pupil = metrics.difference_set_mask(graph.coords_yx, graph.grid_size)
        intensity = build_model("b0", graph).double()(make_masks().double())
        pure = metrics.spectral_mse_decomposition(intensity, torch.zeros_like(intensity), pupil)
        nonlinear = CircularResistHead().double()(intensity)
        cnn = metrics.spectral_mse_decomposition(nonlinear, torch.zeros_like(nonlinear), pupil)
        self.assertLess(pure["out_of_band_mse"], 1e-24)
        self.assertGreater(cnn["out_of_band_mse"], 1e-14)

    def test_cross_family_derangement_and_collapse(self):
        stems = ["A", "B", "C", "D", "E"]
        families = ["f1", "f2", "f1", "f2", "f3"]
        donors = metrics.cross_family_donors(stems, families)
        self.assertEqual(sorted(donors), list(range(5)))
        self.assertTrue(all(families[i] != families[j] for i, j in enumerate(donors)))
        reverse = metrics.cross_family_donors(stems[::-1], families[::-1])
        self.assertEqual([4 - j for j in reverse[::-1]], donors)
        for invalid in (["a"] * 5, ["a", "a", "a", "b", "c"], ["a", "", "b", "d", "f"]):
            with self.assertRaises(ValueError):
                metrics.cross_family_donors(stems, invalid)
        enc = ConstantG0Encoder(2)
        with torch.no_grad():
            enc.g_const.copy_(torch.tensor([3.0, 4.0]))
        gm = metrics.gm_collapse_metrics(enc(make_masks()))
        self.assertEqual(gm, {"gm_mean_l2_norm": 5.0, "gm_inter_mask_std_l2": 0.0, "gm_collapse_ratio": 0.0})
        varied = metrics.gm_collapse_metrics(torch.tensor([[3., 4.], [-3., 4.]]))
        self.assertAlmostEqual(varied["gm_collapse_ratio"], 0.6)

    @mock.patch.object(metadata, "_git", new=lambda *args: "")
    def test_synthetic_cli_checkpoint_history_and_full_split(self):
        observed_orders = []
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp)
            config = synthetic_data(base)
            common = ["--config", str(config), "--data-root", tmp, "--device", "cpu"]
            for name, head in (("c2_g2", "anchored_sigmoid"), ("c2_g0", "circular_cnn"),
                               ("c2_g2_film", "circular_cnn_film")):
                out = base / name
                args = train.build_argparser().parse_args(common + [
                    "--model", name, "--resist-head-type", head, "--smoke-test", "--output-dir", str(out),
                ])
                log = train.train_from_args(args)
                self.assertEqual(log, json.loads((out / f"{name}_train_metrics.json").read_text(encoding="utf-8")))
                self.assertEqual((log["cache_resized_in_ram"], log["effective_num_workers"]), (True, 0))
                self.assertEqual(log["resist_head_type"], head)
                observed_orders.append([row["epoch_order_sha256"] for row in log["history"]])
                self.assertEqual(log["metric_precision"], "fp64")
                paths = train.configured_manifests(config, log["effective_config"]["data"])
                inputs = metadata.input_hashes(config, paths)
                checked, _, hashes = metadata.audit_training(
                    out, name, inputs, train.load_config(config), log["effective_config"]["model"],
                    log["effective_config"], metadata.frozen_stems(paths, inputs))
                self.assertEqual(checked, log)
                self.assertEqual(hashes["epoch_evidence.jsonl"], log["epoch_evidence_sha256"])
                checkpoint = out / f"{name}_best.pt"
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                self.assertEqual(saved["model_cfg"]["resist_head_type"], head)
                self.assertEqual(saved["effective_config"], log["effective_config"])
                scalar = head == "anchored_sigmoid"
                for key, value in [("resist_head_lr_mult", 10.0 if scalar else 1.0),
                                   ("resist_head_weight_decay", 0.0 if scalar else 1e-4)]:
                    self.assertEqual(saved["provenance"][key], value)
                    self.assertEqual(log["effective_config"]["train"][key], value)
                for row in log["history"]:
                    self.assertAlmostEqual(row["resist_head_lr"], row["lr_used"] * log["resist_head_lr_mult"])
                    if scalar:
                        self.assertEqual(set(row["resist_head"]), {"scale", "bias", "zero_response"})
                        self.assertEqual(row["resist_head"]["zero_response"], 0.0)
                path = out / f"{name}_test_eval.json"
                cli = common + ["--checkpoint", str(checkpoint), "--split", "test", "--out-json", str(path)]
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    evaluate.evaluate_from_args(evaluate.build_argparser().parse_args(cli + ["--resist-head-type", "legacy_sigmoid"]))
                reports = []
                for batch in (1, 2, 4):
                    ev = evaluate.build_argparser().parse_args(cli + ["--batch-size", str(batch)])
                    result = evaluate.evaluate_from_args(ev)
                    self.assertEqual(result, json.loads(path.read_text(encoding="utf-8")))
                    self.assertEqual(result["resist_head_type"], head)
                    self.assertEqual(len(result["per_mask_metrics"]), 5)
                    self.assertEqual(result["cross_mask_gm_shuffle_diag"]["num_samples"], 5)
                    self.assertEqual(result["cache_mb"], 5 * 2 * 16 * 16 * 4 / 2**20)
                    self.assertGreater(result["total_wall_sec"], 0)
                    self.assertAlmostEqual(result["metrics"]["mse"],
                                           result["metrics"]["dc_mse"] + result["metrics"]["ac_mse"], places=14)
                    reports.append(result)
                for section in ("per_mask_metrics", "shifted_test_metrics", "gm_collapse_diag",
                                "cross_mask_gm_shuffle_diag"):
                    self.assertTrue(all(report[section] == result[section] for report in reports), section)
                self._check_donor_scores(base, name, saved, result)
                with self.assertRaisesRegex(ValueError, "cross-family permutation"):
                    evaluate.evaluate_from_args(evaluate.build_argparser().parse_args(cli + ["--max-samples", "1"]))
        self.assertTrue(all(order == observed_orders[0] for order in observed_orders))

    @torch.no_grad()
    def _check_donor_scores(self, base, name, saved, result):
        ds = MetalSetDataset(base / "test.csv", base, target_channel="resist", image_size=16)
        model = build_model(name, PupilFrequencyGraph(16, 3), saved["model_cfg"])
        model.load_state_dict(saved["model_state_dict"], strict=True)
        model.eval()
        diag = result["cross_mask_gm_shuffle_diag"]
        index = {r["stem"]: i for i, r in enumerate(ds.records)}
        scores = []
        for i, row in enumerate(result["per_mask_metrics"]):
            mask, target, stem = ds[i]
            self.assertEqual((row["stem"], row["family_id"]), (stem, ds.records[i]["family_id"]))
            j = index[diag["donor_by_stem"][stem]]
            self.assertNotEqual(row["family_id"], ds.records[j]["family_id"])
            donor = model.global_encoder(model.mask_spectrum(ds[j][0].unsqueeze(0)))
            with mock.patch.object(model.global_encoder, "forward", return_value=donor):
                prediction = model(mask.unsqueeze(0))[0]
            errors = (prediction.double() - target.double()).square().sum().item()
            energy = target.double().square().sum().item()
            scores.append(errors / (energy + 1e-12))
        self.assertAlmostEqual(diag["shuffled_nmse"], sum(scores) / len(scores), places=12)
        delta = diag["shuffled_nmse"] - result["metrics"]["nmse"]
        self.assertAlmostEqual(delta, diag["delta_nmse_on_shuffle"], places=12)
        self.assertAlmostEqual(delta / (result["metrics"]["nmse"] + 1e-12), diag["rel_nmse_degradation"], places=12)
        if name == "c2_g0":
            self.assertEqual((delta, diag["max_abs_diff"], result["gm_collapse_diag"]["gm_collapse_ratio"]), (0, 0, 0))
        else:
            self.assertGreater(abs(delta), 0)
            self.assertGreater(result["gm_collapse_diag"]["gm_collapse_ratio"], 0)

    @mock.patch.object(metadata, "_git", new=lambda *args: "")
    def test_frozen_legacy_and_new_cli_overrides(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            config = synthetic_data(Path(tmp))
            cfg = train.load_config(config)
            cfg["model"].pop("resist_head_type")
            cfg["model"]["resist_sigmoid_head"] = True
            config.write_text(json.dumps(cfg), encoding="utf-8")
            common = ["--config", str(config), "--data-root", tmp, "--device", "cpu", "--model", "b0",
                      "--smoke-test", "--epochs", "1", "--output-dir", tmp]
            legacy = train.train_from_args(train.build_argparser().parse_args(common))
            self.assertEqual((legacy["resist_head_type"], legacy["resist_head_lr_mult"],
                              legacy["resist_head_weight_decay"]), ("legacy_sigmoid", 1.0, 1e-4))
            self.assertGreater(legacy["history"][0]["resist_head"]["zero_response"], 0.2)
            # Same two scalar state keys must not silently change their semantics.
            with self.assertRaisesRegex(ValueError, "conflicts"):
                evaluate.evaluate_from_args(evaluate.build_argparser().parse_args(common[:8] + [
                    "--checkpoint", str(Path(tmp) / "b0_best.pt"), "--resist-head-type", "anchored_sigmoid",
                ]))
            custom = train.train_from_args(train.build_argparser().parse_args(common + [
                "--resist-head-type", "anchored_sigmoid", "--resist-head-lr-mult", "3.5",
                "--resist-head-weight-decay", "0.01", "--no-cache-resized-in-ram",
            ]))
            self.assertFalse(custom["cache_resized_in_ram"])
            self.assertEqual((custom["resist_head_lr_mult"], custom["resist_head_weight_decay"]), (3.5, 0.01))

    def test_plan_math_metadata_and_approval_gate(self):
        sha = "a" * 40
        self.assertEqual(metadata.frozen_text_hashes(PLAN.read_bytes())[1], exp0005.PLAN_SHA256)
        text = PLAN.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        _, front, body = text.split("---\n", 2)
        try:
            import yaml
        except ImportError:
            header = train._fallback_yaml_load(front)
            with self.assertRaisesRegex(RuntimeError, "PyYAML"):
                metadata.require_phase_c(PLAN, sha, experiment_id="EXP-0005")
        else:
            header = yaml.safe_load(front)
            self.assertEqual(len(yaml.compose(front).value), len(header))
            with mock.patch.object(metadata, "_git", side_effect=[sha, ""]):
                self.assertEqual(metadata.require_phase_c(PLAN, sha, experiment_id="EXP-0005"), exp0005.PLAN_SHA256)
        self.assertEqual((header["id"], header["type"], header["method_ids"], header["data_ids"]),
                         ("EXP-0005", "experiment-plan", ["METHOD-0003"], ["DATA-0001"]))
        self.assertEqual((header["created_by"], header["content_origin"]), ("ai", "ai-assisted"))
        self.assertEqual((header["lifecycle_status"], header["experiment_state"]), ("active", "preregistered"))
        self.assertEqual((header["review_status"], header["approval_status"]), ("approved", "approved"))
        self.assertEqual((header["reviewed_by"], header["approved_by"]), ("project-lead", "project-lead"))
        self.assertEqual((str(header["updated_at"]), str(header["plan_frozen_at"])), ("2026-12-18", "2026-12-18"))
        reference = ("Project lead explicit chat approval on 2026-12-18 covering METHOD-0003 method-local ablation, "
                     "DATA-0001 pilot reuse, and 7-run L4 execution")
        self.assertEqual(header["approval_ref"], reference)
        signoff = body.split("## 8.", 1)[1]
        self.assertEqual(re.findall(r"(?m)^- \[(.)\]", signoff), ["x"] * 3)
        self.assertEqual(re.findall(r"(?m)^\| [^|]+ \| (.+) \|$", signoff)[1:],
                         ["project-lead，2026-12-18", "project-lead", reference, "2026-12-18"])
        self.assertNotIn("[[", body)
        self.assertNotRegex(body, r"(?i)wiki[/\\]")
        self.assertFalse(re.search(r"\\[()[\]]", body))
        display = False
        for line in body.splitlines():
            if line.strip() == "$$":
                display = not display
                continue
            self.assertNotIn("$$", line)
            self.assertEqual(line.count("$") % 2, 0)
            for literal in re.findall(r"\x60([^\x60]*)\x60", line):
                self.assertNotRegex(literal, r"[$=]|\\(?:frac|sigma|times|Delta)")
                if literal.startswith(("00_", "06_Experiments/EXP-0004/manifests/")):
                    continue  # Checked separately by test_frozen_plan_references.
                if literal.startswith(("src/", "tests/", "configs/", "notebooks/", "scripts/", "02_", "05_", "06_")):
                    self.assertTrue((ROOT / literal).exists(), literal)
        self.assertFalse(display)
        rows = [[x.strip(" \x60$") for x in line.strip("|").split("|")]
                for line in body.splitlines() if re.match(r"^\| \d{3} \|", line)]
        expected = [[f"{i:03d}", spec.variant, "litho" if i <= 3 else "resist", spec.model, spec.head, str(n)]
                    for i, (spec, n) in enumerate(zip(exp0005.MATRIX, COUNTS), 1)]
        self.assertEqual([r[:6] for r in rows], expected)
        self.assertEqual({p.relative_to(ROOT).as_posix() for p in (ROOT / "configs").glob("exp0005_*.yaml")},
                         {s.config for s in exp0005.MATRIX})
        for digest in [*exp0005.CONFIG_SHA256.values(), *exp0005.MANIFEST_SHA256.values(), exp0005.PAYLOAD_SHA256]:
            self.assertIn(digest, body)
        fake = mock.Mock()
        signed = dict(header, experiment_state="preregistered", approval_status="approved",
                      approved_by="project-lead", approval_ref="synthetic fixture", plan_frozen_at="2026-12-18",
                      review_status="approved", reviewed_by="project-lead", lifecycle_status="active")
        def check(fields):
            fake.read_bytes.return_value = ("---\n" + json.dumps(fields, default=str) + "\n---\n").encode()
            return metadata.require_phase_c(fake, sha, experiment_id="EXP-0005")
        with mock.patch.dict(sys.modules, {"yaml": SimpleNamespace(safe_load=json.loads)}), \
                mock.patch.object(metadata, "_git", side_effect=[sha, ""]):
            self.assertRegex(check(signed), "^[a-f0-9]{64}$")
            for key, bad in [("id", "EXP-0004"), ("approval_status", "pending"), ("experiment_state", "draft"),
                             ("approved_by", None), ("review_status", "unreviewed"), ("approval_ref", ""),
                              ("lifecycle_status", "draft"), ("plan_frozen_at", None),
                              ("plan_frozen_at", "2026-02-31"), ("reviewed_by", "  "),
                              ("approval_ref", True), ("data_ids", []), ("method_ids", [])]:
                with self.assertRaises(RuntimeError):
                    check({**signed, key: bad})

    @frozen_integration
    def test_frozen_plan_references(self):
        for literal in re.findall(r"`([^`]*)`", PLAN.read_text(encoding="utf-8")):
            if literal.startswith(("00_", "06_Experiments/EXP-0004/manifests/")):
                self.assertTrue((ROOT / literal).exists(), literal)

    @mock.patch.object(train, "configured_manifests", new=lambda *a: {})
    @mock.patch.object(evaluate, "configured_manifests", new=lambda *a: {})
    @mock.patch.object(train, "run_metadata", new=lambda *a, **kw: {"git_sha": "a" * 40})
    @mock.patch.object(evaluate, "run_metadata", new=lambda *a, **kw: {"git_sha": "a" * 40})
    def test_draft_plan_blocks_both_clis_before_data_access(self):
        # Substitute only the Plan bytes. Exercise the same validator even after the live Plan is frozen.
        draft = (b"---\nid: EXP-0005\ntype: experiment-plan\nlifecycle_status: draft\nexperiment_state: draft\n"
                 b"approval_status: awaiting-project-lead-approval\napproved_by:\napproval_ref:\nplan_frozen_at:\n---\n")
        read_bytes = Path.read_bytes

        def read_with_draft(path):
            return draft if path == PLAN else read_bytes(path)

        common = ["--config", str(ROOT / exp0005.MATRIX[0].config), "--model", "c2_g0",
                  "--data-root", "no-real-input", "--device", "cpu"]
        with mock.patch.object(Path, "read_bytes", read_with_draft), \
                mock.patch.dict(sys.modules, {"yaml": SimpleNamespace(safe_load=train._fallback_yaml_load)}), \
                mock.patch.object(train, "MetalSetDataset", side_effect=AssertionError("Draft training")), \
                mock.patch.object(evaluate, "MetalSetDataset", side_effect=AssertionError("Draft evaluation")):
            with self.assertRaisesRegex(RuntimeError, "Phase C requires an approved"):
                metadata.require_phase_c(PLAN, "a" * 40, experiment_id="EXP-0005")
            for extra in ([], ["--smoke-test"]):
                with self.assertRaisesRegex(RuntimeError, "Phase C requires an approved"):
                    train.train_from_args(train.build_argparser().parse_args(common + extra))
            ev = evaluate.build_argparser().parse_args(common + ["--checkpoint", "no-checkpoint"])
            with self.assertRaisesRegex(RuntimeError, "Phase C requires an approved"):
                evaluate.evaluate_from_args(ev)

    @frozen_integration
    def test_dispatch_binds_both_clis_to_matrix(self):
        pilot = pilot_metadata()
        with mock.patch.object(exp0005, "require_phase_c", return_value=exp0005.PLAN_SHA256) as approval:
            digests = set()
            for spec in exp0005.MATRIX:
                case = exp0005.case_identity(ROOT, spec, "a" * 40, exp0005.PLAN_SHA256, pilot)
                digests.add(case.context["effective_config_sha256"])
                path = ROOT / spec.config
                manifests = train.configured_manifests(path, case.config["data"])
                context = {metadata.EXP0005_COLAB_CONTEXT: json.dumps(case.context)}
                with mock.patch.dict(os.environ, context), mock.patch.object(metadata, "_git", side_effect=["", "a" * 40]):
                    os.environ.pop(metadata.COLAB_CONTEXT, None)
                    provenance = metadata.run_metadata(path, manifests, torch.device("cpu"))
                self.assertEqual(exp0005.require_dispatch(path, provenance), case)
                with self.assertRaises(ValueError):
                    exp0005.require_dispatch(path, {**case.provenance, "effective_config_sha256": "0" * 64})
                with self.assertRaises(RuntimeError):
                    exp0005.require_dispatch(path, {**case.provenance, "variant": "unlisted"})
            self.assertEqual(len(digests), 7)
            with self.assertRaises(RuntimeError):
                exp0005.require_dispatch(ROOT / exp0005.MATRIX[0].config, case.provenance)
            approval.return_value = "c" * 64
            with self.assertRaisesRegex(ValueError, "Plan SHA-256"):
                exp0005.require_dispatch(path, {**case.provenance, "plan_sha256": approval.return_value})

    def test_notebook_settings_and_checkout(self):
        """Exercise Colab setup without network, a GPU, a mounted Drive or Git writes."""
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cells = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
        shell, drive = mock.Mock(), mock.Mock()
        modules = {"google.colab": SimpleNamespace(drive=drive),
                   "IPython.display": SimpleNamespace(Markdown=str, display=mock.Mock())}
        ns = {}
        with mock.patch.dict(sys.modules, modules), redirect_stdout(io.StringIO()), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "get_device_name", return_value="NVIDIA T4") as gpu:
            with self.assertRaisesRegex(RuntimeError, "L4"):
                exec(cells["exp0005-settings"], ns)
            gpu.return_value = "NVIDIA L4"
            exec(cells["exp0005-settings"], ns)
        self.assertIs(ns["EXP0005_PLAN_APPROVED"], True)
        self.assertIs(ns["CACHE_RESIZED_IN_RAM"], True)
        self.assertEqual(ns["REPO_URL"], "https://github.com/Liang-23/lithography---research.git")
        self.assertEqual(ns["BRANCH"], "feat/fd-gnn-alt1-alt4-g2-exp0004")
        self.assertEqual(ns["PILOT_WORK_DIR"], Path("/content"))
        self.assertEqual(ns["OUT_ROOT"], Path("/content/drive/MyDrive/litho_exp0005/outputs"))
        self.assertEqual(ns["PILOT_TAR"], Path("/content/drive/MyDrive/litho_exp0004/metalset_pilot_1400.tar"))
        ns.update(REPO_DIR=ROOT, subprocess=shell)
        sha = "c" * 40
        responses = [ns["BRANCH"], ns["REPO_URL"], "", "", sha, sha]
        with mock.patch.object(os, "chdir"), mock.patch.dict(os.environ), \
                mock.patch.object(sys, "path", sys.path.copy()), mock.patch.object(sys, "dont_write_bytecode", True), \
                mock.patch.object(metadata, "colab_git_dirty", return_value=False), redirect_stdout(io.StringIO()):
            shell.check_output.side_effect = [" M source.py"]
            with self.assertRaisesRegex(RuntimeError, "clean checkout"):
                exec(cells["exp0005-checkout"], ns)
            shell.run.assert_not_called()
            shell.check_output.side_effect = ["", *responses]
            exec(cells["exp0005-checkout"], ns)
            self.assertEqual((ns["GIT_SHA"], ns["LOADED_SHA"]), (sha, sha))
            self.assertIs(ns["exp0005"], exp0005)
            self.assertIs(ns["require_phase_c"], metadata.require_phase_c)
            shell.run.assert_called_once_with([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                                              check=True)
            shell.check_output.side_effect = ["", *responses[:-2], "d" * 40, "d" * 40]
            with self.assertRaisesRegex(RuntimeError, "Restart"):
                exec(cells["exp0005-checkout"], ns)
        drive.mount.assert_not_called()

    def test_synthetic_completion_and_disk_replay(self):
        """Run all artifact checks on a full-sized synthetic history, without the frozen checkout."""
        from tests.test_fd_gnn_physics import _fixture_training, _fixture_evaluation

        spec = exp0005.MATRIX[0]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                mock.patch.object(exp0005, "_verified_inputs", side_effect=self._synthetic_inputs):
            folder = Path(tmp) / spec.variant
            folder.mkdir()
            cfg = train.load_config(ROOT / spec.config)
            manifests = {}
            for split, n in (("train", 1000), ("val", 200), ("test", 200)):
                path = manifests[split] = folder / (split + ".csv")
                cfg["data"][split + "_manifest"] = str(path)
                path.write_text("stem,family_id\n" + "".join(
                    f"{split}{i},{split}-family{i}\n" for i in range(n)), encoding="utf-8")
            config = folder / "synthetic.json"
            config.write_text(json.dumps(cfg), encoding="utf-8")
            model_cfg = resolve_model_config(spec.model, cfg["model"], resist_head_type=spec.head)
            effective = train.effective_training_config(cfg, model_cfg, model_name=spec.model)
            context = dict(experiment_id="EXP-0005", stage=spec.stage, variant=spec.variant, seed=42,
                           plan_sha256="b"*64, payload_sha256="c"*64,
                           effective_config_sha256=metadata.effective_config_hash(effective))
            provenance = dict(context, git_sha="a"*40, git_dirty=False, **metadata.input_hashes(config, manifests),
                              rng_protocol="exp0004-v2", resist_head_type=spec.head)
            keys = tuple((r["stem"], r["family_id"]) for r in metadata.read_manifest(manifests["test"])[0])
            case = exp0005.Case(context, provenance, cfg, model_cfg, spec.model, len(keys), "fixture-1", keys)
            model = build_model(spec.model, PupilFrequencyGraph(128, 16), model_cfg)
            env = dict(torch_version="fixture", python_version="fixture", gpu_name="fixture L4", cuda_version="fixture")
            common = dict(provenance, **env, model=spec.model, image_size=128, k_cut=16, target_channel="litho",
                          num_parameters=count_parameters(model), resist_sigmoid_head=False,
                          direct_cnn_activation=None, evaluation_precision="fp32", cache_resized_in_ram=True)
            ledger = folder / "events.jsonl"
            event = dict(run_id=case.run_id, identity=provenance)
            running = json.dumps(dict(event, state="running", environment=env)) + "\n"
            ledger.write_bytes(running.encode())
            _fixture_training(folder, model, cfg, model_cfg, dict(provenance, **env), dict(common, amp_enabled=True),
                              metadata.frozen_stems(manifests, provenance), True)
            checkpoint = folder / f"{spec.model}_best.pt"
            report = self._synthetic_report(case, checkpoint)
            report.update(common, amp_enabled=False, cache_build_sec=0., cache_mb=25., total_wall_sec=1.)
            report["metrics"].update(peak_vram_mb=12., latency_ms_per_img=1.,
                                     latency_ms_per_img_by_batch={"1": 1., "16": 0.25})
            path = folder / f"{spec.model}_test_eval.json"
            _fixture_evaluation(path, report, provenance)
            first = exp0005.validate_report(path, case)
            self.assertEqual(first["audit_status"], "pending_completion")
            self.assertEqual(len(first["sha256"]), 8)
            self.assertNotIn("events.jsonl", first["sha256"])
            with self.assertRaisesRegex(audit.EvidenceError, "completion"):
                exp0005.validate_report(path, case, require_completed=True)
            completed = json.dumps(dict(event, state="completed", sha256=first["sha256"])) + "\n"
            ledger.write_bytes((running + completed).encode())
            record = exp0005.validate_report(path, case, require_completed=True)
            self.assertEqual(record["audit_status"], "verified_v2")
            self.assertEqual(record["sha256"], first["sha256"])
            exp0005._recheck_record(record, case)
            for name in ("diagnostics.json", "epoch_evidence.jsonl", "artifact_index.json", checkpoint.name):
                item = folder / name
                data = item.read_bytes()
                item.write_bytes(data + b" ")
                with self.subTest(artifact=name), self.assertRaises(audit.EvidenceError):
                    exp0005._recheck_record(record, case)
                item.write_bytes(data)
            for bad in (completed.replace(case.run_id, "wrong"), completed.replace(first["sha256"][path.name], "0"*64)):
                ledger.write_bytes((running + bad).encode())
                with self.assertRaisesRegex(audit.EvidenceError, "completion"):
                    exp0005.validate_report(path, case)

    @frozen_integration
    def test_notebook_gates_and_replay(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual((nb["nbformat"], nb["nbformat_minor"], nb["metadata"]["colab"]["gpuType"]), (4, 5, "L4"))
        self.assertEqual(len({c["id"] for c in nb["cells"]}), len(nb["cells"]))
        cells = {}
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
            source = "".join(cell["source"])
            compile(source, cell["id"], "exec")
            cells[cell["id"].split("-", 1)[1]] = source
        for token in ("EXP0005_PLAN_APPROVED = True", "CACHE_RESIZED_IN_RAM = True", "MyDrive/litho_exp0005/outputs/"):
            self.assertIn(token, cells["settings"])
        self.assertEqual(list(cells), ["settings", "checkout", "gate0", "approval", "pilot", "execution", "summary"])
        fake = mock.Mock()
        fake.run.return_value.returncode = 1
        sha = "a" * 40
        pilot = pilot_metadata()
        drive = mock.Mock()
        gpu = SimpleNamespace(get_device_name=lambda index: "fixture L4",
                              get_device_properties=lambda index: SimpleNamespace(total_memory=22 * 2**30))
        ns = dict(os=os, sys=sys, json=json, subprocess=fake, exp0005=exp0005, REPO_DIR=ROOT,
                  Path=Path, GIT_SHA=sha, BRANCH="fixture", drive=drive,
                  PILOT_TAR=Path("no-archive"), extract_pilot=mock.Mock(return_value=pilot), colab_git_dirty=lambda: False,
                  torch=SimpleNamespace(__version__="fixture", version=SimpleNamespace(cuda="fixture"), cuda=gpu),
                  platform=SimpleNamespace(python_version=lambda: "fixture"),
                  time=time, datetime=datetime, timezone=timezone,
                  EXP0005_COLAB_CONTEXT=metadata.EXP0005_COLAB_CONTEXT, EXP0005_PLAN_APPROVED=True,
                  CACHE_RESIZED_IN_RAM=True, verify_local_pilot=lambda path: pilot,
                  require_phase_c=mock.Mock(return_value=exp0005.PLAN_SHA256), display=mock.Mock(), Markdown=str)
        with self.assertRaisesRegex(RuntimeError, "Gate 0"):
            exec(cells["gate0"], ns)
        self.assertFalse(ns["GATE0_PASSED"])
        with self.assertRaisesRegex(RuntimeError, "Gate 0"):
            exec(cells["approval"], ns)
        ns["require_phase_c"].assert_not_called()
        fake.run.return_value.returncode = 0
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                mock.patch.object(exp0005, "_verified_inputs", side_effect=self._synthetic_inputs):
            ns["PILOT_WORK_DIR"] = ns["OUT_ROOT"] = Path(tmp)
            exec(cells["gate0"], ns)
            self.assertEqual([c.args[0][-1] for c in fake.run.call_args_list[-2:]],
                             ["tests/test_fd_gnn_physics.py", "tests/test_exp0005_modules.py"])
            self.assertNotIn("METALSET_ROOT", fake.run.call_args.kwargs["env"])
            ns["EXP0005_PLAN_APPROVED"] = False
            with self.assertRaisesRegex(RuntimeError, "EXP0005_PLAN_APPROVED"):
                exec(cells["approval"], ns)
            with self.assertRaisesRegex(RuntimeError, "EXP0005_PLAN_APPROVED"):
                exec(cells["pilot"], ns)
            drive.mount.assert_not_called()
            ns["extract_pilot"].assert_not_called()
            ns["EXP0005_PLAN_APPROVED"] = True
            ns["require_phase_c"].side_effect = RuntimeError("draft")
            with self.assertRaisesRegex(RuntimeError, "draft"):
                exec(cells["approval"], ns)
            self.assertFalse(list(Path(tmp).iterdir()))
            ns["require_phase_c"].side_effect = None
            ns["require_phase_c"].return_value = "c" * 64
            with self.assertRaisesRegex(ValueError, "Plan SHA-256"):
                exec(cells["pilot"], ns)
            drive.mount.assert_not_called()
            ns["require_phase_c"].return_value = exp0005.PLAN_SHA256
            exec(cells["approval"], ns)
            ns["require_phase_c"].assert_called_with(PLAN, sha, experiment_id="EXP-0005")
            ns["extract_pilot"].return_value = {**pilot, "payload_sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "pilot payload"):
                exec(cells["pilot"], ns)
            self.assertIsNone(ns["env_meta"])
            with self.assertRaisesRegex(ValueError, "Verify the pilot"):
                exec(cells["execution"], ns)
            ns["pilot_workspace"].cleanup()
            ns["extract_pilot"].reset_mock()
            ns["extract_pilot"].return_value = pilot
            drive.mount.reset_mock()
            exec(cells["pilot"], ns)
            self.addCleanup(ns["pilot_workspace"].cleanup)
            drive.mount.assert_called_once_with("/content/drive")
            ns["extract_pilot"].assert_called_once_with(ns["PILOT_TAR"], ns["DATA_ROOT"])
            # A failed subprocess must leave a ledger and must never be retried in place.
            ns["OUT_ROOT"] = Path(tmp) / "failure"
            fake.run.reset_mock()
            fake.run.side_effect = RuntimeError("synthetic interruption")
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                exec(cells["execution"], ns)
            ledger = ns["OUT_ROOT"] / exp0005.MATRIX[0].variant / "events.jsonl"
            initial = ledger.read_bytes()
            self.assertEqual([json.loads(line)["state"] for line in initial.splitlines()], ["running", "failed"])
            with self.assertRaisesRegex(ValueError, "preserved"):
                exec(cells["execution"], ns)
            self.assertEqual(ledger.read_bytes(), initial)
            self.assertFalse(ns["MATRIX_COMPLETE"])
            fake.run.assert_called_once()
            ns["OUT_ROOT"] = Path(tmp)
            fake.run.reset_mock()
            fake.run.side_effect = self._simulate_colab
            exec(cells["execution"], ns)
            self.assertEqual(fake.run.call_count, 14)
            exec(cells["summary"], ns)
            output = Path(tmp) / "exp0005_colab_summary.json"
            first = output.read_bytes()
            doc = json.loads(first)
            self.assertEqual(len(doc["runs"]), 7)
            self.assertEqual(len(doc["comparison"]["paired"]), 6)
            self.assertTrue(doc["comparison"]["checks"]["validity"])
            self.assertGreater(doc["case_wall_sec"], 0)
            self.assertEqual(doc["comparison"]["rows"][0]["B16 ms/img"], 0.25)
            control = doc["runs"][0]["result"]["cross_mask_gm_shuffle_diag"]
            control["max_abs_diff"] = 0.01
            with self.assertRaises(audit.EvidenceError):
                exp0005.comparison(doc["runs"])
            control["max_abs_diff"] = 0
            self.assertEqual(ns["display"].call_count, 2)
            self.assertIn("ShiftErr", ns["display"].call_args_list[0].args[0])
            exec(cells["execution"], ns)
            exec(cells["summary"], ns)
            self.assertEqual(first, output.read_bytes())
            self.assertEqual(fake.run.call_count, 14)
            with self.assertRaises(ValueError):
                exp0005.comparison(doc["runs"][1:])
            ns["require_phase_c"].return_value = "c" * 64
            with self.assertRaises(ValueError):
                exec(cells["execution"], ns)
            self.assertFalse(ns["MATRIX_COMPLETE"])
            with self.assertRaises(RuntimeError):
                exec(cells["summary"], ns)
            ns["require_phase_c"].return_value = exp0005.PLAN_SHA256
            ns["verify_local_pilot"] = lambda path: {**pilot, "payload_sha256": "0" * 64}
            with self.assertRaises(ValueError):
                exec(cells["execution"], ns)
            ns["verify_local_pilot"] = lambda path: pilot
            report = ns["report_path"](exp0005.MATRIX[0])
            old = json.loads(report.read_text(encoding="utf-8"))
            for bad in ({"resist_head_type": "legacy_sigmoid"}, {"per_mask_metrics": old["per_mask_metrics"][1:]},
                         {"metrics": {**old["metrics"], "out_of_band_mse": 0.9}}, {"seed": 1},
                         {"metrics": {**old["metrics"], "nmse_median": 0.8}},
                         {"metrics": {**old["metrics"], "latency_ms_per_img_by_batch": {"1": 1}}},
                         {"gpu_name": "wrong GPU"}):
                report.write_text(json.dumps({**old, **bad}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    exec(cells["execution"], ns)
            report.write_text(json.dumps(old), encoding="utf-8")
            ckpt = report.with_name("c2_g0_best.pt")
            ckpt.write_bytes(ckpt.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                exec(cells["execution"], ns)
            self.assertEqual(fake.run.call_count, 14)
            self.assertEqual(first, output.read_bytes())

    def _simulate_colab(self, argv, *, check, env):
        """Emit temporary fixture artifacts for the actual identity/summary validators."""
        self.assertTrue(check)
        module = {"fd_gnn.train": train, "fd_gnn.evaluate": evaluate}[argv[3]]
        args = module.build_argparser().parse_args(argv[4:])
        context = json.loads(env[metadata.EXP0005_COLAB_CONTEXT])
        spec = next(s for s in exp0005.MATRIX if s.variant == context["variant"])
        case = exp0005.case_identity(ROOT, spec, "a" * 40, exp0005.PLAN_SHA256, pilot_metadata())
        self.assertEqual(context, case.context)
        self.assertEqual((args.model, args.resist_head_type, args.device), (spec.model, spec.head, "cuda"))
        self.assertEqual(Path(args.config), ROOT / spec.config)
        actual_cfg = resolve_model_config(args.model, case.config["model"], resist_head_type=args.resist_head_type,
                                          resist_sigmoid_head=args.resist_sigmoid_head)
        self.assertEqual(actual_cfg, case.model_cfg)
        model = build_model(spec.model, PupilFrequencyGraph(128, 16), case.model_cfg)
        common = {**case.provenance, "model": args.model, "target_channel": case.config["data"]["target_channel"],
                  "image_size": 128, "k_cut": 16, "num_parameters": count_parameters(model),
                  "resist_sigmoid_head": False, "direct_cnn_activation": None, "cache_resized_in_ram": True,
                  "evaluation_precision": "fp32", "amp_enabled": args.amp, "python_version": "fixture",
                  "torch_version": "fixture", "cuda_version": "fixture", "gpu_name": "fixture L4"}
        if module is train:
            self.assertTrue(args.cache_resized_in_ram and args.amp and args.no_early_stop)
            from tests.test_fd_gnn_physics import _fixture_training
            manifests = train.configured_manifests(Path(args.config), case.config["data"])
            provenance = {**case.provenance, **{k: common[k] for k in metadata.ENVIRONMENT}}
            _fixture_training(Path(args.output_dir), model, case.config, case.model_cfg, provenance, common,
                              metadata.frozen_stems(manifests, case.provenance), True)
            return
        self.assertTrue(args.w3_sparse_diagnostic and args.cross_family_shuffle and not args.amp)
        report = self._synthetic_report(case, args.checkpoint)
        report.update(common, cache_build_sec=0.01, cache_mb=25.0, total_wall_sec=1.0)
        report["metrics"].update(peak_vram_mb=12, latency_ms_per_img=1,
                                 latency_ms_per_img_by_batch={"1": 1, "16": 0.25})
        from tests.test_fd_gnn_physics import _fixture_evaluation
        _fixture_evaluation(Path(args.out_json), report, case.provenance)


    @staticmethod
    def _synthetic_inputs(result, case):
        # Identical pixels let this replay fixture exercise all frozen identities cheaply.
        mask, target = torch.ones(128, 128), torch.full((128, 128), .5)
        return tuple(evaluate._input(mask, target, s, f, "test", case.config["data"]["target_channel"])
                     for s, f in case.test_keys)

    def _synthetic_report(self, case, checkpoint):
        class Repeated(list):
            cache_bytes = 0
            cache_build_sec = 0.

        samples = Repeated((torch.ones(128, 128), torch.full((128, 128), .5), s) for s, _ in case.test_keys[:2])
        samples.records = [dict(stem=s, family_id=f) for s, f in case.test_keys[:2]]
        cfg = dict(case.config, experiment_id="synthetic", model=case.model_cfg, train={"num_workers": 0})
        cli = ["--config", "synthetic", "--data-root", "synthetic", "--device", "cpu", "--checkpoint", str(checkpoint),
               "--w3-sparse-diagnostic", "--cross-family-shuffle"]
        with mock.patch.object(evaluate, "load_config", return_value=cfg), \
                mock.patch.object(evaluate, "configured_manifests", return_value={"test": "synthetic"}), \
                mock.patch.object(evaluate, "run_metadata", return_value={}), \
                mock.patch.object(evaluate, "MetalSetDataset", return_value=samples):
            report = evaluate.evaluate_from_args(evaluate.build_argparser().parse_args(cli))
        # Only the per-mask observations are used to build this separate mock runner report.
        self.assertEqual(report.pop("audit_status"), "legacy_unverified")
        stems, families = zip(*case.test_keys)
        donors = metrics.cross_family_donors(stems, families)
        rows = [dict(report["per_mask_metrics"][0], stem=s, family_id=f, donor_stem=stems[j])
                for (s, f), j in zip(case.test_keys, donors)]
        spec = audit.AuditSpec("EXP-0005", "test", cfg["data"]["target_channel"], case.test_keys,
                               (128, 128), True, True, case.model == "c2_g0", self._synthetic_inputs(None, case), 16, True)
        scores = audit.canonical_scores(rows, spec)
        report.update(experiment_id="EXP-0005", per_mask_metrics=rows, num_samples=len(rows),
                      shifted_test_metrics=scores["shifted_test_metrics"], **audit.input_digests(rows))
        report["metrics"].update(scores["metrics"])
        report["cross_mask_gm_shuffle_diag"], report["gm_collapse_diag"] = audit.shuffle_summary(rows, spec)
        for key in ("graph_diagnostics", "shift_equivariance_diag", "global_phase_invariance_diag", "w3_sparse_diagnostic"):
            report[key].update(num_samples=len(rows), worst_stem=min(stems))
        return report


if __name__ == "__main__":
    unittest.main(verbosity=2)
