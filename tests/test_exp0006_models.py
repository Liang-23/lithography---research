"""Synthetic EXP-0006 model gates. No manifests, checkpoints or data files are written."""

from __future__ import annotations

import hashlib
import itertools
import math
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

import torch
from torch import nn

from fd_gnn import evaluate, exp0005, layers, train
from fd_gnn.fft_ops import mask_to_spectrum
from fd_gnn.graph_builder import PupilFrequencyGraph, build_hex_triples
from fd_gnn.models import (
    CircularResistHead, FDGNNModel, PixelRMSNorm, build_model, count_parameters,
    hex_closure_features, resolve_exp0006_model_config, resolve_model_config,
)
from fd_gnn.run_metadata import effective_config_hash

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 456)
SHIFTS = ((0, 0), (1, 0), (0, 1), (3, -5), (-7, 4), (11, 9), (5, -7))
SMALL = dict(rank=4, d_inv=12, d_eq=4, d_q=4, d_g=16)
R2 = dict(resist_head_type="circular_cnn_film", film_scope="all")
D2 = dict(film_scope="graph_mode", context_norm="layernorm", film_gamma_bound=0.5)
MATRIX = {
    "r1": ("c2_g2_film", R2, 444961),
    "r2": ("c2_g0", R2, 371705),
    "r3": ("c2_g0", dict(R2, film_scope="readout_only"), 303065),
    "r4": ("c2_g0", dict(R2, film_scope="graph_mode"), 362345),
    "r5": ("c2_g0", dict(R2, resist_norm_type="pixel_rmsnorm"), 371705),
    "r6": ("c2_g0", dict(R2, resist_norm_type="none"), 371513),
    "s1_s1": ("c2_g0", dict(R2, hex_closure_mode="triples_22"), 416761),
    "s1_s2": ("c2_g0", dict(R2, complex_transport_mode="smooth_gauge"), 371705),
    "d1": ("c2_g2_film", dict(film_scope="graph_mode"), 419616),
    "d2": ("c2_g2_film", D2, 419616),
}


def variant(key, graph, seed=42, **extra):
    name, cfg, _ = MATRIX[key]
    torch.manual_seed(seed)
    return build_model(name, graph, dict(experiment_id="EXP-0006", model=dict(cfg, **extra)))


def relative(x, y):
    dtype = torch.complex128 if x.is_complex() else torch.float64
    x, y = x.to(dtype).flatten(1), y.to(dtype).flatten(1)
    d, n = (x - y).norm(dim=1), y.norm(dim=1)
    if not torch.isfinite(torch.stack((d, n))).all():
        raise AssertionError("Non-finite norm")
    return float((d / n.clamp_min(1e-12)).max())


def nonzero_film(model):
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, layers.ZeroInitLinear) and module.bias is not None:
                module.bias.uniform_(-.2, .2)
                module.weight.uniform_(-.1, .1)


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(cls.threads, 2))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)


class ModelTests(Gate):
    @torch.no_grad()
    def test_legacy_state_dict_and_outputs(self):
        # Pre-surgery key and effective-config SHA-256 prefixes, plus CPU FP32 output sums.
        golden = (
            (277720, "8400924d163ee3e4", "64e0ed33182ab16a", 9.651928594219498),
            (347544, "6e4993b42e5cda9e", "e8961ac074929f10", 5.778063742967788),
            (419616, "a8e397a97f91bd47", "dfa12e5f2c46cbe7", 8.287892465479672),
            (347546, "f29e683b447963e6", "3ac08a74fd0b4914", .21950078195004608),
            (363529, "17cefccc8943382e", "c21ae15a05e8a122", 33.60949211195111),
            (293705, "fde269a69acaf533", "35f81b57f3fa2d54", 43.022531513124704),
            (444961, "293d136d70f4b126", "0037c6f3d19b5b5e", 41.77645779028535),
        )
        graph = PupilFrequencyGraph(32, 6)
        x = torch.rand(2, 32, 32, generator=torch.Generator().manual_seed(456))
        self.assertEqual(len(exp0005.MATRIX), len(golden))
        for spec, (count, keys, digest, total) in zip(exp0005.MATRIX, golden):
            cfg = train.load_config(ROOT / spec.config)
            args = resolve_model_config(spec.model, cfg["model"], resist_head_type=spec.head)
            effective = train.effective_training_config(cfg, args, model_name=spec.model)
            self.assertEqual(effective_config_hash(effective)[:16], digest)
            torch.manual_seed(42)
            model = build_model(spec.model, graph, args)
            self.assertEqual(count_parameters(model), count)
            self.assertEqual(hashlib.sha256("|".join(model.state_dict()).encode()).hexdigest()[:16], keys)
            y = model(x)
            self.assertAlmostEqual(float(y.double().sum()), total, delta=total * 2e-6)
            torch.manual_seed(42)
            other = build_model(spec.model, graph, args)
            self.assertTrue(torch.equal(other(x), y))
            other.load_state_dict(model.state_dict(), strict=True)
            self.assertTrue(torch.equal(other(x), y))
        for name in ("c2_l0", "c2_g1", "c2_g2", "b2", "b0"):
            self.assertEqual(resolve_model_config(name, {}), {})
            torch.manual_seed(42)
            old = build_model(name, graph)
            torch.manual_seed(42)
            new = build_model(name, graph, {"film_scope": "none"} if name.startswith("c2") else {})
            self.assertTrue(torch.equal(old(x), new(x)))
            new.load_state_dict(old.state_dict(), strict=True)

    def test_parameter_counts(self):
        graph = PupilFrequencyGraph()
        for key, (_, _, count) in MATRIX.items():
            model = variant(key, graph)
            self.assertEqual(count_parameters(model), count, key)
            self.assertEqual(model.mode_head[0].normalized_shape, (160,))
        for name, cfg, count in (("c2_g0", {}, 277720), ("b0", {}, 19128),
                                 ("b0", {"resist_head_type": "circular_cnn"}, 35113),
                                 ("direct_cnn", {}, 362321)):
            self.assertEqual(count_parameters(build_model(name, graph, cfg)), count)

    def test_film_scope_matrix(self):
        graph = PupilFrequencyGraph(16, 3)
        for flags in itertools.product((True, False), repeat=3):
            model = FDGNNModel(graph, global_context="g0", resist_head_type="circular_cnn", **SMALL,
                               graph_film=flags[0], mode_film=flags[1], readout_film=flags[2])
            self.assertEqual((all(m.film is not None for m in model.layers),
                              model.mode_film is not None, model.resist_head.use_film), flags)
            self.assertTrue(torch.isfinite(model(torch.rand(1, 16, 16))).all())
        for key, flags in (("r2", (True, True, True)), ("r3", (False, False, True)),
                           ("r4", (True, True, False))):
            model = variant(key, graph, **SMALL)
            self.assertEqual((model.layers[0].film is not None, model.mode_film is not None,
                              model.resist_head.use_film), flags)
        for name, cfg in (("c2_g0", {"film_scope": "other"}), ("c2_g0", {"graph_film": 1}),
                          ("c2_g0", {"mode_film": None}), ("c2_g0", {"readout_film": True}),
                          ("c2_g0", dict(R2, mode_film=False)), ("c2_g0", {"global_context": "g2"}),
                          ("c2_g1", {"graph_film": True}), ("c2_l0", {"mode_film": True}),
                          ("b0", {"film_scope": "all"}), ("direct_cnn", {"graph_film": False})):
            with self.assertRaises(ValueError, msg=str(cfg)):
                resolve_model_config(name, cfg)

    def test_sota_single_switch(self):
        self.assertEqual(len(MATRIX), 10)
        cfgs = {k: resolve_exp0006_model_config(n, c) for k, (n, c, _) in MATRIX.items()}
        self.assertEqual(sum(c["readout_film"] or c.get("resist_head_type") == "circular_cnn_film"
                             for c in cfgs.values()), 8)
        for key, field in (("s1_s1", "hex_closure_mode"), ("s1_s2", "complex_transport_mode")):
            self.assertEqual({k for k in cfgs[key] if cfgs[key][k] != cfgs["r2"][k]}, {field})
        for bad in (dict(hex_closure_mode="triples_22_mag_ctrl"), dict(complex_transport_mode="gauge"),
                    dict(hex_closure_mode="triples_22", complex_transport_mode="smooth_gauge"),
                    dict(hex_closure_mode="triples_22", num_layers=0), dict(hex_closure_mode="other"),
                    dict(complex_transport_mode="smooth_gauge", use_equivariant_stream=False),
                    dict(complex_transport_mode="smooth_gauge", resist_norm_type="none"),
                    dict(context_norm="batchnorm"), dict(resist_norm_type="unknown"),
                    dict(resist_norm_type="pixel_rmsnorm", resist_norm_eps=1e-5),
                    dict(resist_norm_eps=1e-4), dict(film_gamma_bound=0)):
            with self.assertRaises(ValueError, msg=str(bad)):
                resolve_exp0006_model_config("c2_g0", dict(R2, **bad))
        for eps in (True, 0, -1, math.inf, math.nan, "1e-4"):
            with self.assertRaises(ValueError):
                resolve_model_config("c2_g0", dict(R2, resist_norm_eps=eps))

    def test_shared_initialization(self):
        graph = PupilFrequencyGraph(32, 6)
        ref = variant("r1", graph)
        reference = dict(ref.named_parameters())
        for key in list(MATRIX)[1:8]:
            model = variant(key, graph)
            summary = model.shared_init_summary
            self.assertIn("global_encoder.g_const", summary["unshared"])
            self.assertIn("mode_head.1.weight", summary["shared"])
            self.assertIn("resist_head.out_conv.weight", summary["shared"])
            for name, p in model.named_parameters():
                if name in summary["shared"]:
                    self.assertTrue(torch.equal(p, reference[name]), name)
            if key == "r5":
                self.assertIn("resist_head.stem.1.weight", summary["unshared"])
        a, b = (variant(k, graph) for k in ("d1", "d2"))
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        for n, p in a.named_parameters():
            self.assertTrue(torch.equal(p, b.state_dict()[n]))

    def test_constant_context_learning(self):
        model = variant("r2", PupilFrequencyGraph(16, 3), **SMALL)
        g = model.global_encoder.g_const
        self.assertTrue(g.requires_grad and not g.count_nonzero())
        x = torch.rand(2, 16, 16)
        self.assertTrue(torch.equal(*model.encode_context(model.mask_spectrum(x))))
        films = [m for m in model.modules() if isinstance(m, layers.ZeroInitLinear)]
        for step in range(2):
            model.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
            for p in [g] + [f.weight if step else f.bias for f in films]:
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.count_nonzero())
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(p.grad, alpha=-.01)

    @torch.no_grad()
    def test_full_context_replay(self):
        for key in ("r2", "r3", "r4", "s1_s1", "s1_s2", "d2"):
            model = variant(key, PupilFrequencyGraph(32, 6), **SMALL)
            nonzero_film(model)
            if model.hex_proj is not None:
                model.hex_proj.weight.normal_(std=.01)
            y, aux = model(torch.rand(1, 32, 32), return_aux=True)
            donor = torch.randn_like(aux["g_m"])
            with mock.patch.object(model, "_encode_modes_from_spectrum",
                                   wraps=model._encode_modes_from_spectrum) as replay:
                intervention = model.render_with_shuffled_context(aux, donor)
                self.assertEqual(replay.call_count, int(model.film_policy.graph_film))
            modes, active, _ = model._encode_modes_from_spectrum(aux["A_full"], context_override=donor)
            self.assertTrue(torch.equal(intervention, model._readout(modes, active, donor)))
            self.assertFalse(torch.equal(y, intervention))
            if key == "d2":
                self.assertFalse(model.context_norm.elementwise_affine)
                self.assertTrue(torch.equal(aux["g_m"], model.context_norm(aux["g_m_raw"])))
                self.assertTrue(torch.equal(aux["g_m"], model.encode_context(aux["A_full"])))

    def test_bounded_gamma_and_complex_stream(self):
        x = torch.tensor([-2., 0., 2.], requires_grad=True)
        self.assertIs(layers.bounded_film_gamma(x, None), x)
        y = layers.bounded_film_gamma(x, .5)
        self.assertTrue((y.abs() < .5).all())
        self.assertEqual(torch.autograd.grad(y.sum(), x)[0][1], 1)
        model = variant("d2", PupilFrequencyGraph(32, 6), **SMALL)
        for layer in model.layers:
            self.assertEqual(layer.film.out_features, 2 * model.d_inv + model.d_eq)
            nn.init.constant_(layer.film.bias, 1.)
        nn.init.constant_(model.mode_film.bias, .6)
        values = {}
        model.observer = lambda name, t: values.update({name: t.detach().abs().max().item()})
        _, aux = model(torch.zeros(1, 32, 32), return_aux=True)
        self.assertEqual(aux["u_k"].count_nonzero(), 0)
        for key in ("layers.0.gamma_inv", "layers.1.gamma_eq", "mode.gamma"):
            self.assertGreater(values[key + "_raw"], .5)
            self.assertLess(values[key], .5)
        self.assertGreater(values["mode.gamma_raw"], 1.)

    @torch.no_grad()
    def test_donor_bank_prepares_once(self):
        class Samples(list):
            records = [dict(stem=s, family_id=s) for s in ("a", "b", "c")]

        samples = Samples((torch.rand(32, 32), None, s) for s in ("a", "b", "c"))
        model = variant("d2", PupilFrequencyGraph(32, 6), **SMALL)
        with mock.patch.object(model.context_norm, "forward", wraps=model.context_norm.forward) as norm:
            bank, donors = evaluate._donor_bank(model, samples, torch.device("cpu"))
            self.assertEqual(norm.call_count, 3)
            for x, _, stem in samples:
                _, aux = model(x[None], return_aux=True)
                self.assertTrue(torch.equal(aux["g_m"], bank[stem]))
                model.render_with_shuffled_context(aux, bank[donors[stem]])
            self.assertEqual(norm.call_count, 6)

    def test_telemetry_does_not_change_forward(self):
        model = variant("d2", PupilFrequencyGraph(32, 6), **SMALL)
        nonzero_film(model)
        masks = torch.rand(2, 32, 32, requires_grad=True)
        rng = torch.get_rng_state()
        ref = model(masks)
        ref.square().mean().backward()
        expected = [p.grad.clone() for p in [masks, *model.parameters()]]
        model.zero_grad(set_to_none=True)
        masks.grad = None
        rec = train.StabilityRecorder(model)
        rec.begin_step(8, 2, ["a", "b"])
        actual = model(masks)
        actual.square().mean().backward()
        rec.observe_gradients(model, "pre_clip")
        self.assertTrue(torch.equal(actual, ref))
        for p, grad in zip([masks, *model.parameters()], expected):
            self.assertTrue(torch.equal(p.grad, grad))
        torch.nn.utils.clip_grad_norm_(model.parameters(), .001, error_if_nonfinite=True)
        rec.observe_gradients(model, "post_clip")
        rec.end_step()
        self.assertEqual(model.observer, None)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        stats = rec.events[0]["values"]
        for name in ("g_m_raw_norm", "g_m_norm", "layers.0.z_eq", "layers.1.gamma_inv_raw",
                     "layers.1.beta_inv", "mode.gamma", "mode.beta", "modes", "socs"):
            self.assertTrue(math.isfinite(stats[name]))
        self.assertLessEqual(stats["grad.post_clip.global"], .001001)

    def test_telemetry_window_spikes_and_first_failure(self):
        rec = train.StabilityRecorder()
        for epoch in range(1, 17):
            for j in range(2):
                rec.begin_step(epoch, j, [str(j)])
                rec.observe("loss", torch.tensor(float(j)))
                rec.end_step()
            row = rec.end_epoch({11: 86., 15: 10., 16: 1000.}.get(epoch, 1.))
            self.assertEqual(row["metrics"]["loss"], dict(max=1., mean=.5, count=2, batch=1, stems=["1"]))
            if epoch in (11, 15):
                self.assertTrue(row["spike"])
                self.assertEqual(row["severe"], epoch == 11)
        self.assertEqual([e["epoch"] for e in rec.events if e["kind"] == "batch"],
                         [e for e in range(8, 16) for _ in range(2)])
        self.assertEqual([v["Q_e"] for v in rec.peaks.values()], [86., 86., 100.])
        rec.begin_step(17, 0, ["bad"])
        with self.assertRaises(FloatingPointError):
            rec.observe("gamma", torch.tensor(math.nan))
        self.assertEqual(rec.events[-1]["field"], "gamma")
        self.assertEqual(rec.close()["failure"]["last_valid"]["epoch"], 16)
        with self.assertRaises(RuntimeError):
            rec.begin_step(17, 1, [])

    def test_telemetry_nonfinite_stops_and_detaches(self):
        model = variant("d2", PupilFrequencyGraph(16, 3), **SMALL)
        rec = train.StabilityRecorder(model)
        rec.begin_step(2, 3, ["a"])
        with torch.no_grad():
            model.layers[0].film.bias[0] = math.inf
        with self.assertRaises(FloatingPointError):
            model(torch.rand(1, 16, 16))
        self.assertIsNone(model.observer)
        self.assertEqual(rec.failure["field"], "layers.0.gamma_inv_raw")
        self.assertEqual(rec.failure["location"], dict(epoch=2, batch=3, stems=["a"]))
        self.assertIsNone(rec.failure["last_valid"])
        with self.assertRaises(FloatingPointError):
            rec.fail("second")
        self.assertEqual(len(rec.events), 1)


def norm_sites(head):
    return [head.stem[1], *(b.norm for b in head.blocks)]


class PixelGroup(nn.GroupNorm):
    """The G3 grouped centering control, confined to synthetic probes."""

    def forward(self, x):
        grouped = x.reshape(len(x), 8, 3, *x.shape[2:])
        centered = grouped - grouped.mean(2, keepdim=True)
        scaled = centered * torch.rsqrt(centered.square().mean(2, keepdim=True) + self.eps)
        return scaled.reshape_as(x) * self.weight[:, None, None] + self.bias[:, None, None]


class FrozenGroup(nn.Module):
    def __init__(self, norm, original):
        super().__init__()
        grouped = original.detach().reshape(len(original), 8, -1)
        self.mean = grouped.mean(-1, keepdim=True)
        self.scale = torch.rsqrt(grouped.var(-1, unbiased=False, keepdim=True) + norm.eps)
        self.norm = norm

    def forward(self, x):
        y = (x.reshape(len(x), 8, -1) - self.mean) * self.scale
        return y.reshape_as(x) * self.norm.weight[:, None, None] + self.norm.bias[:, None, None]


class ReadoutTests(Gate):
    def test_pixel_rmsnorm_formula_and_dtype(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            norm = PixelRMSNorm(24)
            self.assertEqual(norm.eps, 1e-4)
            self.assertTrue((norm.weight == 1).all() and (norm.bias == 0).all())
            x = torch.randn(4, 24, 5, 6).to(dtype)
            x[0], x[1], x[2] = 0., 1., 1e-6
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                y = norm(x)
            real = x if dtype == torch.float64 else x.float()
            torch.testing.assert_close(y, real / torch.sqrt(real.square().mean(1, keepdim=True) + 1e-4))
            self.assertTrue(torch.equal(y, PixelRMSNorm(24, affine=False)(x)))
        if torch.cuda.is_available():
            with torch.amp.autocast("cuda"):
                torch.testing.assert_close(norm.cuda()(x.cuda().half()).cpu(), norm.cpu()(x.half()))
        for key, cls, eps in (("r2", nn.GroupNorm, 1e-5), ("r5", PixelRMSNorm, 1e-4), ("r6", nn.Identity, None)):
            head = variant(key, PupilFrequencyGraph(16, 3)).resist_head
            self.assertEqual(count_parameters(head), 25345 - (192 if key == "r6" else 0))
            for m in norm_sites(head):
                self.assertIsInstance(m, cls)
                self.assertEqual(getattr(m, "eps", None), eps)
            self.assertEqual(head.out_conv.bias.item(), -4.)
            self.assertTrue(all(b.conv.weight.count_nonzero() for b in head.blocks))

    def test_pixel_rmsnorm_locality(self):
        x = torch.zeros(2, 24, 8, 8, requires_grad=True)
        y = PixelRMSNorm(24)(x)
        grad = torch.autograd.grad(y[0, 2, 3, 4], x)[0]
        self.assertEqual(grad.count_nonzero(), 1)
        self.assertEqual(grad.max(), 100.)
        for seed in SEEDS:
            torch.manual_seed(seed)
            head = CircularResistHead(norm_type="none")
            for data in (torch.zeros(1, 16, 16), torch.ones(1, 16, 16), torch.rand(1, 16, 16)):
                head.zero_grad()
                out = head(data)
                out.sum().backward()
                self.assertTrue(torch.isfinite(out).all() and ((out > 0) & (out < 1)).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_pixel_rmsnorm_remote_patch(self):
        x = torch.zeros(1, 128, 128, dtype=torch.double)
        changed = x.clone()
        changed[:, 32:40, 32:40] = 1
        changed.requires_grad_()
        descriptor = torch.zeros(1, 64, dtype=x.dtype)
        for seed in SEEDS:
            torch.manual_seed(seed)
            source = CircularResistHead(use_film=True).double()
            for eps, kind in itertools.product((1e-5, 1e-4), ("groupnorm", "pixel_rmsnorm")):
                head = CircularResistHead(use_film=True, norm_type=kind, norm_eps=eps).double()
                head.load_state_dict(source.state_dict(), strict=True)
                y = head(changed, descriptor)
                diff = (y - head(x, descriptor)).abs()
                grad = torch.autograd.grad(y[0, 64, 64], changed)[0]
                self.assertTrue(torch.isfinite(grad).all() and torch.isfinite(diff).all())
                self.assertGreater(diff[:, 32:40, 32:40].max(), 0.)
                for value in (diff[0, 64, 64], grad[:, 32:40, 32:40].abs().max()):
                    self.assertEqual(value == 0., kind == "pixel_rmsnorm")

    def test_frozen_groupnorm_remote_jacobian(self):
        for x in (torch.full((1, 128, 128), .2, dtype=torch.double),
                  torch.rand(1, 16, 16, dtype=torch.double).repeat(1, 8, 8)):
            head = CircularResistHead().double().eval()
            frozen = []
            handles = [m.register_forward_pre_hook(lambda mod, args: frozen.append(FrozenGroup(mod, args[0])))
                       for m in norm_sites(head)]
            original = head(x)
            for h in handles:
                h.remove()
            changed = x.clone()
            changed[:, 32:48, 32:48] += .5
            changed.requires_grad_()
            for freeze in (False, True):
                if freeze:
                    head.stem[1] = frozen[0]
                    for b, norm in zip(head.blocks, frozen[1:]):
                        b.norm = norm
                    torch.testing.assert_close(head(x), original)
                y = head(changed)
                diff = (y - head(x)).abs()
                jac = torch.autograd.grad(y[0, 0, 0], changed)[0]
                self.assertGreater(diff[:, 32:48, 32:48].max(), 0.)
                self.assertEqual(diff[:, :16, :16].count_nonzero() == 0, freeze)
                self.assertEqual(jac[:, 32:48, 32:48].count_nonzero() == 0, freeze)

    def test_resist_head_periodic_receptive_field(self):
        x = torch.rand(1, 16, 16, dtype=torch.double, requires_grad=True)
        for norm in ("pixel_rmsnorm", "none"):
            head = CircularResistHead(norm_type=norm).double()
            jac = torch.autograd.grad(head(x)[0, 0, 0], x)[0]
            d = torch.arange(-8, 8).roll(8).abs() <= 4
            self.assertTrue(torch.equal(jac[0] != 0, d[:, None] & d[None, :]))

    def test_dark_field_and_mixed_dark_gradient(self):
        dark = torch.zeros(1, 16, 16, dtype=torch.double)
        bright = torch.ones_like(dark)
        mixed = torch.cat((dark, bright.expand(7, -1, -1)))
        probes = []
        for seed, film, kind in itertools.product(SEEDS, (False, True), ("pixel_rmsnorm", "groupnorm", "grouped")):
            stats = []
            for eps in (1e-5, 1e-4):
                torch.manual_seed(seed)
                head = CircularResistHead(use_film=film, norm_type="groupnorm" if kind == "grouped" else kind,
                                          norm_eps=eps).double()
                if kind == "grouped":
                    head.stem[1] = PixelGroup(8, 24, eps).double()
                    for b in head.blocks:
                        b.norm = PixelGroup(8, 24, eps).double()
                self.assertEqual(count_parameters(head), 25345 if film else 15985)
                gradients, norms = [], []
                for sample in (dark, bright, mixed):
                    y = head(sample, sample.new_zeros(len(sample), 64) if film else None)
                    params = dict(head.named_parameters())
                    grads = torch.autograd.grad(y.square().mean(), tuple(params.values()))
                    vector = torch.cat([g.flatten() for g in grads])
                    gradients.append(vector)
                    norms.append(float(vector.norm()))
                    self.assertTrue(math.isfinite(norms[-1]) and norms[-1] > 0.)
                    if sample is dark:
                        dark_output = y.detach()
                    elif sample is mixed:
                        torch.testing.assert_close(y[:1], dark_output, rtol=0, atol=1e-14)
                        torch.testing.assert_close(vector, (gradients[0] + 7 * gradients[1]) / 8,
                                                   rtol=1e-9, atol=1e-10)
                    per_layer = {n: float(g.norm()) for n, g in zip(params, grads)}
                    probes.append((seed, film, kind, eps, norms[-1], per_layer, min(1., 1 / norms[-1]),
                                   float(dark_output.mean())))
                stats.append(norms)
            if kind == "pixel_rmsnorm":
                for idx in (0, 2):
                    self.assertLess(stats[1][idx], stats[0][idx])
                print("PixelRMSNorm", seed, "film", film, "mixed gradients", stats[0][2], stats[1][2])
        self.assertEqual(len(probes), 108)

    def test_pixel_rmsnorm_weak_signal_and_periodic_shift(self):
        for dtype, limit in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
            response = defaultdict(list)
            for seed, eps in itertools.product(SEEDS, (1e-5, 1e-4)):
                torch.manual_seed(seed)
                head = CircularResistHead(norm_type="pixel_rmsnorm", norm_eps=eps).to(dtype)
                x = torch.zeros(3, 32, 32, dtype=dtype)
                x[:, 0, 0] = torch.tensor([1., 2., 4.], dtype=dtype) / 255
                x.requires_grad_()
                y = head(x)
                diff = y - head(torch.zeros_like(x))
                self.assertTrue((diff[:, 0, 0] != 0).all())
                response[eps].extend(diff.detach().abs().sum((1, 2)).tolist())
                grad = torch.autograd.grad((y - x.detach()).square().mean(), x)[0]
                self.assertTrue(torch.isfinite(grad).all() and grad.count_nonzero())
                with torch.no_grad():
                    for shift in SHIFTS:
                        self.assertLess(relative(head(x.roll(shift, (1, 2))), y.roll(shift, (1, 2))), limit)
            ratio = torch.tensor(response[1e-4]).median() / torch.tensor(response[1e-5]).median()
            print("weak signal retention", dtype, ratio.item())
            self.assertGreaterEqual(ratio, .5)


def sparse_pair(points, rotate, dc=True, size=128):
    a = torch.zeros(2, size, size, dtype=torch.complex128)
    center = size // 2
    if dc:
        a[:, center, center] = .5
    for y, x in points:
        a[:, center+y, center+x] = .125
        if (y, x) == rotate:
            a[1, center+y, center+x] = .125j
        a[:, center-y, center-x] = a[:, center+y, center+x].conj()
    return a


def harmonic(k):
    return sparse_pair([(0, 1), (0, k)], (0, k))


def unit_diff(graph, spectrum):
    a = graph.extract_active_spectrum(spectrum)
    pair = a[:, graph.pair_k_idx] * a[:, graph.pair_l_idx].conj()
    return layers.segment_complex_sum(pair.unsqueeze(-1), graph.pair_q_idx, graph.num_diff_nodes)


class ClosureTests(Gate):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.graph = PupilFrequencyGraph()
        cls.triples = build_hex_triples(cls.graph.q_coords_yx)
        cls.coords = cls.graph.q_coords_yx[cls.triples]

    def test_hex_triples_exact_graph(self):
        self.assertEqual(self.triples.tolist(), [
            [14,14,15], [14,17,18], [14,18,19], [15,15,16], [15,17,19], [15,21,22], [15,22,23],
            [16,16,20], [16,21,23], [16,24,25], [16,25,26], [20,24,26], [17,17,21], [17,19,22],
            [18,18,22], [19,19,23], [21,21,24], [21,23,25], [22,22,25], [23,23,26], [24,26,27], [25,25,27]])
        for n, k, expected in ((16, 3, (29, 320, 24, 18, 8)), (128, 16, (797, 19164, 28, 22, 10)),
                               (128, 24, (1793, 45476, 28, 22, 10))):
            g = PupilFrequencyGraph(n, k)
            t = build_hex_triples(g.q_coords_yx)
            self.assertEqual((g.num_nodes, g.num_pairs, g.num_diff_nodes, len(t),
                              int((t[:, 0] == t[:, 1]).sum())), expected)
            q, r, qr = g.q_coords_yx[t].unbind(1)
            self.assertTrue(torch.equal(q + r, qr))
            reverse = PupilFrequencyGraph.from_custom(n, g.coords_yx.tolist(),
                list(zip(g.pair_k_idx.tolist(), g.pair_l_idx.tolist()))[::-1])
            rt = build_hex_triples(reverse.q_coords_yx)
            self.assertTrue(torch.equal(g.q_coords_yx[t], reverse.q_coords_yx[rt]))
        for bad in ([[0, 0]], [[1, 0], [1, 0]]):
            with self.assertRaises(ValueError):
                build_hex_triples(torch.tensor(bad))
        with self.assertRaises(ValueError):
            variant("s1_s1", PupilFrequencyGraph(16, 3))

    def check_fourth(self, a, expected):
        points = (a[0] != 0).nonzero().tolist()
        groups = defaultdict(list)
        for (y, x), (v, u) in itertools.product(points, repeat=2):
            groups[y-v, x-u].append(a[:, y, x] * a[:, v, u].conj())
        fourth = torch.stack([p * r.conj() for group in groups.values()
                              for p, r in itertools.product(group, repeat=2)])
        self.assertEqual(len(fourth), expected)
        self.assertTrue(torch.equal(fourth[:, 0], fourth[:, 1]))

    def closures(self, a):
        diff = unit_diff(self.graph, a)
        feat, conf = hex_closure_features(diff, self.triples, return_confidence=True)
        z = torch.view_as_complex(feat.reshape(2, 22, 2).contiguous())
        mag = hex_closure_features(diff, self.triples, "triples_22_mag_ctrl")
        self.assertTrue(torch.equal(*mag))
        self.assertTrue(torch.equal(*conf))
        self.assertLessEqual(z.abs().max(), 1.)
        return z

    def test_hex_closure_c35(self):
        a = harmonic(4)
        self.check_fourth(a, 61)
        p = a[:, 64, 65] * a[:, 64, 63].conj()
        edge = p.square() * (a[:, 64, 68] * a[:, 64, 64].conj()).conj()
        target = torch.tensor([1., -1j], dtype=a.dtype)
        self.assertTrue(torch.equal(edge, target / 65536))
        diff = unit_diff(self.graph, a).squeeze(-1)
        idx = self.graph.q_coords_yx.tolist()
        raw = diff[:, idx.index([0, 2])].square() * diff[:, idx.index([0, 4])].conj()
        self.assertTrue(torch.equal(raw, target / 32768))
        z = self.closures(a)[:, 3]
        self.assertAlmostEqual(float((z[0] - z[1]).abs() / z[0].abs()), math.sqrt(2), places=14)

    def test_hex_closure_c55_nonharmonic(self):
        for dc in (False, True):
            a = sparse_pair([(0, 1), (1, -2), (1, 1)], (1, -2), dc)
            self.check_fourth(a, 127 if dc else 90)
            z = self.closures(a)
            changed = z[0] != z[1]
            if dc:
                self.assertEqual(self.coords[changed].tolist(),
                                 [[[0, 1], [1, -1], [1, 0]], [[0, 2], [1, -1], [1, 1]]])
                for v in z[:, changed].T:
                    self.assertAlmostEqual(float((v[0] - v[1]).abs() / v[0].abs()), math.sqrt(2))
            else:
                self.assertEqual(z.count_nonzero(), 0)

    def test_hex_closure_unidentifiable_negative(self):
        a = harmonic(8)
        z = self.closures(a)
        self.assertEqual(z[0].count_nonzero(), 1)
        self.assertTrue(torch.equal(*z))
        spatial = torch.fft.ifft2(torch.fft.ifftshift(a, dim=(-1, -2)), norm="forward").real
        quant = mask_to_spectrum((spatial * 255).round() / 255)
        leakage = (quant.abs() > 1e-12) & (a == 0)
        self.assertTrue(leakage.any())
        for label, spectrum in (("analytic", a), ("8bit", quant)):
            feat, conf = hex_closure_features(unit_diff(self.graph, spectrum), self.triples,
                                              return_confidence=True)
            high = conf >= 100 / 101
            response = (feat[0] - feat[1]).reshape(-1, 2)
            print(label, "support", (spectrum.abs() > 1e-12).flatten(1).sum(1).tolist(),
                  "accepted", high.sum(1).flatten().tolist(), "rejected", (~high).double().mean().item(),
                  "all/high response", response.norm().item(), response[high.all(0).flatten()].norm().item())
            self.assertTrue(torch.isfinite(response).all())

    def test_hex_closure_mag_ctrl_and_confidence(self):
        d = torch.zeros(2, 28, 16, dtype=torch.complex128)
        d[1] = 2e-5
        d[1, 14, 0] = 1e-8
        d.requires_grad_()
        phase, confidence = hex_closure_features(d, self.triples, return_confidence=True)
        magnitude = hex_closure_features(d * 1j, self.triples, "triples_22_mag_ctrl")
        random = torch.randn(1, 704, generator=torch.Generator().manual_seed(456)).expand(2, -1)
        self.assertTrue(torch.equal(*random))
        for feature in (phase, magnitude):
            self.assertEqual(feature.shape, random.shape)
            self.assertEqual(feature[0].count_nonzero(), 0)
            self.assertTrue(torch.isfinite(torch.autograd.grad(feature.sum(), d, retain_graph=True)[0]).all())
        self.assertTrue(torch.equal(magnitude, hex_closure_features(d, self.triples, "triples_22_mag_ctrl")))
        self.assertEqual(confidence[0].count_nonzero(), 0)
        self.assertLess(confidence[1, 0, 0], 100 / 101)
        self.assertGreater(confidence[1, 0, 1], 100 / 101)
        for i in range(2):
            stats = evaluate.closure_diagnostics(phase[i:i+1], confidence[i:i+1])
            self.assertEqual(stats["coverage"] + stats["rejection"], 1.)
            self.assertEqual(stats["high_rms"] is None, i == 0)
        control = build_model("c2_g0", self.graph, dict(R2, hex_closure_mode="triples_22_mag_ctrl"))
        self.assertEqual(count_parameters(control), 416761)
        self.assertEqual(control.hex_proj.in_features, 704)

    def test_hex_closure_zero_init_and_gradient(self):
        graph = PupilFrequencyGraph(32, 6)
        a, b = (variant(key, graph).double() for key in ("r2", "s1_s1"))
        self.assertNotIn("hex_triples", b.state_dict())
        self.assertEqual(count_parameters(b) - count_parameters(a), 45056)
        self.assertIsNone(b.hex_proj.bias)
        x = torch.rand(1, 32, 32, dtype=torch.double)
        y0, aux0 = a(x, return_aux=True)
        y1, aux1 = b(x, return_aux=True)
        self.assertTrue(torch.equal(y0, y1) and torch.equal(aux0["modes"], aux1["modes"]))
        y0.mean().backward()
        y1.mean().backward()
        grad = b.hex_proj.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.count_nonzero())
        for n, p in a.named_parameters():
            torch.testing.assert_close(p.grad, dict(b.named_parameters())[n].grad, rtol=0, atol=0)
        with torch.no_grad():
            c35 = sparse_pair([(0, 1), (0, 4)], (0, 4), size=32)
            before = b.predict_modes_from_spectrum(c35)
            self.assertLess(relative(before[:1], before[1:]), 1e-12)
            b.hex_proj.weight.normal_(std=.02)
            after = b.predict_modes_from_spectrum(c35)
            self.assertGreater(relative(after[:1], after[1:]), 1e-6)

    @torch.no_grad()
    def test_hex_closure_joint_symmetry(self):
        a = harmonic(4)[:1]
        grid = torch.arange(-64, 64, dtype=torch.double)
        for dtype, limit in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
            model = variant("s1_s1", self.graph).to(dtype).eval()
            model.hex_proj.weight.normal_(std=.01)
            nonzero_film(model)
            y, aux = model.forward_from_spectrum(a, return_aux=True)
            intensity = model.renderer(aux["modes"], aux["A_active"])
            peaks = [0.] * 4
            for (dy, dx), phase in itertools.product(SHIFTS, (0., .73, math.pi)):
                theta = (grid[:, None] * dy + grid * dx) * (2 * math.pi / 128)
                rotated = a * torch.exp(-1j * theta) * (complex(math.cos(phase), math.sin(phase))
                                                          if phase != math.pi else -1)
                out, data = model.forward_from_spectrum(rotated, return_aux=True)
                raw = model.renderer(data["modes"], data["A_active"])
                self.assertTrue((raw >= 0).all())
                errors = [relative(data[k], aux[k]) for k in ("hex_features", "modes")]
                errors.extend(relative(actual, orig.roll((dy, dx), (1, 2)))
                              for actual, orig in ((raw, intensity), (out, y)))
                peaks = list(map(max, peaks, errors))
                self.assertLess(max(errors), limit, (dtype, dy, dx, phase, errors))
            print("joint symmetry", dtype, peaks)


def spectrum_probe(graph):
    sizes = torch.tensor([0., 1e-18, 1e-12, 1e-9, 1e-8, 1e-6, .01, 1.], dtype=torch.double)
    mag = sizes[torch.arange(graph.num_nodes) % len(sizes)]
    data = torch.polar(mag, 2 * math.pi * torch.rand_like(mag))
    a = torch.zeros(1, *graph.grid_size, dtype=data.dtype)
    a.flatten()[graph.grid_flat_idx] = data
    return a


def pair_models(graph, film=True, depth=2, full=False):
    cfg = dict(R2, num_layers=depth, **({} if full else SMALL))
    legacy = build_model("c2_g0", graph, cfg)
    if film:
        nonzero_film(legacy)
    smooth = build_model("c2_g0", graph, dict(cfg, complex_transport_mode="smooth_gauge"))
    smooth.load_state_dict(legacy.state_dict(), strict=True)
    return legacy.double(), smooth.double()


def physical_forward(model, a):
    states = []
    handles = [layer.register_forward_hook(lambda m, args, out: states.append(out[1])) for layer in model.layers]
    try:
        y, aux = model.forward_from_spectrum(a, return_aux=True)
    finally:
        for handle in handles:
            handle.remove()
    active = aux["A_active"]
    if model.complex_transport_mode == "smooth_gauge":
        scale = (active.real.square() + active.imag.square() + model.eps ** 2).sqrt()
        states = [(active / scale).unsqueeze(-1) * state for state in states]
    return (*states, aux["u_k"], aux["modes"], model.renderer(aux["modes"], active), y)


class GaugeTests(Gate):
    @torch.no_grad()
    def test_smooth_gauge_zero_and_tiny_forward(self):
        g = PupilFrequencyGraph(16, 3)
        inputs = [spectrum_probe(g), torch.zeros(1, 16, 16, dtype=torch.complex128),
                  mask_to_spectrum(torch.rand(1, 16, 16, dtype=torch.double)),
                  torch.randn(1, 16, 16, dtype=torch.complex128)]
        inputs[-1][:, ::2, ::2] = 0
        worst = 0.
        for seed, depth, film in itertools.product(SEEDS, (1, 2), (False, True)):
            torch.manual_seed(seed)
            legacy, smooth = pair_models(g, film, depth)
            for a in inputs:
                for x, y in zip(physical_forward(smooth, a), physical_forward(legacy, a)):
                    self.assertTrue(torch.isfinite(x).all())
                    worst = max(worst, relative(x, y))
        for edges in ([], [(0, 1), (1, 0)]):
            graph = PupilFrequencyGraph.from_custom(16, [(0, 0), (0, 1), (1, 0)], edges)
            a = spectrum_probe(graph)
            legacy, smooth = pair_models(graph)
            for x, y in zip(physical_forward(smooth, a), physical_forward(legacy, a)):
                worst = max(worst, relative(x, y))
        print("small gauge physical forward worst", worst)
        self.assertLessEqual(worst, 1e-10)

    def test_smooth_gauge_input_parameter_vjp(self):
        worst, absolute = (0., ""), (0., "")
        by_module = defaultdict(float)
        for seed, real in itertools.product(SEEDS, (False, True)):
            torch.manual_seed(seed)
            graph = PupilFrequencyGraph(16, 3)
            models = pair_models(graph)
            data = torch.rand(1, 16, 16, dtype=torch.double) if real else spectrum_probe(graph)
            inputs, probes, contractions = [], [], []
            for model in models:
                x = data.clone().requires_grad_()
                inputs.append((x, *model.parameters()))
                a = model.mask_spectrum(x) if real else x
                u, b, intensity, y = physical_forward(model, a)[-4:]
                contractions.append(u)
                if not probes:
                    cotangents = [torch.randn_like(v) for v in (b, intensity, y)]
                terms = [(v * w.conj()).real.sum() for v, w in zip((b, intensity, y), cotangents)]
                probes.append([*terms, sum(terms)])
            names = ["input", *dict(models[0].named_parameters())]
            for j in range(4):
                grads = [torch.autograd.grad(values[j], params, allow_unused=True, retain_graph=j < 3)
                         for values, params in zip(probes, inputs)]
                for name, ref, actual in zip(names, *grads):
                    self.assertEqual(ref is None, actual is None)
                    if ref is None:
                        continue
                    self.assertTrue(torch.isfinite(ref).all() and torch.isfinite(actual).all(), name)
                    diff = actual - ref
                    abs_error = float(diff.abs().max())
                    rel_error = float(diff.norm() / ref.norm().clamp_min(1e-12))
                    label = f"{seed}/{real}/{j}/{name}"
                    worst = max(worst, (rel_error, label))
                    absolute = max(absolute, (abs_error, label))
                    err = rel_error if ref.norm() >= 1e-12 else abs_error
                    by_module[name.split(".")[0]] = max(by_module[name.split(".")[0]], err)
                    self.assertLessEqual(err, 1e-10, label)
                if not real and j == 3:
                    bands = evaluate.gauge_band_diagnostics(graph.extract_active_spectrum(data),
                        graph.extract_active_spectrum(grads[1][0]), contractions[1], contractions[0])
                    self.assertEqual(sum(row["count"] for row in bands.values()), graph.num_nodes)
                    for row in bands.values():
                        self.assertGreater(row["count"], 0)
                        self.assertLessEqual(row["contraction_error"], 1e-10)
        print("VJP relative/absolute peaks", worst, absolute, "modules", dict(by_module))

    def test_smooth_gauge_zero_second_derivative(self):
        x = torch.zeros(2, dtype=torch.double, requires_grad=True)
        def energy(x):
            a = torch.view_as_complex(x)
            return a.real.square() + a.imag.square()
        self.assertTrue(torch.equal(torch.autograd.functional.hessian(energy, x), 2 * torch.eye(2)))
        bad = torch.autograd.functional.hessian(lambda v: torch.view_as_complex(v).abs().square(), x)
        self.assertFalse(torch.equal(bad, 2 * torch.eye(2)))

    def test_smooth_gauge_full_vjp(self):
        graph = PupilFrequencyGraph()
        spectrum = spectrum_probe(graph)
        models = pair_models(graph, full=True)
        def vjp(model):
            x = spectrum.clone().requires_grad_()
            b, intensity, y = physical_forward(model, x)[-3:]
            # Independent graphs, identical deterministic real cotangents.
            loss = b.real.mean() + b.imag.mean() + intensity.mean() + y.mean()
            return torch.autograd.grad(loss, (x, *model.parameters()))
        first, second = map(vjp, models)
        worst = (0., "")
        for name, x, y in zip(["input", *dict(models[0].named_parameters())], first, second):
            diff = x - y
            err = diff.norm() / x.norm() if x.norm() >= 1e-12 else diff.abs().max()
            self.assertLessEqual(err, 1e-10, name)
            worst = max(worst, (float(err), name))
        print("full VJP worst", worst)

    def test_smooth_gauge_evaluation_probe_isolated(self):
        graph = PupilFrequencyGraph(16, 3)
        for model in pair_models(graph):
            a = spectrum_probe(graph)
            target = torch.rand(1, 16, 16, dtype=torch.double)
            rng = torch.get_rng_state()
            other = evaluate._gauge_counterpart(model)
            self.assertNotEqual(model.complex_transport_mode, other.complex_transport_mode)
            stats = evaluate._gauge_probe(model, other, a, target)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertTrue(all(v["contraction_error"] < 1e-10 for v in stats.values()))
            self.assertGreater(stats["ordinary"]["input_grad_norm"], 0.)

    @torch.no_grad()
    def test_smooth_gauge_softmod_and_gate(self):
        graph = PupilFrequencyGraph(16, 3)
        # A tiny target with several differently sized sources makes both corrections observable.
        a = spectrum_probe(graph)
        a[:, 8, 8] = 1e-10
        a[:, 8, 7] = a[:, 8, 9] = 1.
        active = graph.extract_active_spectrum(a)
        scale = (active.real.square() + active.imag.square() + 1e-16).sqrt()
        legacy, smooth = pair_models(graph)
        def capture(model):
            observed = {}
            handles = []
            for i, layer in enumerate(model.layers):
                for name, module in (("gate", layer.mlp_gate), ("branches", layer.w_complex)):
                    def record(m, args, key=(name, i)):
                        x = args[0]
                        if key[0] == "branches" and model is smooth:
                            x = (active / scale).unsqueeze(-1) * x
                        observed[key] = x
                    handles.append(module.register_forward_pre_hook(record))
            original = layers.segment_softmax
            def softmax(logits, idx, n):
                weights = original(logits, idx, n)
                if logits.ndim == 3:
                    observed["softmod", len(observed)] = weights
                return weights
            try:
                with mock.patch.object(layers, "segment_softmax", softmax):
                    observed["output"] = model.predict_modes_from_spectrum(a)
            finally:
                for handle in handles:
                    handle.remove()
            return observed
        ref, actual = capture(legacy), capture(smooth)
        self.assertEqual(len(ref), 7)
        for key in ref:
            torch.testing.assert_close(actual[key], ref[key], rtol=1e-10, atol=1e-12)
        correct = layers.scaled_safe_complex_abs
        for omit_edge in (False, True):
            def faulty(x, rho):
                if (x.shape[1] == graph.num_pairs) == omit_edge:
                    return layers.safe_complex_abs(x)
                return correct(x, rho)
            with mock.patch.object(layers, "scaled_safe_complex_abs", faulty):
                bad = capture(smooth)
            target = "softmod" if omit_edge else "gate"
            self.assertTrue(any(not torch.equal(bad[k], actual[k]) for k in actual if k[0] == target))

    @torch.no_grad()
    def test_smooth_gauge_omega_off_phase_capacity(self):
        graph = PupilFrequencyGraph(32, 6)
        odd = torch.zeros(2, 32, 32, dtype=torch.complex128)
        odd[:, 16, 15] = odd[:, 16, 17] = .5
        odd[:, 16, 19] = torch.tensor([.3, .3j], dtype=odd.dtype)
        odd[:, 16, 13] = odd[:, 16, 19].conj()
        base = mask_to_spectrum(torch.rand(1, 32, 32, dtype=torch.double))[0]
        neg = -torch.arange(32) % 32
        theta = torch.rand_like(base.real) * (2 * math.pi)
        theta -= theta[neg[:, None], neg]
        scrambled = torch.stack((base, base * torch.exp(1j * theta)))
        for model in pair_models(graph):
            self.assertEqual(model.hex_closure_mode, "none")
            for off in (False, True):
                if off:
                    for layer in model.layers:
                        layer.mlp_omega[-1].weight.zero_()
                        layer.mlp_omega[-1].bias.zero_()
                for a in (odd, scrambled):
                    modes, aux = model.predict_modes_from_spectrum(a, return_aux=True)
                    self.assertEqual(all(t.count_nonzero() == 0 for t in aux["tau_per_layer"]), off)
                    active = aux["A_active"]
                    fixed = model.renderer(modes, active[:1].expand_as(active))
                    original = model.renderer(modes, active)
                    self.assertGreater(relative(original[1:], original[:1]), 1e-4)
                    for x in (modes, fixed):
                        error = relative(x[1:], x[:1])
                        if off:
                            self.assertLess(error, 1e-12)
                        else:
                            self.assertGreater(error, 1e-7)

    def test_smooth_gauge_parameter_parity(self):
        graph = PupilFrequencyGraph()
        a, b = (variant(k, graph) for k in ("r2", "s1_s2"))
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        for name, p in a.state_dict().items():
            self.assertTrue(torch.equal(p, b.state_dict()[name]), name)
        for model in (a, b):
            self.assertEqual(count_parameters(model), 371705)
        a.load_state_dict(b.state_dict(), strict=True)
        b.load_state_dict(a.state_dict(), strict=True)
        opts = [train.build_optimizer(model, 1e-3, 1e-4) for model in (a, b)]
        self.assertEqual(opts[0].state_dict(), opts[1].state_dict())

    @torch.no_grad()
    def test_gauge_geometry_and_unitary_modes(self):
        for k in (16, 24):
            graph = PupilFrequencyGraph(128, k)
            a = spectrum_probe(graph)
            legacy, smooth = pair_models(graph, full=True)
            for model in (legacy, smooth):
                for name in ("k_norm", "pair_q_norm"):
                    self.assertTrue(torch.equal(getattr(model, name), getattr(graph, name).double()))
            original, actual = physical_forward(legacy, a), physical_forward(smooth, a)
            for x, y in zip(actual, original):
                self.assertLess(relative(x, y), 1e-10)
            u = torch.linalg.qr(torch.randn(12, 12, dtype=a.dtype))[0]
            torch.testing.assert_close(u.mH @ u, torch.eye(12, dtype=a.dtype), atol=1e-12, rtol=0)
            for model, outputs in ((legacy, original), (smooth, actual)):
                rotated = model.renderer(outputs[-3] @ u, graph.extract_active_spectrum(a))
                self.assertLess(relative(rotated, outputs[-2]), 1e-12)
            print("gauge full forward", k, max(relative(x, y) for x, y in zip(actual, original)))

    def test_smooth_gauge_training_dynamics(self):
        graph = PupilFrequencyGraph(16, 3)
        models = pair_models(graph)
        opts = [train.build_optimizer(m, 1e-3, 1e-4) for m in models]
        x = spectrum_probe(graph)
        target = torch.rand(1, 16, 16, dtype=torch.double)
        for step in range(3):
            stats = []
            for m, opt in zip(models, opts):
                opt.zero_grad(set_to_none=True)
                a = x.clone().requires_grad_()
                loss = (m.forward_from_spectrum(a) - target).square().mean()
                loss.backward()
                self.assertTrue(torch.isfinite(a.grad).all())
                grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                before = nn.utils.parameters_to_vector(m.parameters()).detach()
                opt.step()
                update = nn.utils.parameters_to_vector(m.parameters()).detach() - before
                self.assertTrue(torch.isfinite(update).all() and update.norm() > 0)
                self.assertTrue(all(torch.isfinite(t).all() for state in opt.state.values() for t in state.values()))
                stats.append((float(loss), float(grad), update))
            drift = relative(stats[1][2][None], stats[0][2][None])
            print("synthetic step", step, "loss/preclip", stats[0][:2], stats[1][:2], "update drift", drift)
            if step == 0:
                self.assertAlmostEqual(stats[0][0], stats[1][0], places=12)
                self.assertLess(drift, 1e-10)


if __name__ == "__main__":
    unittest.main()
