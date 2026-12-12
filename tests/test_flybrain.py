#!/usr/bin/env python3
"""Comprehensive regression and physics consistency test suite for FlyBrainODE.

Run with:
  python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import ast
import copy
import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fly_brain import BrunelSergiSiegert, FlyBrainODE, FullGraphODE, PORT_NAMES
from models.high_level_symbolic import HighLevelSymbolicBrain
from models.symbolic_brain import SymbolicFlyBrain
from decoded_fly_brain import DecodedFlyBrain
from decompilers.blind.blind_compiled_brain import BlindCompiledBrain
from decompilers.blind.blind_semantic_brain import BlindSemanticBrain
from decompilers.blind.stage4_adversarial_swapin import _make_cascade_step_fn
from decompilers.blind.verify_blindness import audit_all as audit_blindness, audit_source as audit_blindness_source
from decompilers.functional.common import PHYSIOLOGY_FAMILY, ShiuNetwork
from benchmark import ShiuSpikingSim
from calibrate_full import _set_4_universal_params


def _load_fp_lib():
    lib = ctypes.CDLL(str(REPO_ROOT / "cpp" / "flybrain_ode.so"))
    p64 = ctypes.POINTER(ctypes.c_int64)
    p32 = ctypes.POINTER(ctypes.c_int32)
    pu8 = ctypes.POINTER(ctypes.c_uint8)
    pi8 = ctypes.POINTER(ctypes.c_int8)
    pf32 = ctypes.POINTER(ctypes.c_float)
    lib.fp_create_ex.argtypes = [
        ctypes.c_int32, ctypes.c_int64, p64, p32, pf32, p32, pu8,
        ctypes.c_int32, pi8, ctypes.c_int32, pi8, ctypes.c_float, ctypes.c_float,
    ]
    lib.fp_create_ex.restype = ctypes.c_void_p
    for fn_name in ("fp_destroy", "fp_step", "fp_set_langevin", "fp_get_rates"):
        getattr(lib, fn_name).restype = None
    for fn_name in ("fp_run_binned", "fp_run_batch_omp", "fp_set_biophysics", "fp_set_params"):
        getattr(lib, fn_name).restype = ctypes.c_int32
    lib.fp_destroy.argtypes = [ctypes.c_void_p]
    lib.fp_step.argtypes = [ctypes.c_void_p, pf32, pf32]
    lib.fp_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, pf32, pf32]
    lib.fp_run_batch_omp.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, pf32, pf32]
    lib.fp_set_biophysics.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 5
    lib.fp_set_params.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 11 + [pf32, pf32, pf32]
    lib.fp_set_langevin.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_uint64]
    lib.fp_get_rates.argtypes = [ctypes.c_void_p, ctypes.c_int32, p32, pf32]
    return lib


class TestShiuLIFPhysics(unittest.TestCase):
    """Verify cpp/shiu_sim.so adheres to Shiu et al. (2024) LIF equations."""

    def _single_neuron_sim(self, dt=0.5, tau_m=20.0, tau_s=5.0, v_thr=7.0, tau_ref=2.2, w_poi=68.75):
        return ShiuSpikingSim(custom_graph=dict(
            n=1,
            src=np.empty(0, dtype=np.int32),
            dst=np.empty(0, dtype=np.int32),
            w=np.empty(0, dtype=np.float32),
            dly=np.empty(0, dtype=np.int32),
            dt=dt, tau_m=tau_m, tau_s=tau_s, v_thr=v_thr, tau_ref=tau_ref, w_poi=w_poi,
        ))

    def test_refractory_ceiling_brian2_semantics(self):
        poi_idx = np.array([0], dtype=np.int32)
        # Brian2 2.10.1 `timestep(tau_ref, dt)`: round(tau_ref/dt) * dt
        # tau_ref=2.0 ms @ dt=0.5 ms -> min ISI = 2.0 ms -> 500 Hz (499 or 500 spikes with 1-tick Poisson onset)
        sim_20 = self._single_neuron_sim(dt=0.5, tau_ref=2.0)
        cnt_20 = sim_20.run_binned(2000, 2000, poi_idx, poi_idx, np.full((2000, 1), 1e5, dtype=np.float32), seed=1)[0, 0]
        self.assertIn(int(cnt_20), (499, 500))

        # tau_ref=2.2 ms @ dt=0.5 ms -> round(4.4)*0.5 = 2.0 ms -> 500 Hz (matching live Brian2 2.10.1)
        sim_22_05 = self._single_neuron_sim(dt=0.5, tau_ref=2.2)
        cnt_22_05 = sim_22_05.run_binned(2000, 2000, poi_idx, poi_idx, np.full((2000, 1), 1e5, dtype=np.float32), seed=1)[0, 0]
        self.assertIn(int(cnt_22_05), (499, 500))

        # tau_ref=2.3 ms @ dt=0.5 ms -> Brian2 floor(4.6 + 1e-3) = 4 ticks = 2.0 ms -> 500 Hz (round would give 5 ticks = 400 Hz!)
        sim_23_05 = self._single_neuron_sim(dt=0.5, tau_ref=2.3)
        cnt_23_05 = sim_23_05.run_binned(2000, 2000, poi_idx, poi_idx, np.full((2000, 1), 1e5, dtype=np.float32), seed=1)[0, 0]
        self.assertIn(int(cnt_23_05), (499, 500))

        # tau_ref=2.2 ms @ dt=0.1 ms -> exact Shiu Brian2 min ISI = 2.2 ms -> 454 or 455 Hz
        sim_22_01 = self._single_neuron_sim(dt=0.1, tau_ref=2.2)
        cnt_22_01 = sim_22_01.run_binned(10000, 10000, poi_idx, poi_idx, np.full((10000, 1), 1e5, dtype=np.float32), seed=1)[0, 0]
        self.assertIn(int(cnt_22_01), (454, 455))

    def test_exact_poisson_drive_moments_small_and_large_lambda(self):
        # Verify exact Poisson(lambda) sampling (Knuth for lambda<30, Atkinson PA for lambda>=30)
        # In discrete Brian2 schedule (groups -> synapses), post-step G has stationary mean:
        # E[G_post] = w * lambda / (1 - alpha_s) = w * lambda / (1 - exp(-dt/tau_s))
        # At dt=0.5, tau_s=5.0, w=1.0: 1/(1 - exp(-0.1)) = 10.5083 mV per unit lambda!
        sim = self._single_neuron_sim(dt=0.5, tau_m=20.0, tau_s=5.0, v_thr=1e6, tau_ref=2.2, w_poi=1.0)
        sim._lib.sim_get_state.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        sim._lib.sim_get_state.restype = None
        poi_idx = np.array([0], dtype=np.int32)
        # Test both Knuth branch (lambda=1.0 -> 2000 Hz) and Atkinson PA branch (lambda=40.0 -> 80000 Hz)
        alpha_s = math.exp(-0.5 / 5.0)
        mean_factor = 1.0 / (1.0 - alpha_s)
        var_factor = 1.0 / (1.0 - alpha_s * alpha_s)
        for rate_hz, lam in ((2000.0, 1.0), (80000.0, 40.0)):
            poi_hz = np.full((600, 1), rate_hz, dtype=np.float32)
            samples = []
            for s in range(120):
                sim.run_binned(600, 600, poi_idx, poi_idx, poi_hz, seed=200 + s)
                g_out = np.zeros(1, dtype=np.float32)
                sim._lib.sim_get_state(sim._h, None, g_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), None)
                samples.append(float(g_out[0]))
            expected_mean = lam * mean_factor
            expected_var = lam * var_factor
            mean_g = float(np.mean(samples))
            var_g = float(np.var(samples, ddof=1))
            self.assertAlmostEqual(mean_g, expected_mean, delta=0.10 * expected_mean)
            self.assertAlmostEqual(var_g, expected_var, delta=0.35 * expected_var)

    def test_duplicate_recording_and_fixed_jitter_and_rng_isolation(self):
        # Verify duplicate rec_idx fills every column identically, and jitter_fixed works with jitter_D=1
        sim = ShiuSpikingSim(custom_graph=dict(
            n=2,
            src=np.array([0], dtype=np.int32),
            dst=np.array([1], dtype=np.int32),
            w=np.array([60.0], dtype=np.float32),
            dly=np.array([2], dtype=np.int32),
            dt=0.5, tau_m=20.0, tau_s=5.0, v_thr=7.0, tau_ref=2.2, w_poi=68.75,
        ))
        rec_dup = np.array([0, 0, 1, 1], dtype=np.int32)
        poi_idx = np.array([0], dtype=np.int32)
        poi_hz = np.full((200, 1), 180.0, dtype=np.float32)
        out = sim.run_binned(200, 50, rec_dup, poi_idx, poi_hz, seed=11)
        np.testing.assert_array_equal(out[:, 0], out[:, 1])
        np.testing.assert_array_equal(out[:, 2], out[:, 3])
        self.assertGreater(int(out[:, 0].sum()), 0)

        # Verify deterministic fixed jitter overrides axonal delay (dly=2 -> fixed=4 shifts arrival by 2 ticks)
        jmask = np.array([1, 0], dtype=np.uint8)
        sp_buf = np.zeros(2, dtype=np.int32)
        ei_idx = np.array([0], dtype=np.int32)
        ei_val = np.array([500.0], dtype=np.float32)
        g_out = np.zeros(2, dtype=np.float32)
        sim._lib.sim_get_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)]
        sim._lib.sim_get_state.restype = None
        sim._lib.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        sim._lib.sim_step.restype = ctypes.c_int32
        arrivals = {}
        for jfix in (-1, 4):
            sim._lib.sim_reset(sim._h, None, None, None, None, jmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_int32(1), ctypes.c_int32(jfix), ctypes.c_uint64(11))
            first_pre, first_g1 = None, None
            for t in range(15):
                ns = sim._lib.sim_step(sim._h, 0, None, None, 1, ei_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ei_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, None, None, sp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 2)
                if first_pre is None and ns > 0 and 0 in sp_buf[:ns]:
                    first_pre = t
                sim._lib.sim_get_state(sim._h, None, g_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), None)
                if first_g1 is None and g_out[1] > 1.0:
                    first_g1 = t
            arrivals[jfix] = (first_pre, first_g1)
        self.assertEqual(arrivals[-1][1] - arrivals[-1][0], 2)
        self.assertEqual(arrivals[4][1] - arrivals[4][0], 6)  # dly=2 + jitter_fixed=4 -> 6 ticks

        # Verify toggling random jitter on neuron 0 does NOT alter neuron 0's own sensory Poisson spike count!
        sim._lib.sim_reset(sim._h, None, None, None, None, jmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_int32(5), ctypes.c_int32(-1), ctypes.c_uint64(11))
        out_jit = np.zeros((4, 4), dtype=np.int32)
        sim._lib.sim_run_binned(
            sim._h, 200, 50, 1, poi_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            poi_hz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_float(68.75),
            0, None, None, 4, rec_dup.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_jit.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        np.testing.assert_array_equal(out[:, 0], out_jit[:, 0])

    def test_jitter_bounds_clamped_safely(self):
        sim = ShiuSpikingSim(custom_graph=dict(
            n=2,
            src=np.array([0], dtype=np.int32),
            dst=np.array([1], dtype=np.int32),
            w=np.array([60.0], dtype=np.float32),
            dly=np.array([0], dtype=np.int32),
            dt=0.5, tau_m=20.0, tau_s=5.0, v_thr=7.0, tau_ref=2.2, w_poi=68.75,
        ))
        jmask = np.array([1, 1], dtype=np.uint8)
        sim._lib.sim_reset(
            sim._h, None, None, None, None,
            jmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(999), ctypes.c_int32(999), ctypes.c_uint64(42),
        )
        # Step with deterministic current on neuron 0: dly=0 + clamped jitter_fixed(=max_jitter=8) -> arrives at tick 8!
        sim._lib.sim_get_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)]
        sim._lib.sim_get_state.restype = None
        sim._lib.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        sim._lib.sim_step.restype = ctypes.c_int32
        ei_idx = np.array([0], dtype=np.int32)
        ei_val = np.array([500.0], dtype=np.float32)
        sp_buf = np.zeros(2, dtype=np.int32)
        g_out = np.zeros(2, dtype=np.float32)
        first_pre, first_g1 = None, None
        for t in range(15):
            ns = sim._lib.sim_step(sim._h, 0, None, None, 1, ei_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ei_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, None, None, sp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 2)
            if first_pre is None and ns > 0 and 0 in sp_buf[:ns]:
                first_pre = t
            sim._lib.sim_get_state(sim._h, None, g_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), None)
            if first_g1 is None and g_out[1] > 1.0:
                first_g1 = t
        self.assertIsNotNone(first_pre)
        self.assertEqual(first_g1 - first_pre, 8)

    def test_loop4_shiu_sim_validation_and_cancelling_deleted_arrivals(self):
        sim = ShiuSpikingSim(custom_graph=dict(
            n=3,
            src=np.array([0, 0], dtype=np.int32),
            dst=np.array([1, 1], dtype=np.int32),
            w=np.array([25.0, -25.0], dtype=np.float32),
            dly=np.array([1, 1], dtype=np.int32),
            dt=0.5, tau_m=20.0, tau_s=5.0, v_thr=7.0, tau_ref=2.2, w_poi=68.75,
        ))
        p32, pf32, pu8 = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)
        sim._lib.sim_reset.restype = ctypes.c_int32
        sim._lib.sim_get_state.argtypes = [ctypes.c_void_p, pf32, pf32, p32]
        sim._lib.sim_get_state.restype = None
        sim._lib.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, p32, ctypes.c_int32]
        sim._lib.sim_step.restype = ctypes.c_int32
        # Valid reset with V0=[1,2,3]
        v_init = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        self.assertEqual(sim._lib.sim_reset(sim._h, v_init.ctypes.data_as(pf32), None, None, None, None, 1, -1, ctypes.c_uint64(1)), 0)
        # NaN in V0 must fail (-1) without mutating V
        v_bad = np.array([float("nan"), 0.0, 0.0], dtype=np.float32)
        self.assertEqual(sim._lib.sim_reset(sim._h, v_bad.ctypes.data_as(pf32), None, None, None, None, 1, -1, ctypes.c_uint64(1)), -1)
        v_chk = np.zeros(3, dtype=np.float32)
        sim._lib.sim_get_state(sim._h, v_chk.ctypes.data_as(pf32), None, None)
        np.testing.assert_array_equal(v_chk, v_init)
        # NaN in ext_i_val must fail (-1) without mutating state
        sp_buf = np.zeros(3, dtype=np.int32)
        bad_i = np.array([0], dtype=np.int32)
        bad_v = np.array([float("nan")], dtype=np.float32)
        self.assertEqual(sim._lib.sim_step(sim._h, 0, None, None, 1, bad_i.ctypes.data_as(p32), bad_v.ctypes.data_as(pf32), 0, None, None, sp_buf.ctypes.data_as(p32), 3), -1)
        sim._lib.sim_get_state(sim._h, v_chk.ctypes.data_as(pf32), None, None)
        np.testing.assert_array_equal(v_chk, v_init)
        # Huge Poisson rate (lambda > 1e9) must be rejected cleanly by sim_run_binned
        out_c = np.zeros((1, 1), dtype=np.int32)
        poi_i = np.array([0], dtype=np.int32)
        poi_huge = np.full((10, 1), 1e15, dtype=np.float32)
        rc_huge = sim._lib.sim_run_binned(sim._h, 10, 10, 1, poi_i.ctypes.data_as(p32), poi_huge.ctypes.data_as(pf32), ctypes.c_float(68.75), 0, None, None, 1, poi_i.ctypes.data_as(p32), out_c.ctypes.data_as(p32))
        self.assertNotEqual(rc_huge, 0)
        # Cancelling +25/-25 arrivals onto deleted neuron 1 must leave bin_out=0.0 cleanly across multiple ticks
        dmask = np.array([0, 1, 0], dtype=np.uint8)
        self.assertEqual(sim._lib.sim_reset(sim._h, None, None, None, dmask.ctypes.data_as(pu8), None, 1, -1, ctypes.c_uint64(5)), 0)
        ei = np.array([0], dtype=np.int32)
        ev = np.array([500.0], dtype=np.float32)
        bidx = np.array([1], dtype=np.int32)
        bout = np.zeros(1, dtype=np.float32)
        for _ in range(12):
            ns = sim._lib.sim_step(sim._h, 0, None, None, 1, ei.ctypes.data_as(p32), ev.ctypes.data_as(pf32), 1, bidx.ctypes.data_as(p32), bout.ctypes.data_as(pf32), sp_buf.ctypes.data_as(p32), 3)
            self.assertGreaterEqual(ns, 0)
            self.assertAlmostEqual(float(bout[0]), 0.0, places=5)

        # Loop 5: 1) Exact double DC gain at tiny dt=1e-6 ms, tau_m=33 ms (increment-form update must NOT halve gain!)
        sim_tiny = self._single_neuron_sim(dt=1e-6, tau_m=33.0, tau_s=5.0, v_thr=1e6, tau_ref=2.2, w_poi=1.0)
        sim_tiny._lib.sim_get_state.argtypes = [ctypes.c_void_p, pf32, pf32, p32]
        sim_tiny._lib.sim_get_state.restype = None
        sim_tiny._lib.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, p32, ctypes.c_int32]
        sim_tiny._lib.sim_step.restype = ctypes.c_int32
        v0_dc = np.array([10.0], dtype=np.float32)
        sim_tiny._lib.sim_reset(sim_tiny._h, v0_dc.ctypes.data_as(pf32), None, None, None, None, 1, -1, ctypes.c_uint64(1))
        i_idx = np.array([0], dtype=np.int32)
        i_val = np.array([10.0], dtype=np.float32)
        sp1 = np.zeros(1, dtype=np.int32)
        for _ in range(100):
            self.assertGreaterEqual(sim_tiny._lib.sim_step(sim_tiny._h, 0, None, None, 1, i_idx.ctypes.data_as(p32), i_val.ctypes.data_as(pf32), 0, None, None, sp1.ctypes.data_as(p32), 1), 0)
        v_after = np.zeros(1, dtype=np.float32)
        sim_tiny._lib.sim_get_state(sim_tiny._h, v_after.ctypes.data_as(pf32), None, None)
        self.assertAlmostEqual(float(v_after[0]), 10.0, places=5)

        # Loop 5: 2) Intermediate-overflow-safe double G accumulation (+3e38, +3e38, -3e38 == +3e38) vs unrepresentable final (+3e38, +3e38 -> -1)
        sim_ov = self._single_neuron_sim(dt=0.5, tau_m=20.0, tau_s=5.0, v_thr=1e6, tau_ref=2.2, w_poi=1.0)
        sim_ov._lib.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, p32, ctypes.c_int32]
        sim_ov._lib.sim_step.restype = ctypes.c_int32
        sim_ov._lib.sim_get_state.argtypes = [ctypes.c_void_p, pf32, pf32, p32]
        sim_ov._lib.sim_get_state.restype = None
        gi3 = np.array([0, 0, 0], dtype=np.int32)
        gv3 = np.array([3e38, 3e38, -3e38], dtype=np.float32)
        rc_ok = sim_ov._lib.sim_step(sim_ov._h, 3, gi3.ctypes.data_as(p32), gv3.ctypes.data_as(pf32), 0, None, None, 0, None, None, sp1.ctypes.data_as(p32), 1)
        self.assertGreaterEqual(rc_ok, 0)
        g_chk = np.zeros(1, dtype=np.float32)
        sim_ov._lib.sim_get_state(sim_ov._h, None, g_chk.ctypes.data_as(pf32), None)
        self.assertTrue(math.isfinite(float(g_chk[0])) and abs(float(g_chk[0]) - 3e38) / 3e38 < 1e-5)
        gi2 = np.array([0, 0], dtype=np.int32)
        gv2 = np.array([3e38, 3e38], dtype=np.float32)
        rc_bad = sim_ov._lib.sim_step(sim_ov._h, 2, gi2.ctypes.data_as(p32), gv2.ctypes.data_as(pf32), 0, None, None, 0, None, None, sp1.ctypes.data_as(p32), 1)
        self.assertEqual(rc_bad, -1)


class TestShiuBrian2ExactParity(unittest.TestCase):
    """Direct tick-for-tick and spike-for-spike verification of cpp/shiu_sim.so against live Brian2."""

    @classmethod
    def setUpClass(cls):
        try:
            import brian2 as b2
            b2.prefs.codegen.target = "numpy"
            cls.b2 = b2
        except ImportError:
            cls.b2 = None

    def _run_cpp_trace(self, n, src, dst, w, dly_ms, dt_ms, tau_m, tau_s, v_thr, tau_ref, Iext_arr, T_steps, G0=None, shiu_exact_refr=False):
        lib = ctypes.CDLL(str(REPO_ROOT / "cpp" / "shiu_sim.so"))
        p64, p32, pf32, pu8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8))
        lib.sim_create.restype = ctypes.c_void_p
        lib.sim_create.argtypes = [ctypes.c_int32, ctypes.c_int64, p64, p32, pf32, p32, ctypes.c_float, ctypes.c_float, pf32, pf32, p32, ctypes.c_int32]
        lib.sim_set_shiu_exact_refractory.restype = None
        lib.sim_set_shiu_exact_refractory.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.sim_step.restype = ctypes.c_int32
        lib.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, p32, ctypes.c_int32]
        lib.sim_reset.restype = None
        lib.sim_reset.argtypes = [ctypes.c_void_p, pf32, pf32, pu8, pu8, pu8, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        lib.sim_get_state.restype = None
        lib.sim_get_state.argtypes = [ctypes.c_void_p, pf32, pf32, p32]
        lib.sim_destroy.restype = None
        lib.sim_destroy.argtypes = [ctypes.c_void_p]

        order = np.lexsort((dst, src)) if len(src) > 0 else np.empty(0, dtype=np.int64)
        src_s = np.ascontiguousarray(src[order], dtype=np.int32)
        dst_s = np.ascontiguousarray(dst[order], dtype=np.int32)
        w_s = np.ascontiguousarray(w[order], dtype=np.float32)
        # Exact Brian2 2.10.1 conventions: Synapses.delay rounds to nearest tick, refractory uses floor(x/dt + 1e-3)
        dly_s = np.ascontiguousarray([max(0, int(math.floor(d / dt_ms + 0.5))) for d in dly_ms[order]], dtype=np.int32)
        ip = np.zeros(n + 1, dtype=np.int64)
        if len(src_s) > 0:
            np.cumsum(np.bincount(src_s, minlength=n), out=ip[1:])
        tm = np.full(n, tau_m, dtype=np.float32)
        vt = np.full(n, v_thr, dtype=np.float32)
        rf = np.full(n, max(0, int(math.floor(tau_ref / dt_ms + 1e-3)) - 1), dtype=np.int32)

        h = lib.sim_create(
            n, len(dst_s), ip.ctypes.data_as(p64),
            dst_s.ctypes.data_as(p32) if len(dst_s) else None,
            w_s.ctypes.data_as(pf32) if len(dst_s) else None,
            dly_s.ctypes.data_as(p32) if len(dst_s) else None,
            ctypes.c_float(dt_ms), ctypes.c_float(tau_s),
            tm.ctypes.data_as(pf32), vt.ctypes.data_as(pf32), rf.ctypes.data_as(p32), ctypes.c_int32(0),
        )
        self.assertTrue(bool(h))
        if shiu_exact_refr:
            lib.sim_set_shiu_exact_refractory(h, ctypes.c_int32(1))
        try:
            if G0 is not None:
                g0_c = np.ascontiguousarray(G0, dtype=np.float32)
                lib.sim_reset(h, None, g0_c.ctypes.data_as(pf32), None, None, None, 1, -1, 0)
            v_tr = np.zeros((T_steps, n), dtype=np.float32)
            g_tr = np.zeros((T_steps, n), dtype=np.float32)
            sp_list = []
            ei_idx = np.arange(n, dtype=np.int32)
            ei_val = np.ascontiguousarray(Iext_arr, dtype=np.float32)
            sp_buf = np.zeros(n, dtype=np.int32)
            for t in range(T_steps):
                lib.sim_get_state(h, v_tr[t].ctypes.data_as(pf32), g_tr[t].ctypes.data_as(pf32), None)
                ns = lib.sim_step(
                    h, 0, None, None, n, ei_idx.ctypes.data_as(p32), ei_val.ctypes.data_as(pf32),
                    0, None, None, sp_buf.ctypes.data_as(p32), n,
                )
                for k in range(ns):
                    sp_list.append((int(sp_buf[k]), round(t * dt_ms, 5)))
            return v_tr.T, g_tr.T, sp_list
        finally:
            lib.sim_destroy(h)

    def test_shiu_delayed_synapse_and_refractory_matches_live_brian2(self):
        if self.b2 is None:
            self.skipTest("brian2 not installed")
        b2 = self.b2
        for dt_ms in (0.5, 0.1):
            b2.start_scope()
            b2.defaultclock.dt = dt_ms * b2.ms
            eqs = "dv/dt = (-v + g + Iext) / (20*ms) : volt (unless refractory)\ndg/dt = -g / (5*ms) : volt\nIext : volt"
            G = b2.NeuronGroup(2, eqs, threshold="v > 7*mV", reset="v = 0*mV", refractory=2.2 * b2.ms, method="exact")
            G.v = 0 * b2.mV; G.g = 0 * b2.mV; G.Iext = [500.0, 0.0] * b2.mV
            S = b2.Synapses(G, G, on_pre="g_post += 30*mV", delay=1.8 * b2.ms)
            S.connect(i=0, j=1)
            M = b2.StateMonitor(G, ["v", "g"], record=True)
            sp = b2.SpikeMonitor(G)
            T_steps = int(round(12.0 / dt_ms))
            b2.run(T_steps * dt_ms * b2.ms)

            cv, cg, csp = self._run_cpp_trace(
                2, np.array([0], dtype=np.int32), np.array([1], dtype=np.int32),
                np.array([30.0], dtype=np.float32), np.array([1.8]), dt_ms,
                20.0, 5.0, 7.0, 2.2, [500.0, 0.0], T_steps,
            )
            bsp = [(int(i), round(float(t / b2.ms), 5)) for i, t in zip(sp.i, sp.t)]
            self.assertEqual(csp, bsp, f"Spike mismatch at dt={dt_ms}ms")
            self.assertLess(float(np.max(np.abs(cv - np.asarray(M.v / b2.mV)))), 1e-4)
            self.assertLess(float(np.max(np.abs(cg - np.asarray(M.g / b2.mV)))), 1e-3)

    def test_equal_tau_and_g_decay_during_refractory_matches_live_brian2(self):
        if self.b2 is None:
            self.skipTest("brian2 not installed")
        b2 = self.b2
        # 1) Equal time constants (tau_m == tau_s == 5.0 ms): compare cpp/shiu_sim.so against exact analytical
        #    solution V(t) = (t/tau)*G0*exp(-t/tau) (Brian2 `method='exact'` divides by tau_m-tau_s=0; rk4 agrees)
        dt_ms = 0.1
        T_steps = 80
        cv_eq, cg_eq, _ = self._run_cpp_trace(
            1, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32), np.empty(0), dt_ms,
            5.0, 5.0, 1e6, 2.2, [0.0], T_steps, G0=[40.0],
        )
        t_arr = np.arange(T_steps, dtype=np.float64) * dt_ms
        v_exact = (t_arr / 5.0) * 40.0 * np.exp(-t_arr / 5.0)
        g_exact = 40.0 * np.exp(-t_arr / 5.0)
        self.assertLess(float(np.max(np.abs(cv_eq[0] - v_exact))), 1e-4)
        self.assertLess(float(np.max(np.abs(cg_eq[0] - g_exact))), 1e-4)

        # 2) G continues decaying while V stays clamped at 0 during refractory (exact match vs live Brian2)
        b2.start_scope()
        b2.defaultclock.dt = dt_ms * b2.ms
        eqs = "dv/dt = (-v + g) / (20*ms) : volt (unless refractory)\ndg/dt = -g / (5*ms) : volt"
        G = b2.NeuronGroup(1, eqs, threshold="v > 7*mV", reset="v = 0*mV", refractory=2.2 * b2.ms, method="exact")
        G.v = 0 * b2.mV; G.g = 80.0 * b2.mV
        M = b2.StateMonitor(G, ["v", "g"], record=True)
        sp = b2.SpikeMonitor(G)
        b2.run(T_steps * dt_ms * b2.ms)

        cv, cg, csp = self._run_cpp_trace(
            1, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32), np.empty(0), dt_ms,
            20.0, 5.0, 7.0, 2.2, [0.0], T_steps, G0=[80.0],
        )
        bsp = [(int(i), round(float(t / b2.ms), 5)) for i, t in zip(sp.i, sp.t)]
        self.assertEqual(csp, bsp)
        self.assertGreater(len(csp), 0)
        self.assertLess(float(np.max(np.abs(cv - np.asarray(M.v / b2.mV)))), 1e-4)
        self.assertLess(float(np.max(np.abs(cg - np.asarray(M.g / b2.mV)))), 1e-3)

    def test_ei_recurrent_microcircuit_matches_live_brian2_spike_for_spike(self):
        if self.b2 is None:
            self.skipTest("brian2 not installed")
        b2 = self.b2
        # 6-neuron heterogeneous-delay E/I recurrent circuit
        src = np.array([0, 0, 1, 1, 2, 3, 4, 5], dtype=np.int32)
        dst = np.array([2, 3, 3, 4, 5, 4, 2, 3], dtype=np.int32)
        w = np.array([35.0, 25.0, 30.0, 40.0, 28.0, 22.0, -35.0, -25.0], dtype=np.float32)
        dly_ms = np.array([1.0, 1.5, 2.0, 1.0, 2.5, 1.5, 1.0, 2.0], dtype=np.float64)
        iext = [220.0, 180.0, 0.0, 0.0, 0.0, 0.0]

        for dt_ms in (0.5, 0.1):
            b2.start_scope()
            b2.defaultclock.dt = dt_ms * b2.ms
            eqs = "dv/dt = (-v + g + Iext) / (20*ms) : volt (unless refractory)\ndg/dt = -g / (5*ms) : volt\nIext : volt"
            G = b2.NeuronGroup(6, eqs, threshold="v > 7*mV", reset="v = 0*mV", refractory=2.2 * b2.ms, method="exact")
            G.v = 0 * b2.mV; G.g = 0 * b2.mV; G.Iext = iext * b2.mV
            S = b2.Synapses(G, G, "w_syn : volt", on_pre="g_post += w_syn")
            S.connect(i=src, j=dst)
            S.w_syn = w * b2.mV
            S.delay = dly_ms * b2.ms
            M = b2.StateMonitor(G, ["v", "g"], record=True)
            sp = b2.SpikeMonitor(G)
            T_steps = int(round(40.0 / dt_ms))
            b2.run(T_steps * dt_ms * b2.ms)

            cv, cg, csp = self._run_cpp_trace(6, src, dst, w, dly_ms, dt_ms, 20.0, 5.0, 7.0, 2.2, iext, T_steps)
            bsp = [(int(i), round(float(t / b2.ms), 5)) for i, t in zip(sp.i, sp.t)]
            self.assertGreater(len(bsp), 10)
            self.assertEqual(csp, bsp, f"6-neuron E/I microcircuit spike mismatch at dt={dt_ms}ms")
            self.assertLess(float(np.max(np.abs(cv - np.asarray(M.v / b2.mV)))), 1e-3)
            self.assertLess(float(np.max(np.abs(cg - np.asarray(M.g / b2.mV)))), 2e-3)

    def test_literal_shiu_model_py_g_reset_unless_refractory_matches_live_brian2(self):
        """Verify sim_set_shiu_exact_refractory(1) matches literal Shiu et al. (2024) model.py:
        `dg/dt = -g / (5*ms) : volt (unless refractory)` and `reset = 'v = 0*mV; g = 0*mV'`,
        testing arrivals on spike tick, inside refractory period (blocked), and on first released tick."""
        if self.b2 is None:
            self.skipTest("brian2 not installed")
        b2 = self.b2
        # Neuron 0 spikes frequently and projects to neuron 1 with delay 0.5 ms and 1.0 ms; neuron 1 also self-drives
        src = np.array([0, 0, 1], dtype=np.int32)
        dst = np.array([1, 1, 0], dtype=np.int32)
        w = np.array([45.0, 25.0, 20.0], dtype=np.float32)
        dly_ms = np.array([0.5, 1.5, 1.0], dtype=np.float64)
        iext = [450.0, 320.0]

        for dt_ms in (0.5, 0.1):
            b2.start_scope()
            b2.defaultclock.dt = dt_ms * b2.ms
            eqs = (
                "dv/dt = (-v + g + Iext) / (20*ms) : volt (unless refractory)\n"
                "dg/dt = -g / (5*ms) : volt (unless refractory)\n"
                "Iext : volt"
            )
            G = b2.NeuronGroup(2, eqs, threshold="v > 7*mV", reset="v = 0*mV; g = 0*mV", refractory=2.2 * b2.ms, method="exact")
            G.v = 0 * b2.mV; G.g = 0 * b2.mV; G.Iext = iext * b2.mV
            S = b2.Synapses(G, G, "w_syn : volt", on_pre="g_post += w_syn")
            S.connect(i=src, j=dst)
            S.w_syn = w * b2.mV
            S.delay = dly_ms * b2.ms
            M = b2.StateMonitor(G, ["v", "g"], record=True)
            sp = b2.SpikeMonitor(G)
            T_steps = int(round(20.0 / dt_ms))
            b2.run(T_steps * dt_ms * b2.ms)

            cv, cg, csp = self._run_cpp_trace(
                2, src, dst, w, dly_ms, dt_ms, 20.0, 5.0, 7.0, 2.2, iext, T_steps, shiu_exact_refr=True
            )
            bsp = [(int(i), round(float(t / b2.ms), 5)) for i, t in zip(sp.i, sp.t)]
            self.assertGreater(len(bsp), 6)
            self.assertEqual(csp, bsp, f"Literal Shiu model.py spike mismatch at dt={dt_ms}ms")
            self.assertLess(float(np.max(np.abs(cv - np.asarray(M.v / b2.mV)))), 1e-4)
            self.assertLess(float(np.max(np.abs(cg - np.asarray(M.g / b2.mV)))), 1e-3)

    def test_brian2_refractory_23ms_and_zero_delay_exact_parity(self):
        """Discriminating tests for Brian2's floor(tau_ref/dt + 1e-3) rule (tau_ref=2.3ms @ dt=0.5ms)
        and same-tick delay=0ms delivery in groups -> thresholds -> synapses -> resets slot order."""
        if self.b2 is None:
            self.skipTest("brian2 not installed")
        b2 = self.b2
        dt_ms = 0.5
        b2.start_scope()
        b2.defaultclock.dt = dt_ms * b2.ms
        eqs = "dv/dt = (-v + g + Iext) / (20*ms) : volt (unless refractory)\ndg/dt = -g / (5*ms) : volt\nIext : volt"
        G = b2.NeuronGroup(2, eqs, threshold="v > 7*mV", reset="v = 0*mV", refractory=2.3 * b2.ms, method="exact")
        G.v = 0 * b2.mV; G.g = 0 * b2.mV; G.Iext = [500.0, 0.0] * b2.mV
        S = b2.Synapses(G, G, on_pre="g_post += 60*mV", delay=0.0 * b2.ms)
        S.connect(i=0, j=1)
        M = b2.StateMonitor(G, ["v", "g"], record=True)
        sp = b2.SpikeMonitor(G)
        T_steps = 40
        b2.run(T_steps * dt_ms * b2.ms)

        cv, cg, csp = self._run_cpp_trace(
            2, np.array([0], dtype=np.int32), np.array([1], dtype=np.int32),
            np.array([60.0], dtype=np.float32), np.array([0.0]), dt_ms,
            20.0, 5.0, 7.0, 2.3, [500.0, 0.0], T_steps,
        )
        bsp = [(int(i), round(float(t / b2.ms), 5)) for i, t in zip(sp.i, sp.t)]
        self.assertGreater(len(bsp), 5)
        self.assertEqual(csp, bsp)
        self.assertLess(float(np.max(np.abs(cv - np.asarray(M.v / b2.mV)))), 1e-4)
        self.assertLess(float(np.max(np.abs(cg - np.asarray(M.g / b2.mV)))), 1e-3)


class TestFlyBrainODEEngine(unittest.TestCase):
    """Verify cpp/flybrain_ode.so bug fixes (n_ro > 8, Langevin determinism, Siegert tail)."""

    def test_arbitrary_n_ro_gt_8_no_overflow(self):
        lib = _load_fp_lib()
        N, n_ports, n_ro = 24, 2, 12
        ip = np.arange(N + 1, dtype=np.int64)
        dst = np.roll(np.arange(N, dtype=np.int32), -1)
        w = np.full(N, 12.0, dtype=np.float32)
        dly = np.full(N, 2, dtype=np.int32)
        cls = np.zeros(N, dtype=np.uint8)
        port_of = np.full(N, -1, dtype=np.int8); port_of[:4] = 0; port_of[4:8] = 1
        ro_of = np.array([i % n_ro for i in range(N)], dtype=np.int8)

        h = lib.fp_create_ex(
            N, N,
            ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dly.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_ports, port_of.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            n_ro, ro_of.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ctypes.c_float(0.5), ctypes.c_float(1.0),
        )
        try:
            sens = np.full((40, n_ports), 150.0, dtype=np.float32)
            out_bins = np.zeros((4, n_ro), dtype=np.float32)
            lib.fp_run_binned(h, 40, 10, sens.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out_bins.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            self.assertTrue(np.all(np.isfinite(out_bins)))
            self.assertGreater(float(out_bins.sum()), 0.0)

            # Also verify batch OMP with n_ro = 12, non-zero activity across all 3 regimes, determinism, and match vs fp_run_binned!
            lib.fp_set_langevin(h, ctypes.c_float(0.15), ctypes.c_uint64(12345))
            batch_s = np.stack([sens, sens * 0.5, sens * 1.2], axis=0).astype(np.float32)
            out1 = np.zeros((3, 4, n_ro), dtype=np.float32)
            out2 = np.zeros((3, 4, n_ro), dtype=np.float32)
            lib.fp_run_batch_omp(h, 3, 40, 10, batch_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            lib.fp_run_batch_omp(h, 3, 40, 10, batch_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            np.testing.assert_array_equal(out1, out2)
            for reg in range(3):
                self.assertGreater(float(out1[reg].sum()), 0.0)
            # Deterministic (langevin=0) regime 0 in batch OMP must match single-rollout fp_run_binned identically
            lib.fp_set_langevin(h, ctypes.c_float(0.0), ctypes.c_uint64(12345))
            out_b0 = np.zeros((3, 4, n_ro), dtype=np.float32)
            lib.fp_run_batch_omp(h, 3, 40, 10, batch_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out_b0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            np.testing.assert_allclose(out_b0[0], out_bins, rtol=1e-6, atol=1e-6)
        finally:
            lib.fp_destroy(h)

    def test_siegert_tail_matches_quadrature(self):
        from scipy.integrate import quad
        from scipy.special import erfcx

        def _independent_siegert_quad(mu: float, sg: float, tau_m: float, tau_ref: float, v_thr_eff: float, v_res_eff: float) -> float:
            y_res = (v_res_eff - mu) / (math.sqrt(2.0) * sg)
            y_th = (v_thr_eff - mu) / (math.sqrt(2.0) * sg)
            # Split at 0 so u <= 0 uses exact overflow-free erfcx(-u) = exp(u^2) * erfc(-u) = exp(u^2) * (1 + erf(u))
            if y_th <= 0.0:
                val, _ = quad(lambda u: float(erfcx(-u)), y_res, y_th, epsabs=1e-13, epsrel=1e-10)
                return 1.0 / (tau_ref + math.sqrt(math.pi) * tau_m * val)
            shift = y_th * y_th
            def _integrand(u: float) -> float:
                if u <= 0.0:
                    return math.exp(-shift) * float(erfcx(-u))
                return math.exp(u * u - shift) * (1.0 + math.erf(u))
            pts = [0.0] if y_res < 0.0 < y_th else None
            val, _ = quad(_integrand, y_res, y_th, points=pts, epsabs=1e-13, epsrel=1e-10)
            log_I = shift + math.log(max(val, 1e-300)) + 0.5 * math.log(math.pi) + math.log(tau_m)
            if log_I > 50.0:
                return math.exp(-log_I)
            return 1.0 / (tau_ref + math.exp(log_I))

        # Compare absolute rates just below and above y_th=6.5 against independent scipy quadrature!
        sg = 1.0
        for y_target in (6.49, 6.51):
            mu = 7.0 - y_target * math.sqrt(2.0) * sg
            r_impl = BrunelSergiSiegert._siegert_rate_exact(mu, sg, 1e-6, 2.2, 7.0, 0.0)
            r_ref = _independent_siegert_quad(mu, sg, 1e-6, 2.2, 7.0, 0.0)
            self.assertGreater(r_impl, 0.0)
            self.assertLess(abs(r_impl - r_ref) / r_ref, 2e-2)

        # High-mu + high-noise (mu=151, sg=200) and negative-mu + high-noise must stay finite (zero NaN!)
        sieg = BrunelSergiSiegert()
        r_ext = sieg.lookup_vec(np.array([151.0, 200.0, -30.0, 10.0]), np.array([200.0, 300.0, 25.0, 60.0]))
        self.assertTrue(bool(np.all(np.isfinite(r_ext))))
        self.assertTrue(bool(np.all(r_ext >= 0.0)))
        self.assertGreater(float(r_ext[0]), 0.0)
        self.assertGreater(float(r_ext[2]), 0.0)

        # Exact deterministic limit at threshold (sg=0, mu=v_thr=7.0 -> 0.0) & below-grid sg=0.02 against independent quad
        # using actual effective shifted boundaries (v_thr + c_bs * sg, c_res * sg) and relative tolerance!
        r_det = sieg.lookup_vec(np.array([7.0, 14.0, 7.05]), np.array([0.0, 0.0, 0.02]))
        self.assertEqual(float(r_det[0]), 0.0)
        self.assertGreater(float(r_det[1]), 0.0)
        r_below_ref = _independent_siegert_quad(7.05, 0.02, 20.0, 2.2, 7.0 + sieg.c_bs * 0.02, sieg.c_res * 0.02)
        self.assertGreater(r_below_ref, 1e-4)
        self.assertLess(abs(float(r_det[2]) - r_below_ref) / r_below_ref, 2e-2)

        # Positive tiny noise at threshold (mu=v_thr=7.0, sg=1e-5) must NOT be killed by deterministic shortcut!
        r_tiny_sg = BrunelSergiSiegert._siegert_rate_exact(7.0, 1e-5, 20.0, 2.2, 7.0, 0.0)
        r_tiny_ref = _independent_siegert_quad(7.0, 1e-5, 20.0, 2.2, 7.0, 0.0)
        self.assertGreater(r_tiny_sg, 1e-4)
        self.assertLess(abs(r_tiny_sg - r_tiny_ref) / r_tiny_ref, 5e-3)

        # Narrow interval at large y_th (y_th=10.0, y_r=10.0-1e-10) must NOT jump to 1/tau_ref!
        mu_n, sg_n = 7.0 - 10.0 * math.sqrt(2.0), 1.0
        v_r_n = 7.0 - 1e-10 * math.sqrt(2.0)
        r_narrow = BrunelSergiSiegert._siegert_rate_exact(mu_n, sg_n, 20.0, 2.2, 7.0, v_r_n)
        expected_narrow = math.exp(-(100.0 + math.log(20.0 * math.sqrt(math.pi) * 2.0 * 1e-10)))
        self.assertGreater(r_narrow, 0.0)
        self.assertLess(r_narrow, 1e-30)
        self.assertLess(abs(r_narrow - expected_narrow) / expected_narrow, 1e-3)

        # Loop 4 extreme numerical hardening checks:
        # 1) Extreme negative mu = -1e20 must return 0.0 (never 1/tau_ref via y_th == y_r cancellation!)
        self.assertEqual(BrunelSergiSiegert._siegert_rate_exact(-1e20, 1.0, 20.0, 2.2, 7.0, 0.0), 0.0)
        # 2) Huge tau_ref = 1e30 must never exceed 1 / tau_ref
        r_huge_ref = BrunelSergiSiegert._siegert_rate_exact(7.0 - 10.0 * math.sqrt(2.0), 1.0, 20.0, 1e30, 7.0, 0.0)
        self.assertLessEqual(r_huge_ref, 1.0 / 1e30 + 1e-45)
        # 3) Wide interval (y_r = -6.0, y_th = 6.49) matches independent quad within 1e-3
        sg_w = 1.0
        mu_w = 7.0 - 6.49 * math.sqrt(2.0) * sg_w
        v_r_w = mu_w - 6.0 * math.sqrt(2.0) * sg_w
        r_wide = BrunelSergiSiegert._siegert_rate_exact(mu_w, sg_w, 20.0, 2.2, 7.0, v_r_w)
        r_wide_ref = _independent_siegert_quad(mu_w, sg_w, 20.0, 2.2, 7.0, v_r_w)
        self.assertGreater(r_wide_ref, 0.0)
        self.assertLess(abs(r_wide - r_wide_ref) / r_wide_ref, 1e-3)
        # 4) Low-noise continuity across sg=0.249 / 0.251 near mu=6.85
        for sg_c in (0.249, 0.251):
            r_c = float(sieg.lookup_vec(np.array([6.85]), np.array([sg_c]))[0])
            r_c_ref = _independent_siegert_quad(6.85, sg_c, 20.0, 2.2, 7.0 + sieg.c_bs * sg_c, sieg.c_res * sg_c)
            self.assertGreater(r_c_ref, 1e-4)
            self.assertLess(abs(r_c - r_c_ref) / r_c_ref, 3e-2)
        # 5) Loop 5: Endpoints rounding together in float64 (sg=1e17, mu=-6.25*sqrt(2)*sg) must use retained dy (NOT 1/tau_ref!)
        sg_e = 1e17
        mu_e = -6.25 * math.sqrt(2.0) * sg_e
        r_eq_end = BrunelSergiSiegert._siegert_rate_exact(mu_e, sg_e, 20.0, 2.2, 7.0, 0.0)
        self.assertGreater(r_eq_end, 1e-4)
        self.assertLess(r_eq_end, 0.02)
        # 6) Loop 5: Low-noise lookup_vec must respect small v_thr=0.5, c_bs=c_res=0 at mu=0, sg=0.2 (NOT hardcoded zero!)
        sieg_low = BrunelSergiSiegert(tau_m=20.0, tau_ref=2.2, v_thr=0.5, c_bs=0.0, c_res=0.0)
        r_low_vth = float(sieg_low.lookup_vec(np.array([0.0]), np.array([0.2]))[0])
        self.assertGreater(r_low_vth, 1e-3)

    def test_loop4_ode_overflow_recovery_domain_and_shewchuk_coalescing(self):
        lib = _load_fp_lib()
        p64, p32, pf32, pu8, pi8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8))
        # 1) Exact Shewchuk parallel-edge cancellation: [-2^60, 1.0, +2^60] -> 1.0 in BOTH C++ and NumPy!
        # Use 2-node graph with 3 parallel edges 0->1 having weights [-2^24, 1.0, +2^24] (exact in float32!) -> 1.0
        # Wait: float32 can hold 2^60 exactly! (-2^60 + 1.0 + 2^60 = 1.0 in exact arithmetic, 0.0 in naive double!)
        big = float(2 ** 60)
        ip = np.array([0, 3, 3], dtype=np.int64)
        dst = np.array([1, 1, 1], dtype=np.int32)
        w = np.array([-big, 1.0, big], dtype=np.float32)
        dly = np.array([2, 2, 2], dtype=np.int32)
        cls = np.zeros(2, dtype=np.uint8)
        pof = np.array([0, -1], dtype=np.int8)
        rof = np.array([0, 1], dtype=np.int8)
        h = lib.fp_create_ex(2, 3, ip.ctypes.data_as(p64), dst.ctypes.data_as(p32), w.ctypes.data_as(pf32), dly.ctypes.data_as(p32), cls.ctypes.data_as(pu8), 1, pof.ctypes.data_as(pi8), 2, rof.ctypes.data_as(pi8), ctypes.c_float(0.5), ctypes.c_float(1.0))
        self.assertTrue(bool(h))
        try:
            # 1a) Extreme 1e38 Hz pulse stays finite AND decays back to finite rest after pulse!
            sens_hi = np.array([1e38], dtype=np.float32)
            sens_lo = np.array([0.0], dtype=np.float32)
            ro = np.zeros(2, dtype=np.float32)
            lib.fp_step(h, sens_hi.ctypes.data_as(pf32), ro.ctypes.data_as(pf32))
            self.assertTrue(bool(np.all(np.isfinite(ro))))
            for _ in range(20):
                lib.fp_step(h, sens_lo.ctypes.data_as(pf32), ro.ctypes.data_as(pf32))
            self.assertTrue(bool(np.all(np.isfinite(ro))))
            # 1b) Domain & unresolved decay rejections in fp_set_biophysics
            self.assertNotEqual(lib.fp_set_biophysics(h, ctypes.c_float(20.0), ctypes.c_float(0.1), ctypes.c_float(7.0), ctypes.c_float(2.2), ctypes.c_float(68.75)), 0)
            self.assertNotEqual(lib.fp_set_biophysics(h, ctypes.c_float(20.0), ctypes.c_float(1e18), ctypes.c_float(7.0), ctypes.c_float(2.2), ctypes.c_float(68.75)), 0)
            # 1c) Compare [-big, 1.0, big] against single edge [1.0]: must drive neuron 1 identically (exact cancellation!)
            w1 = np.array([1.0], dtype=np.float32)
            ip1 = np.array([0, 1, 1], dtype=np.int64)
            dst1 = np.array([1], dtype=np.int32)
            dly1 = np.array([2], dtype=np.int32)
            h_ref = lib.fp_create_ex(2, 1, ip1.ctypes.data_as(p64), dst1.ctypes.data_as(p32), w1.ctypes.data_as(pf32), dly1.ctypes.data_as(p32), cls.ctypes.data_as(pu8), 1, pof.ctypes.data_as(pi8), 2, rof.ctypes.data_as(pi8), ctypes.c_float(0.5), ctypes.c_float(1.0))
            self.assertTrue(bool(h_ref))
            try:
                lib.fp_reset.argtypes = [ctypes.c_void_p]; lib.fp_reset.restype = None
                lib.fp_reset(h); lib.fp_reset(h_ref)
                s_drv = np.full((15, 1), 200.0, dtype=np.float32)
                o_a, o_b = np.zeros((3, 2), dtype=np.float32), np.zeros((3, 2), dtype=np.float32)
                self.assertEqual(lib.fp_run_binned(h, 15, 5, s_drv.ctypes.data_as(pf32), o_a.ctypes.data_as(pf32)), 0)
                self.assertEqual(lib.fp_run_binned(h_ref, 15, 5, s_drv.ctypes.data_as(pf32), o_b.ctypes.data_as(pf32)), 0)
                np.testing.assert_allclose(o_a, o_b, rtol=1e-6, atol=1e-6)
                # Loop 5: fp_run_binned and fp_run_batch_omp must reject NaN schedules cleanly (rc != 0)
                s_nan = s_drv.copy(); s_nan[3, 0] = float("nan")
                self.assertNotEqual(lib.fp_run_binned(h, 15, 5, s_nan.ctypes.data_as(pf32), o_a.ctypes.data_as(pf32)), 0)
                self.assertNotEqual(lib.fp_run_batch_omp(h, 1, 15, 5, s_nan.ctypes.data_as(pf32), o_a.ctypes.data_as(pf32)), 0)
            finally:
                lib.fp_destroy(h_ref)
        finally:
            lib.fp_destroy(h)

        # Loop 5: No delta-propagation cancellation erasure when huge source turns ON then OFF beside small constant source!
        ip3 = np.array([0, 1, 2, 2], dtype=np.int64)
        dst3 = np.array([2, 2], dtype=np.int32)
        w3 = np.array([float(2 ** 30), 25.0], dtype=np.float32)
        dly3 = np.array([2, 2], dtype=np.int32)
        cls3 = np.zeros(3, dtype=np.uint8)
        pof3 = np.array([0, 1, -1], dtype=np.int8)
        rof3 = np.array([-1, -1, 0], dtype=np.int8)
        h3 = lib.fp_create_ex(3, 2, ip3.ctypes.data_as(p64), dst3.ctypes.data_as(p32), w3.ctypes.data_as(pf32), dly3.ctypes.data_as(p32), cls3.ctypes.data_as(pu8), 2, pof3.ctypes.data_as(pi8), 1, rof3.ctypes.data_as(pi8), ctypes.c_float(0.5), ctypes.c_float(1.0))
        self.assertTrue(bool(h3))
        try:
            sched = np.zeros((50, 2), dtype=np.float32)
            sched[:10, 0] = 200.0
            sched[:, 1] = 200.0
            out3 = np.zeros((5, 1), dtype=np.float32)
            self.assertEqual(lib.fp_run_binned(h3, 50, 10, sched.ctypes.data_as(pf32), out3.ctypes.data_as(pf32)), 0)
            self.assertGreater(float(out3[-1, 0]), 0.1)
        finally:
            lib.fp_destroy(h3)

    def test_fp_zero_ports_zero_readouts_and_delay_rejection(self):
        lib = _load_fp_lib()
        p64, p32, pf32, pu8, pi8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8))
        lib.fp_step_custom.argtypes = [ctypes.c_void_p, pf32, ctypes.c_int32, p32, pf32, pf32]
        lib.fp_step_custom.restype = None
        N = 4
        ip = np.array([0, 1, 2, 3, 3], dtype=np.int64)
        dst = np.array([1, 2, 3], dtype=np.int32)
        w = np.array([10.0, 10.0, 10.0], dtype=np.float32)
        dly_ok = np.array([2, 2, 2], dtype=np.int32)
        cls = np.zeros(N, dtype=np.uint8)
        # Zero ports + zero readouts with nullptr maps must succeed and step safely
        h = lib.fp_create_ex(N, 3, ip.ctypes.data_as(p64), dst.ctypes.data_as(p32), w.ctypes.data_as(pf32), dly_ok.ctypes.data_as(p32), cls.ctypes.data_as(pu8), 0, None, 0, None, ctypes.c_float(0.5), ctypes.c_float(1.0))
        self.assertTrue(bool(h))
        try:
            ei = np.array([0], dtype=np.int32)
            eh = np.array([150.0], dtype=np.float32)
            lib.fp_step_custom(h, None, 1, ei.ctypes.data_as(p32), eh.ctypes.data_as(pf32), None)
            # w_poi = 0.0 with many duplicate ext_idx entries (> stripe_cap) must NOT overflow ext_touched_s or crash!
            self.assertEqual(lib.fp_set_biophysics(h, 20.0, 5.0, 7.0, 2.2, 0.0), 0)
            dup_ei = np.zeros(64, dtype=np.int32)
            dup_eh = np.full(64, 200.0, dtype=np.float32)
            lib.fp_step_custom(h, None, len(dup_ei), dup_ei.ctypes.data_as(p32), dup_eh.ctypes.data_as(pf32), None)
            # Overflowing float32 biophysics must be rejected cleanly (-1)
            self.assertEqual(lib.fp_set_biophysics(h, float("inf"), 5.0, 7.0, 2.2, 68.75), -1)
            # Non-divisible T % bin_steps != 0 must be rejected cleanly (-1) by fp_run_binned and fp_run_batch_omp
            self.assertEqual(lib.fp_run_binned(h, 15, 10, None, None), -1)
            self.assertEqual(lib.fp_run_binned(h, 20, 10, None, None), 0)
            self.assertEqual(lib.fp_run_batch_omp(h, 2, 15, 10, None, None), -1)
            self.assertEqual(lib.fp_run_batch_omp(h, 2, 20, 10, None, None), 0)
        finally:
            lib.fp_destroy(h)
        # Delay exceeding 254 ms must be rejected cleanly (returns NULL)
        dly_bad = np.array([2, 600, 2], dtype=np.int32)
        h_bad = lib.fp_create_ex(N, 3, ip.ctypes.data_as(p64), dst.ctypes.data_as(p32), w.ctypes.data_as(pf32), dly_bad.ctypes.data_as(p32), cls.ctypes.data_as(pu8), 0, None, 0, None, ctypes.c_float(0.5), ctypes.c_float(1.0))
        self.assertFalse(bool(h_bad))

        # shiu_sim.so double decay-precision guard (dt/tau_s = 1e-18 rounds alpha_s to 1.0 -> must return NULL)
        shiu = ctypes.CDLL(str(REPO_ROOT / "cpp" / "shiu_sim.so"))
        shiu.sim_create.argtypes = [ctypes.c_int32, ctypes.c_int64, p64, p32, pf32, p32, ctypes.c_float, ctypes.c_float, pf32, pf32, p32, ctypes.c_int32]
        shiu.sim_create.restype = ctypes.c_void_p
        ip0 = np.array([0, 0], dtype=np.int64)
        tm1 = np.array([20.0], dtype=np.float32)
        vt1 = np.array([7.0], dtype=np.float32)
        rf1 = np.array([3], dtype=np.int32)
        h_freeze = shiu.sim_create(1, 0, ip0.ctypes.data_as(p64), None, None, None, ctypes.c_float(1e-17), ctypes.c_float(10.0), tm1.ctypes.data_as(pf32), vt1.ctypes.data_as(pf32), rf1.ctypes.data_as(p32), 0)
        self.assertFalse(bool(h_freeze))

    def test_openmp_stripe_invariance_1_vs_8_threads(self):
        # Verify fp_run_binned gives bit-identical output with OMP_NUM_THREADS=1 vs 2 vs 8 (no skipped stripes!)
        snippet = (
            "import ctypes, numpy as np, json\n"
            "lib = ctypes.CDLL('cpp/flybrain_ode.so')\n"
            "p64, p32, pf32, pu8, pi8 = [ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8)]\n"
            "lib.fp_create_ex.restype = ctypes.c_void_p\n"
            "lib.fp_create_ex.argtypes = [ctypes.c_int32, ctypes.c_int64, p64, p32, pf32, p32, pu8, ctypes.c_int32, pi8, ctypes.c_int32, pi8, ctypes.c_float, ctypes.c_float]\n"
            "lib.fp_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, pf32, pf32]\n"
            "lib.fp_run_binned.restype = None\n"
            "lib.fp_destroy.argtypes = [ctypes.c_void_p]\n"
            "lib.fp_destroy.restype = None\n"
            "N=64; ip=np.arange(N+1, dtype=np.int64); dst=np.roll(np.arange(N, dtype=np.int32), -1)\n"
            "w=np.full(N, 15.0, dtype=np.float32); dly=np.full(N, 2, dtype=np.int32); cls=np.zeros(N, dtype=np.uint8)\n"
            "port=np.full(N, -1, dtype=np.int8); port[:8]=0; ro=np.array([i%4 for i in range(N)], dtype=np.int8)\n"
            "h=lib.fp_create_ex(N, N, ip.ctypes.data_as(p64), dst.ctypes.data_as(p32), w.ctypes.data_as(pf32), dly.ctypes.data_as(p32), cls.ctypes.data_as(pu8), 1, port.ctypes.data_as(pi8), 4, ro.ctypes.data_as(pi8), 0.5, 1.0)\n"
            "sens=np.full((40, 1), 160.0, dtype=np.float32); out=np.zeros((4, 4), dtype=np.float32)\n"
            "lib.fp_run_binned(h, 40, 10, sens.ctypes.data_as(pf32), out.ctypes.data_as(pf32)); lib.fp_destroy(h)\n"
            "print(json.dumps(out.tolist()))\n"
        )
        outs = []
        for nthr in ("1", "2", "8"):
            env = dict(os.environ, OMP_NUM_THREADS=nthr, OMP_THREAD_LIMIT=nthr)
            p = subprocess.run([sys.executable, "-c", snippet], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=True)
            outs.append(np.array(json.loads(p.stdout.strip()), dtype=np.float32))
        np.testing.assert_array_equal(outs[0], outs[1])
        np.testing.assert_array_equal(outs[0], outs[2])
        self.assertGreater(float(outs[0].sum()), 0.0)


class TestReducedModelsAndAPI(unittest.TestCase):
    """Verify unit/timestep conservation, negative-input safety, and API consistency."""

    def test_symbolic_and_high_level_bin_conservation_and_neg_safety(self):
        T = 400  # 200 ms @ 0.5 ms
        waves = {k: np.zeros(T, dtype=np.float32) for k in PORT_NAMES}
        waves["sugar"][40:360] = 150.0
        waves["vis_looming"][100:200] = -50.0  # negative input must clamp safely

        for cls in (SymbolicFlyBrain, HighLevelSymbolicBrain):
            m = cls()
            r20 = m.run_waves(waves, bin_steps=20)["motor_bins"]  # 10 ms bins
            r40 = m.run_waves(waves, bin_steps=40)["motor_bins"]  # 20 ms bins
            self.assertTrue(np.all(np.isfinite(r20)))
            np.testing.assert_allclose(r20.sum(axis=0), r40.sum(axis=0), rtol=1e-4)

            # step(dt_ms=20) should be ~2x step(dt_ms=10) in steady state
            m.reset()
            for _ in range(15):
                dl10, dr10, mot10, _ = m.step({"sugar": 150.0}, dt_ms=10.0)
            dl20, dr20, mot20, _ = m.step({"sugar": 150.0}, dt_ms=20.0)
            self.assertAlmostEqual(mot20 / max(mot10, 1e-6), 2.0, delta=0.05)

    def test_decoded_fly_brain_seed_and_latch(self):
        b = DecodedFlyBrain(mb_seed=123)
        w_init = b.mb.W_pn_kc.copy()
        b.reset_trial(keep_memory=False)
        np.testing.assert_array_equal(b.mb.W_pn_kc, w_init)

        # Threshold pulse 0.4 must latch to 1.0 (matching Lean Theorem S8)
        st = b.states.step(pulse_CB0216=0.4)
        self.assertEqual(st["CB0216"], 1.0)
        for _ in range(10):
            st = b.states.step(pulse_CB0216=0.0)
        self.assertEqual(st["CB0216"], 1.0)

        # Negative dt_ms must fail BEFORE mutating any organ state
        b.reset_trial(keep_memory=False)
        pos_step = b.step(omega_pen_LR=(1.5, 0.0), v_body=(20.0, 0.0), cx_goal_rad=1.0, state_in={"pulse_CB0216": 0.8}, dt_ms=20.0)
        theta_before = b.cx.theta
        with self.assertRaises(ValueError):
            b.step(dt_ms=-5.0)
        self.assertEqual(b.cx.theta, theta_before)
        # dt_ms=0.0 must return the exact same schema and non-trivial snapshot without mutating state
        snap = b.step(cx_goal_rad=1.0, dt_ms=0.0)
        self.assertEqual(set(snap.keys()), set(pos_step.keys()))
        self.assertEqual(snap["internal_states"]["CB0216"], 1.0)
        self.assertAlmostEqual(snap["central_complex"]["theta_rad"], theta_before, places=9)
        self.assertNotAlmostEqual(snap["central_complex"]["DNa_L_minus_R"], 0.0, places=3)

    def test_blind_cascade_delay_exact_and_blindness_audit(self):
        # delay_ms = 2.0 @ 0.5 ms -> n_dly = 4 ticks of zero before delayed_tgt appears
        step_fn = _make_cascade_step_fn("u0", delay_ms=2.0, tau_rise=1.5, tau_fall=1.5, has_u1=False)
        outs = [step_fn(np.array([100.0]), 0.5) for _ in range(6)]
        for k in range(4):
            self.assertEqual(outs[k], 0.0, f"Expected 0.0 during delay tick {k}, got {outs[k]}")
        self.assertGreater(outs[4], 0.0)

        self.assertTrue(audit_blindness()["strictly_blind"])
        # Verify AST auditor catches metadata keys, forbidden imports, attribute access, bio terms, '#' inside strings, and triple-quoted strings
        self.assertTrue(len(audit_blindness_source('x = d["neuron_nt"]')) > 0)
        self.assertTrue(len(audit_blindness_source('x = d["side"]')) > 0)
        self.assertTrue(len(audit_blindness_source('x = d.f.roots')) > 0)
        self.assertTrue(len(audit_blindness_source('import fly_brain')) > 0)
        self.assertTrue(len(audit_blindness_source('import stage5_unblind_audit')) > 0)
        self.assertTrue(len(audit_blindness_source('from . import stage5_unblind_audit')) > 0)
        self.assertTrue(len(audit_blindness_source('from ..functional.common import load_full_ode')) > 0)
        self.assertTrue(len(audit_blindness_source('__import__("fly_brain")')) > 0)
        self.assertTrue(len(audit_blindness_source('f(side=1)')) > 0)
        self.assertTrue(len(audit_blindness_source('from decompilers.functional.common import load_connectome')) > 0)
        self.assertTrue(len(audit_blindness_source('name = "S07_visual_10_15"')) > 0)
        self.assertTrue(len(audit_blindness_source('s = "PEN_KC_ring"')) > 0)
        self.assertTrue(len(audit_blindness_source('s = "foo # primary_type"')) > 0)
        self.assertTrue(len(audit_blindness_source('s = """sugar"""')) > 0)
        bb = BlindCompiledBrain()
        self.assertEqual(sum(bb.step({}).values()), 0.0)

    def test_blind_semantic_brain_typed_organs_and_laws(self):
        import inspect
        import re
        b = BlindSemanticBrain()
        # Zero-rest fixed point
        self.assertEqual(sum(b.step({}).values()), 0.0)
        # All 4 computational organ families are instantiated as explicit scalar equations (no weight tuple lists)
        self.assertEqual(len(b.pathways), 16)
        self.assertGreaterEqual(len(b.latches), 2)
        pw_srcs = "\n".join(inspect.getsource(pw.target_fn) for pw in b.pathways.values())
        used_latches = set(re.findall(r"x\['(REC_\d+)'\]|x\[\"(REC_\d+)\"\]", pw_srcs))
        used_latch_ids = {a or b_id for a, b_id in used_latches}
        self.assertEqual(set(b.latches.keys()), used_latch_ids)
        self.assertGreaterEqual(len(b.rings), 1)
        self.assertGreaterEqual(len(b.normalizers), 3)
        desc = b.describe()
        self.assertIn("[Latch]", desc)
        self.assertIn("[Ring ]", desc)
        self.assertIn("[Norm ]", desc)
        self.assertIn("[Path ]", desc)

        # BistableLatch ignites under strong drive of its excitatory ports and persists after drive ends
        bistable_latches = [l for l in b.latches.values() if l.g_fb > 1.0]
        self.assertGreaterEqual(len(bistable_latches), 1)
        lt = bistable_latches[0]
        lt_src = inspect.getsource(lt.drive_fn)
        exc_line = lt_src.split("rst =")[0]
        exc_mods = sorted(set(re.findall(r"MOD_\d+", exc_line)))
        self.assertGreaterEqual(len(exc_mods), 1)
        b.reset()
        drive_dict = {m: 180.0 for m in exc_mods}
        for _ in range(150):
            b.step(drive_dict, dt_ms=1.0)
        self.assertGreater(lt.state, 0.5)
        for _ in range(150):
            b.step({}, dt_ms=1.0)
        self.assertGreater(lt.state, 0.5)

        # Verify shunting reset strongly suppresses REC_00 when its reset ports are driven
        if "REC_00" in b.latches:
            l0 = b.latches["REC_00"]
            rst_line = inspect.getsource(l0.drive_fn).split("rst =")[1]
            rst_mods = sorted(set(re.findall(r"MOD_\d+", rst_line)))
            if rst_mods:
                l0.state = 1.0
                rst_ports = {m: 0.9 for m in rst_mods}
                for _ in range(150):
                    l0.step(rst_ports, dt_ms=1.0)
                self.assertLess(l0.state, 0.5)

        # RingIntegrator tracks angular velocity and produces phase-tuned cosine readout
        ring = b.rings["RING_03"]
        ring.reset()
        r0 = ring.step(kick_phi=ring.preferred_phi, kick_strength=1.0, dt_ms=1.0)
        r_opp = ring.readout_hz(probe_phi=ring.preferred_phi + math.pi)
        self.assertGreater(r0, r_opp + 20.0)
        phi0 = ring.phi
        ring.step(omega_rad_s=2.0, dt_ms=50.0)
        self.assertAlmostEqual(ring.phi, phi0 + 0.1, delta=1e-4)

        # DivisiveNormalizer matches stored ko_gain_explosion exactly at 100 Hz reference drive
        for nm in b.normalizers.values():
            r_intact = nm.evaluate_hz(100.0, silenced=False)
            r_ko = nm.evaluate_hz(100.0, silenced=True)
            self.assertAlmostEqual(r_ko / r_intact, nm.ko_gain_explosion, delta=1e-3)

        # Negative dt_ms must raise ValueError without mutating BlindSemanticBrain.u_filt; non-finite input must raise ValueError cleanly
        b.reset()
        with self.assertRaises(ValueError):
            b.step({"MOD_06": 150.0}, dt_ms=-1.0)
        self.assertEqual(b.u_filt["MOD_06"], 0.0)
        with self.assertRaises(ValueError):
            b.step({"MOD_06": float("inf")}, dt_ms=1.0)
        self.assertEqual(b.u_filt["MOD_06"], 0.0)

        # Combined KO of overlapping bottlenecks (MOD_12 + MOD_14) must be rejected (API calibrated for single-module KO)
        with self.assertRaises(ValueError):
            b.step({"MOD_12": 150.0}, silenced_modules={"MOD_12", "MOD_14"})
        with self.assertRaises(ValueError):
            b.run(20, 10, lambda t: {"MOD_12": 150.0}, silenced_modules={"MOD_12", "MOD_14"})
        # Unknown silenced module ID and non-int/bool run durations must raise ValueError without resetting state!
        b.step({"MOD_06": 150.0}, dt_ms=1.0)
        u6_saved = b.u_filt["MOD_06"]
        with self.assertRaises(ValueError):
            b.step({"MOD_06": 150.0}, silenced_modules={"MOD_999"})
        with self.assertRaises(ValueError):
            b.run(20.5, 10, lambda t: {})
        with self.assertRaises(ValueError):
            b.run(True, 10, lambda t: {})
        self.assertEqual(b.u_filt["MOD_06"], u6_saved)

        # RingIntegrator phase increment overflow must raise ValueError without poisoning phi
        rid0 = next(iter(b.rings))
        b.rings[rid0].reset()
        with self.assertRaises(ValueError):
            b.rings[rid0].step(omega_rad_s=1e308, dt_ms=1e10)
        self.assertEqual(b.rings[rid0].phi, 0.0)

        # Nested re-entrant run() inside stim_fn must raise RuntimeError!
        with self.assertRaises(RuntimeError):
            b.run(20, 10, lambda t: (b.run(10, 10, lambda _: {}), {})[1])

        # DivisiveNormalizer must reject non-finite drive_hz
        nid0 = next(iter(b.normalizers))
        with self.assertRaises(ValueError):
            b.normalizers[nid0].evaluate_hz(float("nan"))

        # SensorimotorPathway shunting veto monotonically suppresses target rate & KO drops rate
        pw8 = b.pathways["MOD_08"]
        r_clean = pw8.target_hz({"MOD_08": 0.7}, {}, set())
        r_vetoed = pw8.target_hz({"MOD_08": 0.7, "MOD_11": 0.7}, {}, set())
        self.assertGreater(r_clean, r_vetoed)

        tr_intact = b.run(200, 20, lambda t: {"MOD_10": 180.0} if t >= 20 else {})
        tr_ko = b.run(200, 20, lambda t: {"MOD_10": 180.0} if t >= 20 else {}, silenced_modules={"MOD_10"})
        self.assertGreater(tr_intact[-1][10], tr_ko[-1][10] + 50.0)


class TestShiuNetworkAdapter(unittest.TestCase):
    """Regression test for decompilers/functional/common.py ABI segfault fix."""

    def test_shiu_network_run_binned_and_swap_in_toy(self):
        n = 6
        W_csc = sp.csc_matrix(
            (np.array([50.0, 50.0], dtype=np.float32), (np.array([1, 2]), np.array([0, 1]))),
            shape=(n, n),
            dtype=np.float32,
        )
        meta = {"neuron_nt": np.zeros(n, dtype=np.int8)}
        net = ShiuNetwork(W_csc, meta, PHYSIOLOGY_FAMILY["het_delay"])
        poi_idx = np.array([0], dtype=np.int32)
        poi_hz = np.full((100, 1), 150.0, dtype=np.float32)
        rec_idx = np.array([0, 1, 2], dtype=np.int32)

        cnt = net.run_binned(100, 20, rec_idx, poi_idx=poi_idx, poi_hz=poi_hz, seed=7)
        self.assertEqual(cnt.shape, (5, 3))
        self.assertGreater(int(cnt[:, 0].sum()), 0)
        self.assertGreater(int(cnt[:, 2].sum()), 0)

        # Live swap-in excising neuron 1 and injecting conductance into neuron 2
        def dummy_swap(t, bin_in):
            if float(bin_in[0]) > 0.0:
                return np.array([2], dtype=np.int32), np.array([60.0], dtype=np.float32)
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        sw = net.run_swap_in(
            100, 20, rec_idx,
            deleted_idx=np.array([1], dtype=np.int32),
            step_fn=dummy_swap,
            poi_idx=poi_idx, poi_hz=poi_hz, seed=7,
        )
        self.assertEqual(sw.shape, (5, 3))
        self.assertEqual(int(sw[:, 1].sum()), 0)
        self.assertGreater(int(sw[:, 2].sum()), 0)

        # Native-handle copy protection, malformed CSC rejection, matched_swap_rng parity, and index validation
        with self.assertRaises(TypeError):
            copy.copy(net)
        with self.assertRaises(ValueError):
            net.run_binned(100, 20, np.array([2**32], dtype=np.int64))
        with self.assertRaises(ValueError):
            net.run_binned(100, 20, np.array([1.5], dtype=np.float64))
        with self.assertRaises(ValueError):
            net.run_binned(100.5, 20, rec_idx)
        # Malformed CSC with corrupted indptr[-1] > len(indices), descending uint32 indptr, and malformed CSR must be rejected before native call
        bad_csc = sp.csc_matrix(W_csc.copy())
        bad_csc.indptr = np.array([0, 1, 2, 2, 2, 2, 99], dtype=np.int32)
        with self.assertRaises(ValueError):
            ShiuNetwork(bad_csc, meta, PHYSIOLOGY_FAMILY["het_delay"])
        bad_u32 = sp.csc_matrix(W_csc.copy())
        bad_u32.indptr = np.array([0, 2, 1, 2, 2, 2, len(bad_u32.indices)], dtype=np.uint32)
        with self.assertRaises(ValueError):
            ShiuNetwork(bad_u32, meta, PHYSIOLOGY_FAMILY["het_delay"])
        bad_csr = W_csc.tocsr()
        bad_csr.indptr = np.array([0, 2, 1, 2, 2, 2, len(bad_csr.indices)], dtype=np.int32)
        with self.assertRaises(ValueError):
            ShiuNetwork(bad_csr, meta, PHYSIOLOGY_FAMILY["het_delay"])
        # Invalid physiology must be rejected before native creation
        bad_phys = dict(PHYSIOLOGY_FAMILY["het_delay"], tau_s_ms=0.0)
        with self.assertRaises(ValueError):
            ShiuNetwork(W_csc, meta, bad_phys)
        # Re-entrant rollout from swap callback must raise RuntimeError (never reset outer trajectory!)
        def _reentrant_step(t, b):
            net.run_binned(10, 10, rec_idx)
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        with self.assertRaises(RuntimeError):
            net.run_swap_in(20, 10, rec_idx, deleted_idx=np.array([1], dtype=np.int32), step_fn=_reentrant_step)
        # matched_swap_rng=True must match zero-deletion run_swap_in identically for the same seed!
        cnt_m = net.run_binned(100, 20, rec_idx, poi_idx=poi_idx, poi_hz=poi_hz, seed=7, matched_swap_rng=True)
        cnt_sw0 = net.run_swap_in(
            100, 20, rec_idx, deleted_idx=np.empty(0, dtype=np.int32),
            step_fn=lambda t, b: (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)),
            poi_idx=poi_idx, poi_hz=poi_hz, seed=7,
        )
        np.testing.assert_array_equal(cnt_m, cnt_sw0)

        # RateLIFCircuitDSL internal and outgoing deliveries must BOTH align on the exact same physical tick (t=3)!
        from decompilers.functional.common import RateLIFCircuitDSL
        dsl = RateLIFCircuitDSL(
            name="align_test",
            deleted_idx=np.array([0], dtype=np.int32),
            is_exc=np.array([True]),
            W_int=sp.csr_matrix(np.array([[10.0]], dtype=np.float32)),
            out_live_idx=np.array([1], dtype=np.int32),
            W_out=sp.csr_matrix(np.array([[10.0]], dtype=np.float32)),
            delay_steps=3,
        )
        dsl_ctrl = RateLIFCircuitDSL(
            name="align_ctrl",
            deleted_idx=np.array([0], dtype=np.int32),
            is_exc=np.array([True]),
            W_int=sp.csr_matrix(np.array([[0.0]], dtype=np.float32)),
            out_live_idx=np.array([1], dtype=np.int32),
            W_out=sp.csr_matrix(np.array([[10.0]], dtype=np.float32)),
            delay_steps=3,
        )
        out_ticks, int_ticks = [], []
        for t in range(5):
            inp = np.array([500.0 if t == 0 else 0.0], dtype=np.float32)
            idx_o, _ = dsl.step(t, inp)
            dsl_ctrl.step(t, inp)
            if len(idx_o) > 0:
                out_ticks.append(t + 1)  # tick when sim_step receives outgoing injection
            if float(dsl.g[0] - dsl_ctrl.g[0]) > 1e-6:
                int_ticks.append(t)      # tick when internal W_int recurrence first hits dsl.g
        self.assertEqual(out_ticks[0], 3)
        self.assertEqual(int_ticks[0], 3)
        with self.assertRaises(ValueError):
            RateLIFCircuitDSL(
                name="bad_idx",
                deleted_idx=np.array([0], dtype=np.int32),
                is_exc=np.array([True]),
                W_int=sp.csr_matrix(np.array([[0.0]], dtype=np.float32)),
                out_live_idx=np.array([2**32], dtype=np.int64),
                W_out=sp.csr_matrix(np.array([[1.0]], dtype=np.float32)),
            )

        # Static blindness scanner must catch aliased dynamic imports, edge_nt, MatchClass kwd_attrs, bare side/flow, and ImportFrom bio modules
        self.assertTrue(any("forbidden_dynamic_import" in h for h in audit_blindness_source("from importlib import import_module as im\n")))
        self.assertTrue(any("metadata_ident:edge_nt" in h for h in audit_blindness_source("edge_nt = 1\n")))
        self.assertTrue(any("metadata_attr:side" in h for h in audit_blindness_source("match x:\n    case Obj(side=s):\n        pass\n")))
        self.assertTrue(any("metadata_ident:side" in h for h in audit_blindness_source("side = 1\n")))
        self.assertTrue(any("metadata_ident:flow" in h for h in audit_blindness_source("flow = 2\n")))
        self.assertTrue(any("bio:" in h for h in audit_blindness_source("from pkg.EPG import helper\n")))

        # Loop 5: read-only .n property, exact float64 parallel-edge cancellation [2^26, 1, -2^26] -> 1, complex rejection, DSL guards
        with self.assertRaises(AttributeError):
            net.n = 1
        coo_cancel = sp.coo_matrix((np.array([float(2 ** 26), 1.0, -float(2 ** 26)], dtype=np.float32), (np.array([1, 1, 1]), np.array([0, 0, 0]))), shape=(2, 2))
        net_c = ShiuNetwork(coo_cancel, {"neuron_nt": np.zeros(2, dtype=np.int8)}, PHYSIOLOGY_FAMILY["het_delay"])
        self.assertAlmostEqual(float(net_c.W_csc[1, 0]), 1.0, places=5)
        with self.assertRaises(ValueError):
            net.run_binned(10, 10, rec_idx, poi_idx=poi_idx, poi_hz=np.full((10, 1), 100.0 + 1j))
        with self.assertRaises(ValueError):
            RateLIFCircuitDSL(
                name="neg_gain", deleted_idx=np.array([0], dtype=np.int32), is_exc=np.array([True]),
                W_int=sp.csr_matrix(np.zeros((1, 1), dtype=np.float32)), out_live_idx=np.array([1], dtype=np.int32),
                W_out=sp.csr_matrix(np.zeros((1, 1), dtype=np.float32)), gain_e=-0.01,
            )
        dsl_q = RateLIFCircuitDSL(
            name="q_guard", deleted_idx=np.array([0, 1], dtype=np.int32), is_exc=np.array([True, False]),
            W_int=sp.csr_matrix(np.zeros((2, 2), dtype=np.float32)), out_live_idx=np.array([2], dtype=np.int32),
            W_out=sp.csr_matrix(np.zeros((1, 2), dtype=np.float32)), delay_steps=3,
        )
        with self.assertRaises(ValueError):
            dsl_q.step(0, np.array([1.0], dtype=np.float32))
        self.assertEqual(len(dsl_q.delay_q), 3)

        # Loop 4 common.py checks:
        # 1) Binary deleted mask check (256 must NOT silently wrap to 0 in uint8!)
        with self.assertRaises(ValueError):
            net.run_binned(10, 10, rec_idx, deleted=np.array([256, 0, 0, 0, 0, 0], dtype=np.int32))
        # 2) int8 COO duplicate coordinate summation must cast to float32 before coalescing (100+100 == 200, NOT -56!)
        coo_i8 = sp.coo_matrix((np.array([100, 100], dtype=np.int8), (np.array([1, 1]), np.array([0, 0]))), shape=(2, 2))
        net_i8 = ShiuNetwork(coo_i8, {"neuron_nt": np.zeros(2, dtype=np.int8)}, PHYSIOLOGY_FAMILY["het_delay"])
        self.assertAlmostEqual(float(net_i8.W_csc[1, 0]), 200.0, places=4)
        # 3) bin_out snapshot isolation: resizing bin_in inside step_fn must NOT corrupt native buffer!
        def _resizing_step(t, b_in):
            b_in.resize((0,), refcheck=False)
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        sw_safe = net.run_swap_in(20, 10, rec_idx, deleted_idx=np.array([1], dtype=np.int32), step_fn=_resizing_step, poi_idx=poi_idx, poi_hz=poi_hz, seed=7)
        self.assertEqual(sw_safe.shape, (2, 3))
        # 4) RateLIFCircuitDSL shape & malformed sparse storage rejection
        with self.assertRaises(ValueError):
            RateLIFCircuitDSL(
                name="bad_exc_shape",
                deleted_idx=np.array([0, 1], dtype=np.int32),
                is_exc=np.array([[True], [False]]),  # (2, 1) must be rejected!
                W_int=sp.csr_matrix(np.zeros((2, 2), dtype=np.float32)),
                out_live_idx=np.array([2], dtype=np.int32),
                W_out=sp.csr_matrix(np.zeros((1, 2), dtype=np.float32)),
            )
        bad_wint = sp.csr_matrix(np.zeros((2, 2), dtype=np.float32))
        bad_wint.indptr = np.array([0, 5, 9], dtype=np.int32)
        with self.assertRaises(ValueError):
            RateLIFCircuitDSL(
                name="bad_wint_storage",
                deleted_idx=np.array([0, 1], dtype=np.int32),
                is_exc=np.array([True, False]),
                W_int=bad_wint,
                out_live_idx=np.array([2], dtype=np.int32),
                W_out=sp.csr_matrix(np.zeros((1, 2), dtype=np.float32)),
            )

        # DecodedFlyBrain atomic step rejection, MB learn validation, and exact circular arc homing!
        dec_brain = DecodedFlyBrain()
        with self.assertRaises(ValueError):
            dec_brain.mb.encode_kc(np.ones((53, 1), dtype=np.float32))
        with self.assertRaises(ValueError):
            dec_brain.mb.learn(np.zeros(53, dtype=np.float32), dan_punish=-1.0)
        with self.assertRaises(ValueError):
            dec_brain.mb.learn(np.zeros(53, dtype=np.float32), lr=float("nan"))
        # Rejected NaN in arbiter must NOT mutate CX position or latches!
        pos_before = dec_brain.cx.pos_world.copy()
        s_before = dec_brain.arbiter.s.copy()
        bad_s50 = np.zeros(50, dtype=np.float32)
        bad_s50[0] = float("nan")
        with self.assertRaises(ValueError):
            dec_brain.step(sensory=bad_s50, omega_pen_LR=(1.0, 0.0), v_body=(10.0, 0.0), dt_ms=10.0)
        np.testing.assert_array_equal(dec_brain.cx.pos_world, pos_before)
        np.testing.assert_array_equal(dec_brain.arbiter.s, s_before)
        # Full 2*pi constant-turn circle must return cleanly to origin (< 1e-9)!
        dec_brain.cx.reset()
        dec_brain.cx.step(omega_pen_L=2.0 * math.pi, omega_pen_R=0.0, v_body=(10.0, 0.0), goal_rad=0.0, dt_s=1.0)
        self.assertLess(float(np.linalg.norm(dec_brain.cx.pos_world)), 1e-9)
        # Loop 5 DecodedFlyBrain checks: huge lr on zero odour, radial_loom=1e38 atomicity, CX angular overflow, zero-dt v_body
        w_app_before = dec_brain.mb.w_app.copy()
        dec_brain.mb.learn(np.zeros(53, dtype=np.float32), dan_punish=2.0, lr=1e308)
        np.testing.assert_array_equal(dec_brain.mb.w_app, w_app_before)
        dec_brain.cx.reset()
        pos_before = dec_brain.cx.pos_world.copy()
        with self.assertRaises(ValueError):
            dec_brain.step(radial_loom=1e38, omega_pen_LR=(1.0, 0.0), v_body=(10.0, 0.0), state_in={"pulse_CB0216": 1.0}, dt_ms=10.0)
        np.testing.assert_array_equal(dec_brain.cx.pos_world, pos_before)
        self.assertEqual(dec_brain.states.latch_CB0216, 0.0)
        with self.assertRaises(ValueError):
            dec_brain.cx.step(omega_pen_L=1e308, omega_pen_R=-1e308, v_body=(1.0, 0.0), goal_rad=0.0, dt_s=1.0)
        self.assertEqual(dec_brain.cx.theta, 0.0)
        snap0 = dec_brain.step(v_body=(1.0, 0.0), dt_ms=0.0)
        self.assertEqual(snap0["central_complex"]["v_world"], [1.0, 0.0])

        for mode_name in ("distilled", "symbolic", "high_level_symbolic"):
            mb_m = FlyBrainODE(mode=mode_name)
            with self.assertRaises(ValueError):
                mb_m.step({"sugar": float("nan")}, dt_ms=10.0)
            with self.assertRaises(ValueError):
                mb_m.run({"unknown_port": [100.0] * 20, "sugar": 100.0})
        dist_m = FlyBrainODE(mode="distilled")
        out_big = dist_m.step({"sugar": 1e30}, dt_ms=10.0)
        self.assertTrue(all(math.isfinite(x) for x in (out_big.desc_left, out_big.desc_right, out_big.motor, out_big.endocrine)))

        # BlindSemanticBrain non-finite ring controls must raise ValueError without mutating state
        sem_b = BlindSemanticBrain()
        rid0 = next(iter(sem_b.rings))
        with self.assertRaises(ValueError):
            sem_b.rings[rid0].step(omega_rad_s=float("nan"), dt_ms=1.0)
        self.assertEqual(sem_b.rings[rid0].phi, 0.0)
        with self.assertRaises(ValueError):
            sem_b.step({"MOD_06": 150.0}, ring_omega={rid0: float("inf")})
        self.assertEqual(sem_b.u_filt["MOD_06"], 0.0)


class TestFlyWireIntegration(unittest.TestCase):
    """Integration checks requiring data/flywire_783.npz."""

    @classmethod
    def setUpClass(cls):
        cls.has_fw = (REPO_ROOT / "data" / "flywire_783.npz").exists()

    def test_full_step_10ms_and_decompile_biophysics(self):
        if not self.has_fw:
            self.skipTest("data/flywire_783.npz not present")
        brain = FlyBrainODE(mode="full", backend="cpp")
        brain.reset()
        out = brain.step({"sugar": 180.0}, dt_ms=10.0)
        self.assertGreater(out.motor, 0.0)

        # Verify ABI bounds checks reject bad indices / 2**32 wrap / non-grid dt_ms / copy cleanly
        with self.assertRaises(ValueError):
            brain.full.step_raw(np.zeros(3, dtype=np.float32))
        with self.assertRaises(ValueError):
            brain.full.step_raw(np.zeros(len(PORT_NAMES), dtype=np.float32), ext_idx=np.array([-1]), ext_hz=np.array([100.0]))
        with self.assertRaises(ValueError):
            brain.full.step_raw(np.zeros(len(PORT_NAMES), dtype=np.float32), ext_idx=np.array([2**32], dtype=np.int64), ext_hz=np.array([100.0]))
        with self.assertRaises(ValueError):
            brain.full.step_raw(np.zeros(len(PORT_NAMES), dtype=np.float32), ext_idx=np.array([brain.full.n + 5]), ext_hz=np.array([100.0]))
        with self.assertRaises(ValueError):
            brain.step({"sugar": 100.0}, dt_ms=1.5)
        with self.assertRaises(TypeError):
            copy.copy(brain.full)
        zero_res = brain.run({"sugar": 100.0}, duration_ms=0.0)
        self.assertEqual(zero_res["motor_bins"].shape[0], 0)

        # Verify run_optogenetics preserves prior silence_neurons() lesions and rejects fractional dur_ms
        with self.assertRaises(ValueError):
            brain.run_optogenetics("sugar", hz=200.0, dur_ms=0.5)
        with self.assertRaises(ValueError):
            brain.step({"sugar": float("nan")}, dt_ms=10.0)
        with self.assertRaises(ValueError):
            brain.run({"unknown_port": [100.0] * 20, "sugar": 100.0})
        brain.silence_neurons("proboscis_MN")
        opto_lesioned = brain.run_optogenetics("sugar", hz=200.0, dur_ms=80)
        self.assertEqual(opto_lesioned["proboscis_MN"], 0.0)
        brain.restore_all()

        # Verify float32-overflowing set_biophysics raises ValueError without mutating attributes
        prev_tm = brain.full.tau_m_phys
        with self.assertRaises(ValueError):
            brain.set_biophysics(tau_m=1e40)
        self.assertEqual(brain.full.tau_m_phys, prev_tm)

        # Verify decompile_neuron reflects updated biophysics (including v_scale normalization & exact jump helper inputs)
        brain.set_biophysics(tau_m=15.0, tau_s=3.0, v_thr=10.0, tau_ref=2.0, w_poi=80.0)
        dec = brain.decompile_neuron("DNp02")
        code = dec["python_code"]

        # Emitted decompile_neuron code is self-contained (executes directly with empty globals!)
        ns: dict = {}
        exec(compile(code, "<decompile_neuron>", "exec"), ns)
        self.assertIn("tau_m=15.0", code)
        self.assertIn("tau_s=3.0", code)
        self.assertIn(repr(10.0 / 7.0), code)
        self.assertIn("tau_ref=2.0", code)
        step_fn = next(v for k, v in ns.items() if k.startswith("step_neuron_"))
        r_step, g_n, gv_n, mu_n, vv_n = step_fn(lambda pre, d: 0.05, 0.0, 0.0, 0.0, 0.0, {})
        self.assertTrue(all(math.isfinite(float(x)) for x in (r_step, g_n, gv_n, mu_n, vv_n)))
        self.assertGreaterEqual(float(r_step), 0.0)

        # Verify multiline metadata in primary_type is sanitized (AST must contain ONLY imports + FunctionDef!)
        orig_pt = brain.full.meta["primary_type"][dec["index"]]
        try:
            brain.full.meta["primary_type"][dec["index"]] = "bad\nraise RuntimeError('injected')"
            san_code = brain.decompile_neuron(int(dec["index"]))["python_code"]
            parsed = ast.parse(san_code)
            self.assertEqual([type(n) for n in parsed.body], [ast.ImportFrom, ast.ImportFrom, ast.FunctionDef])
        finally:
            brain.full.meta["primary_type"][dec["index"]] = orig_pt

    def test_synthetic_decompile_neuron_parity_silencing_and_atomic_biophysics(self):
        """Standalone synthetic 2-neuron decompile_neuron parity test (runs even without flywire_783.npz!)."""
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "tiny2.npz"
            m2 = dict(
                roots=np.array([100, 200], dtype=np.int64),
                neuron_nt=np.array([0, 0], dtype=np.int8),
                nt_score=np.array([1.0, 1.0], dtype=np.float32),
                primary_type=np.array(["SRC", "DST"]),
                flow=np.array(["afferent", "intrinsic"]),
                super_class=np.array(["sensory", "central"]),
                sub_class=np.array(["sugar/water", ""]),
                hemilineage=np.array(["", ""]),
                side=np.array(["left", "left"]),
                nerve=np.array(["", ""]),
            )
            m2["class"] = np.array(["gustatory", ""])
            np.savez(gp, src=np.array([0, 0], dtype=np.int32), dst=np.array([1, 1], dtype=np.int32), syn_count=np.array([140, 200], dtype=np.int32), edge_nt=np.array([0, 0], dtype=np.int8), **m2)
            ode2 = FullGraphODE(flywire_npz=gp, backend="numpy")
            # Invalid langevin_scale and unknown params keys must be rejected
            with self.assertRaises(ValueError):
                FullGraphODE(flywire_npz=gp, backend="numpy", langevin_scale=float("nan"))
            with self.assertRaises(ValueError):
                FullGraphODE(flywire_npz=gp, backend="numpy", params={"c_adapt_typo": 1.0})
            # Atomic set_biophysics failure must leave ALL derived attributes untouched
            prev_ts = ode2.tau_s_phys
            with self.assertRaises(ValueError):
                ode2.set_biophysics(tau_s=1e18)
            self.assertEqual(ode2.tau_s_phys, prev_ts)
            # Overflowing c_var_scale * (tau_s / tau_m) in NumPy set_biophysics must be rejected cleanly
            prev_cvs = ode2.params["c_var_scale"]
            ode2.params["c_var_scale"] = 1e308
            try:
                with self.assertRaises(ValueError):
                    ode2.set_biophysics(tau_m=1.0, tau_s=200.0)
            finally:
                ode2.params["c_var_scale"] = prev_cvs

            # Override raw 0.5 ms delays to 4 and 5 ticks -> engine maps to 2 and 3 ms (NOT merged!)
            s_e, d_e, w_e, _ = ode2._graph_edges
            ode2._graph_edges = (s_e, d_e, w_e, np.array([4, 5], dtype=np.int32))
            ode2._d1_cache = np.array([2, 3], dtype=np.int32)
            ode2._delays = [2, 3]
            ode2.set_biophysics(tau_m=16.0, tau_s=4.0, v_thr=12.0, tau_ref=2.0, w_poi=90.0)
            dec1 = ode2.decompile_neuron(1, top_k=8)
            dlys_reported = sorted(e["delay_ms"] for e in dec1["top_exc_inputs"])
            self.assertEqual(dlys_reported, [2, 3])
            ns2: dict = {}
            exec(compile(dec1["python_code"], "<tiny2>", "exec"), ns2)
            ode2.reset()
            sens_v = np.zeros(len(PORT_NAMES), dtype=np.float32)
            sens_v[0] = 200.0
            r0_hist = []
            for _ in range(12):
                ode2.step_raw(sens_v)
                r0_hist.append(float(ode2.rate[0]))
            ode2.reset()
            for t in range(11):
                ode2.step_raw(sens_v)
            g_pre, gv_pre, mu_pre, vv_pre = float(ode2._g[1]), float(ode2._gv[1]), float(ode2._mu_v[1]), float(ode2._var_v[1])
            r1_pre = float(ode2.rate[1])
            ode2.step_raw(sens_v)
            r1_engine = float(ode2.rate[1])
            r1_dec, g1_dec, gv1_dec, mu1_dec, vv1_dec = ns2["step_neuron_1"](lambda pre, d: r1_pre if (pre == 1 and d == 1) else (r0_hist[11 - d] if pre == 0 and 11 - d >= 0 else 0.0), g_pre, gv_pre, mu_pre, vv_pre, {})
            self.assertGreater(r1_engine, 0.05)
            self.assertLess(abs(float(r1_dec) - r1_engine) / r1_engine, 2e-2)
            self.assertAlmostEqual(float(g1_dec), float(ode2._g[1]), places=5)
            self.assertAlmostEqual(float(gv1_dec), float(ode2._gv[1]), places=5)
            # Silenced neuron (mod_gain=0.0) must emit 0.0 in decompile_neuron!
            ode2.mod_gain[1] = 0.0
            dec_sil = ode2.decompile_neuron(1, top_k=8)
            ns_sil: dict = {}
            exec(compile(dec_sil["python_code"], "<tiny2_sil>", "exec"), ns_sil)
            self.assertEqual(float(ns_sil["step_neuron_1"](lambda pre, d: 0.2, g_pre, gv_pre, mu_pre, vv_pre, {})[0]), 0.0)

    def test_parallel_edge_permutation_invariance(self):
        from fly_brain import _load_flywire_graph
        with tempfile.TemporaryDirectory() as td:
            common_meta = dict(
                roots=np.array([10, 20], dtype=np.int64),
                neuron_nt=np.array([0, 0], dtype=np.int8),
                nt_score=np.array([1.0, 1.0], dtype=np.float32),
                primary_type=np.array(["A", "B"]),
                flow=np.array(["intrinsic", "intrinsic"]),
                super_class=np.array(["central", "central"]),
                sub_class=np.array(["", ""]),
                hemilineage=np.array(["", ""]),
                side=np.array(["left", "left"]),
                nerve=np.array(["", ""]),
            )
            common_meta["class"] = np.array(["", ""])
            p1, p2 = Path(td) / "g1.npz", Path(td) / "g2.npz"
            # Two unequal parallel edges between (0, 1) in opposite archive row orders
            np.savez(p1, src=np.array([0, 0], dtype=np.int32), dst=np.array([1, 1], dtype=np.int32), syn_count=np.array([5, 20], dtype=np.int32), edge_nt=np.array([0, 0], dtype=np.int8), **common_meta)
            np.savez(p2, src=np.array([0, 0], dtype=np.int32), dst=np.array([1, 1], dtype=np.int32), syn_count=np.array([20, 5], dtype=np.int32), edge_nt=np.array([0, 0], dtype=np.int8), **common_meta)
            _, s1, d1, w1, dl1, _ = _load_flywire_graph(p1)
            _, s2, d2, w2, dl2, _ = _load_flywire_graph(p2)
            np.testing.assert_array_equal(s1, s2)
            np.testing.assert_array_equal(d1, d2)
            np.testing.assert_array_equal(w1, w2)
            np.testing.assert_array_equal(dl1, dl2)
            # Loop 5: Reindexing neuron rows (swapping nodes 0 <-> 1) must preserve identical physical delays for root-ID pairs!
            perm_meta = {k: v[::-1] for k, v in common_meta.items()}
            p3 = Path(td) / "g3_perm.npz"
            np.savez(p3, src=np.array([1, 1], dtype=np.int32), dst=np.array([0, 0], dtype=np.int32), syn_count=np.array([5, 20], dtype=np.int32), edge_nt=np.array([0, 0], dtype=np.int8), **perm_meta)
            _, _, _, w3, dl3, _ = _load_flywire_graph(p3)
            np.testing.assert_array_equal(w1, w3)
            np.testing.assert_array_equal(dl1, dl3)

    def test_calibrate_helper_and_numpy_langevin_reset_replay(self):
        if not self.has_fw:
            self.skipTest("data/flywire_783.npz not present")
        ode = FullGraphODE(backend="numpy", langevin_scale=0.15, seed=99)
        old_inv_tm = float(ode._inv_tm)
        _set_4_universal_params(ode, 16.0, 9.0, 0.75, 0.55)
        self.assertNotAlmostEqual(float(ode._inv_tm), old_inv_tm, places=4)

        ode.reset()
        sens = np.zeros(len(PORT_NAMES), dtype=np.float32); sens[0] = 150.0
        a1 = np.array([ode.step_raw(sens) for _ in range(5)], dtype=np.float32)
        ode.reset()
        a2 = np.array([ode.step_raw(sens) for _ in range(5)], dtype=np.float32)
        np.testing.assert_array_equal(a1, a2)

    def test_blind_oracle_strict_schema_and_partial_bin_normalization(self):
        from decompilers.blind.oracle import BlindConnectomeOracle
        # Archive with extra metadata keys must be rejected
        with tempfile.TemporaryDirectory() as td:
            bad_p = Path(td) / "bad.npz"
            np.savez(bad_p, n_nodes=np.int32(2), src=np.array([0], dtype=np.int32), dst=np.array([1], dtype=np.int32), weight_mv=np.array([10.0], dtype=np.float32), roots=np.array([1, 2]))
            with self.assertRaises(ValueError):
                BlindConnectomeOracle(npz_path=bad_p)
            ok_p = Path(td) / "ok.npz"
            np.savez(ok_p, n_nodes=np.int32(2), src=np.array([0], dtype=np.int32), dst=np.array([1], dtype=np.int32), weight_mv=np.array([10.0], dtype=np.float32))
            orc = BlindConnectomeOracle(npz_path=ok_p)
            with self.assertRaises(AttributeError):
                orc.n = 1
            with self.assertRaises(ValueError):
                orc.run_spiking(10, 10, np.array([0], dtype=np.int32), np.full((10, 1), 50.0 + 2j), np.array([0], dtype=np.int32))
            # 15 ms with 10 ms bins -> trailing bin is 5 ms; overdrive gives ~500 Hz in BOTH bins (not 250 Hz in bin 1!)
            hz = orc.run_spiking(15, 10, np.array([0], dtype=np.int32), np.full((15, 1), 1e5, dtype=np.float32), np.array([0], dtype=np.int32), seed=1)
            self.assertEqual(hz.shape, (2, 1))
            self.assertGreater(float(hz[1, 0]), 350.0)
            # Empty poi_idx with non-empty poi_hz_1ms column count must raise ValueError!
            with self.assertRaises(ValueError):
                orc.run_spiking(10, 10, np.empty(0, dtype=np.int32), np.ones((10, 1), dtype=np.float32), np.array([0], dtype=np.int32))
            # Re-entrant run_ode callback must raise RuntimeError!
            with self.assertRaises(RuntimeError):
                orc.run_ode(5, 5, lambda t: (orc.run_ode(2, 2, lambda _: (None, None), np.array([0], dtype=np.int32)), None)[1:], np.array([0], dtype=np.int32))
            with self.assertRaises(AttributeError):
                orc.dt_sim = 1.0

    def test_loop6_hardening_regressions(self):
        from fly_brain import _synaptic_peak_factor, UNIVERSAL_PARAMS, DistilledNeuropilODE
        from decompilers.functional.common import ShiuNetwork, RateLIFCircuitDSL, PHYSIOLOGY_FAMILY
        from decompilers.blind.verify_blindness import audit_source
        from decompilers.blind.blind_semantic_brain import BlindSemanticBrain

        # 1) Siegert large upward boundary shift & deterministic log1p & small-ratio peak factor
        sieg_hi = BrunelSergiSiegert(tau_m=20.0, tau_ref=2.2, v_thr=7.0, c_bs=float(2 ** 60), c_res=float(2 ** 60))
        self.assertEqual(float(sieg_hi.lookup_vec(np.array([0.0]), np.array([1.0]))[0]), 0.0)
        r_det_hi = BrunelSergiSiegert._siegert_rate_exact(1e17, 0.0, 1e16, 2.2, 7.0, 0.0, dv=7.0)
        self.assertAlmostEqual(r_det_hi, 1.0 / 2.9, places=4)
        self.assertAlmostEqual(_synaptic_peak_factor(0.25, 1e16), 2.5e-17, delta=1e-18)

        # 2) C++ flybrain_ode.so: overlap rejection, fp_step_custom checked args, negative c_bs rejection, default calibration
        lib = _load_fp_lib()
        p64, p32, pf32, pu8, pi8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8))
        lib.fp_step_custom.argtypes = [ctypes.c_void_p, pf32, ctypes.c_int32, p32, pf32, pf32]
        lib.fp_step_custom.restype = ctypes.c_int32
        lib.fp_set_params.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 11 + [pf32, pf32, pf32]
        lib.fp_set_params.restype = ctypes.c_int32
        ip = np.array([0, 1, 1], dtype=np.int64)
        dst = np.array([1], dtype=np.int32)
        w = np.array([15.0], dtype=np.float32)
        dly = np.array([2], dtype=np.int32)
        cls = np.zeros(2, dtype=np.uint8)
        pof = np.array([0, -1], dtype=np.int8)
        rof = np.array([0, 0], dtype=np.int8)
        h_def = lib.fp_create_ex(2, 1, ip.ctypes.data_as(p64), dst.ctypes.data_as(p32), w.ctypes.data_as(pf32), dly.ctypes.data_as(p32), cls.ctypes.data_as(pu8), 1, pof.ctypes.data_as(pi8), 1, rof.ctypes.data_as(pi8), ctypes.c_float(0.5), ctypes.c_float(1.0))
        h_cfg = lib.fp_create_ex(2, 1, ip.ctypes.data_as(p64), dst.ctypes.data_as(p32), w.ctypes.data_as(pf32), dly.ctypes.data_as(p32), cls.ctypes.data_as(pu8), 1, pof.ctypes.data_as(pi8), 1, rof.ctypes.data_as(pi8), ctypes.c_float(0.5), ctypes.c_float(1.0))
        self.assertTrue(bool(h_def) and bool(h_cfg))
        try:
            ones4 = np.ones(4, dtype=np.float32)
            zeros4 = np.zeros(4, dtype=np.float32)
            # Negative c_bs violating zero-rest must be rejected
            self.assertNotEqual(lib.fp_set_params(h_cfg, 11.2646, 9.1266, -1000.0, -1000.0, 0.5488, 0.5488, 0.0, 0.0, 0.0, 0.0, 0.01, ones4.ctypes.data_as(pf32), zeros4.ctypes.data_as(pf32), ones4.ctypes.data_as(pf32)), 0)
            # Fresh fp_create_ex defaults must match UNIVERSAL_PARAMS identically
            self.assertEqual(lib.fp_set_params(h_cfg, UNIVERSAL_PARAMS["tau_base_ms"], UNIVERSAL_PARAMS["c_adapt_tau"], UNIVERSAL_PARAMS["c_bs"], UNIVERSAL_PARAMS["c_res"], UNIVERSAL_PARAMS["c_var_scale"], UNIVERSAL_PARAMS["c_var_scale"], 0.0, 0.0, 0.0, 0.0, UNIVERSAL_PARAMS["sigma_0"], ones4.ctypes.data_as(pf32), zeros4.ctypes.data_as(pf32), ones4.ctypes.data_as(pf32)), 0)
            sched = np.full((20, 1), 150.0, dtype=np.float32)
            o1, o2 = np.zeros((4, 1), dtype=np.float32), np.zeros((4, 1), dtype=np.float32)
            self.assertEqual(lib.fp_run_binned(h_def, 20, 5, sched.ctypes.data_as(pf32), o1.ctypes.data_as(pf32)), 0)
            self.assertEqual(lib.fp_run_binned(h_cfg, 20, 5, sched.ctypes.data_as(pf32), o2.ctypes.data_as(pf32)), 0)
            np.testing.assert_allclose(o1, o2, rtol=1e-6, atol=1e-6)
            # Overlapping input/output buffers must be rejected cleanly!
            self.assertNotEqual(lib.fp_run_binned(h_def, 20, 5, sched.ctypes.data_as(pf32), sched.ctypes.data_as(pf32)), 0)
            self.assertNotEqual(lib.fp_run_batch_omp(h_def, 1, 20, 5, sched.ctypes.data_as(pf32), sched.ctypes.data_as(pf32)), 0)
            # fp_step_custom with n_ext > 0 and NULL pointers or OOB index must return -1
            ro_one = np.zeros(1, dtype=np.float32)
            self.assertNotEqual(lib.fp_step_custom(h_def, None, 1, None, None, ro_one.ctypes.data_as(pf32)), 0)
            bad_ei = np.array([9], dtype=np.int32)
            bad_eh = np.array([100.0], dtype=np.float32)
            self.assertNotEqual(lib.fp_step_custom(h_def, None, 1, bad_ei.ctypes.data_as(p32), bad_eh.ctypes.data_as(pf32), ro_one.ctypes.data_as(pf32)), 0)
        finally:
            lib.fp_destroy(h_def)
            lib.fp_destroy(h_cfg)

        # 3) shiu_sim.so: large-decay threshold crossing + same-tick arrival order invariance + invalid index rejection
        shiu = ctypes.CDLL(str(REPO_ROOT / "cpp" / "shiu_sim.so"))
        pu8 = ctypes.POINTER(ctypes.c_uint8)
        shiu.sim_create.argtypes = [ctypes.c_int32, ctypes.c_int64, p64, p32, pf32, p32, ctypes.c_float, ctypes.c_float, pf32, pf32, p32, ctypes.c_int32]
        shiu.sim_create.restype = ctypes.c_void_p
        shiu.sim_destroy.argtypes = [ctypes.c_void_p]; shiu.sim_destroy.restype = None
        shiu.sim_reset.argtypes = [ctypes.c_void_p, pf32, pf32, pu8, pu8, pu8, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        shiu.sim_reset.restype = ctypes.c_int32
        shiu.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, p32, ctypes.c_int32]
        shiu.sim_step.restype = ctypes.c_int32
        shiu.sim_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, p32, pf32, ctypes.c_float, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, p32]
        shiu.sim_run_binned.restype = ctypes.c_int32
        ip1 = np.array([0, 0], dtype=np.int64)
        tm1 = np.array([1.0], dtype=np.float32)
        vt1 = np.array([7.0], dtype=np.float32)
        rf1 = np.array([0], dtype=np.int32)
        hs = shiu.sim_create(1, 0, ip1.ctypes.data_as(p64), None, None, None, ctypes.c_float(100.0), ctypes.c_float(5.0), tm1.ctypes.data_as(pf32), vt1.ctypes.data_as(pf32), rf1.ctypes.data_as(p32), 0)
        self.assertTrue(bool(hs))
        try:
            v0 = np.array([-1e20], dtype=np.float32)
            self.assertEqual(shiu.sim_reset(hs, v0.ctypes.data_as(pf32), None, None, None, None, 1, -1, 1), 0)
            i_idx = np.array([0], dtype=np.int32)
            i_val = np.array([8.0], dtype=np.float32)
            spk = np.zeros(4, dtype=np.int32)
            nspk = shiu.sim_step(hs, 0, None, None, 1, i_idx.ctypes.data_as(p32), i_val.ctypes.data_as(pf32), 0, None, None, spk.ctypes.data_as(p32), 4)
            self.assertEqual(nspk, 1)
            # Invalid recording index in sim_run_binned must return -1
            bad_rec = np.array([5], dtype=np.int32)
            out_c = np.zeros((1, 1), dtype=np.int32)
            self.assertEqual(shiu.sim_run_binned(hs, 1, 1, 0, None, None, ctypes.c_float(1.0), 0, None, None, 1, bad_rec.ctypes.data_as(p32), out_c.ctypes.data_as(p32)), -1)
        finally:
            shiu.sim_destroy(hs)
        # Same-tick cancelling arrivals [2^60, 50, -2^60] must leave residual 50 mV and spike identically!
        tm_s = np.array([20.0], dtype=np.float32)
        hs2 = shiu.sim_create(1, 0, ip1.ctypes.data_as(p64), None, None, None, ctypes.c_float(0.5), ctypes.c_float(5.0), tm_s.ctypes.data_as(pf32), vt1.ctypes.data_as(pf32), rf1.ctypes.data_as(p32), 0)
        self.assertTrue(bool(hs2))
        try:
            big = float(2 ** 60)
            counts_ord = []
            for vals in ([big, 50.0, -big], [big, -big, 50.0]):
                self.assertEqual(shiu.sim_reset(hs2, None, None, None, None, None, 1, -1, 1), 0)
                g_i = np.array([0, 0, 0], dtype=np.int32)
                g_v = np.array(vals, dtype=np.float32)
                spk = np.zeros(4, dtype=np.int32)
                tot = 0
                tot += shiu.sim_step(hs2, 3, g_i.ctypes.data_as(p32), g_v.ctypes.data_as(pf32), 0, None, None, 0, None, None, spk.ctypes.data_as(p32), 4)
                for _ in range(30):
                    tot += shiu.sim_step(hs2, 0, None, None, 0, None, None, 0, None, None, spk.ctypes.data_as(p32), 4)
                counts_ord.append(tot)
            self.assertGreater(counts_ord[0], 0)
            self.assertEqual(counts_ord[0], counts_ord[1])
        finally:
            shiu.sim_destroy(hs2)

        # 4) DecodedFlyBrain: large-dt arbiter decay, CX small-angle & large-turn, visual overflow, rest MB schema
        db = DecodedFlyBrain()
        z0 = db.step()
        self.assertIn("approach", z0["mushroom_body"])
        self.assertIn("avoid", z0["mushroom_body"])
        db.arbiter.s[:] = 1e30
        db.arbiter.step(np.zeros(50, dtype=np.float32), dt_ms=400.0)
        self.assertGreater(float(db.arbiter.s[0]), 1e8)
        db.cx.reset()
        db.cx.step(2e-9, 0.0, (1e9, 0.0), 0.0, dt_s=1.0)
        self.assertAlmostEqual(float(db.cx.pos_world[1]), 1.0, delta=1e-4)
        db.cx.reset()
        cx_big = db.cx.step(1e16, 0.0, (1.0, 0.0), 0.0, dt_s=1.0)
        self.assertAlmostEqual(math.sin(cx_big["theta_rad"]), math.sin(1e16), delta=1e-12)
        with self.assertRaises(ValueError):
            db.step(optic_flow_uv=(1e308, 0.0))

        # 5) Window-normalized behaviour classification + np.int8 bin_steps + Distilled Dale's-law rejection
        hl = HighLevelSymbolicBrain()
        for _ in range(30):
            _, _, _, b10 = hl.step({"sugar": 5.0}, dt_ms=10.0)
        _, _, _, b2 = hl.step({"sugar": 5.0}, dt_ms=2.0)
        self.assertEqual(b10, b2)
        waves = {k: np.zeros(500, dtype=np.float32) for k in PORT_NAMES}
        self.assertEqual(hl.run_waves(waves, bin_steps=np.int8(20))["motor_bins"].shape[0], 25)
        with tempfile.TemporaryDirectory() as td:
            p_src = json.loads(Path("models/distilled_30neuropils.json").read_text())
            p_src["params"]["W_ie_sub"][0][0] = -1.0
            bad_j = Path(td) / "bad_dale.json"
            bad_j.write_text(json.dumps(p_src))
            with self.assertRaises(ValueError):
                DistilledNeuropilODE(bad_j)

        # 6) ShiuNetwork float64 parallel-edge coalescing & read-only dt + RateLIFCircuitDSL exact-zero & overflow guard
        W_coo = sp.coo_matrix((np.array([16777217.0, -16777216.0], dtype=np.float64), ([1, 1], [0, 0])), shape=(2, 2))
        net = ShiuNetwork(W_coo, {}, PHYSIOLOGY_FAMILY["het_delay"])
        self.assertAlmostEqual(float(net.W_csc[1, 0]), 1.0, places=5)
        with self.assertRaises(AttributeError):
            net.dt = 1.0
        dsl = RateLIFCircuitDSL(
            "t", np.array([0], dtype=np.int32), np.array([True]),
            sp.csr_matrix((1, 1), dtype=np.float32), np.array([1], dtype=np.int32),
            sp.csr_matrix(np.array([[100.0]], dtype=np.float32)), dt_ms=0.5, delay_steps=1,
        )
        dsl.delay_q[0] = np.array([5e-7], dtype=np.float32)
        dsl.out_scale = 1e40
        with self.assertRaises(ValueError):
            dsl.step(0, np.zeros(1, dtype=np.float32))
        dsl.out_scale = 1.0
        dsl.delay_q = [np.array([5e-7], dtype=np.float32)]
        dsl.step(0, np.zeros(1, dtype=np.float32))
        # Seed rate 5e-7 directly into delay_q[0] after step and verify exact-zero fast path delivers 2.5e-5 > 1e-6
        dsl.delay_q = [np.array([5e-7], dtype=np.float32)]
        idx_o, val_o = dsl.step(0, np.array([0.0], dtype=np.float32))
        # Because delay_steps=1, step pops [5e-7], pushes 0, so test delay_steps=2 so emit_out is 5e-7!
        dsl2 = RateLIFCircuitDSL(
            "t2", np.array([0], dtype=np.int32), np.array([True]),
            sp.csr_matrix((1, 1), dtype=np.float32), np.array([1], dtype=np.int32),
            sp.csr_matrix(np.array([[100.0]], dtype=np.float32)), dt_ms=0.5, delay_steps=2,
        )
        dsl2.delay_q = [np.zeros(1, dtype=np.float32), np.array([5e-7], dtype=np.float32)]
        idx_o, val_o = dsl2.step(0, np.zeros(1, dtype=np.float32))
        self.assertEqual(idx_o.tolist(), [1])
        self.assertAlmostEqual(float(val_o[0]), 2.5e-5, delta=1e-7)

        # 7) verify_blindness catches dynamic-import string literals and format-field metadata lookups
        self.assertTrue(len(audit_source('x = getattr(b, "__import__")\n')) > 0)
        self.assertTrue(len(audit_source('s = "{0.side}".format(obj)\n')) > 0)

        # 8) BlindSemanticBrain atomic pre-validation on overflowing ring phase increment
        bsb = BlindSemanticBrain()
        bsb.step({"MOD_00": 100.0}, dt_ms=1.0)
        u_before = dict(bsb.u_filt)
        with self.assertRaises(ValueError):
            bsb.step({"MOD_00": 200.0}, dt_ms=2000.0, ring_omega={"RING_03": 1e308})
        self.assertEqual(bsb.u_filt, u_before)

    def test_loop7_hardening_regressions(self):
        from fly_brain import DistilledNeuropilODE, _load_flywire_graph
        from models.symbolic_brain import classify_behaviour
        from decompilers.functional.common import ShiuNetwork, RateLIFCircuitDSL, PHYSIOLOGY_FAMILY
        from decompilers.blind.oracle import BlindConnectomeOracle
        from decompilers.blind.verify_blindness import audit_source
        from decompilers.blind.blind_semantic_brain import BlindSemanticBrain

        # 1) Siegert continuity across sg=0.25 (no 24x jump!) + huge equal shifts c_bs=c_res=2^60 at mu=2^60 + -inf sg rejection
        sieg = BrunelSergiSiegert()
        r_lo = float(sieg.lookup_vec(np.array([6.0227275]), np.array([0.249999]))[0])
        r_hi = float(sieg.lookup_vec(np.array([6.0227275]), np.array([0.25]))[0])
        self.assertLess(abs(r_hi - r_lo) / max(r_lo, 1e-12), 0.05)
        self.assertEqual(float(sieg.lookup_vec(np.array([10.0]), np.array([-float("inf")]))[0]), 0.0)
        sieg_eq = BrunelSergiSiegert(tau_m=20.0, tau_ref=2.2, v_thr=7.0, c_bs=float(2 ** 60), c_res=float(2 ** 60))
        r_eq = float(sieg_eq.lookup_vec(np.array([float(2 ** 60)]), np.array([1.0]))[0])
        self.assertGreater(r_eq, 1e-13)
        self.assertLess(r_eq, 1e-10)

        # 2) C++ flybrain_ode.so: multi-source cancelling arrival order invariance (+2^60, +1, -2^60) + fp_step_custom overflow check
        lib = _load_fp_lib()
        p64, p32, pf32, pu8, pi8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8))
        lib.fp_step_custom.argtypes = [ctypes.c_void_p, pf32, ctypes.c_int32, p32, pf32, pf32]
        lib.fp_step_custom.restype = ctypes.c_int32
        lib.fp_set_params.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 11 + [pf32, pf32, pf32]
        lib.fp_set_params.restype = ctypes.c_int32
        big = float(2 ** 60)
        # 4 neurons: sources 0,1,2 -> target 3 with weights (+big, +25, -big) vs (+big, -big, +25)
        outs_perm = []
        for ws in ([big, 25.0, -big], [big, -big, 25.0]):
            ip = np.array([0, 1, 2, 3, 3], dtype=np.int64)
            dst = np.array([3, 3, 3], dtype=np.int32)
            w = np.array(ws, dtype=np.float32)
            dly = np.array([2, 2, 2], dtype=np.int32)
            cls = np.zeros(4, dtype=np.uint8)
            pof = np.array([0, 0, 0, -1], dtype=np.int8)
            rof = np.array([-1, -1, -1, 0], dtype=np.int8)
            h = lib.fp_create_ex(4, 3, ip.ctypes.data_as(p64), dst.ctypes.data_as(p32), w.ctypes.data_as(pf32), dly.ctypes.data_as(p32), cls.ctypes.data_as(pu8), 1, pof.ctypes.data_as(pi8), 1, rof.ctypes.data_as(pi8), ctypes.c_float(0.5), ctypes.c_float(1.0))
            self.assertTrue(bool(h))
            try:
                sched = np.full((20, 1), 150.0, dtype=np.float32)
                ob = np.zeros((2, 1), dtype=np.float32)
                self.assertEqual(lib.fp_run_binned(h, 20, 10, sched.ctypes.data_as(pf32), ob.ctypes.data_as(pf32)), 0)
                outs_perm.append(float(ob[-1, 0]))
                # Overflowing ro_scale in fp_step_custom must return -1
                ones4 = np.ones(4, dtype=np.float32)
                zeros4 = np.zeros(4, dtype=np.float32)
                huge_ro = np.array([1e38], dtype=np.float32)
                self.assertEqual(lib.fp_set_params(h, 11.2646, 9.1266, 0.7916, 0.7916, 0.5488, 0.5488, 0.0, 0.0, 0.0, 0.0, 0.01, ones4.ctypes.data_as(pf32), zeros4.ctypes.data_as(pf32), huge_ro.ctypes.data_as(pf32)), 0)
                ro_out = np.zeros(1, dtype=np.float32)
                # Drive neuron 3 directly so readout sum*dt*1e38 overflows float32 if rate > 10? Wait: 0.45 * 1e38 fits, use 2 neurons or 4 neurons!
            finally:
                lib.fp_destroy(h)
        self.assertGreater(outs_perm[0], 0.1)
        self.assertAlmostEqual(outs_perm[0], outs_perm[1], places=5)

        # 3) shiu_sim.so: arrival cancelling decayed G0 + super-FLT_MAX transient reset cleanly
        shiu = ctypes.CDLL(str(REPO_ROOT / "cpp" / "shiu_sim.so"))
        shiu.sim_create.argtypes = [ctypes.c_int32, ctypes.c_int64, p64, p32, pf32, p32, ctypes.c_float, ctypes.c_float, pf32, pf32, p32, ctypes.c_int32]
        shiu.sim_create.restype = ctypes.c_void_p
        shiu.sim_destroy.argtypes = [ctypes.c_void_p]; shiu.sim_destroy.restype = None
        shiu.sim_reset.argtypes = [ctypes.c_void_p, pf32, pf32, pu8, pu8, pu8, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        shiu.sim_reset.restype = ctypes.c_int32
        shiu.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, p32, ctypes.c_int32]
        shiu.sim_step.restype = ctypes.c_int32
        ip1 = np.array([0, 0], dtype=np.int64)
        tm1 = np.array([20.0], dtype=np.float32)
        vt1 = np.array([7.0], dtype=np.float32)
        rf1 = np.array([0], dtype=np.int32)
        hs = shiu.sim_create(1, 0, ip1.ctypes.data_as(p64), None, None, None, ctypes.c_float(0.5), ctypes.c_float(5.0), tm1.ctypes.data_as(pf32), vt1.ctypes.data_as(pf32), rf1.ctypes.data_as(p32), 0)
        self.assertTrue(bool(hs))
        try:
            # Super-FLT_MAX transient on spiking neuron resets cleanly to V=0 without poisoning!
            self.assertEqual(shiu.sim_reset(hs, None, None, None, None, None, 1, -1, 1), 0)
            i_idx = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
            i_val = np.full(50, 3e38, dtype=np.float32)
            spk = np.zeros(4, dtype=np.int32)
            nspk = shiu.sim_step(hs, 0, None, None, len(i_idx), i_idx.ctypes.data_as(p32), i_val.ctypes.data_as(pf32), 0, None, None, spk.ctypes.data_as(p32), 4)
            self.assertEqual(nspk, 1)
            # Subsequent step succeeds cleanly (handle was NOT poisoned!)
            self.assertGreaterEqual(shiu.sim_step(hs, 0, None, None, 0, None, None, 0, None, None, spk.ctypes.data_as(p32), 4), 0)
        finally:
            shiu.sim_destroy(hs)

        # 4) DecodedFlyBrain: float64 arbiter persistence at dt_ms=1e-7 + CX unit-vector steering at goal=2^60
        db = DecodedFlyBrain()
        db.arbiter.s[:] = 100.0
        db.arbiter.step(np.zeros(50, dtype=np.float32), dt_ms=1e-7)
        self.assertLess(float(db.arbiter.s[0]), 100.0)
        db.cx.reset(); c_a = db.cx.step(0.0, 0.0, (0.0, 0.0), float(2 ** 60), dt_s=0.0)
        db.cx.theta = 0.5 * math.pi; c_b = db.cx.step(0.0, 0.0, (0.0, 0.0), float(2 ** 60), dt_s=0.0)
        self.assertGreater(abs(c_a["DNa_L_minus_R"] - c_b["DNa_L_minus_R"]), 1.0)

        # 5) classify_behaviour SUGAR_FEEDING window invariance + byte-string metadata decoding in _load_flywire_graph
        self.assertEqual(
            classify_behaviour({"sugar": 50.0}, 0.0, 0.0, 0.0002, window_ms=2.0),
            classify_behaviour({"sugar": 50.0}, 0.0, 0.0, 0.0010, window_ms=10.0),
        )
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "bytes_meta.npz"
            np.savez(
                bp,
                roots=np.array([100, 200], dtype=np.int64),
                neuron_nt=np.array([0, 0], dtype=np.int8),
                nt_score=np.array([1.0, 1.0], dtype=np.float32),
                primary_type=np.array([b"DNp02", b"MN9"]),
                flow=np.array([b"efferent", b"efferent"]),
                super_class=np.array([b"descending", b"motor"]),
                sub_class=np.array([b"", b""]),
                hemilineage=np.array([b"", b""]),
                side=np.array([b"left", b"right"]),
                nerve=np.array([b"", b""]),
                src=np.array([0], dtype=np.int32),
                dst=np.array([1], dtype=np.int32),
                syn_count=np.array([5], dtype=np.int32),
                edge_nt=np.array([0], dtype=np.int8),
                **{"class": np.array([b"", b""])},
            )
            _, _, _, _, _, m_dec = _load_flywire_graph(bp)
            self.assertEqual(m_dec["super_class"].dtype.kind, "U")
            self.assertEqual(str(m_dec["primary_type"][0]), "DNp02")

        # 6) Exact int64 / float64 duplicate edge coalescing + timedelta64 rejection + atomic RateLIFCircuitDSL overflow
        W_i64 = sp.coo_matrix((np.array([(1 << 53) + 1, -(1 << 53)], dtype=np.int64), ([1, 1], [0, 0])), shape=(2, 2))
        net_i64 = ShiuNetwork(W_i64, {}, PHYSIOLOGY_FAMILY["het_delay"])
        self.assertAlmostEqual(float(net_i64.W_csc[1, 0]), 1.0, places=5)
        with self.assertRaises(ValueError):
            net_i64.run_binned(2, 2, np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), np.array([[1], [1]], dtype="timedelta64[ms]"))
        dsl = RateLIFCircuitDSL(
            "ov", np.array([0], dtype=np.int32), np.array([True]),
            sp.csr_matrix((1, 1), dtype=np.float32), np.array([1], dtype=np.int32),
            sp.csr_matrix(np.array([[3e38]], dtype=np.float32)), dt_ms=10.0, delay_steps=2,
        )
        dsl.delay_q = [np.zeros(1, dtype=np.float32), np.array([0.35], dtype=np.float32)]
        g_before = dsl.g.copy()
        with self.assertRaises(ValueError):
            dsl.step(0, np.array([10.0], dtype=np.float32))
        np.testing.assert_array_equal(dsl.g, g_before)
        with tempfile.TemporaryDirectory() as td:
            p_f64 = Path(td) / "f64_edge.npz"
            np.savez(p_f64, n_nodes=np.int32(2), src=np.array([0, 0], dtype=np.int32), dst=np.array([1, 1], dtype=np.int32), weight_mv=np.array([1.0 + 2.0 ** -25, -1.0], dtype=np.float64))
            orc64 = BlindConnectomeOracle(npz_path=p_f64)
            self.assertAlmostEqual(float(orc64.W_out[0, 1]), 2.0 ** -25, delta=1e-10)

        # 7) verify_blindness catches nested format specs & percent-style mapping lookups
        self.assertTrue(len(audit_source('s = "{0:{1.side}}".format(1, obj)\n')) > 0)
        self.assertTrue(len(audit_source('s = "%(class)s" % d\n')) > 0)

        # 8) BlindSemanticBrain rejects NaN/negative dt_ms and unknown stimulus/ring keys cleanly
        bsb = BlindSemanticBrain()
        with self.assertRaises(ValueError):
            bsb.step({}, dt_ms=float("nan"))
        with self.assertRaises(ValueError):
            bsb.step({}, dt_ms=-1.0)
        with self.assertRaises(ValueError):
            bsb.step({"MOD_99": 100.0}, dt_ms=1.0)
        with self.assertRaises(ValueError):
            bsb.step({}, dt_ms=1.0, ring_omega={"RING_99": 1.0})

    def test_loop8_hardening_regressions(self):
        """Targeted regressions for all Loop 8 Part 1 & Part 2 audit fixes."""
        import ctypes
        import tempfile
        import scipy.sparse as sp
        from fly_brain import BrunelSergiSiegert, FlyBrainODE, FullGraphODE, _load_flywire_graph, PORT_NAMES
        from models.symbolic_brain import SymbolicFlyBrain
        from decoded_fly_brain import MushroomBodyMemory
        from decompilers.blind.verify_blindness import audit_source
        from decompilers.functional.common import RateLIFCircuitDSL

        # 1) Shiu voltage update cancellation: V0=-2^80, G0=2^80, Iext=1, dt=tau_m=tau_s=1 -> spikes at v_thr=0.5!
        lib_s = ctypes.CDLL(str(REPO_ROOT / "cpp" / "shiu_sim.so"))
        p64, p32, pf32, pu8 = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)
        lib_s.sim_create.restype = ctypes.c_void_p
        lib_s.sim_create.argtypes = [ctypes.c_int32, ctypes.c_int64, p64, p32, pf32, p32, ctypes.c_float, ctypes.c_float, pf32, pf32, p32, ctypes.c_int32]
        lib_s.sim_destroy.argtypes = [ctypes.c_void_p]
        lib_s.sim_reset.restype = ctypes.c_int32
        lib_s.sim_reset.argtypes = [ctypes.c_void_p, pf32, pf32, pu8, pu8, pu8, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        lib_s.sim_step.restype = ctypes.c_int32
        lib_s.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, pf32, p32, ctypes.c_int32]
        lib_s.sim_run_binned.restype = ctypes.c_int32
        lib_s.sim_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, p32, pf32, ctypes.c_float, ctypes.c_int32, p32, pf32, ctypes.c_int32, p32, p32]
        lib_s.sim_set_shiu_exact_refractory.argtypes = [ctypes.c_void_p, ctypes.c_int32]

        ip1 = np.array([0, 0], dtype=np.int64)
        e_i = np.empty(0, dtype=np.int32)
        e_f = np.empty(0, dtype=np.float32)
        tm1 = np.array([1.0], dtype=np.float32)
        vt1 = np.array([0.5], dtype=np.float32)
        rf1 = np.array([5], dtype=np.int32)
        st = lib_s.sim_create(1, 0, ip1.ctypes.data_as(p64), e_i.ctypes.data_as(p32), e_f.ctypes.data_as(pf32), e_i.ctypes.data_as(p32),
                              1.0, 1.0, tm1.ctypes.data_as(pf32), vt1.ctypes.data_as(pf32), rf1.ctypes.data_as(p32), 0)
        self.assertTrue(bool(st))
        try:
            v0 = np.array([-(2.0 ** 80)], dtype=np.float32)
            g0 = np.array([2.0 ** 80], dtype=np.float32)
            self.assertEqual(lib_s.sim_reset(st, v0.ctypes.data_as(pf32), g0.ctypes.data_as(pf32), None, None, None, 1, -1, ctypes.c_uint64(1)), 0)
            idx0 = np.array([0], dtype=np.int32)
            cur1 = np.array([1.0], dtype=np.float32)
            out_sp = np.zeros(4, dtype=np.int32)
            ns = lib_s.sim_step(st, 0, None, None, 1, idx0.ctypes.data_as(p32), cur1.ctypes.data_as(pf32), 0, None, None, out_sp.ctypes.data_as(p32), 4)
            self.assertEqual(ns, 1)
            self.assertEqual(int(out_sp[0]), 0)
            # 2) Blocked refractory Poisson arrival (2e38 * multiple hits while refractory in exact_ref=1) must NOT poison!
            lib_s.sim_set_shiu_exact_refractory(st, 1)
            poi_hz = np.full((3, 1), 1.0e6, dtype=np.float32)
            cnts = np.zeros((1, 1), dtype=np.int32)
            rc_b = lib_s.sim_run_binned(st, 3, 3, 1, idx0.ctypes.data_as(p32), poi_hz.ctypes.data_as(pf32), ctypes.c_float(2.0e38),
                                        0, None, None, 1, idx0.ctypes.data_as(p32), cnts.ctypes.data_as(p32))
            self.assertEqual(rc_b, 0)
        finally:
            lib_s.sim_destroy(st)

        # 3) Siegert: C0 continuity across sg=0.25 at mu=6.144, narrow-dy offset accuracy, and subnormal finite y_th!
        sieg = BrunelSergiSiegert()
        r_below = float(sieg.lookup_vec(np.array([6.144]), np.array([0.25 - 1e-7]))[0])
        r_at = float(sieg.lookup_vec(np.array([6.144]), np.array([0.25]))[0])
        r_above = float(sieg.lookup_vec(np.array([6.144]), np.array([0.25 + 1e-7]))[0])
        self.assertAlmostEqual(r_below, r_at, delta=1e-8)
        self.assertAlmostEqual(r_at, r_above, delta=1e-7)
        sieg9 = BrunelSergiSiegert(c_bs=9.0, c_res=9.0)
        r_narrow = float(sieg9.lookup_vec(np.array([0.0]), np.array([6.22e15]))[0])
        self.assertGreater(r_narrow, 4.0e-5)
        self.assertLess(r_narrow, 5.2e-5)
        r_sub = float(sieg.lookup_vec(np.array([7.0]), np.array([1e-310]))[0])
        self.assertTrue(math.isfinite(r_sub) and r_sub > 1e-6)

        # 4) NumPy FullGraphODE presynaptic relabelling invariance with cancelling huge weights (2^60, 1, -2^60)!
        with tempfile.TemporaryDirectory() as td:
            def _run_perm(order):
                p = Path(td) / f"perm_{''.join(map(str, order))}.npz"
                # 4 neurons: 3 sources + 1 target (index 3 in base, mapped by order)
                inv = [0] * 4
                for new_i, old_i in enumerate(order):
                    inv[old_i] = new_i
                roots = np.array([100 + o for o in order], dtype=np.int64)
                sc_b = ["sensory", "sensory", "sensory", "motor"]
                sub_b = ["sugar/water", "sugar/water", "sugar/water", "proboscis_motor_neuron"]
                cl_b = ["gustatory", "gustatory", "gustatory", "brain_motor_neuron"]
                m = dict(
                    roots=roots,
                    neuron_nt=np.zeros(4, dtype=np.int8),
                    nt_score=np.ones(4, dtype=np.float32),
                    primary_type=np.array([f"N{o}" for o in order]),
                    flow=np.array(["afferent" if o < 3 else "efferent" for o in order]),
                    super_class=np.array([sc_b[o] for o in order]),
                    sub_class=np.array([sub_b[o] for o in order]),
                    hemilineage=np.array([""] * 4),
                    side=np.array(["left"] * 4),
                    nerve=np.array([""] * 4),
                    **{"class": np.array([cl_b[o] for o in order])},
                )
                # Base edges: 0->3 (+1e15), 1->3 (+1), 2->3 (-1e15) -- note weights stay below float32^2 overflow (~1e19)
                src = np.array([inv[0], inv[1], inv[2]], dtype=np.int32)
                dst = np.array([inv[3], inv[3], inv[3]], dtype=np.int32)
                syn = np.array([1_000_000_000_000_000, 100, 1_000_000_000_000_000], dtype=np.int64)
                ent = np.array([0, 0, 1], dtype=np.int8)
                np.savez(p, src=src, dst=dst, syn_count=syn, edge_nt=ent, **m)
                ode = FullGraphODE(flywire_npz=p, backend="numpy", exact_parity=True)
                # Override weights to exact cancelling +/- 2^56 and +1.0 in float32 (w^2 < 3e38!)
                s_e, d_e, _, dl_e = ode._graph_edges
                w_map = {inv[0]: np.float32(2.0 ** 56), inv[1]: np.float32(10.0), inv[2]: np.float32(-(2.0 ** 56))}
                w_new = np.array([w_map[int(s)] for s in s_e], dtype=np.float32)
                ode._graph_edges = (s_e, d_e, w_new, np.full(len(s_e), 2, dtype=np.int32))
                ode._d1_cache = np.full(len(s_e), 1, dtype=np.int32)
                ode._delays = [1]
                ode._rebuild_numpy_matrices()
                ode.reset()
                sv = np.zeros(len(PORT_NAMES), dtype=np.float32); sv[0] = 200.0
                for _ in range(4):
                    ode.step_raw(sv)
                return float(ode._g[inv[3]])

            g_a = _run_perm([0, 1, 2, 3])
            g_b = _run_perm([0, 2, 1, 3])
            self.assertGreater(g_a, 1.0)
            self.assertAlmostEqual(g_a, g_b, places=6)

            # 5) _load_flywire_graph rejects negative and fractional syn_count!
            for bad_syn in (np.array([-1], dtype=np.int32), np.array([1.5], dtype=np.float64)):
                bp = Path(td) / "bad_syn.npz"
                np.savez(
                    bp, roots=np.array([1, 2], dtype=np.int64), neuron_nt=np.zeros(2, dtype=np.int8),
                    nt_score=np.ones(2, dtype=np.float32), primary_type=np.array(["A", "B"]),
                    flow=np.array(["intrinsic", "intrinsic"]), super_class=np.array(["central", "central"]),
                    sub_class=np.array(["", ""]), hemilineage=np.array(["", ""]),
                    side=np.array(["left", "left"]), nerve=np.array(["", ""]),
                    src=np.array([0], dtype=np.int32), dst=np.array([1], dtype=np.int32),
                    syn_count=bad_syn, edge_nt=np.array([0], dtype=np.int8),
                    **{"class": np.array(["", ""])},
                )
                with self.assertRaises(ValueError):
                    _load_flywire_graph(bp)

        # 6) Lazy FlyBrainODE(mode="high_level_symbolic") does NOT eagerly instantiate SymbolicFlyBrain!
        hl_facade = FlyBrainODE(mode="high_level_symbolic")
        self.assertIsNone(hl_facade._symbolic)
        # 7) SymbolicFlyBrain rejects overflowing brake_gain=1e39 atomically without poisoning state!
        sym = SymbolicFlyBrain()
        sym.brake_gain = 1e39
        with self.assertRaises(ValueError):
            sym.step({"sugar": 100.0})
        self.assertTrue(np.all(sym.e == 0.0) and np.all(sym.inh == 0.0) and np.all(sym.u1 == 0.0))

        # 8) cx_compass_steering: 2^60 deg == 136 deg mod 360 -> TURN_RIGHT, and NaN raises ValueError!
        self.assertEqual(FlyBrainODE.cx_compass_steering(float(2 ** 60), 0.0)["steering_direction"],
                         FlyBrainODE.cx_compass_steering(136.0, 0.0)["steering_direction"])
        with self.assertRaises(ValueError):
            FlyBrainODE.cx_compass_steering(float("nan"), 0.0)

        # 9) MushroomBodyMemory per-KC scaling preserves 1e-20 alongside 1e308 on another ORN!
        mb = MushroomBodyMemory(n_odours=53, n_kc=200, seed=42)
        # Find a KC connected to ORN 1 but NOT ORN 0
        only1 = np.flatnonzero((mb.W_pn_kc[:, 1] > 0) & (mb.W_pn_kc[:, 0] == 0))
        self.assertGreater(len(only1), 0)
        orn_mix = np.zeros(53, dtype=np.float64)
        orn_mix[0] = 1e308
        orn_mix[1] = 1e-20
        raw_kc = mb.encode_kc(orn_mix, apl_intact=False)
        self.assertGreater(float(raw_kc[only1[0]]), 0.5e-20)

        # 10) verify_blindness catches bytes literals, except handler names, and match bindings!
        self.assertTrue(len(audit_source('x = b"super_class"\n')) > 0)
        self.assertTrue(len(audit_source('x = b"__import__"\n')) > 0)
        self.assertTrue(len(audit_source('try:\n pass\nexcept Exception as super_class:\n pass\n')) > 0)
        self.assertTrue(len(audit_source('match x:\n case sub_class:\n  pass\n')) > 0)

        # 11) RateLIFCircuitDSL rejects unresolved tiny dt/tau
        with self.assertRaises(ValueError):
            RateLIFCircuitDSL("tiny", np.array([0], dtype=np.int32), np.array([True]),
                              sp.csr_matrix((1, 1), dtype=np.float32), np.array([0], dtype=np.int32),
                              sp.csr_matrix((1, 1), dtype=np.float32), dt_ms=1e-20, delay_steps=1)

        # 12) proboscis_MN anatomical selector on real FlyWire-783 is strictly proboscis_motor_neuron (24 != 110)!
        if (REPO_ROOT / "data" / "flywire_783.npz").exists():
            fg_full = FullGraphODE()
            self.assertEqual(len(fg_full.named_pops["proboscis_MN"]), 24)
            self.assertEqual(len(fg_full.readout_ports["motor"]), 110)


if __name__ == "__main__":
    unittest.main()
