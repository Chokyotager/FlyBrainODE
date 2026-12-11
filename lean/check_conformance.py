#!/usr/bin/env python3
"""Executable-to-Lean Conformance Bridge (`lean/check_conformance.py`).

Directly exercises the ACTUAL compiled C++17 engines (`cpp/flybrain_ode.so`, `cpp/shiu_sim.so`)
and the standalone Python brain (`decoded_fly_brain.py`) to verify empirical conformance with the
formal Lean 4 theorems in `lean/FlyBrainVerified.lean` and `lean/SemanticFlyBrainProofs.lean`:

  1. Theorem 1  (Zero-Hallucination): Exact 0.00 Hz resting state across C++ ODE + Python brains.
  2. Theorem 17 & 25 (Graph Isomorphism + Complete Label/Observer Invariance): Random neuron
     relabelling, cell-class shuffling, and readout-tag flips produce 0.000000 drift in `cpp/flybrain_ode.so`.
  3. Theorem 26 (Multi-Step Continuous Time-Scale Equivariance): Rescaling `(tau_m, tau_s, tau_ref, dt, 1/I)`
     by `alpha in {0.5, 2.0}` preserves full multi-step rate trajectories `alpha * r'(t) == r(t)` in C++17.
  4. Theorem 29 (Uniform Multi-Step Global Boundedness): Under 2,000 Hz overdrive on a coupled E/I graph,
     all neuron firing rates stay strictly inside `[0, 1/2.2 spk/ms]` (`454.55 Hz`) with zero NaN/Inf.
  5. Theorem 31 (Synchrony Impossibility Motif):
     Runs the exact 4-neuron LIF motif `A -> {B, C} -> D` (`w = 25 mV`, `v_thr = 7 mV`) inside the actual
     `cpp/shiu_sim.so` spiking engine under synchronous vs. independent `(B, C)` spikes with matched
     marginal counts `p`, confirming empirical `r_D(sync) >> r_D(indep)` and matching Theorem 31.
  6. Semantic Theorems S1-S10: Verifies all 10 Rung-4 cognitive invariants directly on `DecodedFlyBrain`.
"""
from __future__ import annotations

import ctypes as C
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_fp_lib():
    so = REPO_ROOT / "cpp" / "flybrain_ode.so"
    if not so.exists():
        return None
    lib = C.CDLL(str(so))
    p64 = C.POINTER(C.c_int64)
    p32 = C.POINTER(C.c_int32)
    pu8 = C.POINTER(C.c_uint8)
    pi8 = C.POINTER(C.c_int8)
    pf32 = C.POINTER(C.c_float)

    lib.fp_create_ex.argtypes = [C.c_int32, C.c_int64, p64, p32, pf32, p32, pu8, C.c_int32, pi8, C.c_int32, pi8, C.c_float, C.c_float]
    lib.fp_create_ex.restype = C.c_void_p
    for fn in ("fp_destroy", "fp_get_rates"):
        getattr(lib, fn).restype = None
    for fn in ("fp_set_biophysics", "fp_set_params", "fp_step_custom"):
        getattr(lib, fn).restype = C.c_int32
    lib.fp_destroy.argtypes = [C.c_void_p]
    lib.fp_set_biophysics.argtypes = [C.c_void_p, C.c_float, C.c_float, C.c_float, C.c_float, C.c_float]
    lib.fp_set_params.argtypes = [C.c_void_p] + [C.c_float] * 11 + [pf32, pf32, pf32]
    lib.fp_step_custom.argtypes = [C.c_void_p, pf32, C.c_int32, p32, pf32, pf32]
    lib.fp_get_rates.argtypes = [C.c_void_p, C.c_int32, p32, pf32]
    return lib


def _load_shiu_lib():
    so = REPO_ROOT / "cpp" / "shiu_sim.so"
    if not so.exists():
        return None
    lib = C.CDLL(str(so))
    p64 = C.POINTER(C.c_int64)
    p32 = C.POINTER(C.c_int32)
    pu8 = C.POINTER(C.c_uint8)
    pf32 = C.POINTER(C.c_float)
    lib.sim_create.argtypes = [C.c_int32, C.c_int64, p64, p32, pf32, p32, C.c_float, C.c_float, pf32, pf32, p32, C.c_int32]
    lib.sim_create.restype = C.c_void_p
    lib.sim_destroy.argtypes = [C.c_void_p]
    lib.sim_destroy.restype = None
    lib.sim_reset.argtypes = [C.c_void_p, pf32, pf32, pu8, pu8, pu8, C.c_int32, C.c_int32, C.c_uint64]
    lib.sim_reset.restype = C.c_int32
    lib.sim_step.argtypes = [C.c_void_p, C.c_int32, p32, pf32, C.c_int32, p32, pf32, C.c_int32, p32, pf32, p32, C.c_int32]
    lib.sim_step.restype = C.c_int32
    return lib


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _build_toy_csr(N: int = 32, seed: int = 7):
    rng = np.random.default_rng(seed)
    src_l, dst_l, w_l, d_l = [], [], [], []
    for u in range(N):
        for v in range(N):
            if u == v or rng.random() > 0.25:
                continue
            sign = 1.0 if u < int(0.75 * N) else -1.0
            src_l.append(u)
            dst_l.append(v)
            w_l.append(sign * float(rng.uniform(2.0, 14.0)))
            d_l.append(int(rng.integers(2, 6)))
    src = np.asarray(src_l, dtype=np.int32)
    dst = np.asarray(dst_l, dtype=np.int32)
    w = np.asarray(w_l, dtype=np.float32)
    dly = np.asarray(d_l, dtype=np.int32)
    return src, dst, w, dly


def _to_csr(N: int, src: np.ndarray, dst: np.ndarray, w: np.ndarray, dly: np.ndarray):
    order = np.argsort(src, kind="mergesort")
    src, dst, w, dly = src[order], dst[order], w[order], dly[order]
    counts = np.bincount(src, minlength=N)
    ip = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(counts, out=ip[1:])
    return (
        np.require(ip, dtype=np.int64, requirements=("C", "A")),
        np.require(dst, dtype=np.int32, requirements=("C", "A")),
        np.require(w, dtype=np.float32, requirements=("C", "A")),
        np.require(dly, dtype=np.int32, requirements=("C", "A")),
    )


def _run_fp_rollout(lib, N, ip, dst, w, dly, cls, port_of, ro_of, sens_seq, dt_ms=1.0, sim_dt_ms=0.5, biophys=None, use_prod_params: bool = True):
    p64, p32, pu8, pi8, pf32 = C.POINTER(C.c_int64), C.POINTER(C.c_int32), C.POINTER(C.c_uint8), C.POINTER(C.c_int8), C.POINTER(C.c_float)
    N = int(N)
    ip = np.require(ip, dtype=np.int64, requirements=("C", "A"))
    dst = np.require(dst, dtype=np.int32, requirements=("C", "A"))
    w = np.require(w, dtype=np.float32, requirements=("C", "A"))
    dly = np.require(dly, dtype=np.int32, requirements=("C", "A"))
    cls = np.require(cls, dtype=np.uint8, requirements=("C", "A"))
    port_of = np.require(port_of, dtype=np.int8, requirements=("C", "A"))
    ro_of = np.require(ro_of, dtype=np.int8, requirements=("C", "A"))
    sens_arr = np.require(sens_seq, dtype=np.float32, requirements=("C", "A"))
    _check(N > 0 and ip.shape == (N + 1,), f"Invalid ip shape {ip.shape} for N={N}")
    nnz = len(dst)
    _check(dst.ndim == 1 and w.shape == (nnz,) and dly.shape == (nnz,), "Mismatched edge array shapes")
    _check(cls.shape == (N,) and port_of.shape == (N,) and ro_of.shape == (N,), "Mismatched node label shapes")
    n_ports = int(max(1, int(port_of.max()) + 1))
    n_ro = int(max(1, int(ro_of.max()) + 1))
    _check(sens_arr.ndim == 2 and sens_arr.shape[1] == n_ports, f"sens_seq must have shape (T, {n_ports}), got {sens_arr.shape}")
    h = lib.fp_create_ex(
        N, nnz,
        ip.ctypes.data_as(p64), dst.ctypes.data_as(p32), w.ctypes.data_as(pf32), dly.ctypes.data_as(p32),
        cls.ctypes.data_as(pu8), n_ports, port_of.ctypes.data_as(pi8), n_ro, ro_of.ctypes.data_as(pi8),
        float(sim_dt_ms), float(dt_ms),
    )
    _check(bool(h), "fp_create_ex returned null handle")
    try:
        if use_prod_params:
            from fly_brain import UNIVERSAL_PARAMS
            p = UNIVERSAL_PARAMS
            ones_ro = np.ones(n_ro, dtype=np.float32)
            zeros4 = np.zeros(4, dtype=np.float32)
            rc_p = lib.fp_set_params(
                h, C.c_float(p["tau_base_ms"]), C.c_float(p["c_adapt_tau"]),
                C.c_float(p["c_bs"]), C.c_float(p["c_res"]),
                C.c_float(p["c_var_scale"]), C.c_float(p["c_var_scale"]),
                C.c_float(0.0), C.c_float(0.0), C.c_float(0.0),
                C.c_float(0.0), C.c_float(p["sigma_0"]),
                zeros4.ctypes.data_as(pf32), zeros4.ctypes.data_as(pf32), ones_ro.ctypes.data_as(pf32),
            )
            _check(rc_p == 0, f"fp_set_params failed (rc={rc_p})")
        if biophys is not None:
            rc_b = lib.fp_set_biophysics(h, *[float(x) for x in biophys])
            _check(rc_b == 0, f"fp_set_biophysics failed (rc={rc_b})")
        idx = np.require(np.arange(N, dtype=np.int32), dtype=np.int32, requirements=("C", "A"))
        ro_buf = np.require(np.zeros(n_ro, dtype=np.float32), dtype=np.float32, requirements=("C", "A"))
        r_buf = np.require(np.zeros(N, dtype=np.float32), dtype=np.float32, requirements=("C", "A"))
        empty_i = np.require(np.empty(0, dtype=np.int32), dtype=np.int32, requirements=("C", "A"))
        empty_f = np.require(np.empty(0, dtype=np.float32), dtype=np.float32, requirements=("C", "A"))
        traj = np.zeros((len(sens_arr), N), dtype=np.float32)
        for t in range(len(sens_arr)):
            s_arr = np.require(sens_arr[t], dtype=np.float32, requirements=("C", "A"))
            rc_s = lib.fp_step_custom(h, s_arr.ctypes.data_as(pf32), 0, empty_i.ctypes.data_as(p32), empty_f.ctypes.data_as(pf32), ro_buf.ctypes.data_as(pf32))
            _check(rc_s == 0, f"fp_step_custom failed at tick {t} (rc={rc_s})")
            lib.fp_get_rates(h, N, idx.ctypes.data_as(p32), r_buf.ctypes.data_as(pf32))
            traj[t] = r_buf
        return traj
    finally:
        lib.fp_destroy(h)


def check_cpp_conformance() -> dict:
    fp = _load_fp_lib()
    shiu = _load_shiu_lib()
    if fp is None or shiu is None:
        return {"skipped": True, "reason": "cpp/flybrain_ode.so or cpp/shiu_sim.so not built (run `make build`)"}

    N = 32
    src, dst, w, dly = _build_toy_csr(N=N, seed=7)
    ip, dst_c, w_c, dly_c = _to_csr(N, src, dst, w, dly)
    cls1 = np.zeros(N, dtype=np.uint8)
    port_of = np.full(N, -1, dtype=np.int8); port_of[:4] = 0; port_of[4:8] = 1
    ro_of1 = np.full(N, -1, dtype=np.int8); ro_of1[20:] = 0

    # 1. Theorem 1: Resting zero-hallucination
    zero_seq = np.zeros((100, 2), dtype=np.float32)
    tr_zero = _run_fp_rollout(fp, N, ip, dst_c, w_c, dly_c, cls1, port_of, ro_of1, zero_seq)
    t1_max = float(np.max(np.abs(tr_zero)))
    _check(t1_max == 0.0, f"Theorem 1 violation: resting max={t1_max}")

    # 2. Theorems 17 & 25: Graph permutation + arbitrary label/readout flips -> 0.00% trajectory drift
    stim = np.zeros((120, 2), dtype=np.float32)
    stim[10:80, 0] = 160.0
    stim[40:100, 1] = 120.0
    tr_ref = _run_fp_rollout(fp, N, ip, dst_c, w_c, dly_c, cls1, port_of, ro_of1, stim)
    # Non-vacuity guard: driven and non-driven connected neurons must fire positively!
    _check(float(tr_ref[:, :8].max()) > 0.01, "ODE conformance vacuous: driven neurons silent")
    _check(float(tr_ref[:, 8:].max()) > 0.001, "ODE conformance vacuous: recurrent non-driven neurons silent")

    rng = np.random.default_rng(123)
    perm = rng.permutation(N)
    inv_perm = np.argsort(perm)
    src_p = perm[src].astype(np.int32)
    dst_p = perm[dst].astype(np.int32)
    ip_p, dst_pc, w_pc, dly_pc = _to_csr(N, src_p, dst_p, w, dly)
    cls2 = rng.integers(0, 7, size=N, dtype=np.uint8)
    port_p = port_of[inv_perm]
    ro_of2 = rng.integers(-1, 3, size=N, dtype=np.int8)
    tr_perm = _run_fp_rollout(fp, N, ip_p, dst_pc, w_pc, dly_pc, cls2, port_p, ro_of2, stim)
    t25_drift = float(np.max(np.abs(tr_ref - tr_perm[:, perm])))
    _check(t25_drift < 1e-6, f"Theorem 25 drift: {t25_drift}")

    # 3. Theorem 26: Continuous time-scale equivariance (alpha = 0.5x and 2.0x)
    tr_1x = _run_fp_rollout(fp, N, ip, dst_c, w_c, dly_c, cls1, port_of, ro_of1, stim, dt_ms=1.0, sim_dt_ms=0.5,
                            biophys=(20.0, 5.0, 7.0, 2.5, 68.75))
    tr_2x = _run_fp_rollout(fp, N, ip, dst_c, w_c, dly_c, cls1, port_of, ro_of1, stim / 2.0, dt_ms=2.0, sim_dt_ms=1.0,
                            biophys=(40.0, 10.0, 7.0, 5.0, 68.75))
    tr_05x = _run_fp_rollout(fp, N, ip, dst_c, w_c, dly_c, cls1, port_of, ro_of1, stim * 2.0, dt_ms=0.5, sim_dt_ms=0.25,
                             biophys=(10.0, 2.5, 7.0, 1.25, 68.75))
    # Non-vacuity guard directly on the actual compared time-scale trajectories!
    _check(float(tr_1x[:, :8].max()) > 0.01 and float(tr_1x[:, 8:].max()) > 0.001, "Theorem 26 trajectories vacuous")
    t26_err_2x = float(np.max(np.abs(tr_1x - 2.0 * tr_2x)))
    t26_err_05x = float(np.max(np.abs(tr_1x - 0.5 * tr_05x)))
    _check(t26_err_2x < 1e-4 and t26_err_05x < 1e-4, f"Theorem 26 error: 2x={t26_err_2x}, 0.5x={t26_err_05x}")

    # 4. Theorem 29: Uniform boundedness under extreme 2,000 Hz overdrive (Shiu tau_ref = 2.2 ms -> rMax = 5/11 spk/ms)
    overdrive = np.full((150, 2), 2000.0, dtype=np.float32)
    tr_od = _run_fp_rollout(fp, N, ip, dst_c, w_c, dly_c, cls1, port_of, ro_of1, overdrive)
    _check(bool(np.all(np.isfinite(tr_od))), "Theorem 29 non-finite rate")
    t29_min, t29_max = float(tr_od.min()), float(tr_od.max())
    r_max_shiu = 1.0 / 2.2
    _check(t29_max > 0.05, f"Theorem 29 vacuous overdrive response: max={t29_max}")
    _check(0.0 <= t29_min and t29_max <= r_max_shiu + 1e-5, f"Theorem 29 bound violation: [{t29_min}, {t29_max}]")

    # 5. Theorem 31: Live 4-neuron LIF synchrony impossibility motif A(0) -> {B(1), C(2)} -> D(3) in `cpp/shiu_sim.so`
    #    with matched marginal firing counts and clean state resets between trials
    p64, p32, pf32 = C.POINTER(C.c_int64), C.POINTER(C.c_int32), C.POINTER(C.c_float)
    n4 = 4
    ip4 = np.array([0, 2, 3, 4, 4], dtype=np.int64)
    ix4 = np.array([1, 2, 3, 3], dtype=np.int32)
    w4 = np.array([50.0, 50.0, 25.0, 25.0], dtype=np.float32)
    d4 = np.array([1, 1, 1, 1], dtype=np.int32)
    tm4 = np.full(n4, 20.0, dtype=np.float32)
    vt4 = np.full(n4, 7.0, dtype=np.float32)
    rf4 = np.full(n4, max(0, int(math.floor(2.2 / 0.5 + 1e-3)) - 1), dtype=np.int32)

    def run_motif_shiu(synchronous: bool, n_events: int = 400, p: float = 0.25, seed: int = 42, indep_pulse_tick: int = 0):
        rng_m = np.random.default_rng(seed)
        st = shiu.sim_create(
            n4, 4, ip4.ctypes.data_as(p64), ix4.ctypes.data_as(p32), w4.ctypes.data_as(pf32), d4.ctypes.data_as(p32),
            0.5, 5.0, tm4.ctypes.data_as(pf32), vt4.ctypes.data_as(pf32), rf4.ctypes.data_as(p32), 0,
        )
        _check(bool(st), "sim_create returned null handle")
        out_sp = np.zeros(16, dtype=np.int32)
        null_i32 = C.POINTER(C.c_int32)()
        null_f32 = C.POINTER(C.c_float)()
        null_u8 = C.POINTER(C.c_uint8)()
        b_spikes = c_spikes = d_spikes = obs_coinc = 0
        a_hist = np.zeros(60, dtype=np.int32)
        b_hist = np.zeros(60, dtype=np.int32)
        c_hist = np.zeros(60, dtype=np.int32)
        try:
            n_on = int(round(p * n_events))
            b_sched = np.array([1] * n_on + [0] * (n_events - n_on), dtype=np.int8)
            rng_m.shuffle(b_sched)
            c_sched = b_sched.copy()
            if not synchronous:
                rng_m.shuffle(c_sched)
            for ev in range(n_events):
                rc_rst = shiu.sim_reset(st, null_f32, null_f32, null_u8, null_u8, null_u8, 1, -1, C.c_uint64(ev + 1))
                _check(rc_rst == 0, f"Theorem 31 sim_reset failed (rc={rc_rst}) on trial {ev}")
                b_fire, c_fire = bool(b_sched[ev]), bool(c_sched[ev])
                b_ticks, c_ticks = set(), set()
                d_ev = 0
                for step in range(60):
                    # In synchronous mode, drive upstream fork A(0) at step=0 so A->B and A->C deliver correlated spikes;
                    # in independent mode, drive B(1) and C(2) at exact fork-arrival tick so per-tick marginal histograms match identically!
                    if step == 0 and synchronous and b_fire:
                        g_idx = np.array([0], dtype=np.int32)
                        g_val = np.array([50.0], dtype=np.float32)
                        ns = shiu.sim_step(st, 1, g_idx.ctypes.data_as(p32), g_val.ctypes.data_as(pf32),
                                           0, null_i32, null_f32, 0, null_i32, null_f32, out_sp.ctypes.data_as(p32), 16)
                    elif step == indep_pulse_tick and (not synchronous) and (b_fire or c_fire):
                        g_idx = np.array(([1] if b_fire else []) + ([2] if c_fire else []), dtype=np.int32)
                        g_val = np.full(len(g_idx), 50.0, dtype=np.float32)
                        ns = shiu.sim_step(st, len(g_idx), g_idx.ctypes.data_as(p32), g_val.ctypes.data_as(pf32),
                                           0, null_i32, null_f32, 0, null_i32, null_f32, out_sp.ctypes.data_as(p32), 16)
                    else:
                        ns = shiu.sim_step(st, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32,
                                           out_sp.ctypes.data_as(p32), 16)
                    _check(ns >= 0, f"Theorem 31 sim_step failed (rc={ns}) on trial {ev}, step {step}")
                    if ns > 0:
                        sp_set = set(int(x) for x in out_sp[:ns])
                        if 0 in sp_set:
                            a_hist[step] += 1
                        if 1 in sp_set:
                            b_spikes += 1
                            b_ticks.add(step)
                            b_hist[step] += 1
                        if 2 in sp_set:
                            c_spikes += 1
                            c_ticks.add(step)
                            c_hist[step] += 1
                        if 3 in sp_set:
                            d_spikes += 1
                            d_ev += 1
                bc_coinc_ev = bool(b_ticks & c_ticks)
                if bc_coinc_ev:
                    obs_coinc += 1
                _check((d_ev == 1) == bc_coinc_ev, (
                    f"Theorem 31 per-trial coincidence mismatch on trial {ev}: "
                    f"b_ticks={sorted(b_ticks)}, c_ticks={sorted(c_ticks)}, d_ev={d_ev}"
                ))
        finally:
            shiu.sim_destroy(st)
        return d_spikes / float(n_events), b_spikes, c_spikes, d_spikes, obs_coinc, a_hist, b_hist, c_hist

    p_sync, b_s, c_s, d_s, coinc_s, a_hist_s, b_hist_s, c_hist_s = run_motif_shiu(synchronous=True, n_events=400, p=0.25, seed=42)
    # In sync arm: A spikes at sync_a_tick -> A->B/C (delay=1) arrives at sync_a_tick + 1 -> B/C receive identical g=50.0.
    # Driving B/C directly at indep_pulse_tick = sync_a_tick + 1 produces the EXACT same per-tick marginal spike histograms!
    sync_a_tick = int(np.flatnonzero(a_hist_s > 0)[0])
    p_indep, b_i, c_i, d_i, coinc_i, _, b_hist_i, c_hist_i = run_motif_shiu(
        synchronous=False, n_events=400, p=0.25, seed=42, indep_pulse_tick=sync_a_tick + 1
    )
    _check(np.array_equal(b_hist_s, b_hist_i) and np.array_equal(c_hist_s, c_hist_i), (
        f"Theorem 31 per-tick marginal histogram mismatch: sync_B={np.flatnonzero(b_hist_s)}, indep_B={np.flatnonzero(b_hist_i)}"
    ))
    _check(b_s == b_i == 100 and c_s == c_i == 100, f"Theorem 31 marginal B/C mismatch: sync=({b_s},{c_s}), indep=({b_i},{c_i})")
    _check(d_s == coinc_s == 100 and d_i == coinc_i and coinc_i > 0, (
        f"Theorem 31 realized coincidence mismatch: d_s={d_s}/{coinc_s}, d_i={d_i}/{coinc_i}"
    ))
    _check(p_sync > 0.18 and 0.0 < p_indep < 0.12 and p_sync > 2.0 * p_indep, (
        f"Theorem 31 motif mismatch in shiu_sim.so: sync={p_sync:.3f}, indep={p_indep:.3f}"
    ))

    return {
        "skipped": False,
        "T1_zero_rest_max_rate": t1_max,
        "T17_T25_perm_and_label_flip_max_drift": t25_drift,
        "T26_timescale_2x_max_err": t26_err_2x,
        "T26_timescale_05x_max_err": t26_err_05x,
        "T29_overdrive_rate_range_spk_ms": [round(t29_min, 6), round(t29_max, 6)],
        "T31_shiu_motif_p025_sync_vs_indep": {"p_sync": round(p_sync, 4), "p_indep": round(p_indep, 4), "theory": [0.25, 0.0625]},
        "all_cpp_checks_passed": True,
    }


def check_semantic_conformance() -> dict:
    from decoded_fly_brain import DecodedFlyBrain

    b = DecodedFlyBrain()
    # S1: Zero-rest
    z = b.step()
    _check(float(np.max(np.abs(z["commands_50"]))) == 0.0 and float(np.max(np.abs(z["hubs_24"]))) == 0.0, "S1 zero-rest failed")
    # S2 & S3: Horizontal flow separation HS * H2 == 0 for all (vx, 0)
    for vx in np.linspace(-2.0, 2.0, 21):
        vis = b.optic.compute((float(vx), 0.0))
        _check(vis["HS"] * vis["H2"] == 0.0, f"S2 failed at vx={vx}")
        if vx < -1e-6:
            _check(vis["HS"] > 0.0 and vis["H2"] == 0.0, f"S3 FTB failed at vx={vx}")
        elif vx > 1e-6:
            _check(vis["H2"] > 0.0 and vis["HS"] == 0.0, f"S3 BTF failed at vx={vx}")
    # S4 & S5: MB LTD locality, active weight decrease, and 0.05 floor
    w_before = b.mb.w_app.copy()
    orn = np.zeros(53, dtype=np.float32); orn[:4] = 1.0
    kc = b.mb.encode_kc(orn)
    active = (kc > 0.0)
    inactive = ~active
    _check(int(active.sum()) > 0, "S4/S5 expected active KCs")
    b.mb.learn(orn, dan_punish=1.0)
    _check(bool(np.all(b.mb.w_app[inactive] == w_before[inactive])), "S4 inactive KC modified")
    _check(bool(np.all(b.mb.w_app[active] < w_before[active])), "S4 active KC did not depress")
    # Repeated LTD must monotonically depress EVERY active weight at each step into the exact 0.05 floor
    for step_idx in range(5):
        w_prev = b.mb.w_app.copy()
        b.mb.learn(orn, dan_punish=1.0)
        _check(bool(np.all(b.mb.w_app[inactive] == w_before[inactive])), f"S4 inactive KC modified on LTD step {step_idx + 1}")
        _check(bool(np.all(b.mb.w_app[active] <= w_prev[active])), f"S5 active KC increased on LTD step {step_idx + 1}")
        _check(bool(np.all(b.mb.w_app >= 0.05 - 1e-6)), f"S5 floor violated on LTD step {step_idx + 1}")
    _check(bool(np.all(np.abs(b.mb.w_app[active] - 0.05) < 1e-6)), "S5 repeated LTD did not converge all active KCs to 0.05 floor")
    # S6 & S7: CX closed-loop strict Lyapunov descent away from equilibria & signed nonzero PEN antisymmetry
    for err in np.linspace(-np.pi + 0.2, np.pi - 0.2, 17):
        b.cx.reset(); b.cx.theta = float(err)
        v0 = 1.0 - math.cos(b.cx.theta)
        c1 = b.cx.step(0.0, 0.0, (0.0, 0.0), 0.0)
        turn = 0.08 * c1["DNa_L_minus_R"]
        c2 = b.cx.step(max(0.0, -turn), max(0.0, turn), (0.0, 0.0), 0.0)
        v1 = 1.0 - math.cos(c2["theta_rad"])
        if abs(err) > 0.15:
            _check(v1 < v0 - 1e-4, f"S6 Lyapunov did not strictly decrease at err={err}: {v0} -> {v1}")
        else:
            _check(v1 <= v0 + 1e-9, f"S6 Lyapunov increased at err={err}: {v0} -> {v1}")
    b.cx.reset(); c_lr = b.cx.step(2.0, 0.5, (0.0, 0.0), 0.0)["theta_rad"]
    b.cx.reset(); c_rl = b.cx.step(0.5, 2.0, (0.0, 0.0), 0.0)["theta_rad"]
    c_lr_signed = ((c_lr + math.pi) % (2.0 * math.pi)) - math.pi
    c_rl_signed = ((c_rl + math.pi) % (2.0 * math.pi)) - math.pi
    _check(c_lr_signed > 0.01 and c_rl_signed < -0.01 and abs(c_lr_signed + c_rl_signed) < 1e-9, "S7 PEN signed antisymmetry failed")
    # S8, S9 & S10: CB0216 hysteresis (low -> latched high -> reset low), pC1 gain inversion (base -> active -> released),
    # and production-arbiter shunting veto monotonicity
    b.reset_trial(keep_memory=True)
    st_pre = b.states.step(pulse_CB0216=0.0)
    _check(st_pre["CB0216"] == 0.0, "S8 CB0216 was not low before pulse")
    b.states.step(pulse_CB0216=0.4)
    for _ in range(25):
        st = b.states.step(pulse_CB0216=0.0)
    _check(st["CB0216"] == 1.0, "S8 CB0216 latch failed")
    st_rst = b.states.step(reset_latches=True)
    _check(st_rst["CB0216"] == 0.0, "S8 CB0216 did not clear on reset_latches")
    g25_base = b.states.modulate_module_gains(b.module_ids)
    _check(abs(float(g25_base[6]) - 1.0) < 1e-6 and abs(float(g25_base[17]) - 1.0) < 1e-6, "S9 base pC1 gains not unity")
    b.states.step(pC1_drive=1.0)
    g25 = b.states.modulate_module_gains(b.module_ids)
    _check(g25[6] > 2.0 and g25[17] < 0.5, "S9 pC1 gain inversion failed")
    b.states.step(pC1_drive=0.0)
    g25_rel = b.states.modulate_module_gains(b.module_ids)
    _check(abs(float(g25_rel[6]) - 1.0) < 1e-6 and abs(float(g25_rel[17]) - 1.0) < 1e-6, "S9 released pC1 gains did not return to unity")
    # S10: Production WholeBrainSymbolicArbiter veto toggle test — run two identically initialized arbiters
    # differing ONLY in V_shunt[ci, vj] under active positive drive on ci and active veto feature vj!
    b_with = DecodedFlyBrain()
    b_noveto = DecodedFlyBrain()
    nz_v = np.argwhere(b_with.arbiter.V_shunt > 0.1)
    _check(len(nz_v) > 0, "S10 could not find any positive veto rule in arbiter")
    chosen = None
    for ci_c, vj_c in nz_v:
        ci_i, vj_i = int(ci_c), int(vj_c)
        drv_ch = np.flatnonzero(b_with.arbiter.W_feat[ci_i, :50] > 0.1)
        if vj_i < 50 and len(drv_ch) > 0:
            chosen = (ci_i, vj_i, int(drv_ch[0]))
            break
    _check(chosen is not None, "S10 could not find a sensory-driven command with a sensory veto channel")
    ci, vj, dj = chosen
    b_noveto.arbiter.V_shunt[ci, vj] = 0.0
    inp_50 = np.zeros(50, dtype=np.float32)
    inp_50[dj] = 160.0
    inp_50[vj] = 160.0
    for _ in range(5):
        r_with, _ = b_with.arbiter.step(inp_50, dt_ms=10.0)
        r_noveto, _ = b_noveto.arbiter.step(inp_50, dt_ms=10.0)
    _check(float(r_noveto[ci]) > 1.0 and float(r_with[ci]) < float(r_noveto[ci]) - 1e-3, (
        f"S10 production arbiter veto toggle failed for ({ci},{vj}): with={r_with[ci]:.4f}, without={r_noveto[ci]:.4f}"
    ))
    return {"all_semantic_checks_passed": True, "M07_pC1_gain": round(float(g25[6]), 3), "M18_pC1_gain": round(float(g25[17]), 3)}


def main():
    t0 = time.time()
    cpp_res = check_cpp_conformance()
    sem_res = check_semantic_conformance()
    cpp_ok = bool(not cpp_res.get("skipped") and cpp_res.get("all_cpp_checks_passed"))
    report = {
        "elapsed_s": round(time.time() - t0, 3),
        "cpp_conformance": cpp_res,
        "semantic_conformance": sem_res,
        "all_passed": bool(sem_res["all_semantic_checks_passed"] and cpp_ok),
    }
    print(json.dumps(report, indent=2))
    _check(report["all_passed"], "Executable conformance bridge failed (or native C++ checks were skipped)!")


if __name__ == "__main__":
    main()
