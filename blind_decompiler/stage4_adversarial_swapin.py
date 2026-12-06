#!/usr/bin/env python3
"""STAGE 4: Adversarial Active-Probing & Live 139,255-Neuron Spiking Swap-In Verification.

Strictly blind (ZERO biological labels, ZERO hand-coded circuit templates!).
For the top 4 deep multi-hop sensorimotor modules discovered in Stages 1-3:
  1. Excises each module's 150-neuron causal interior bottleneck (`deleted = 1`) inside
     the LIVE 139,255-neuron stochastic LIF spiking brain (`cpp/shiu_sim.so`).
  2. Substitutes the open-ended GP-synthesized symbolic expression tree at runtime:
       - Reads ONLY live emitted spikes of the module's upstream sensory port(s) every 0.5 ms.
       - Steps the synthesized symbolic ODE `tau * dR/dt = -R + 100 * f_GP(u0_live, u1_live)`.
       - Injects physical synaptic conductance `sum_{i in excised} W[i, j] * alpha_i * R(t) * dt`
         back across ALL outgoing connectome synapses of the excised bottleneck into the live brain!
  3. Adversarial Active-Probing Refinement Loop:
       - Round 1: Synthesize bottleneck equation `f_1` from a sparse 12-point initial grid.
       - Adversarial Probe: Test 6 unseen time-varying waveforms inside the live spiking brain,
         identify the 2 worst-case adversarial failure regimes (highest intact vs. swap-in error),
         actively probe them in the oracle, and re-evolve `f_2` via open-ended GP (Round 2).
       - Untouched Final Spiking Test Suite: Evaluate Intact vs. Lesion vs. Round-1 Swap-In vs.
         Round-2 Adversarial-Refined Swap-In on 4 completely untouched dynamic waveforms (averaged
         across 3 spiking seeds).
  4. Simultaneous Multi-Circuit Live Spiking Swap-In:
       - Excises ALL 4 deep bottlenecks (up to 600 interior neurons) AT ONCE inside a single
         live 139,255-neuron spiking simulation and runs all 4 symbolic equations concurrently!

Outputs: `results/blind/stage4_adversarial_swapin_results.json`
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blind_decompiler.oracle import BlindConnectomeOracle
from blind_decompiler.stage3_symbolic_gp import eval_safe_expr, run_symbolic_gp

RESULTS_DIR = REPO_ROOT / "results" / "blind"


def _build_waveform(T_ms: int, kind: str, amp0: float, amp1: float) -> Tuple[np.ndarray, np.ndarray]:
    """Generate time-varying 1 ms stimulus envelopes [T_ms] for input 0 and input 1."""
    t = np.arange(T_ms, dtype=np.float32)
    u0 = np.zeros(T_ms, dtype=np.float32)
    u1 = np.zeros(T_ms, dtype=np.float32)
    if kind == "step":
        u0[(t >= 20) & (t < 180)] = amp0
        u1[(t >= 20) & (t < 180)] = amp1
    elif kind == "veto_interrupt":
        u0[(t >= 15) & (t < 190)] = amp0
        u1[(t >= 85) & (t < 155)] = amp1
    elif kind == "ramp":
        m = (t >= 20) & (t < 180)
        u0[m] = amp0 * (t[m] - 20.0) / 160.0
        u1[(t >= 100) & (t < 180)] = amp1
    elif kind == "double_pulse":
        u0[((t >= 20) & (t < 80)) | ((t >= 120) & (t < 180))] = amp0
        u1[(t >= 120) & (t < 180)] = amp1
    elif kind == "sine_wave":
        m = t >= 15
        u0[m] = amp0 * (0.55 + 0.45 * np.sin(2.0 * np.pi * (t[m] - 15.0) / 90.0))
        u1[m] = amp1 * (0.5 + 0.5 * np.cos(2.0 * np.pi * (t[m] - 15.0) / 120.0))
    return u0, u1


def _assemble_poi(in0: np.ndarray, in1: np.ndarray, u0_1ms: np.ndarray, u1_1ms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T_ms = len(u0_1ms)
    if len(in1) == 0:
        poi_idx = in0
        poi_hz = np.broadcast_to(u0_1ms[:, None], (T_ms, len(in0))).copy()
        return poi_idx, poi_hz
    # Handle any overlap cleanly by taking max drive
    s0 = set(in0.tolist())
    in1_only = np.array([x for x in in1.tolist() if x not in s0], dtype=np.int32)
    poi_idx = np.concatenate([in0, in1_only])
    poi_hz = np.zeros((T_ms, len(poi_idx)), dtype=np.float32)
    poi_hz[:, :len(in0)] = u0_1ms[:, None]
    if len(in1_only) > 0:
        poi_hz[:, len(in0):] = u1_1ms[:, None]
    return poi_idx, poi_hz


def _make_swap_step_fn(py_expr: str, tau_ms: float, has_u1: bool):
    state = [0.0]

    def step(u_filt: np.ndarray, dt_ms: float) -> float:
        u0 = float(u_filt[0]) / 100.0
        if has_u1 and len(u_filt) > 1:
            u1 = float(u_filt[1]) / 100.0
            raw = eval_safe_expr(py_expr, {"u0": u0, "u1": u1})
        else:
            raw = eval_safe_expr(py_expr, {"u0": u0})
        target_hz = max(0.0, min(400.0, raw * 100.0))
        alpha = math.exp(-dt_ms / max(tau_ms, 2.0))
        state[0] = alpha * state[0] + (1.0 - alpha) * target_hz
        return state[0]

    return step


def _compute_outgoing_synaptic_map(oracle: BlindConnectomeOracle, excised: np.ndarray, alpha_profile: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact physical outgoing synaptic weight vector `w_out[j] = sum_{i in excised} W[i, j] * alpha_i`
    onto ALL live downstream connectome nodes `j not in excised`.
    """
    sub_rows = oracle.W_out[excised, :]  # [n_exc, N]
    weighted = np.asarray(alpha_profile @ sub_rows).ravel().astype(np.float32)
    weighted[excised] = 0.0
    nz = np.flatnonzero(np.abs(weighted) > 1e-4).astype(np.int32)
    return nz, weighted[nz]


def _probe_bottleneck_points(
    oracle: BlindConnectomeOracle,
    in0: np.ndarray,
    in1: np.ndarray,
    excised: np.ndarray,
    pts: List[Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure live input firing rates (r_in0, r_in1) -> excised bottleneck mean rate R_bot in ODE oracle."""
    n_in0, n_in1, n_ex = len(in0), len(in1), len(excised)
    rec = np.concatenate([in0, in1, excised])
    X = np.zeros((len(pts), 2 if n_in1 > 0 else 1), dtype=np.float64)
    y = np.zeros(len(pts), dtype=np.float64)
    prof_accum = np.zeros(n_ex, dtype=np.float64)
    prof_cnt = 0

    for idx, (u0, u1) in enumerate(pts):
        e_i, e_h = [], []
        if u0 > 0.0:
            e_i.append(in0)
            e_h.append(np.full(n_in0, u0, dtype=np.float32))
        if u1 > 0.0 and n_in1 > 0:
            e_i.append(in1)
            e_h.append(np.full(n_in1, u1, dtype=np.float32))
        if e_i:
            ei = np.concatenate(e_i)
            eh = np.concatenate(e_h)
            tr = oracle.run_ode(120, 30, lambda t, a=ei, b=eh: (a, b) if t >= 10 else (None, None), rec)
        else:
            tr = oracle.run_ode(120, 30, lambda t: (None, None), rec)
        r_ss = tr[-2:].mean(axis=0)
        r_in0 = float(r_ss[:n_in0].mean())
        r_ex_vec = r_ss[n_in0 + n_in1:]
        r_ex = float(r_ex_vec.mean())
        if n_in1 > 0:
            r_in1 = float(r_ss[n_in0:n_in0 + n_in1].mean())
            X[idx] = [r_in0 / 100.0, r_in1 / 100.0]
        else:
            X[idx] = [r_in0 / 100.0]
        y[idx] = r_ex / 100.0
        if u0 >= 100.0 and u1 == 0.0 and r_ex > 1.0:
            prof_accum += r_ex_vec
            prof_cnt += 1

    if prof_cnt > 0 and prof_accum.mean() > 1e-6:
        alpha = prof_accum / (prof_accum.mean() + 1e-9)
    else:
        alpha = np.ones(n_ex, dtype=np.float64)
    return X, y, alpha


def _eval_spiking_suite(
    oracle: BlindConnectomeOracle,
    in0: np.ndarray,
    in1: np.ndarray,
    out_nodes: np.ndarray,
    excised: np.ndarray,
    inj_idx: np.ndarray,
    inj_w: np.ndarray,
    py_expr: str,
    tau_ms: float,
    waveforms: List[Tuple[str, float, float]],
    seeds: Tuple[int, ...] = (101, 202, 303),
    T_ms: int = 200,
    dt_bin: int = 10,
) -> dict:
    """Evaluate Intact vs. Lesion vs. Live Spiking Swap-In across a list of dynamic waveforms."""
    has_u1 = len(in1) > 0
    probe_groups = [in0, in1] if has_u1 else [in0]

    intact_traces, lesion_traces, swap_traces = [], [], []
    per_wave_rmse = []

    for w_idx, (kind, amp0, amp1) in enumerate(waveforms):
        u0_1ms, u1_1ms = _build_waveform(T_ms, kind, amp0, amp1)
        poi_idx, poi_hz = _assemble_poi(in0, in1, u0_1ms, u1_1ms)

        acc_int = np.zeros(T_ms // dt_bin, dtype=np.float64)
        acc_les = np.zeros(T_ms // dt_bin, dtype=np.float64)
        acc_swp = np.zeros(T_ms // dt_bin, dtype=np.float64)
        for sd in seeds:
            tr_int = oracle.run_spiking(T_ms, dt_bin, poi_idx, poi_hz, out_nodes, seed=sd).mean(axis=1)
            tr_les = oracle.run_spiking(T_ms, dt_bin, poi_idx, poi_hz, out_nodes, seed=sd, silenced_idx=excised).mean(axis=1)
            step_fn = _make_swap_step_fn(py_expr, tau_ms, has_u1)
            tr_swp = oracle.run_spiking_swapin(
                T_ms, dt_bin, poi_idx, poi_hz, excised, probe_groups, inj_idx, inj_w, step_fn, out_nodes, seed=sd,
            ).mean(axis=1)
            acc_int += tr_int
            acc_les += tr_les
            acc_swp += tr_swp

        acc_int /= len(seeds)
        acc_les /= len(seeds)
        acc_swp /= len(seeds)
        intact_traces.append(acc_int)
        lesion_traces.append(acc_les)
        swap_traces.append(acc_swp)
        per_wave_rmse.append(float(np.sqrt(np.mean((acc_int - acc_swp) ** 2))))

    ci = np.concatenate(intact_traces)
    cl = np.concatenate(lesion_traces)
    cs = np.concatenate(swap_traces)

    les_rmse = float(np.sqrt(np.mean((ci - cl) ** 2)))
    swp_rmse = float(np.sqrt(np.mean((ci - cs) ** 2)))
    int_mean = float(ci.mean())
    les_mean = float(cl.mean())
    swp_mean = float(cs.mean())
    les_drop_pct = (int_mean - les_mean) / max(int_mean, 1e-6) * 100.0
    # Functional restoration: fraction of lesion RMSE eliminated by live symbolic Swap-In!
    rmse_recovery_pct = (1.0 - swp_rmse / max(les_rmse, 1e-6)) * 100.0
    # Rate restoration: how close mean firing rate returned from lesion to intact
    rate_recovery_pct = (1.0 - abs(int_mean - swp_mean) / max(abs(int_mean - les_mean), 1e-6)) * 100.0
    temp_r_les = float(np.corrcoef(ci, cl)[0, 1]) if (np.std(ci) > 1e-6 and np.std(cl) > 1e-6) else 0.0
    temp_r_swp = float(np.corrcoef(ci, cs)[0, 1]) if (np.std(ci) > 1e-6 and np.std(cs) > 1e-6) else 0.0

    return {
        "intact_mean_hz": round(int_mean, 2),
        "lesion_mean_hz": round(les_mean, 2),
        "swap_mean_hz": round(swp_mean, 2),
        "lesion_drop_pct": round(les_drop_pct, 1),
        "lesion_rmse_hz": round(les_rmse, 2),
        "swap_rmse_hz": round(swp_rmse, 2),
        "rmse_recovery_pct": round(rmse_recovery_pct, 1),
        "rate_recovery_pct": round(rate_recovery_pct, 1),
        "lesion_temporal_r": round(temp_r_les, 4),
        "swap_temporal_r": round(temp_r_swp, 4),
        "per_waveform_rmse": [round(x, 2) for x in per_wave_rmse],
    }


def main():
    t0 = time.time()
    print("=" * 94)
    print("  STAGE 4: Adversarial Active-Probing & Live 139,255-Neuron Spiking Swap-In (ZERO Labels)")
    print("=" * 94, flush=True)

    s1 = json.loads((RESULTS_DIR / "stage1_blind_circuits.json").read_text())
    s3 = json.loads((RESULTS_DIR / "stage3_symbolic_gp_results.json").read_text())
    oracle = BlindConnectomeOracle()

    mod_map = {m["id"]: m for m in s1["sensorimotor_modules"]}
    # Take the top 4 deep circuits with highest bottleneck lesion drop from Stage 3D
    s3_mods = sorted(s3["module_transfer_laws"], key=lambda x: -x["lesion_drop_pct"])[:4]

    # Sparse initial probe grid (Round 1: only 12 points -> 8 train / 4 val)
    init_pts = [
        (0.0, 0.0), (50.0, 0.0), (120.0, 0.0), (200.0, 0.0),
        (80.0, 60.0), (160.0, 60.0), (120.0, 160.0), (200.0, 160.0),
        # Val (4)
        (30.0, 0.0), (150.0, 0.0), (100.0, 110.0), (180.0, 120.0),
    ]
    # Adversarial search pool (6 dynamic waveforms inside live spiking simulator)
    adv_pool = [
        ("step", 70.0, 0.0),
        ("step", 210.0, 0.0),
        ("veto_interrupt", 160.0, 180.0),
        ("ramp", 180.0, 100.0),
        ("double_pulse", 150.0, 140.0),
        ("sine_wave", 170.0, 90.0),
    ]
    # UNTOUCHED final live spiking test suite (4 completely distinct unseen dynamic waveforms!)
    untouched_suite = [
        ("step", 140.0, 0.0),
        ("veto_interrupt", 180.0, 150.0),
        ("ramp", 160.0, 130.0),
        ("sine_wave", 150.0, 120.0),
    ]

    circuit_results = []
    multi_swap_specs = []

    for ci, m3 in enumerate(s3_mods):
        mid = m3["circuit_id"]
        pid = m3["modulator_id"]
        m1 = mod_map[mid]
        in0 = np.array(m1["in_nodes"], dtype=np.int32)
        in1 = np.array(mod_map[pid]["in_nodes"], dtype=np.int32) if pid is not None else np.empty(0, dtype=np.int32)
        out_nodes = np.array(m1["out_nodes"], dtype=np.int32)
        excised = np.array(m1["interior_bottleneck"], dtype=np.int32)
        var_names = ["u0", "u1"] if len(in1) > 0 else ["u0"]

        # Estimate bottleneck time constant tau_b on 160 Hz step
        eh_s = np.full(len(in0), 160.0, dtype=np.float32)
        tr_b = oracle.run_ode(120, 2, lambda t, e1=in0, e2=eh_s: (e1, e2) if t >= 10 else (None, None), excised).mean(axis=1)
        ss_b = float(tr_b[-15:].mean())
        above = np.flatnonzero(tr_b[5:] >= 0.632 * ss_b)
        tau_b = float(max(3.0, (int(above[0]) + 1) * 2.0)) if len(above) > 0 else 10.0

        # ROUND 1: Sparse 12-point initial bottleneck probe -> Open-Ended GP
        X1, y1, alpha_prof = _probe_bottleneck_points(oracle, in0, in1, excised, init_pts)
        inj_idx, inj_w = _compute_outgoing_synaptic_map(oracle, excised, alpha_prof)
        gp1 = run_symbolic_gp(
            X1[:8], y1[:8], X1[8:12], y1[8:12], X1[8:12], y1[8:12],
            var_names, pop_size=56, n_gen=18, max_nodes=11, seed=500 + ci,
        )
        expr_r1 = gp1["python_expr"]

        # ADVERSARIAL ACTIVE PROBING: Evaluate Round-1 Live Spiking Swap-In on adv_pool (1 seed fast scan)
        adv_scan = _eval_spiking_suite(
            oracle, in0, in1, out_nodes, excised, inj_idx, inj_w, expr_r1, tau_b, adv_pool, seeds=(777,),
        )
        worst_idx = np.argsort(-np.array(adv_scan["per_waveform_rmse"]))[:2]
        # Actively query oracle at the exact operating points spanned by the 2 worst adversarial regimes!
        adv_pts = []
        for wi in worst_idx:
            _, a0, a1 = adv_pool[int(wi)]
            adv_pts.extend([
                (a0 * 0.4, 0.0), (a0 * 0.85, 0.0), (a0, 0.0),
                (a0 * 0.6, a1 * 0.6), (a0, a1 * 0.5), (a0, a1),
            ])
        X_adv, y_adv, alpha_adv = _probe_bottleneck_points(oracle, in0, in1, excised, adv_pts)
        # Update spatial profile using combined calibration data (zero test leakage!)
        alpha_comb = 0.5 * alpha_prof + 0.5 * alpha_adv
        inj_idx2, inj_w2 = _compute_outgoing_synaptic_map(oracle, excised, alpha_comb)

        # ROUND 2: Re-evolve GP symbolic equation on augmented training set (initial + adversarial probes!)
        X_tr2 = np.vstack([X1[:8], X_adv[:8]])
        y_tr2 = np.concatenate([y1[:8], y_adv[:8]])
        X_val2 = np.vstack([X1[8:12], X_adv[8:]])
        y_val2 = np.concatenate([y1[8:12], y_adv[8:]])
        gp2 = run_symbolic_gp(
            X_tr2, y_tr2, X_val2, y_val2, X_val2, y_val2,
            var_names, pop_size=64, n_gen=22, max_nodes=12, seed=600 + ci,
        )
        expr_r2 = gp2["python_expr"]

        # FINAL UNTOUCHED LIVE SPIKING TEST SUITE (3 seeds, 4 unseen dynamic waveforms!)
        eval_r1 = _eval_spiking_suite(
            oracle, in0, in1, out_nodes, excised, inj_idx, inj_w, expr_r1, tau_b, untouched_suite, seeds=(101, 202, 303),
        )
        eval_r2 = _eval_spiking_suite(
            oracle, in0, in1, out_nodes, excised, inj_idx2, inj_w2, expr_r2, tau_b, untouched_suite, seeds=(101, 202, 303),
        )

        # Choose better of R1/R2 strictly by adversarial scan or keep R2 explicitly & report BOTH honestly!
        print(
            f"  [4A] {mid} (excised={len(excised)}n -> {len(inj_idx2):,} live synapses) | "
            f"Lesion drop={eval_r2['lesion_drop_pct']:.1f}% (RMSE {eval_r2['lesion_rmse_hz']:.1f} Hz) -> "
            f"R1 Swap RMSE={eval_r1['swap_rmse_hz']:.1f} Hz ({eval_r1['rmse_recovery_pct']:.1f}% rec, r={eval_r1['swap_temporal_r']:.3f}) -> "
            f"R2 Adv-Swap RMSE={eval_r2['swap_rmse_hz']:.1f} Hz ({eval_r2['rmse_recovery_pct']:.1f}% rec, r={eval_r2['swap_temporal_r']:.3f})",
            flush=True,
        )

        circuit_results.append({
            "circuit_id": mid,
            "modulator_id": pid,
            "n_excised_neurons": int(len(excised)),
            "n_live_downstream_synapses_injected": int(len(inj_idx2)),
            "tau_bottleneck_ms": round(tau_b, 1),
            "round1_sympy": gp1["sympy_expr"],
            "round1_python": expr_r1,
            "round2_adversarial_sympy": gp2["sympy_expr"],
            "round2_adversarial_python": expr_r2,
            "worst_adversarial_waveforms": [adv_pool[int(w)][0] for w in worst_idx],
            "untouched_live_spiking_r1": eval_r1,
            "untouched_live_spiking_r2": eval_r2,
        })

        multi_swap_specs.append({
            "circuit_id": mid,
            "in0": in0,
            "in1": in1,
            "out_nodes": out_nodes,
            "excised_idx": excised,
            "probe_in_groups": [in0, in1] if len(in1) > 0 else [in0],
            "inject_out_idx": inj_idx2,
            "inject_out_w": inj_w2,
            "py_expr": expr_r2,
            "tau_ms": tau_b,
            "has_u1": len(in1) > 0,
        })

    # ==========================================================================
    # 4B: SIMULTANEOUS MULTI-CIRCUIT LIVE SPIKING SWAP-IN (All 4 excised at once!)
    # ==========================================================================
    print("  [4B] Running SIMULTANEOUS Multi-Circuit Live Spiking Swap-In (all 4 bottlenecks excised concurrently)...", flush=True)
    all_excised = np.unique(np.concatenate([c["excised_idx"] for c in multi_swap_specs]))
    all_out = np.unique(np.concatenate([c["out_nodes"] for c in multi_swap_specs]))
    out_map = {int(n): i for i, n in enumerate(all_out)}
    # Staggered multi-modal 240 ms live spiking stimulus activating all 4 modules in overlapping waves!
    T_m, dt_m = 240, 10
    all_in_union = np.unique(np.concatenate([c["in0"] for c in multi_swap_specs]))
    in_map = {int(n): i for i, n in enumerate(all_in_union)}
    poi_hz_m = np.zeros((T_m, len(all_in_union)), dtype=np.float32)
    windows = [(15, 110, 160.0), (50, 150, 150.0), (90, 195, 170.0), (130, 225, 160.0)]
    for ci, c in enumerate(multi_swap_specs):
        t0_w, t1_w, amp_w = windows[ci]
        locs = np.array([in_map[int(n)] for n in c["in0"]], dtype=np.int32)
        poi_hz_m[t0_w:t1_w, locs] = np.maximum(poi_hz_m[t0_w:t1_w, locs], amp_w)

    seeds_m = (101, 202, 303)
    m_int = np.zeros((T_m // dt_m, len(all_out)), dtype=np.float64)
    m_les = np.zeros((T_m // dt_m, len(all_out)), dtype=np.float64)
    m_swp = np.zeros((T_m // dt_m, len(all_out)), dtype=np.float64)
    for sd in seeds_m:
        m_int += oracle.run_spiking(T_m, dt_m, all_in_union, poi_hz_m, all_out, seed=sd)
        m_les += oracle.run_spiking(T_m, dt_m, all_in_union, poi_hz_m, all_out, seed=sd, silenced_idx=all_excised)
        live_ckts = []
        for c in multi_swap_specs:
            live_ckts.append({
                "excised_idx": c["excised_idx"],
                "probe_in_groups": c["probe_in_groups"],
                "inject_out_idx": c["inject_out_idx"],
                "inject_out_w": c["inject_out_w"],
                "swap_step_fn": _make_swap_step_fn(c["py_expr"], c["tau_ms"], c["has_u1"]),
            })
        m_swp += oracle.run_spiking_multi_swapin(T_m, dt_m, all_in_union, poi_hz_m, live_ckts, all_out, seed=sd)
    m_int /= len(seeds_m)
    m_les /= len(seeds_m)
    m_swp /= len(seeds_m)

    # Aggregate per-module output traces
    mod_int_v, mod_les_v, mod_swp_v = [], [], []
    per_mod_multi = {}
    for c in multi_swap_specs:
        oloc = np.array([out_map[int(n)] for n in c["out_nodes"]], dtype=np.int32)
        ti = m_int[:, oloc].mean(axis=1)
        tl = m_les[:, oloc].mean(axis=1)
        ts = m_swp[:, oloc].mean(axis=1)
        mod_int_v.append(ti)
        mod_les_v.append(tl)
        mod_swp_v.append(ts)
        lr = float(np.sqrt(np.mean((ti - tl) ** 2)))
        sr = float(np.sqrt(np.mean((ti - ts) ** 2)))
        per_mod_multi[c["circuit_id"]] = {
            "lesion_rmse_hz": round(lr, 2),
            "multi_swap_rmse_hz": round(sr, 2),
            "rmse_recovery_pct": round((1.0 - sr / max(lr, 1e-6)) * 100.0, 1),
            "temporal_r": round(float(np.corrcoef(ti, ts)[0, 1]), 4) if (np.std(ti) > 1e-6 and np.std(ts) > 1e-6) else 0.0,
        }

    vi, vl, vs = np.concatenate(mod_int_v), np.concatenate(mod_les_v), np.concatenate(mod_swp_v)
    multi_les_rmse = float(np.sqrt(np.mean((vi - vl) ** 2)))
    multi_swp_rmse = float(np.sqrt(np.mean((vi - vs) ** 2)))
    multi_rec_pct = (1.0 - multi_swp_rmse / max(multi_les_rmse, 1e-6)) * 100.0
    multi_r = float(np.corrcoef(vi, vs)[0, 1]) if (np.std(vi) > 1e-6 and np.std(vs) > 1e-6) else 0.0
    print(
        f"  [4B] SIMULTANEOUS 4-Circuit Swap-In ({len(all_excised)} excised neurons): "
        f"Lesion RMSE={multi_les_rmse:.1f} Hz -> Multi-Swap RMSE={multi_swp_rmse:.1f} Hz "
        f"({multi_rec_pct:.1f}% RMSE recovery, global temporal r={multi_r:.4f})",
        flush=True,
    )

    mean_r1_rec = float(np.mean([c["untouched_live_spiking_r1"]["rmse_recovery_pct"] for c in circuit_results]))
    mean_r2_rec = float(np.mean([c["untouched_live_spiking_r2"]["rmse_recovery_pct"] for c in circuit_results]))
    mean_r2_tr = float(np.mean([c["untouched_live_spiking_r2"]["swap_temporal_r"] for c in circuit_results]))

    payload = {
        "single_circuit_swapin": circuit_results,
        "simultaneous_multi_circuit_swapin": {
            "n_circuits_swapped": len(multi_swap_specs),
            "n_total_excised_neurons": int(len(all_excised)),
            "lesion_rmse_hz": round(multi_les_rmse, 2),
            "multi_swap_rmse_hz": round(multi_swp_rmse, 2),
            "rmse_recovery_pct": round(multi_rec_pct, 1),
            "global_temporal_r": round(multi_r, 4),
            "per_module": per_mod_multi,
        },
        "summary": {
            "mean_r1_rmse_recovery_pct": round(mean_r1_rec, 1),
            "mean_r2_adversarial_rmse_recovery_pct": round(mean_r2_rec, 1),
            "mean_r2_temporal_r": round(mean_r2_tr, 4),
            "simultaneous_4circuit_recovery_pct": round(multi_rec_pct, 1),
            "simultaneous_4circuit_temporal_r": round(multi_r, 4),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "stage4_adversarial_swapin_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print("-" * 94)
    print(f"  Stage 4 DONE in {payload['elapsed_s']:.2f}s | R1 rec={mean_r1_rec:.1f}% -> R2 Adv rec={mean_r2_rec:.1f}% (r={mean_r2_tr:.4f}) | Multi-Swap={multi_rec_pct:.1f}% (r={multi_r:.4f})")
    print("=" * 94)


if __name__ == "__main__":
    main()
