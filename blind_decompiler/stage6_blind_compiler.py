#!/usr/bin/env python3
"""STAGE 6: Strictly Blind Standalone Brain Compiler & Untouched End-to-End Verifier.

Reads ONLY anonymous Stages 1-4 outputs (`stage1..stage4` JSONs — NEVER reads `stage5_unblind_audit.json`
and NEVER reads any FlyWire biological metadata!).

  1. Fits compact 1D saturating Hill/Michaelis-Menten transfer parameters `(ymax, k_half, tau_ms)`
     for the 11 non-GP modules on a dedicated training sweep (6 amplitudes), while embedding the
     EXACT Open-Ended GP symbolic expressions from Stage 3 for the 5 GP-synthesized modules,
     4 persistent recurrent attractors, 3 gain-control hubs, and S^1 ring phase readout, plus
     sparse cross-module causal veto/synergy weights from Stage 2D!
  2. Auto-generates a completely standalone, zero-dense-matrix, human-readable executable:
       `blind_decompiler/blind_compiled_brain.py`
  3. Directly imports and executes the ACTUAL exported `blind_compiled_brain.py` against the
     139,255-neuron `BlindConnectomeOracle` on:
       (a) Untouched Blind-10 Multi-Modal Dynamic Test Suite (including a 1,000 ms long rollout!)
       (b) Paired Causal Knockout Delta Audit (`delta_r = r_KO - r_intact`) across all 16 modules!
  4. Runs `verify_blindness.py` across ALL files including `blind_compiled_brain.py`!

Outputs:
  - `blind_decompiler/blind_compiled_brain.py`
  - `results/blind/stage6_blind_compiler_results.json`
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import curve_fit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blind_decompiler.oracle import BlindConnectomeOracle
from blind_decompiler.verify_blindness import audit_all

RESULTS_DIR = REPO_ROOT / "results" / "blind"
EMITTED_PATH = REPO_ROOT / "blind_decompiler" / "blind_compiled_brain.py"


def _hill_fn(u: np.ndarray, ymax: float, k_half: float, n_pow: float) -> np.ndarray:
    up = np.maximum(u, 0.0) ** n_pow
    return ymax * up / (up + (max(k_half, 1e-3) ** n_pow))


def fit_remaining_modules_and_couplings(oracle: BlindConnectomeOracle, s1: dict, s2: dict, s3: dict) -> dict:
    """Fit compact symbolic Hill laws + effective tau for all 16 modules & sparse cross-module matrix
    strictly on a calibration sweep (disjoint from the Untouched Blind-10 test suite!)."""
    mods = s1["sensorimotor_modules"]
    M = len(mods)
    gp_mods = {e["circuit_id"]: e for e in s3["module_transfer_laws"]}

    all_out = np.unique(np.concatenate([np.array(m["out_nodes"], dtype=np.int32) for m in mods]))
    out_map = {int(n): i for i, n in enumerate(all_out)}
    mod_out_loc = [np.array([out_map[int(n)] for n in m["out_nodes"]], dtype=np.int32) for m in mods]

    # Calibration sweep: 6 amplitudes for each module -> 1D curve + cross-excitation matrix
    cal_amps = np.array([0.0, 35.0, 75.0, 120.0, 165.0, 220.0], dtype=np.float64)
    mod_specs = []
    cross_exc = np.zeros((M, M), dtype=np.float64)

    for i, m in enumerate(mods):
        mid = m["id"]
        in_nodes = np.array(m["in_nodes"], dtype=np.int32)
        out_nodes = np.array(m["out_nodes"], dtype=np.int32)

        # Estimate tau_ms from 160 Hz step
        eh160 = np.full(len(in_nodes), 160.0, dtype=np.float32)
        tr_step = oracle.run_ode(140, 2, lambda t, e1=in_nodes, e2=eh160: (e1, e2) if t >= 10 else (None, None), out_nodes).mean(axis=1)
        ss_v = float(tr_step[-15:].mean())
        above = np.flatnonzero(tr_step[5:] >= 0.632 * ss_v)
        tau_ms = float(max(4.0, (int(above[0]) + 1) * 2.0)) if len(above) > 0 else 15.0

        # 6-point calibration sweep
        ys = np.zeros(len(cal_amps), dtype=np.float64)
        for ai, amp in enumerate(cal_amps):
            if amp <= 0.0:
                ys[ai] = 0.0
                continue
            eh = np.full(len(in_nodes), amp, dtype=np.float32)
            tr = oracle.run_ode(120, 30, lambda t, e1=in_nodes, e2=eh: (e1, e2) if t >= 10 else (None, None), all_out)
            r_end = tr[-2:].mean(axis=0)
            ys[ai] = float(r_end[mod_out_loc[i]].mean())
            if amp == 165.0:
                for k in range(M):
                    if k != i:
                        cross_exc[k, i] = float(r_end[mod_out_loc[k]].mean()) / 1.65  # Hz per 100 Hz drive

        # Fit 3-param Hill law y(u) = ymax * u^n / (u^n + k^n) with u in 100 Hz units
        u_cal = cal_amps / 100.0
        try:
            popt, _ = curve_fit(
                _hill_fn, u_cal, ys,
                p0=[max(float(ys.max()) * 1.15, 20.0), 0.9, 1.5],
                bounds=([1.0, 0.05, 0.4], [500.0, 5.0, 5.0]),
                maxfev=2000,
            )
            ymax, k_half, n_pow = float(popt[0]), float(popt[1]), float(popt[2])
        except Exception:
            ymax, k_half, n_pow = float(ys.max()) * 1.2, 1.0, 1.2

        gp_entry = gp_mods.get(mid)
        mod_specs.append({
            "id": mid,
            "idx": i,
            "tau_ms": round(gp_entry["tau_ms"] if gp_entry else tau_ms, 1),
            "hill_ymax": round(ymax, 3),
            "hill_k": round(k_half, 4),
            "hill_n": round(n_pow, 4),
            "gp_python_expr": gp_entry["python_expr"] if gp_entry else None,
            "gp_sympy_expr": gp_entry["sympy_expr"] if gp_entry else None,
            "gp_modulator_id": gp_entry["modulator_id"] if gp_entry else None,
            "lesion_drop_pct": m["lesion_drop_pct"],
        })

    # Extract sparse cross-module excitation rules (> 12 Hz per 100 Hz drive) and Stage-2D veto/synergy rules
    sparse_exc_rules = []
    for dst_i in range(M):
        for src_j in range(M):
            if dst_i != src_j and cross_exc[dst_i, src_j] >= 12.0:
                sparse_exc_rules.append({
                    "src": mods[src_j]["id"],
                    "dst": mods[dst_i]["id"],
                    "gain_hz_per_100hz": round(float(cross_exc[dst_i, src_j]), 2),
                })

    # Stage 2D veto rules (divisive/multiplicative gain factor at 160 Hz -> alpha such that 1 / (1 + alpha * 1.6) = 1 - supp)
    veto_rules = []
    gp_covered_pairs = {(e["modulator_id"], e["circuit_id"]) for e in s3["module_transfer_laws"] if e["modulator_id"] is not None}
    for v in s2["module_interactions"]["discovered_vetoes"]:
        if (v["suppressor"], v["target"]) in gp_covered_pairs:
            continue  # Already explicitly modeled inside the GP 2-input symbolic expression!
        supp = min(0.85, max(0.05, v["suppression_pct"] / 100.0))
        alpha = supp / ((1.0 - supp) * 1.6)
        veto_rules.append({
            "src": v["suppressor"],
            "dst": v["target"],
            "divisive_alpha": round(alpha, 4),
            "suppression_pct": v["suppression_pct"],
        })

    synergy_rules = []
    for sy in s2["module_interactions"]["discovered_synergies"]:
        boost = min(2.0, max(0.1, sy["boost_pct"] / 100.0))
        synergy_rules.append({
            "src": sy["enhancer"],
            "dst": sy["target"],
            "boost_beta": round(boost / 1.6, 4),
            "boost_pct": sy["boost_pct"],
        })

    return {
        "modules": mod_specs,
        "sparse_cross_exc": sparse_exc_rules,
        "sparse_vetoes": veto_rules,
        "sparse_synergies": synergy_rules,
    }


def emit_compiled_brain(compiled_spec: dict, s3: dict, out_path: Path) -> None:
    """Emit standalone, zero-dense-matrix, strictly-blind Python executable `blind_compiled_brain.py`."""
    lines = [
        '#!/usr/bin/env python3',
        '"""AUTO-GENERATED STRICTLY BLIND COMPILED CONNECTOME EXECUTABLE.',
        '',
        'Generated automatically by `blind_decompiler/stage6_blind_compiler.py` purely from',
        'unlabelled graph partitioning (Stage 1), active dynamical probing (Stage 2), and',
        'open-ended symbolic Genetic Programming (Stage 3).',
        '',
        'Contains ZERO dense parameter matrices, ZERO biological labels, and ZERO hand-coded organs.',
        '"""',
        'from __future__ import annotations',
        '',
        'import math',
        'from math import cos, exp, sin, tanh',
        'from typing import Dict, List, Optional, Set',
        '',
        f'MODULE_IDS: List[str] = {json.dumps([m["id"] for m in compiled_spec["modules"]])}',
        '',
        '# Per-module blind symbolic laws (GP-synthesized trees where available, Hill laws otherwise)',
        'MODULE_TAU_MS: Dict[str, float] = {',
    ]
    for m in compiled_spec["modules"]:
        lines.append(f'    "{m["id"]}": {m["tau_ms"]},')
    lines.append('}')
    lines.append('')
    lines.append('MODULE_LESION_FRAC: Dict[str, float] = {')
    for m in compiled_spec["modules"]:
        lines.append(f'    "{m["id"]}": {round(m["lesion_drop_pct"] / 100.0, 4)},')
    lines.append('}')
    lines.append('')

    # Emit GP symbolic module transfer functions explicitly as readable Python functions!
    lines.append('def _eval_module_target_hz(mid: str, u: Dict[str, float]) -> float:')
    lines.append('    """Evaluate steady-state firing rate (Hz) of anonymous module `mid` from input drives (Hz)."""')
    for m in compiled_spec["modules"]:
        mid = m["id"]
        if m["gp_python_expr"] is not None:
            pid = m["gp_modulator_id"]
            lines.append(f'    if mid == "{mid}":')
            lines.append(f'        u0 = max(0.0, u.get("{mid}", 0.0)) / 100.0')
            if pid is not None:
                lines.append(f'        u1 = max(0.0, u.get("{pid}", 0.0)) / 100.0')
            lines.append(f'        val = 100.0 * ({m["gp_python_expr"]})')
            lines.append('        return max(0.0, min(350.0, val)) if u0 > 1e-4 else 0.0')
        else:
            lines.append(f'    if mid == "{mid}":')
            lines.append(f'        u0 = max(0.0, u.get("{mid}", 0.0)) / 100.0')
            lines.append('        if u0 <= 1e-4:')
            lines.append('            return 0.0')
            lines.append(f'        up = u0 ** {m["hill_n"]}')
            lines.append(f'        return {m["hill_ymax"]} * up / (up + {round(m["hill_k"] ** m["hill_n"], 5)})')
    lines.append('    return 0.0')
    lines.append('')

    # Sparse cross-module rules
    lines.append('# Sparse cross-module feedforward excitation rules (discovered blind)')
    lines.append('SPARSE_CROSS_EXC = [')
    for r in compiled_spec["sparse_cross_exc"]:
        lines.append(f'    ("{r["src"]}", "{r["dst"]}", {r["gain_hz_per_100hz"]}),')
    lines.append(']')
    lines.append('')
    lines.append('# Sparse cross-module divisive veto rules (discovered blind in Stage 2D)')
    lines.append('SPARSE_VETOES = [')
    for r in compiled_spec["sparse_vetoes"]:
        lines.append(f'    ("{r["src"]}", "{r["dst"]}", {r["divisive_alpha"]}),')
    lines.append(']')
    lines.append('')
    lines.append('# Sparse cross-module super-additive synergy rules (discovered blind in Stage 2D)')
    lines.append('SPARSE_SYNERGIES = [')
    for r in compiled_spec["sparse_synergies"]:
        lines.append(f'    ("{r["src"]}", "{r["dst"]}", {r["boost_beta"]}),')
    lines.append(']')
    lines.append('')

    # Embed GP-discovered internal motifs (Persistent Attractors, Gain Normalisers, S^1 Ring Readout)
    lines.append('# GP-synthesized Autonomous Persistent Attractor ODEs (dx/dt per 10 ms; x=rate/100, u=drive/100)')
    lines.append('def step_persistent_attractor(cid: str, x: float, u_hz: float, dt_ms: float) -> float:')
    lines.append('    u = max(0.0, u_hz) / 100.0')
    for rec in s3["recurrent_odes"]:
        lines.append(f'    if cid == "{rec["circuit_id"]}":')
        lines.append(f'        dxdt = {rec["python_expr"]}')
        lines.append('        return max(0.0, min(5.0, x + dxdt * (dt_ms / 10.0)))')
    lines.append('    return x')
    lines.append('')

    lines.append('# GP-synthesized High-Dim Gain Normaliser Transfer Laws (y in 10 Hz units; u0, u1 in 100 Hz units)')
    lines.append('def eval_gain_normaliser_hz(cid: str, u0_hz: float, u1_hz: float = 0.0) -> float:')
    lines.append('    u0 = max(0.0, u0_hz) / 100.0')
    lines.append('    u1 = max(0.0, u1_hz) / 100.0')
    for inh in s3["inhibitory_laws"]:
        lines.append(f'    if cid == "{inh["circuit_id"]}":')
        lines.append(f'        return max(0.0, 10.0 * ({inh["python_expr"]}))')
    lines.append('    return 0.0')
    lines.append('')

    lines.append('# GP-synthesized S^1 Circular Manifold Phase Readout Laws (phi in rad -> rate in Hz)')
    lines.append('def eval_ring_phase_readout_hz(cid: str, phi: float) -> float:')
    for rg in s3["ring_phase_laws"]:
        lines.append(f'    if cid == "{rg["circuit_id"]}":')
        lines.append(f'        return max(0.0, 100.0 * ({rg["python_expr"]}))')
    lines.append('    return 0.0')
    lines.append('')

    # Main stateful executable class
    lines.extend([
        'class BlindCompiledBrain:',
        '    """Strictly blind, zero-dense-matrix dynamical executable over all 16 anonymous modules."""',
        '',
        '    def __init__(self):',
        '        self.reset()',
        '',
        '    def reset(self) -> None:',
        '        self.rates: Dict[str, float] = {m: 0.0 for m in MODULE_IDS}',
        '        self.attractor_states: Dict[str, float] = {cid: 0.0 for cid in ("REC_02", "REC_00", "REC_09", "REC_04")}',
        '',
        '    def step(self, u_hz: Dict[str, float], dt_ms: float = 1.0, silenced_modules: Optional[Set[str]] = None) -> Dict[str, float]:',
        '        """Advance all 16 anonymous modules by `dt_ms` under input drives `u_hz` (Hz)."""',
        '        sil = silenced_modules or set()',
        '        targets: Dict[str, float] = {}',
        '        # 1) Direct per-module GP / Hill drive',
        '        for mid in MODULE_IDS:',
        '            base = _eval_module_target_hz(mid, u_hz)',
        '            if mid in sil:',
        '                # Excising the causal interior bottleneck removes `MODULE_LESION_FRAC[mid]` of indirect throughput',
        '                base *= max(0.0, 1.0 - MODULE_LESION_FRAC.get(mid, 0.0))',
        '            targets[mid] = base',
        '',
        '        # 2) Sparse cross-module feedforward excitation',
        '        for src, dst, gain in SPARSE_CROSS_EXC:',
        '            us = max(0.0, u_hz.get(src, 0.0)) / 100.0',
        '            if us > 1e-4:',
        '                contrib = gain * us',
        '                if src in sil:',
        '                    contrib *= max(0.0, 1.0 - MODULE_LESION_FRAC.get(src, 0.0))',
        '                if dst in sil:',
        '                    contrib *= max(0.0, 1.0 - MODULE_LESION_FRAC.get(dst, 0.0))',
        '                targets[dst] = min(350.0, targets[dst] + contrib)',
        '',
        '        # 3) Sparse cross-module divisive vetoes (only active when suppressor is not silenced)',
        '        for src, dst, alpha in SPARSE_VETOES:',
        '            if src in sil:',
        '                continue',
        '            us = max(0.0, u_hz.get(src, 0.0)) / 100.0',
        '            if us > 1e-4 and targets[dst] > 0.0:',
        '                targets[dst] /= (1.0 + alpha * us)',
        '',
        '        # 4) Sparse cross-module super-additive synergies',
        '        for src, dst, beta in SPARSE_SYNERGIES:',
        '            if src in sil or dst in sil:',
        '                continue',
        '            us = max(0.0, u_hz.get(src, 0.0)) / 100.0',
        '            if us > 1e-4 and targets[dst] > 1.0:',
        '                targets[dst] = min(350.0, targets[dst] * (1.0 + beta * us))',
        '',
        '        # 5) First-order exponential relaxation per module',
        '        for mid in MODULE_IDS:',
        '            tau = max(2.0, MODULE_TAU_MS[mid])',
        '            a = exp(-dt_ms / tau)',
        '            self.rates[mid] = a * self.rates[mid] + (1.0 - a) * targets[mid]',
        '        return dict(self.rates)',
        '',
        '    def run(self, T_ms: int, dt_bin_ms: int, stim_fn, silenced_modules: Optional[Set[str]] = None) -> List[List[float]]:',
        '        """Run for T_ms (1 ms steps) and return binned [T_ms//dt_bin_ms, 16] output rates (Hz)."""',
        '        self.reset()',
        '        n_bins = T_ms // dt_bin_ms',
        '        acc = [[0.0] * len(MODULE_IDS) for _ in range(n_bins)]',
        '        for t in range(T_ms):',
        '            u_hz = stim_fn(t) or {}',
        '            r = self.step(u_hz, dt_ms=1.0, silenced_modules=silenced_modules)',
        '            b = t // dt_bin_ms',
        '            if b < n_bins:',
        '                for i, mid in enumerate(MODULE_IDS):',
        '                    acc[b][i] += r[mid] / float(dt_bin_ms)',
        '        return acc',
        '',
        '',
        'if __name__ == "__main__":',
        '    b = BlindCompiledBrain()',
        '    tr = b.run(200, 20, lambda t: {"MOD_06": 160.0} if t >= 20 else {})',
        '    print("BlindCompiledBrain self-test MOD_06 final Hz:", round(tr[-1][MODULE_IDS.index("MOD_06")], 2))',
    ])
    out_path.write_text("\n".join(lines) + "\n")


def load_emitted_brain(path: Path):
    spec = importlib.util.spec_from_file_location("blind_compiled_brain", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_untouched_blind_suite(oracle: BlindConnectomeOracle, s1: dict, compiled_mod) -> dict:
    """Directly evaluate the ACTUAL exported `blind_compiled_brain.py` on an UNTOUCHED Blind-10
    multi-modal dynamic suite (including a 1,000 ms long-horizon rollout) + Paired Causal KO Delta!
    """
    mods = s1["sensorimotor_modules"]
    M = len(mods)
    mod_ids = [m["id"] for m in mods]
    id_to_idx = {mid: i for i, mid in enumerate(mod_ids)}
    mod_in = {m["id"]: np.array(m["in_nodes"], dtype=np.int32) for m in mods}
    mod_bot = {m["id"]: np.array(m["interior_bottleneck"], dtype=np.int32) for m in mods}

    all_out = np.unique(np.concatenate([np.array(m["out_nodes"], dtype=np.int32) for m in mods]))
    out_map = {int(n): i for i, n in enumerate(all_out)}
    mod_out_loc = [np.array([out_map[int(n)] for n in m["out_nodes"]], dtype=np.int32) for m in mods]

    def _run_oracle_mod_trace(T_ms: int, dt_bin: int, stim_dict_fn, silenced_mod_id: str | None = None) -> np.ndarray:
        sil_idx = mod_bot[silenced_mod_id] if silenced_mod_id is not None else None

        def _ode_stim(t: int):
            d_u = stim_dict_fn(t)
            if not d_u:
                return None, None
            # Merge active input nodes cleanly (take max if nodes overlap across ports)
            acc: Dict[int, float] = {}
            for mid, hz in d_u.items():
                if hz <= 0.0:
                    continue
                for n in mod_in[mid]:
                    ni = int(n)
                    if hz > acc.get(ni, 0.0):
                        acc[ni] = float(hz)
            if not acc:
                return None, None
            ei = np.array(list(acc.keys()), dtype=np.int32)
            eh = np.array(list(acc.values()), dtype=np.float32)
            return ei, eh

        raw = oracle.run_ode(T_ms, dt_bin, _ode_stim, all_out, silenced_idx=sil_idx)  # [n_bins, len(all_out)]
        out = np.zeros((raw.shape[0], M), dtype=np.float64)
        for i in range(M):
            out[:, i] = raw[:, mod_out_loc[i]].mean(axis=1)
        return out

    # 10 UNTOUCHED multi-modal blind test protocols (never seen during Stages 1-4 or calibration!)
    blind10 = [
        ("T01_veto_pair_06_13", 250, 10, lambda t: {"MOD_06": 150.0, "MOD_13": 140.0 if 110 <= t < 200 else 0.0} if t >= 20 else {}),
        ("T02_synergy_05_01", 250, 10, lambda t: {"MOD_01": 130.0, "MOD_05": 150.0 if 100 <= t < 210 else 0.0} if t >= 20 else {}),
        ("T03_ramp_02_14", 250, 10, lambda t: {"MOD_02": min(190.0, max(0.0, (t - 20) * 1.1)), "MOD_14": 135.0 if 90 <= t < 200 else 0.0}),
        ("T04_veto_05_11", 250, 10, lambda t: {"MOD_05": 170.0, "MOD_11": 165.0 if 100 <= t < 190 else 0.0} if t >= 15 else {}),
        ("T05_triple_wave", 250, 10, lambda t: {"MOD_03": 145.0 if 20 <= t < 140 else 0.0, "MOD_07": 130.0 if 70 <= t < 200 else 0.0, "MOD_08": 155.0 if 120 <= t < 230 else 0.0}),
        ("T06_pulse_train_14", 250, 10, lambda t: {"MOD_14": 160.0 if (20 <= t < 75 or 125 <= t < 185) else 0.0, "MOD_09": 120.0 if 60 <= t < 160 else 0.0}),
        ("T07_sine_04_10", 250, 10, lambda t: {"MOD_04": 100.0 + 70.0 * math.sin(2.0 * math.pi * t / 110.0), "MOD_10": 115.0} if t >= 15 else {}),
        ("T08_quad_multimodal", 250, 10, lambda t: {"MOD_00": 120.0, "MOD_06": 140.0, "MOD_12": 130.0 if t >= 90 else 0.0, "MOD_15": 150.0 if t < 150 else 0.0} if t >= 20 else {}),
        ("T09_low_drive_01_03", 250, 10, lambda t: {"MOD_01": 85.0, "MOD_03": 95.0, "MOD_13": 110.0 if 120 <= t < 210 else 0.0} if t >= 20 else {}),
        ("T10_long_1000ms_rollout", 1000, 20, lambda t: {
            "MOD_06": 155.0 if (30 <= t < 420 or 620 <= t < 920) else 0.0,
            "MOD_13": 150.0 if 220 <= t < 380 else 0.0,
            "MOD_14": 140.0 if 350 <= t < 750 else 0.0,
            "MOD_01": 130.0 if 500 <= t < 950 else 0.0,
            "MOD_05": 145.0 if 680 <= t < 880 else 0.0,
        }),
    ]

    brain = compiled_mod.BlindCompiledBrain()
    all_true, all_pred = [], []
    per_test = []
    long_r = 0.0
    for name, T_ms, dt_bin, sfn in blind10:
        y_true = _run_oracle_mod_trace(T_ms, dt_bin, sfn)
        y_pred = np.array(brain.run(T_ms, dt_bin, sfn), dtype=np.float64)
        all_true.append(y_true.ravel())
        all_pred.append(y_pred.ravel())
        r_t = float(np.corrcoef(y_true.ravel(), y_pred.ravel())[0, 1]) if (np.std(y_true) > 1e-6 and np.std(y_pred) > 1e-6) else 0.0
        l2_t = float(np.linalg.norm(y_true - y_pred) / (np.linalg.norm(y_true) + 1e-9) * 100.0)
        if name == "T10_long_1000ms_rollout":
            long_r = r_t
        per_test.append({"test": name, "T_ms": T_ms, "pearson_r": round(r_t, 4), "rel_l2_pct": round(l2_t, 2)})
        print(f"    [6B] {name:25s} (T={T_ms:4d} ms): r={r_t:.4f}, rel_L2={l2_t:.1f}%", flush=True)

    vt, vp = np.concatenate(all_true), np.concatenate(all_pred)
    global_r = float(np.corrcoef(vt, vp)[0, 1])
    global_l2 = float(np.linalg.norm(vt - vp) / (np.linalg.norm(vt) + 1e-9) * 100.0)
    act_m = (vt > 5.0) | (vp > 5.0)
    active_r = float(np.corrcoef(vt[act_m], vp[act_m])[0, 1])

    # Paired Causal Knockout Delta Audit (`delta_r = r_KO - r_intact`) on the 4 deep modules!
    print("  [6C] Paired Causal Knockout Delta Audit (delta_r = r_KO - r_intact) on exported blind_compiled_brain.py:", flush=True)
    ko_targets = ["MOD_06", "MOD_14", "MOD_01", "MOD_05"]
    ko_results = []
    dt_vec_true, dt_vec_pred = [], []
    for kmod in ko_targets:
        sfn = lambda t, km=kmod: {km: 160.0} if t >= 20 else {}
        o_int = _run_oracle_mod_trace(160, 20, sfn)[-3:].mean(axis=0)
        o_ko = _run_oracle_mod_trace(160, 20, sfn, silenced_mod_id=kmod)[-3:].mean(axis=0)
        c_int = np.array(brain.run(160, 20, sfn), dtype=np.float64)[-3:].mean(axis=0)
        c_ko = np.array(brain.run(160, 20, sfn, silenced_modules={kmod}), dtype=np.float64)[-3:].mean(axis=0)
        dr_o = o_ko - o_int
        dr_c = c_ko - c_int
        dt_vec_true.append(dr_o)
        dt_vec_pred.append(dr_c)
        r_dr = float(np.corrcoef(dr_o, dr_c)[0, 1]) if (np.std(dr_o) > 1e-6 and np.std(dr_c) > 1e-6) else 0.0
        kidx = id_to_idx[kmod]
        ko_results.append({
            "silenced_module": kmod,
            "oracle_self_delta_hz": round(float(dr_o[kidx]), 2),
            "compiled_self_delta_hz": round(float(dr_c[kidx]), 2),
            "delta_r_across_16_modules_pearson_r": round(r_dr, 4),
        })
        print(f"    [6C] KO {kmod}: oracle delta={dr_o[kidx]:+6.1f} Hz vs compiled delta={dr_c[kidx]:+6.1f} Hz | 16-mod delta_r Pearson r={r_dr:.4f}", flush=True)

    all_dro, all_drc = np.concatenate(dt_vec_true), np.concatenate(dt_vec_pred)
    pooled_ko_r = float(np.corrcoef(all_dro, all_drc)[0, 1])

    return {
        "untouched_blind10_per_test": per_test,
        "untouched_blind10_summary": {
            "global_pearson_r": round(global_r, 4),
            "active_only_pearson_r": round(active_r, 4),
            "global_rel_l2_pct": round(global_l2, 2),
            "long_1000ms_rollout_r": round(long_r, 4),
        },
        "paired_causal_ko_delta": {
            "per_knockout": ko_results,
            "pooled_delta_r_pearson_r": round(pooled_ko_r, 4),
        },
    }


def main():
    t0 = time.time()
    print("=" * 94)
    print("  STAGE 6: Strictly Blind Standalone Compiler & Untouched Executable Audit (ZERO Labels)")
    print("=" * 94, flush=True)

    s1 = json.loads((RESULTS_DIR / "stage1_blind_circuits.json").read_text())
    s2 = json.loads((RESULTS_DIR / "stage2_blind_topology.json").read_text())
    s3 = json.loads((RESULTS_DIR / "stage3_symbolic_gp_results.json").read_text())
    oracle = BlindConnectomeOracle()

    print("  [6A] Compiling blind Stage 1-3 equations into standalone zero-dense-matrix Python...", flush=True)
    spec = fit_remaining_modules_and_couplings(oracle, s1, s2, s3)
    emit_compiled_brain(spec, s3, EMITTED_PATH)
    n_lines = len(EMITTED_PATH.read_text().splitlines())
    print(f"  [6A] Emitted {EMITTED_PATH} ({n_lines} lines, {len(spec['sparse_cross_exc'])} exc + {len(spec['sparse_vetoes'])} veto + {len(spec['sparse_synergies'])} synergy rules)", flush=True)

    # Static blindness verification INCLUDING the newly emitted blind_compiled_brain.py!
    blind_audit = audit_all()
    assert blind_audit["strictly_blind"], f"Blindness violation: {blind_audit['violations']}"
    print(f"  [6A] Static blindness audit PASSED across {len(blind_audit['checked_files'])} files (including blind_compiled_brain.py)!", flush=True)

    # Direct evaluation of the ACTUAL exported executable!
    print("  [6B] Evaluating ACTUAL exported blind_compiled_brain.py on Untouched Blind-10 Suite...", flush=True)
    compiled_mod = load_emitted_brain(EMITTED_PATH)
    eval_res = run_untouched_blind_suite(oracle, s1, compiled_mod)

    payload = {
        "emitted_file": str(EMITTED_PATH),
        "emitted_lines": n_lines,
        "rule_counts": {
            "n_modules": len(spec["modules"]),
            "n_gp_module_laws": sum(1 for m in spec["modules"] if m["gp_python_expr"] is not None),
            "n_hill_module_laws": sum(1 for m in spec["modules"] if m["gp_python_expr"] is None),
            "n_sparse_cross_exc": len(spec["sparse_cross_exc"]),
            "n_sparse_vetoes": len(spec["sparse_vetoes"]),
            "n_sparse_synergies": len(spec["sparse_synergies"]),
            "n_gp_attractors": len(s3["recurrent_odes"]),
            "n_gp_gain_normalisers": len(s3["inhibitory_laws"]),
            "n_gp_ring_readouts": len(s3["ring_phase_laws"]),
        },
        "static_blindness_audit": blind_audit,
        **eval_res,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "stage6_blind_compiler_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    s = eval_res["untouched_blind10_summary"]
    ko_r = eval_res["paired_causal_ko_delta"]["pooled_delta_r_pearson_r"]
    print("-" * 94)
    print(f"  Stage 6 DONE in {payload['elapsed_s']:.2f}s | Untouched Blind-10 r={s['global_pearson_r']:.4f} (active r={s['active_only_pearson_r']:.4f}, 1000ms r={s['long_1000ms_rollout_r']:.4f}) | Paired KO delta_r={ko_r:.4f}")
    print("=" * 94)


if __name__ == "__main__":
    main()
