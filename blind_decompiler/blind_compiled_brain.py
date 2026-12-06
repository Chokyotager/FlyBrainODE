#!/usr/bin/env python3
"""AUTO-GENERATED STRICTLY BLIND COMPILED CONNECTOME EXECUTABLE.

Generated automatically by `blind_decompiler/stage6_blind_compiler.py` purely from
unlabelled graph partitioning (Stage 1), active dynamical probing (Stage 2), and
open-ended symbolic Genetic Programming (Stage 3).

Contains ZERO dense parameter matrices, ZERO biological labels, and ZERO hand-coded organs.
"""
from __future__ import annotations

import math
from math import cos, exp, sin, tanh
from typing import Dict, List, Optional, Set

MODULE_IDS: List[str] = ["MOD_00", "MOD_01", "MOD_02", "MOD_03", "MOD_04", "MOD_05", "MOD_06", "MOD_07", "MOD_08", "MOD_09", "MOD_10", "MOD_11", "MOD_12", "MOD_13", "MOD_14", "MOD_15"]

# Per-module blind symbolic laws (GP-synthesized trees where available, Hill laws otherwise)
MODULE_TAU_MS: Dict[str, float] = {
    "MOD_00": 12.0,
    "MOD_01": 80.0,
    "MOD_02": 38.0,
    "MOD_03": 22.0,
    "MOD_04": 40.0,
    "MOD_05": 42.0,
    "MOD_06": 36.0,
    "MOD_07": 62.0,
    "MOD_08": 20.0,
    "MOD_09": 26.0,
    "MOD_10": 14.0,
    "MOD_11": 14.0,
    "MOD_12": 34.0,
    "MOD_13": 32.0,
    "MOD_14": 48.0,
    "MOD_15": 16.0,
}

MODULE_LESION_FRAC: Dict[str, float] = {
    "MOD_00": 0.079,
    "MOD_01": 0.904,
    "MOD_02": 0.901,
    "MOD_03": 0.537,
    "MOD_04": 0.723,
    "MOD_05": 0.723,
    "MOD_06": 0.997,
    "MOD_07": 0.788,
    "MOD_08": 0.891,
    "MOD_09": 0.666,
    "MOD_10": 0.0,
    "MOD_11": 0.24,
    "MOD_12": 0.868,
    "MOD_13": 0.835,
    "MOD_14": 0.907,
    "MOD_15": 0.122,
}

def _eval_module_target_hz(mid: str, u: Dict[str, float]) -> float:
    """Evaluate steady-state firing rate (Hz) of anonymous module `mid` from input drives (Hz)."""
    if mid == "MOD_00":
        u0 = max(0.0, u.get("MOD_00", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 1.278
        return 78.452 * up / (up + 1.11564)
    if mid == "MOD_01":
        u0 = max(0.0, u.get("MOD_01", 0.0)) / 100.0
        u1 = max(0.0, u.get("MOD_00", 0.0)) / 100.0
        val = 100.0 * ((((0.6646) * (((exp(-min(12.0, max(-4.0, u1))) - cos(u0)) - (0.8965)) * (1.0 / (1.0 + max(0.0, u1))))) + (0.5663)))
        return max(0.0, min(350.0, val)) if u0 > 1e-4 else 0.0
    if mid == "MOD_02":
        u0 = max(0.0, u.get("MOD_02", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 0.4
        return 203.824 * up / (up + 0.30171)
    if mid == "MOD_03":
        u0 = max(0.0, u.get("MOD_03", 0.0)) / 100.0
        u1 = max(0.0, u.get("MOD_13", 0.0)) / 100.0
        val = 100.0 * ((((0.3135) * ((sin((u0 - (1.2138))) - (-0.5356)) / (abs(tanh((u1 + (0.5324)))) + 0.15))) + (0.1960)))
        return max(0.0, min(350.0, val)) if u0 > 1e-4 else 0.0
    if mid == "MOD_04":
        u0 = max(0.0, u.get("MOD_04", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 2.2967
        return 191.775 * up / (up + 0.11996)
    if mid == "MOD_05":
        u0 = max(0.0, u.get("MOD_05", 0.0)) / 100.0
        u1 = max(0.0, u.get("MOD_11", 0.0)) / 100.0
        val = 100.0 * ((((-0.0579) * (((u0)**2) * (((u1 - (0.8572)) - (0.8572)) - ((4.3488) / (abs(u0) + 0.15))))) + (-0.0087)))
        return max(0.0, min(350.0, val)) if u0 > 1e-4 else 0.0
    if mid == "MOD_06":
        u0 = max(0.0, u.get("MOD_06", 0.0)) / 100.0
        u1 = max(0.0, u.get("MOD_13", 0.0)) / 100.0
        val = 100.0 * ((((-0.1792) * ((1.0000) / (abs(((u0 * (0.2195)) / (abs(max(0.0, u1)) + 0.15))) + 0.15))) + (1.3085)))
        return max(0.0, min(350.0, val)) if u0 > 1e-4 else 0.0
    if mid == "MOD_07":
        u0 = max(0.0, u.get("MOD_07", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 3.0813
        return 182.408 * up / (up + 1.06806)
    if mid == "MOD_08":
        u0 = max(0.0, u.get("MOD_08", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 1.3977
        return 272.597 * up / (up + 3.17814)
    if mid == "MOD_09":
        u0 = max(0.0, u.get("MOD_09", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 2.2888
        return 188.744 * up / (up + 0.38127)
    if mid == "MOD_10":
        u0 = max(0.0, u.get("MOD_10", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 1.8058
        return 212.561 * up / (up + 1.30879)
    if mid == "MOD_11":
        u0 = max(0.0, u.get("MOD_11", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 1.856
        return 145.798 * up / (up + 1.58325)
    if mid == "MOD_12":
        u0 = max(0.0, u.get("MOD_12", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 2.1034
        return 210.833 * up / (up + 0.03135)
    if mid == "MOD_13":
        u0 = max(0.0, u.get("MOD_13", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 0.707
        return 215.175 * up / (up + 0.71167)
    if mid == "MOD_14":
        u0 = max(0.0, u.get("MOD_14", 0.0)) / 100.0
        val = 100.0 * ((((-2.2937) * (1.0 / (1.0 + max(0.0, (((-2.4472) * ((-4.5925) * u0)) + (-2.3994)))))) + (2.2938)))
        return max(0.0, min(350.0, val)) if u0 > 1e-4 else 0.0
    if mid == "MOD_15":
        u0 = max(0.0, u.get("MOD_15", 0.0)) / 100.0
        if u0 <= 1e-4:
            return 0.0
        up = u0 ** 2.1877
        return 136.301 * up / (up + 1.6904)
    return 0.0

# Sparse cross-module feedforward excitation rules (discovered blind)
SPARSE_CROSS_EXC = [
    ("MOD_03", "MOD_00", 19.91),
    ("MOD_02", "MOD_01", 27.77),
    ("MOD_04", "MOD_01", 71.2),
    ("MOD_06", "MOD_01", 18.81),
    ("MOD_07", "MOD_01", 50.65),
    ("MOD_09", "MOD_01", 67.24),
    ("MOD_12", "MOD_01", 34.62),
    ("MOD_13", "MOD_01", 35.16),
    ("MOD_14", "MOD_01", 30.7),
    ("MOD_00", "MOD_02", 14.66),
    ("MOD_01", "MOD_02", 17.62),
    ("MOD_04", "MOD_02", 92.63),
    ("MOD_07", "MOD_02", 55.86),
    ("MOD_09", "MOD_02", 64.35),
    ("MOD_12", "MOD_02", 84.27),
    ("MOD_13", "MOD_02", 61.36),
    ("MOD_14", "MOD_02", 95.91),
    ("MOD_00", "MOD_03", 40.79),
    ("MOD_02", "MOD_03", 15.8),
    ("MOD_04", "MOD_03", 14.32),
    ("MOD_14", "MOD_03", 16.23),
    ("MOD_01", "MOD_04", 16.67),
    ("MOD_02", "MOD_04", 65.63),
    ("MOD_07", "MOD_04", 54.79),
    ("MOD_09", "MOD_04", 93.8),
    ("MOD_12", "MOD_04", 74.1),
    ("MOD_13", "MOD_04", 61.79),
    ("MOD_14", "MOD_04", 68.62),
    ("MOD_01", "MOD_05", 17.53),
    ("MOD_02", "MOD_05", 12.45),
    ("MOD_04", "MOD_05", 41.84),
    ("MOD_06", "MOD_05", 22.91),
    ("MOD_07", "MOD_05", 18.51),
    ("MOD_09", "MOD_05", 43.33),
    ("MOD_14", "MOD_05", 13.83),
    ("MOD_01", "MOD_07", 28.64),
    ("MOD_02", "MOD_07", 47.73),
    ("MOD_04", "MOD_07", 86.26),
    ("MOD_09", "MOD_07", 77.16),
    ("MOD_12", "MOD_07", 57.25),
    ("MOD_13", "MOD_07", 53.5),
    ("MOD_14", "MOD_07", 52.03),
    ("MOD_00", "MOD_08", 22.37),
    ("MOD_02", "MOD_08", 22.78),
    ("MOD_04", "MOD_08", 17.08),
    ("MOD_12", "MOD_08", 18.12),
    ("MOD_14", "MOD_08", 22.91),
    ("MOD_01", "MOD_09", 18.19),
    ("MOD_02", "MOD_09", 29.52),
    ("MOD_04", "MOD_09", 117.83),
    ("MOD_07", "MOD_09", 33.15),
    ("MOD_12", "MOD_09", 29.22),
    ("MOD_13", "MOD_09", 19.84),
    ("MOD_14", "MOD_09", 29.58),
    ("MOD_04", "MOD_11", 21.94),
    ("MOD_07", "MOD_11", 13.35),
    ("MOD_09", "MOD_11", 18.94),
    ("MOD_12", "MOD_11", 12.38),
    ("MOD_01", "MOD_12", 14.7),
    ("MOD_02", "MOD_12", 119.86),
    ("MOD_04", "MOD_12", 110.91),
    ("MOD_07", "MOD_12", 52.91),
    ("MOD_09", "MOD_12", 67.34),
    ("MOD_13", "MOD_12", 99.84),
    ("MOD_14", "MOD_12", 122.33),
    ("MOD_01", "MOD_13", 12.23),
    ("MOD_02", "MOD_13", 70.84),
    ("MOD_04", "MOD_13", 79.59),
    ("MOD_07", "MOD_13", 42.13),
    ("MOD_09", "MOD_13", 51.57),
    ("MOD_12", "MOD_13", 97.67),
    ("MOD_14", "MOD_13", 74.57),
    ("MOD_00", "MOD_14", 16.27),
    ("MOD_01", "MOD_14", 15.15),
    ("MOD_02", "MOD_14", 127.83),
    ("MOD_04", "MOD_14", 105.46),
    ("MOD_07", "MOD_14", 53.64),
    ("MOD_08", "MOD_14", 12.86),
    ("MOD_09", "MOD_14", 57.61),
    ("MOD_12", "MOD_14", 116.72),
    ("MOD_13", "MOD_14", 80.38),
]

# Sparse cross-module divisive veto rules (discovered blind in Stage 2D)
SPARSE_VETOES = [
    ("MOD_12", "MOD_06", 0.5072),
    ("MOD_07", "MOD_00", 0.3913),
    ("MOD_02", "MOD_06", 0.3365),
    ("MOD_14", "MOD_06", 0.2887),
    ("MOD_13", "MOD_05", 0.2407),
    ("MOD_03", "MOD_01", 0.2383),
    ("MOD_04", "MOD_06", 0.2288),
    ("MOD_08", "MOD_01", 0.2219),
    ("MOD_03", "MOD_06", 0.2162),
    ("MOD_07", "MOD_06", 0.2117),
    ("MOD_00", "MOD_06", 0.2094),
    ("MOD_08", "MOD_05", 0.1877),
    ("MOD_12", "MOD_05", 0.1815),
]

# Sparse cross-module super-additive synergy rules (discovered blind in Stage 2D)
SPARSE_SYNERGIES = [
    ("MOD_05", "MOD_01", 0.5881),
    ("MOD_05", "MOD_00", 0.1962),
]

# GP-synthesized Autonomous Persistent Attractor ODEs (dx/dt per 10 ms; x=rate/100, u=drive/100)
def step_persistent_attractor(cid: str, x: float, u_hz: float, dt_ms: float) -> float:
    u = max(0.0, u_hz) / 100.0
    if cid == "REC_02":
        dxdt = ((0.5138) * ((tanh(u) / (abs(u) + 0.15)) / (abs((((((1.1394))**2) - x) * tanh((0.2385)))) + 0.15)))
        return max(0.0, min(5.0, x + dxdt * (dt_ms / 10.0)))
    if cid == "REC_00":
        dxdt = ((0.5451) * (max(0.0, sin(((3.0449) - x))) * ((2.6225) + u)))
        return max(0.0, min(5.0, x + dxdt * (dt_ms / 10.0)))
    if cid == "REC_09":
        dxdt = ((0.6611) * cos((((1.0517) * x) - (1.4986))))
        return max(0.0, min(5.0, x + dxdt * (dt_ms / 10.0)))
    if cid == "REC_04":
        dxdt = ((1.2992) * max(0.0, (sin(((0.4649) + x)) + (((0.3513) * u) - (0.3533)))))
        return max(0.0, min(5.0, x + dxdt * (dt_ms / 10.0)))
    return x

# GP-synthesized High-Dim Gain Normaliser Transfer Laws (y in 10 Hz units; u0, u1 in 100 Hz units)
def eval_gain_normaliser_hz(cid: str, u0_hz: float, u1_hz: float = 0.0) -> float:
    u0 = max(0.0, u0_hz) / 100.0
    u1 = max(0.0, u1_hz) / 100.0
    if cid == "INH_02":
        return max(0.0, 10.0 * ((((-1.7069) * (tanh(((0.6654) + u0)) + (1.0 / (1.0 + max(0.0, (((2.1720) * u0) + (0.3724))))))) + (2.2371))))
    if cid == "INH_00":
        return max(0.0, 10.0 * (((0.1224) * (u0 + (((1.0784) * u0) / (abs(((0.2105) - u0)) + 0.15))))))
    if cid == "INH_01":
        return max(0.0, 10.0 * ((((0.0316) * ((u0)**2)) + (0.0053))))
    return 0.0

# GP-synthesized S^1 Circular Manifold Phase Readout Laws (phi in rad -> rate in Hz)
def eval_ring_phase_readout_hz(cid: str, phi: float) -> float:
    if cid == "RING_03":
        return max(0.0, 100.0 * ((((-0.7019) * cos((phi - (-0.0886)))) + (0.7955))))
    if cid == "RING_09":
        return max(0.0, 100.0 * ((((4.2484) * exp(-min(12.0, max(-4.0, ((15.0000) / (abs((phi / (abs((phi - (1.0837))) + 0.15))) + 0.15)))))) + (-0.0010))))
    return 0.0

class BlindCompiledBrain:
    """Strictly blind, zero-dense-matrix dynamical executable over all 16 anonymous modules."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.rates: Dict[str, float] = {m: 0.0 for m in MODULE_IDS}
        self.attractor_states: Dict[str, float] = {cid: 0.0 for cid in ("REC_02", "REC_00", "REC_09", "REC_04")}

    def step(self, u_hz: Dict[str, float], dt_ms: float = 1.0, silenced_modules: Optional[Set[str]] = None) -> Dict[str, float]:
        """Advance all 16 anonymous modules by `dt_ms` under input drives `u_hz` (Hz)."""
        sil = silenced_modules or set()
        targets: Dict[str, float] = {}
        # 1) Direct per-module GP / Hill drive
        for mid in MODULE_IDS:
            base = _eval_module_target_hz(mid, u_hz)
            if mid in sil:
                # Excising the causal interior bottleneck removes `MODULE_LESION_FRAC[mid]` of indirect throughput
                base *= max(0.0, 1.0 - MODULE_LESION_FRAC.get(mid, 0.0))
            targets[mid] = base

        # 2) Sparse cross-module feedforward excitation
        for src, dst, gain in SPARSE_CROSS_EXC:
            us = max(0.0, u_hz.get(src, 0.0)) / 100.0
            if us > 1e-4:
                contrib = gain * us
                if src in sil:
                    contrib *= max(0.0, 1.0 - MODULE_LESION_FRAC.get(src, 0.0))
                if dst in sil:
                    contrib *= max(0.0, 1.0 - MODULE_LESION_FRAC.get(dst, 0.0))
                targets[dst] = min(350.0, targets[dst] + contrib)

        # 3) Sparse cross-module divisive vetoes (only active when suppressor is not silenced)
        for src, dst, alpha in SPARSE_VETOES:
            if src in sil:
                continue
            us = max(0.0, u_hz.get(src, 0.0)) / 100.0
            if us > 1e-4 and targets[dst] > 0.0:
                targets[dst] /= (1.0 + alpha * us)

        # 4) Sparse cross-module super-additive synergies
        for src, dst, beta in SPARSE_SYNERGIES:
            if src in sil or dst in sil:
                continue
            us = max(0.0, u_hz.get(src, 0.0)) / 100.0
            if us > 1e-4 and targets[dst] > 1.0:
                targets[dst] = min(350.0, targets[dst] * (1.0 + beta * us))

        # 5) First-order exponential relaxation per module
        for mid in MODULE_IDS:
            tau = max(2.0, MODULE_TAU_MS[mid])
            a = exp(-dt_ms / tau)
            self.rates[mid] = a * self.rates[mid] + (1.0 - a) * targets[mid]
        return dict(self.rates)

    def run(self, T_ms: int, dt_bin_ms: int, stim_fn, silenced_modules: Optional[Set[str]] = None) -> List[List[float]]:
        """Run for T_ms (1 ms steps) and return binned [T_ms//dt_bin_ms, 16] output rates (Hz)."""
        self.reset()
        n_bins = T_ms // dt_bin_ms
        acc = [[0.0] * len(MODULE_IDS) for _ in range(n_bins)]
        for t in range(T_ms):
            u_hz = stim_fn(t) or {}
            r = self.step(u_hz, dt_ms=1.0, silenced_modules=silenced_modules)
            b = t // dt_bin_ms
            if b < n_bins:
                for i, mid in enumerate(MODULE_IDS):
                    acc[b][i] += r[mid] / float(dt_bin_ms)
        return acc


if __name__ == "__main__":
    b = BlindCompiledBrain()
    tr = b.run(200, 20, lambda t: {"MOD_06": 160.0} if t >= 20 else {})
    print("BlindCompiledBrain self-test MOD_06 final Hz:", round(tr[-1][MODULE_IDS.index("MOD_06")], 2))
