#!/usr/bin/env python3
"""AUTO-GENERATED STRICTLY BLIND COMPUTATIONAL-SEMANTIC BRAIN (`BlindSemanticBrain`).

Generated automatically by `decompilers/blind/stage6_blind_semantic_compiler.py` strictly
blindly from anonymous graph topology (Stage 1), dynamical probing (Stage 2), symbolic laws
(Stage 3), and 260 train + 40 internal-validation teacher rollouts on `BlindConnectomeOracle`
— ZERO biological labels, ZERO dense matrices, ZERO weight lists, ZERO NMF/polynomial arrays.

Every circuit is represented as an explicit scalar Python equation and typed organ:
  - `BistableLatch`       : Hill/saddle-node persistent memory latches
  - `RingIntegrator`      : S^1 angular phase integrators with cosine readouts
  - `DivisiveNormalizer`  : Inhibitory gain-control normalisers with KO explosion law
  - `SensorimotorPathway` : Role-classified pathways (`drive * synergy / veto`)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from math import cos, exp, pi
import threading
from typing import Callable, Dict, List, Optional, Set, Tuple

MODULE_IDS: List[str] = ["MOD_00", "MOD_01", "MOD_02", "MOD_03", "MOD_04", "MOD_05", "MOD_06", "MOD_07", "MOD_08", "MOD_09", "MOD_10", "MOD_11", "MOD_12", "MOD_13", "MOD_14", "MOD_15"]
LATCH_IDS: List[str] = ["REC_00", "REC_02", "REC_09", "REC_13", "REC_19"]
TAU_IN_MS: float = 18.0
K_HALF_SAT: float = 60.0


# =============================================================================
# 1. Typed Computational Organ Primitives (Canonical Normal Forms)
# =============================================================================

@dataclass
class BistableLatch:
    """Canonical Hill/saddle-node persistent bistable attractor (`tau dx/dt = -x + g*x^3/(x^3+th^3) + drive`)."""
    organ_id: str
    role: str
    hysteresis_hz: float
    tau_ms: float
    g_fb: float
    theta: float
    bias: float
    drive_fn: Callable[[Dict[str, float]], Tuple[float, float]]
    equation: str
    state: float = 0.0

    def reset(self) -> None:
        self.state = 0.0

    def step(self, sat_ports: Dict[str, float], dt_ms: float) -> float:
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")
        if not math.isfinite(self.state):
            raise ValueError(f"Non-finite latch state in {self.organ_id}: {self.state!r}")
        u: Dict[str, float] = {}
        for m in MODULE_IDS:
            v = float(sat_ports.get(m, 0.0))
            if not math.isfinite(v):
                raise ValueError(f"Non-finite sat_ports[{m!r}]={v!r} in latch {self.organ_id}.")
            u[m] = v
        exc, rst = self.drive_fn(u)
        if not (math.isfinite(exc) and math.isfinite(rst)) or rst < -1.0 + 1e-9:
            raise ValueError(f"Invalid latch drive/reset ({exc!r}, {rst!r}) in {self.organ_id}.")
        if dt_ms == 0.0:
            return self.state
        net = max(0.0, exc - self.bias)
        inv_shunt = 1.0 / (1.0 + rst)
        n_sub = max(1, int(math.ceil(dt_ms / 2.0)))
        dt_sub = dt_ms / float(n_sub)
        thr3 = (self.theta ** 3) + 1e-9
        x = self.state
        for _ in range(n_sub):
            x3 = x * x * x
            fb = (self.g_fb * x3 / (x3 + thr3)) * inv_shunt
            x_next = x + (dt_sub / self.tau_ms) * (-x + fb + net - rst)
            if not math.isfinite(x_next):
                raise ValueError(f"Non-finite latch update in {self.organ_id}.")
            x = max(0.0, min(4.2, x_next))
        self.state = x
        return self.state


@dataclass
class RingIntegrator:
    """S^1 circular manifold integrator with phase state `phi` and cosine readout."""
    organ_id: str
    role: str
    n_nodes: int
    circular_tracking_r: float
    bump_persist: float
    readout_amp_hz: float
    readout_offset_hz: float
    preferred_phi: float = 0.0
    phi: float = 0.0
    amplitude: float = 0.0

    def reset(self) -> None:
        self.phi = 0.0
        self.amplitude = 0.0

    def step(self, omega_rad_s: float = 0.0, kick_phi: Optional[float] = None, kick_strength: float = 0.0, dt_ms: float = 1.0) -> float:
        if not math.isfinite(omega_rad_s):
            raise ValueError(f"Non-finite omega_rad_s: {omega_rad_s!r}")
        if not math.isfinite(kick_strength):
            raise ValueError(f"Non-finite kick_strength: {kick_strength!r}")
        if kick_phi is not None and not math.isfinite(kick_phi):
            raise ValueError(f"Non-finite kick_phi: {kick_phi!r}")
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")
        if dt_ms == 0.0:
            return self.readout_hz()
        if kick_phi is not None and kick_strength > 0.0:
            new_phi = ((kick_phi + pi) % (2.0 * pi)) - pi
            if not math.isfinite(new_phi):
                raise ValueError(f"Non-finite kick phase update: kick_phi={kick_phi!r}")
            self.phi = new_phi
            self.amplitude = min(1.0, max(self.amplitude, kick_strength))
        else:
            delta_phi = omega_rad_s * (dt_ms * 1e-3)
            new_phi = ((self.phi + delta_phi + pi) % (2.0 * pi)) - pi
            if not (math.isfinite(delta_phi) and math.isfinite(new_phi)):
                raise ValueError(f"Non-finite ring phase increment: omega={omega_rad_s!r}, dt_ms={dt_ms!r}")
            self.phi = new_phi
            tau_decay = max(10.0, -100.0 / math.log(max(min(self.bump_persist, 0.99), 0.01)))
            self.amplitude *= exp(-dt_ms / tau_decay)
        return self.readout_hz()

    def readout_hz(self, probe_phi: Optional[float] = None) -> float:
        p = self.preferred_phi if probe_phi is None else probe_phi
        if not math.isfinite(p):
            raise ValueError(f"Non-finite probe_phi: {p!r}")
        return max(0.0, self.amplitude * (self.readout_amp_hz * cos(self.phi - p) + self.readout_offset_hz))


@dataclass
class DivisiveNormalizer:
    """High-dimensional inhibitory gain-control loop (`y = g0 * u / (k + u + beta * gain_inh * u)`)."""
    organ_id: str
    role: str
    n_inh: int
    n_partners: int
    expansion_ratio: float
    ko_gain_explosion: float
    intact_sparseness: float
    g0: float = 10.0
    k_half: float = 0.35

    def evaluate_hz(self, drive_hz: float, silenced: bool = False) -> float:
        d = float(drive_hz)
        if not math.isfinite(d):
            raise ValueError(f"Non-finite drive_hz: {drive_hz!r}")
        u = max(0.0, d) / 100.0
        # Fit beta so KO / intact ratio equals ko_gain_explosion at the 100 Hz reference drive (u=1.0).
        beta = 0.0 if silenced else max(0.0, (self.ko_gain_explosion - 1.0) * (1.0 + self.k_half))
        return self.g0 * u / (self.k_half + (1.0 + beta) * u + 1e-9)


@dataclass
class SensorimotorPathway:
    """Role-classified pathway driven by an explicit scalar target equation."""
    module_id: str
    role: str
    lesion_drop_frac: float
    r_max_hz: float
    tau_rise_ms: float
    tau_fall_ms: float
    target_fn: Callable[[Dict[str, float], Dict[str, float], Set[str]], float]
    equation: str
    rate_hz: float = 0.0

    def reset(self) -> None:
        self.rate_hz = 0.0

    def target_hz(self, sat_ports: Dict[str, float], latch_states: Dict[str, float], silenced: Set[str]) -> float:
        u: Dict[str, float] = {}
        for m in MODULE_IDS:
            v = float(sat_ports.get(m, 0.0))
            if not math.isfinite(v):
                raise ValueError(f"Non-finite sat_ports[{m!r}]={v!r} in pathway {self.module_id}.")
            u[m] = v
        x: Dict[str, float] = {}
        for lid in LATCH_IDS:
            v = float(latch_states.get(lid, 0.0))
            if not math.isfinite(v):
                raise ValueError(f"Non-finite latch_states[{lid!r}]={v!r} in pathway {self.module_id}.")
            x[lid] = v
        tgt = self.target_fn(u, x, silenced)
        if not math.isfinite(tgt):
            raise ValueError(f"Non-finite pathway target in {self.module_id}.")
        return tgt

    def step(self, sat_ports: Dict[str, float], latch_states: Dict[str, float], silenced: Set[str], dt_ms: float) -> float:
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")
        if dt_ms == 0.0:
            return self.rate_hz
        tgt = self.target_hz(sat_ports, latch_states, silenced)
        tau = self.tau_rise_ms if tgt >= self.rate_hz else self.tau_fall_ms
        a = exp(-dt_ms / tau)
        self.rate_hz = a * self.rate_hz + (1.0 - a) * tgt
        return self.rate_hz


# =============================================================================
# 2. Auto-Discovered Scalar Circuit Equations (Zero Weight Lists)
# =============================================================================

def _latch_REC_00_drive(u: Dict[str, float]) -> Tuple[float, float]:
    exc = 0.62 * u['MOD_04'] + 0.598 * u['MOD_09']
    rst = 0.601 * u['MOD_06'] + 0.596 * u['MOD_07'] + 0.565 * u['MOD_15']
    return exc, rst

def _latch_REC_02_drive(u: Dict[str, float]) -> Tuple[float, float]:
    exc = (
        0.625 * u['MOD_14'] + 0.687 * u['MOD_12'] + 0.37 * u['MOD_13']
        + 0.078 * u['MOD_09']
    )
    rst = 0.0
    return exc, rst

def _latch_REC_09_drive(u: Dict[str, float]) -> Tuple[float, float]:
    exc = (
        0.696 * u['MOD_14'] + 1.284 * u['MOD_12'] + 0.873 * u['MOD_13']
        + 0.063 * u['MOD_09']
    )
    rst = 0.0
    return exc, rst

def _latch_REC_13_drive(u: Dict[str, float]) -> Tuple[float, float]:
    exc = 1.708 * u['MOD_13'] + 0.804 * u['MOD_14'] + 1.212 * u['MOD_12']
    rst = 0.0
    return exc, rst

def _latch_REC_19_drive(u: Dict[str, float]) -> Tuple[float, float]:
    exc = 0.7 * u['MOD_04'] + 0.313 * u['MOD_07'] + 0.314 * u['MOD_06']
    rst = 0.772 * u['MOD_03'] + 0.252 * u['MOD_05'] + 0.054 * u['MOD_08']
    return exc, rst

def _pathway_MOD_00_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        55.9 * u['MOD_00'] + 4.01 * u['MOD_14'] + 18.92 * u['MOD_07']
        + 9.27 * u['MOD_11'] + 44.85 * x['REC_00'] + 2.99 * x['REC_09']
    )
    veto = (
        1.0 + 0.279 * u['MOD_06'] + 1.891 * u['MOD_09']
        + 0.481 * u['MOD_04']
    )
    tgt = max(0.0, min(138.7, drive / veto))
    if 'MOD_00' in silenced:
        tgt *= 0.921
    elif 'MOD_07' in silenced:
        tgt *= 0.966
    return tgt

def _pathway_MOD_01_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        35.01 * u['MOD_01'] + 77.88 * u['MOD_04'] + 71.18 * u['MOD_06']
        + 41.37 * u['MOD_09'] + 16.53 * u['MOD_14'] + 20.15 * u['MOD_10']
        + 25.17 * u['MOD_05'] + 21.86 * u['MOD_03'] + 26.19 * x['REC_19']
        + 12.34 * x['REC_02']
    )
    synergy = 1.0 + 0.157 * u['MOD_01'] * u['MOD_05'] + 0.184 * u['MOD_01'] * u['MOD_10']
    veto = 1.0 + 0.479 * u['MOD_14']
    tgt = max(0.0, min(154.8, drive * synergy / veto))
    if 'MOD_01' in silenced:
        tgt *= 0.077
    elif 'MOD_05' in silenced:
        tgt *= 0.604
    elif 'MOD_02' in silenced:
        tgt *= 0.631
    elif 'MOD_03' in silenced:
        tgt *= 0.684
    elif 'MOD_06' in silenced:
        tgt *= 0.684
    elif 'MOD_04' in silenced:
        tgt *= 0.71
    elif 'MOD_09' in silenced:
        tgt *= 0.842
    elif 'MOD_12' in silenced:
        tgt *= 0.842
    elif 'MOD_13' in silenced:
        tgt *= 0.842
    elif 'MOD_14' in silenced:
        tgt *= 0.842
    return tgt

def _pathway_MOD_02_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        26.45 * u['MOD_02'] + 48.54 * u['MOD_04'] + 48.69 * u['MOD_06']
        + 8.39 * u['MOD_09'] + 11.96 * u['MOD_07'] + 7.73 * u['MOD_10']
        + 12.72 * u['MOD_03'] + 9.54 * u['MOD_01'] + 8.71 * u['MOD_11']
        + 17.49 * x['REC_19'] + 2.29 * x['REC_02']
    )
    veto = (
        1.0 + 0.289 * u['MOD_12'] + 0.364 * u['MOD_14']
        + 0.708 * u['MOD_07'] + 0.21 * u['MOD_13']
    )
    tgt = max(0.0, min(97.5, drive / veto))
    if 'MOD_02' in silenced:
        tgt *= 0.261
    elif 'MOD_03' in silenced:
        tgt *= 0.837
    elif 'MOD_06' in silenced:
        tgt *= 0.842
    elif 'MOD_07' in silenced:
        tgt *= 0.887
    return tgt

def _pathway_MOD_03_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        90.55 * u['MOD_03'] + 20.52 * u['MOD_06'] + 8.5 * u['MOD_04']
        + 6.04 * u['MOD_09'] + 5.5 * u['MOD_07'] + 4.09 * x['REC_02']
        + 12.22 * x['REC_19']
    )
    veto = 1.0 + 0.32 * u['MOD_14']
    tgt = max(0.0, min(121.7, drive / veto))
    if 'MOD_03' in silenced:
        tgt *= 0.713
    elif 'MOD_02' in silenced:
        tgt *= 0.937
    return tgt

def _pathway_MOD_04_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        131.62 * u['MOD_04'] + 17.83 * u['MOD_14'] + 57.3 * u['MOD_06']
        + 17.33 * u['MOD_09'] + 16.37 * u['MOD_10'] + 19.26 * u['MOD_01']
        + 22.65 * u['MOD_05'] + 11.45 * u['MOD_11'] + 20.18 * x['REC_02']
        + 42.0 * x['REC_19']
    )
    veto = (
        1.0 + 0.512 * u['MOD_07'] + 0.422 * u['MOD_14']
        + 0.217 * u['MOD_12']
    )
    tgt = max(0.0, min(250.6, drive / veto))
    if 'MOD_04' in silenced:
        tgt *= 0.337
    elif 'MOD_06' in silenced:
        tgt *= 0.819
    elif 'MOD_09' in silenced:
        tgt *= 0.872
    elif 'MOD_13' in silenced:
        tgt *= 0.881
    elif 'MOD_14' in silenced:
        tgt *= 0.881
    elif 'MOD_12' in silenced:
        tgt *= 0.885
    return tgt

def _pathway_MOD_05_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        57.56 * u['MOD_05'] + 52.52 * u['MOD_04'] + 26.52 * u['MOD_10']
        + 23.51 * u['MOD_06'] + 29.23 * u['MOD_09'] + 9.69 * u['MOD_14']
        + 15.22 * u['MOD_01'] + 7.11 * u['MOD_12'] + 9.1 * u['MOD_07']
        + 8.81 * x['REC_19'] + 4.45 * x['REC_02']
    )
    veto = (
        1.0 + 0.711 * u['MOD_09'] + 0.414 * u['MOD_07']
        + 0.615 * u['MOD_12'] + 0.636 * u['MOD_14']
    )
    tgt = max(0.0, min(97.4, drive / veto))
    if 'MOD_05' in silenced:
        tgt *= 0.277
    return tgt

def _pathway_MOD_06_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        117.01 * u['MOD_06'] + 72.44 * u['MOD_04'] + 55.13 * u['MOD_09']
        + 16.57 * u['MOD_14'] + 15.65 * u['MOD_10'] + 26.61 * u['MOD_01']
        + 20.1 * x['REC_02'] + 38.2 * x['REC_19']
    )
    veto = (
        1.0 + 0.542 * u['MOD_13'] + 0.618 * u['MOD_14']
        + 0.372 * u['MOD_12']
    )
    tgt = max(0.0, min(205.6, drive / veto))
    if 'MOD_06' in silenced:
        tgt *= 0.202
    elif 'MOD_04' in silenced:
        tgt *= 0.782
    elif 'MOD_02' in silenced:
        tgt *= 0.83
    return tgt

def _pathway_MOD_07_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        69.0 * u['MOD_07'] + 53.28 * u['MOD_00'] + 60.03 * u['MOD_04']
        + 17.48 * u['MOD_09'] + 30.47 * u['MOD_11'] + 50.6 * u['MOD_06']
        + 8.31 * u['MOD_10'] + 22.79 * x['REC_02'] + 2.01 * x['REC_13']
    )
    veto = (
        1.0 + 0.797 * u['MOD_09'] + 0.204 * u['MOD_14']
        + 0.224 * u['MOD_12'] + 1.019 * u['MOD_04'] + 0.778 * u['MOD_06']
    )
    tgt = max(0.0, min(160.6, drive / veto))
    if 'MOD_07' in silenced:
        tgt *= 0.443
    elif 'MOD_00' in silenced:
        tgt *= 0.762
    elif 'MOD_02' in silenced:
        tgt *= 0.915
    return tgt

def _pathway_MOD_08_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = 152.14 * u['MOD_08']
    veto = (
        1.0 + 1.322 * u['MOD_11'] + 0.359 * u['MOD_15']
        + 0.237 * u['MOD_13']
    )
    tgt = max(0.0, min(179.5, drive / veto))
    return tgt

def _pathway_MOD_09_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        70.26 * u['MOD_09'] + 75.67 * u['MOD_04'] + 43.6 * u['MOD_06']
        + 32.49 * x['REC_02'] + 3.59 * x['REC_13']
    )
    veto = (
        1.0 + 0.344 * u['MOD_13'] + 0.27 * u['MOD_14']
        + 0.261 * u['MOD_12']
    )
    tgt = max(0.0, min(196.0, drive / veto))
    if 'MOD_09' in silenced:
        tgt *= 0.195
    elif 'MOD_12' in silenced:
        tgt *= 0.667
    elif 'MOD_04' in silenced:
        tgt *= 0.689
    elif 'MOD_14' in silenced:
        tgt *= 0.689
    elif 'MOD_13' in silenced:
        tgt *= 0.699
    elif 'MOD_06' in silenced:
        tgt *= 0.775
    return tgt

def _pathway_MOD_10_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        167.4 * u['MOD_10'] + 11.36 * u['MOD_04'] + 7.71 * u['MOD_01']
        + 11.4 * u['MOD_07'] + 22.82 * u['MOD_09'] + 10.22 * u['MOD_05']
        + 11.63 * u['MOD_14'] + 4.24 * x['REC_19'] + 7.98 * x['REC_00']
    )
    veto = (
        1.0 + 0.791 * u['MOD_09'] + 0.342 * u['MOD_12']
        + 0.556 * u['MOD_14'] + 0.095 * u['MOD_06'] + 0.233 * u['MOD_04']
    )
    tgt = max(0.0, min(183.2, drive / veto))
    if 'MOD_10' in silenced:
        tgt *= 0.003
    return tgt

def _pathway_MOD_11_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        109.35 * u['MOD_11'] + 4.52 * u['MOD_13'] + 21.97 * u['MOD_00']
        + 31.44 * u['MOD_07'] + 22.66 * u['MOD_04'] + 4.68 * u['MOD_09']
        + 4.62 * u['MOD_10'] + 8.01 * x['REC_02']
    )
    veto = (
        1.0 + 0.819 * u['MOD_04'] + 0.726 * u['MOD_07']
        + 0.316 * u['MOD_09']
    )
    tgt = max(0.0, min(152.0, drive / veto))
    if 'MOD_11' in silenced:
        tgt *= 0.109
    elif 'MOD_00' in silenced:
        tgt *= 0.822
    return tgt

def _pathway_MOD_12_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        50.75 * u['MOD_09'] + 153.02 * u['MOD_04'] + 94.76 * u['MOD_06']
        + 24.43 * u['MOD_10'] + 26.37 * u['MOD_01'] + 47.9 * x['REC_02']
    )
    veto = 1.0 + 0.108 * u['MOD_13']
    tgt = max(0.0, min(240.3, drive / veto))
    if 'MOD_12' in silenced:
        tgt *= 0.109
    elif 'MOD_14' in silenced:
        tgt *= 0.185
    elif 'MOD_09' in silenced:
        tgt *= 0.211
    elif 'MOD_13' in silenced:
        tgt *= 0.287
    elif 'MOD_04' in silenced:
        tgt *= 0.338
    elif 'MOD_06' in silenced:
        tgt *= 0.644
    elif 'MOD_01' in silenced:
        tgt *= 0.847
    return tgt

def _pathway_MOD_13_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        21.28 * u['MOD_09'] + 76.99 * u['MOD_04'] + 55.14 * u['MOD_06']
        + 28.64 * u['MOD_11'] + 23.12 * u['MOD_07'] + 21.27 * u['MOD_10']
        + 41.95 * x['REC_02']
    )
    veto = 1.0 + 0.123 * u['MOD_14'] + 0.116 * u['MOD_12']
    tgt = max(0.0, min(213.9, drive / veto))
    if 'MOD_13' in silenced:
        tgt *= 0.089
    elif 'MOD_14' in silenced:
        tgt *= 0.193
    elif 'MOD_09' in silenced:
        tgt *= 0.271
    elif 'MOD_12' in silenced:
        tgt *= 0.271
    elif 'MOD_04' in silenced:
        tgt *= 0.297
    elif 'MOD_06' in silenced:
        tgt *= 0.636
    elif 'MOD_01' in silenced:
        tgt *= 0.844
    return tgt

def _pathway_MOD_14_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = (
        21.47 * u['MOD_09'] + 82.74 * u['MOD_04'] + 57.96 * u['MOD_06']
        + 26.11 * u['MOD_11'] + 21.08 * u['MOD_07'] + 19.2 * u['MOD_10']
        + 41.26 * x['REC_02']
    )
    veto = 1.0 + 0.099 * u['MOD_12']
    tgt = max(0.0, min(210.3, drive / veto))
    if 'MOD_14' in silenced:
        tgt *= 0.087
    elif 'MOD_12' in silenced:
        tgt *= 0.165
    elif 'MOD_13' in silenced:
        tgt *= 0.191
    elif 'MOD_09' in silenced:
        tgt *= 0.244
    elif 'MOD_04' in silenced:
        tgt *= 0.296
    elif 'MOD_06' in silenced:
        tgt *= 0.661
    elif 'MOD_01' in silenced:
        tgt *= 0.843
    return tgt

def _pathway_MOD_15_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:
    drive = 87.93 * u['MOD_15']
    veto = (
        1.0 + 1.186 * u['MOD_03'] + 0.716 * u['MOD_12']
        + 0.4 * u['MOD_00']
    )
    tgt = max(0.0, min(113.2, drive / veto))
    if 'MOD_15' in silenced:
        tgt *= 0.878
    return tgt

# =============================================================================
# 3. Auto-Discovered Blind Computational Brain (Typed Organ Assembly)
# =============================================================================

class BlindSemanticBrain:
    """Strictly blind, equation-only computational-semantic fly brain (zero biological labels)."""

    def __init__(self):
        self.latches: Dict[str, BistableLatch] = {
            'REC_00': BistableLatch(organ_id='REC_00', role='persistent_bistable_latch', hysteresis_hz=319.5, tau_ms=20.03, g_fb=2.664, theta=0.364, bias=0.331, drive_fn=_latch_REC_00_drive, equation='exc=0.62*MOD_04 + 0.598*MOD_09; reset=0.601*MOD_06 + 0.596*MOD_07 + 0.565*MOD_15'),
            'REC_02': BistableLatch(organ_id='REC_02', role='persistent_bistable_latch', hysteresis_hz=365.9, tau_ms=20.05, g_fb=3.547, theta=0.198, bias=0.0, drive_fn=_latch_REC_02_drive, equation='exc=0.625*MOD_14 + 0.687*MOD_12 + 0.37*MOD_13 + 0.078*MOD_09; reset=0'),
            'REC_09': BistableLatch(organ_id='REC_09', role='persistent_bistable_latch', hysteresis_hz=290.9, tau_ms=20.15, g_fb=2.738, theta=0.17, bias=0.0, drive_fn=_latch_REC_09_drive, equation='exc=0.696*MOD_14 + 1.284*MOD_12 + 0.873*MOD_13 + 0.063*MOD_09; reset=0'),
            'REC_13': BistableLatch(organ_id='REC_13', role='persistent_bistable_latch', hysteresis_hz=247.3, tau_ms=19.93, g_fb=1.891, theta=0.08, bias=0.0, drive_fn=_latch_REC_13_drive, equation='exc=1.708*MOD_13 + 0.804*MOD_14 + 1.212*MOD_12; reset=0'),
            'REC_19': BistableLatch(organ_id='REC_19', role='persistent_bistable_latch', hysteresis_hz=155.1, tau_ms=20.09, g_fb=1.441, theta=0.601, bias=0.013, drive_fn=_latch_REC_19_drive, equation='exc=0.7*MOD_04 + 0.313*MOD_07 + 0.314*MOD_06; reset=0.772*MOD_03 + 0.252*MOD_05 + 0.054*MOD_08'),
        }
        self.rings: Dict[str, RingIntegrator] = {
            'RING_03': RingIntegrator(organ_id='RING_03', role='s1_ring_integrator', n_nodes=41, circular_tracking_r=0.9722, bump_persist=0.1773, readout_amp_hz=53.73, readout_offset_hz=49.27, preferred_phi=0.0),
            'RING_09': RingIntegrator(organ_id='RING_09', role='s1_ring_integrator', n_nodes=218, circular_tracking_r=0.7677, bump_persist=0.0, readout_amp_hz=669.02, readout_offset_hz=-595.79, preferred_phi=0.536),
        }
        self.normalizers: Dict[str, DivisiveNormalizer] = {
            'INH_00': DivisiveNormalizer(organ_id='INH_00', role='sparse_high_dim_expander', n_inh=5, n_partners=2718, expansion_ratio=33.98, ko_gain_explosion=3.99, intact_sparseness=0.968),
            'INH_01': DivisiveNormalizer(organ_id='INH_01', role='sparse_high_dim_expander', n_inh=5, n_partners=4074, expansion_ratio=50.92, ko_gain_explosion=2.1, intact_sparseness=0.992),
            'INH_02': DivisiveNormalizer(organ_id='INH_02', role='sparse_high_dim_expander', n_inh=2, n_partners=2683, expansion_ratio=33.54, ko_gain_explosion=4.99, intact_sparseness=0.976),
            'INH_05': DivisiveNormalizer(organ_id='INH_05', role='divisive_gain_normaliser', n_inh=3, n_partners=311, expansion_ratio=3.89, ko_gain_explosion=1.61, intact_sparseness=0.926),
            'INH_06': DivisiveNormalizer(organ_id='INH_06', role='divisive_gain_normaliser', n_inh=3, n_partners=302, expansion_ratio=3.77, ko_gain_explosion=1.66, intact_sparseness=0.942),
        }
        self.pathways: Dict[str, SensorimotorPathway] = {
            'MOD_00': SensorimotorPathway(module_id='MOD_00', role='recurrent_modulated_relay', lesion_drop_frac=0.079, r_max_hz=138.7, tau_rise_ms=2.51, tau_fall_ms=2.0, target_fn=_pathway_MOD_00_target_hz, equation='drive=(55.9*MOD_00 + 4.01*MOD_14 + 18.92*MOD_07 + 9.27*MOD_11 + +2 more) | veto=(1 + 0.279*MOD_06 + 1.891*MOD_09 + 0.481*MOD_04)'),
            'MOD_01': SensorimotorPathway(module_id='MOD_01', role='synergy_integrator', lesion_drop_frac=0.923, r_max_hz=154.8, tau_rise_ms=6.85, tau_fall_ms=25.35, target_fn=_pathway_MOD_01_target_hz, equation='drive=(35.01*MOD_01 + 77.88*MOD_04 + 71.18*MOD_06 + 41.37*MOD_09 + +6 more) | synergy=(0.157*MOD_01*MOD_05 + 0.184*MOD_01*MOD_10) | veto=(1 + 0.479*MOD_14)'),
            'MOD_02': SensorimotorPathway(module_id='MOD_02', role='persistent_modulated_pathway', lesion_drop_frac=0.739, r_max_hz=97.5, tau_rise_ms=5.16, tau_fall_ms=6.59, target_fn=_pathway_MOD_02_target_hz, equation='drive=(26.45*MOD_02 + 48.54*MOD_04 + 48.69*MOD_06 + 8.39*MOD_09 + +7 more) | veto=(1 + 0.289*MOD_12 + 0.364*MOD_14 + 0.708*MOD_07 + 0.21*MOD_13)'),
            'MOD_03': SensorimotorPathway(module_id='MOD_03', role='recurrent_modulated_relay', lesion_drop_frac=0.287, r_max_hz=121.7, tau_rise_ms=4.8, tau_fall_ms=2.0, target_fn=_pathway_MOD_03_target_hz, equation='drive=(90.55*MOD_03 + 20.52*MOD_06 + 8.5*MOD_04 + 6.04*MOD_09 + +3 more) | veto=(1 + 0.32*MOD_14)'),
            'MOD_04': SensorimotorPathway(module_id='MOD_04', role='persistent_modulated_pathway', lesion_drop_frac=0.663, r_max_hz=250.6, tau_rise_ms=4.19, tau_fall_ms=12.8, target_fn=_pathway_MOD_04_target_hz, equation='drive=(131.62*MOD_04 + 17.83*MOD_14 + 57.3*MOD_06 + 17.33*MOD_09 + +6 more) | veto=(1 + 0.512*MOD_07 + 0.422*MOD_14 + 0.217*MOD_12)'),
            'MOD_05': SensorimotorPathway(module_id='MOD_05', role='persistent_modulated_pathway', lesion_drop_frac=0.723, r_max_hz=97.4, tau_rise_ms=5.79, tau_fall_ms=2.65, target_fn=_pathway_MOD_05_target_hz, equation='drive=(57.56*MOD_05 + 52.52*MOD_04 + 26.52*MOD_10 + 23.51*MOD_06 + +7 more) | veto=(1 + 0.711*MOD_09 + 0.414*MOD_07 + 0.615*MOD_12 + 0.636*MOD_14)'),
            'MOD_06': SensorimotorPathway(module_id='MOD_06', role='persistent_modulated_pathway', lesion_drop_frac=0.798, r_max_hz=205.6, tau_rise_ms=6.84, tau_fall_ms=41.76, target_fn=_pathway_MOD_06_target_hz, equation='drive=(117.01*MOD_06 + 72.44*MOD_04 + 55.13*MOD_09 + 16.57*MOD_14 + +4 more) | veto=(1 + 0.542*MOD_13 + 0.618*MOD_14 + 0.372*MOD_12)'),
            'MOD_07': SensorimotorPathway(module_id='MOD_07', role='persistent_modulated_pathway', lesion_drop_frac=0.557, r_max_hz=160.6, tau_rise_ms=8.11, tau_fall_ms=75.31, target_fn=_pathway_MOD_07_target_hz, equation='drive=(69*MOD_07 + 53.28*MOD_00 + 60.03*MOD_04 + 17.48*MOD_09 + +5 more) | veto=(1 + 0.797*MOD_09 + 0.204*MOD_14 + 0.224*MOD_12 + 1.019*MOD_04 + +1 more)'),
            'MOD_08': SensorimotorPathway(module_id='MOD_08', role='direct_feedforward', lesion_drop_frac=0.0, r_max_hz=179.5, tau_rise_ms=3.5, tau_fall_ms=2.0, target_fn=_pathway_MOD_08_target_hz, equation='drive=(152.14*MOD_08) | veto=(1 + 1.322*MOD_11 + 0.359*MOD_15 + 0.237*MOD_13)'),
            'MOD_09': SensorimotorPathway(module_id='MOD_09', role='persistent_modulated_pathway', lesion_drop_frac=0.805, r_max_hz=196.0, tau_rise_ms=5.41, tau_fall_ms=120.0, target_fn=_pathway_MOD_09_target_hz, equation='drive=(70.26*MOD_09 + 75.67*MOD_04 + 43.6*MOD_06 + 32.49*REC_02 + +1 more) | veto=(1 + 0.344*MOD_13 + 0.27*MOD_14 + 0.261*MOD_12)'),
            'MOD_10': SensorimotorPathway(module_id='MOD_10', role='persistent_modulated_pathway', lesion_drop_frac=0.997, r_max_hz=183.2, tau_rise_ms=11.18, tau_fall_ms=29.64, target_fn=_pathway_MOD_10_target_hz, equation='drive=(167.4*MOD_10 + 11.36*MOD_04 + 7.71*MOD_01 + 11.4*MOD_07 + +5 more) | veto=(1 + 0.791*MOD_09 + 0.342*MOD_12 + 0.556*MOD_14 + 0.095*MOD_06 + +1 more)'),
            'MOD_11': SensorimotorPathway(module_id='MOD_11', role='persistent_modulated_pathway', lesion_drop_frac=0.891, r_max_hz=152.0, tau_rise_ms=7.03, tau_fall_ms=2.0, target_fn=_pathway_MOD_11_target_hz, equation='drive=(109.35*MOD_11 + 4.52*MOD_13 + 21.97*MOD_00 + 31.44*MOD_07 + +4 more) | veto=(1 + 0.819*MOD_04 + 0.726*MOD_07 + 0.316*MOD_09)'),
            'MOD_12': SensorimotorPathway(module_id='MOD_12', role='persistent_modulated_pathway', lesion_drop_frac=0.891, r_max_hz=240.3, tau_rise_ms=7.73, tau_fall_ms=120.0, target_fn=_pathway_MOD_12_target_hz, equation='drive=(50.75*MOD_09 + 153.02*MOD_04 + 94.76*MOD_06 + 24.43*MOD_10 + +2 more) | veto=(1 + 0.108*MOD_13)'),
            'MOD_13': SensorimotorPathway(module_id='MOD_13', role='persistent_modulated_pathway', lesion_drop_frac=0.911, r_max_hz=213.9, tau_rise_ms=5.29, tau_fall_ms=120.0, target_fn=_pathway_MOD_13_target_hz, equation='drive=(21.28*MOD_09 + 76.99*MOD_04 + 55.14*MOD_06 + 28.64*MOD_11 + +3 more) | veto=(1 + 0.123*MOD_14 + 0.116*MOD_12)'),
            'MOD_14': SensorimotorPathway(module_id='MOD_14', role='persistent_modulated_pathway', lesion_drop_frac=0.913, r_max_hz=210.3, tau_rise_ms=7.32, tau_fall_ms=120.0, target_fn=_pathway_MOD_14_target_hz, equation='drive=(21.47*MOD_09 + 82.74*MOD_04 + 57.96*MOD_06 + 26.11*MOD_11 + +3 more) | veto=(1 + 0.099*MOD_12)'),
            'MOD_15': SensorimotorPathway(module_id='MOD_15', role='direct_feedforward', lesion_drop_frac=0.122, r_max_hz=113.2, tau_rise_ms=4.93, tau_fall_ms=2.0, target_fn=_pathway_MOD_15_target_hz, equation='drive=(87.93*MOD_15) | veto=(1 + 1.186*MOD_03 + 0.716*MOD_12 + 0.4*MOD_00)'),
        }
        self._run_lock = threading.Lock()
        self._reset_unlocked()

    def _reset_unlocked(self) -> None:
        self.u_filt: Dict[str, float] = {m: 0.0 for m in MODULE_IDS}
        self.rates: Dict[str, float] = {m: 0.0 for m in MODULE_IDS}
        for latch in self.latches.values():
            latch.reset()
        for ring in self.rings.values():
            ring.reset()
        for pw in self.pathways.values():
            pw.reset()

    def reset(self) -> None:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Cannot call reset() while BlindSemanticBrain rollout is active.")
        try:
            self._reset_unlocked()
        finally:
            self._run_lock.release()

    def _validate_silenced(self, silenced_modules: Optional[Set[str]]) -> Set[str]:
        sil = set(silenced_modules) if silenced_modules else set()
        if len(sil) > 1:
            raise ValueError("BlindSemanticBrain KO attenuation is calibrated for single-module knockouts (len(silenced_modules) <= 1).")
        unknown_sil = sorted(m for m in sil if m not in self.pathways)
        if unknown_sil:
            raise ValueError(f"Unknown silenced module ID(s): {unknown_sil}; expected subset of {MODULE_IDS}.")
        return sil

    def _step_unlocked(
        self,
        u_hz: Dict[str, float],
        dt_ms: float = 1.0,
        silenced_modules: Optional[Set[str]] = None,
        ring_omega: Optional[Dict[str, float]] = None,
        ring_kick: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, float]:
        sil = self._validate_silenced(silenced_modules)
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")
        unknown_u = sorted(k for k in u_hz if k not in self.pathways)
        if unknown_u:
            raise ValueError(f"Unknown stimulus module ID(s): {unknown_u}; expected subset of {MODULE_IDS}.")
        if ring_omega is not None:
            unknown_ro = sorted(k for k in ring_omega if k not in self.rings)
            if unknown_ro:
                raise ValueError(f"Unknown ring_omega organ ID(s): {unknown_ro}; expected subset of {sorted(self.rings)}.")
        if ring_kick is not None:
            unknown_rk = sorted(k for k in ring_kick if k not in self.rings)
            if unknown_rk:
                raise ValueError(f"Unknown ring_kick organ ID(s): {unknown_rk}; expected subset of {sorted(self.rings)}.")
        raw_in: Dict[str, float] = {}
        for mid in MODULE_IDS:
            val = float(u_hz.get(mid, 0.0))
            if not math.isfinite(val):
                raise ValueError(f"Non-finite input rate for {mid}: {val!r}")
            raw_in[mid] = max(0.0, val)
        ring_ctrl: Dict[str, Tuple[float, Optional[float], float]] = {}
        for rid, ring in self.rings.items():
            om = float((ring_omega or {}).get(rid, 0.0))
            kp_raw, ks_raw = (ring_kick or {}).get(rid, (None, 0.0))
            kp = None if kp_raw is None else float(kp_raw)
            ks = float(ks_raw)
            if not math.isfinite(om) or not math.isfinite(ks) or (kp is not None and not math.isfinite(kp)):
                raise ValueError(f"Non-finite ring control for {rid}: omega={om!r}, kick=({kp!r}, {ks!r})")
            if dt_ms > 0.0:
                if kp is not None and ks > 0.0:
                    if not math.isfinite(((kp + pi) % (2.0 * pi)) - pi):
                        raise ValueError(f"Non-finite kick phase update for {rid}: kick_phi={kp!r}")
                else:
                    delta_phi = om * (dt_ms * 1e-3)
                    if not (math.isfinite(delta_phi) and math.isfinite(((ring.phi + delta_phi + pi) % (2.0 * pi)) - pi)):
                        raise ValueError(f"Non-finite ring phase increment for {rid}: omega={om!r}, dt_ms={dt_ms!r}")
            ring_ctrl[rid] = (om, kp, ks)
        if dt_ms == 0.0:
            return dict(self.rates)
        a_in = exp(-dt_ms / TAU_IN_MS)
        sat_ports: Dict[str, float] = {}
        for mid in MODULE_IDS:
            self.u_filt[mid] = a_in * self.u_filt[mid] + (1.0 - a_in) * raw_in[mid]
            u = self.u_filt[mid]
            # Silencing acts on the interior bottleneck inside target_hz (not on upstream sensory ports)
            sat_ports[mid] = u / (u + K_HALF_SAT)

        # 1. Advance persistent bistable latches
        latch_states = {lid: l.step(sat_ports, dt_ms) for lid, l in self.latches.items()}

        # 2. Advance S^1 ring integrators
        for rid, ring in self.rings.items():
            om, kp, ks = ring_ctrl[rid]
            ring.step(omega_rad_s=om, kick_phi=kp, kick_strength=ks, dt_ms=dt_ms)

        # 3. Advance role-classified sensorimotor pathways
        for mid in MODULE_IDS:
            self.rates[mid] = self.pathways[mid].step(sat_ports, latch_states, sil, dt_ms)
        return dict(self.rates)

    def step(
        self,
        u_hz: Dict[str, float],
        dt_ms: float = 1.0,
        silenced_modules: Optional[Set[str]] = None,
        ring_omega: Optional[Dict[str, float]] = None,
        ring_kick: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, float]:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Re-entrant or concurrent step() on active BlindSemanticBrain is not allowed.")
        try:
            return self._step_unlocked(u_hz, dt_ms=dt_ms, silenced_modules=silenced_modules, ring_omega=ring_omega, ring_kick=ring_kick)
        finally:
            self._run_lock.release()

    def run(self, T_ms: int, dt_bin_ms: int, stim_fn, silenced_modules: Optional[Set[str]] = None) -> List[List[float]]:
        if isinstance(T_ms, bool) or not isinstance(T_ms, int) or T_ms <= 0:
            raise ValueError(f"T_ms must be a positive integer, got {T_ms!r}.")
        if isinstance(dt_bin_ms, bool) or not isinstance(dt_bin_ms, int) or dt_bin_ms <= 0:
            raise ValueError(f"dt_bin_ms must be a positive integer, got {dt_bin_ms!r}.")
        sil = self._validate_silenced(silenced_modules)
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Re-entrant or concurrent run() on active BlindSemanticBrain is not allowed.")
        try:
            self._reset_unlocked()
            n_bins = T_ms // dt_bin_ms
            acc = [[0.0] * len(MODULE_IDS) for _ in range(n_bins)]
            for t in range(T_ms):
                r = self._step_unlocked(stim_fn(t) or {}, dt_ms=1.0, silenced_modules=sil)
                b = t // dt_bin_ms
                if b < n_bins:
                    for i, mid in enumerate(MODULE_IDS):
                        acc[b][i] += r[mid] / float(dt_bin_ms)
            return acc
        finally:
            self._run_lock.release()

    def describe(self) -> str:
        """Return a concise human-readable schematic of every discovered blind organ."""
        out = [f"BlindSemanticBrain ({len(self.pathways)} pathways, {len(self.latches)} latches, {len(self.rings)} rings, {len(self.normalizers)} normalisers)"]
        for lid, l in self.latches.items():
            out.append(f"  [Latch] {lid}: hyst={l.hysteresis_hz:.0f}Hz | {l.equation}")
        for rid, rg in self.rings.items():
            out.append(f"  [Ring ] {rid}: n={rg.n_nodes}, circ_r={rg.circular_tracking_r:.3f}, readout=max(0, amp*({rg.readout_amp_hz:.1f}*cos(phi-{rg.preferred_phi:.2f})+{rg.readout_offset_hz:.1f}))Hz")
        for nid, nm in self.normalizers.items():
            out.append(f"  [Norm ] {nid} ({nm.role}): {nm.n_inh}->{nm.n_partners}n, KO={nm.ko_gain_explosion:.2f}x")
        for mid, pw in self.pathways.items():
            out.append(f"  [Path ] {mid} ({pw.role}, drop={pw.lesion_drop_frac*100:.0f}%): {pw.equation}")
        return "\n".join(out)


if __name__ == "__main__":
    b = BlindSemanticBrain()
    print(b.describe())
    tr = b.run(200, 20, lambda t: {"MOD_06": 160.0} if t >= 20 else {})
    print("Self-test MOD_06 final Hz:", round(tr[-1][MODULE_IDS.index("MOD_06")], 2))
