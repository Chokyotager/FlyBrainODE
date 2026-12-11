#!/usr/bin/env python3
"""AUTO-GENERATED STRICTLY BLIND COMPUTATIONAL-SEMANTIC BRAIN (`BlindSemanticBrain`).

Generated automatically by `decompilers/blind/stage6_blind_semantic_compiler.py` strictly
blindly from anonymous graph topology (Stage 1), dynamical probing (Stage 2), symbolic laws
(Stage 3), and 260 train + 40 internal-validation teacher rollouts on `BlindConnectomeOracle`
— ZERO biological labels, ZERO dense matrices, ZERO NMF vectors, ZERO polynomial feature arrays.

Every circuit is represented as an explicit typed computational organ:
  - `BistableLatch`       : Hill/saddle-node persistent memory latches
  - `RingIntegrator`      : S^1 angular phase integrators with cosine readouts
  - `DivisiveNormalizer`  : Inhibitory gain-control normalizers with KO explosion law
  - `SensorimotorPathway` : Role-classified pathways (`drive * synergy / (1 + veto)`)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from math import cos, exp, pi
import threading
from typing import Dict, List, Optional, Set, Tuple

MODULE_IDS: List[str] = ["MOD_00", "MOD_01", "MOD_02", "MOD_03", "MOD_04", "MOD_05", "MOD_06", "MOD_07", "MOD_08", "MOD_09", "MOD_10", "MOD_11", "MOD_12", "MOD_13", "MOD_14", "MOD_15"]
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
    exc_drivers: List[Tuple[str, float]] = field(default_factory=list)
    reset_drivers: List[Tuple[str, float]] = field(default_factory=list)
    state: float = 0.0

    def reset(self) -> None:
        self.state = 0.0

    def step(self, sat_ports: Dict[str, float], dt_ms: float) -> float:
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")
        if not math.isfinite(self.state):
            raise ValueError(f"Non-finite latch state in {self.organ_id}: {self.state!r}")
        exc = 0.0
        for m, w in self.exc_drivers:
            v = float(sat_ports.get(m, 0.0))
            if not math.isfinite(v):
                raise ValueError(f"Non-finite sat_ports[{m!r}]={v!r} in latch {self.organ_id}.")
            exc += w * v
        rst = 0.0
        for m, w in self.reset_drivers:
            v = float(sat_ports.get(m, 0.0))
            if not math.isfinite(v):
                raise ValueError(f"Non-finite sat_ports[{m!r}]={v!r} in latch {self.organ_id}.")
            rst += w * v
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
    """Role-classified pathway with explicit excitatory, latch, synergy, and shunting-veto links."""
    module_id: str
    role: str
    lesion_drop_frac: float
    r_max_hz: float
    tau_rise_ms: float
    tau_fall_ms: float
    exc_drivers: List[Tuple[str, float]] = field(default_factory=list)
    latch_drivers: List[Tuple[str, float]] = field(default_factory=list)
    synergies: List[Tuple[str, str, float]] = field(default_factory=list)
    vetoes: List[Tuple[str, float]] = field(default_factory=list)
    shared_bottlenecks: List[Tuple[str, float]] = field(default_factory=list)
    rate_hz: float = 0.0

    def reset(self) -> None:
        self.rate_hz = 0.0

    def target_hz(self, sat_ports: Dict[str, float], latch_states: Dict[str, float], silenced: Set[str]) -> float:
        drive = 0.0
        for m, w in self.exc_drivers:
            v = float(sat_ports.get(m, 0.0))
            if not math.isfinite(v):
                raise ValueError(f"Non-finite sat_ports[{m!r}]={v!r} in pathway {self.module_id}.")
            drive += w * v
        for lid, w in self.latch_drivers:
            v = float(latch_states.get(lid, 0.0))
            if not math.isfinite(v):
                raise ValueError(f"Non-finite latch_states[{lid!r}]={v!r} in pathway {self.module_id}.")
            drive += w * v
        boost = 1.0
        for a, b, w in self.synergies:
            va = float(sat_ports.get(a, 0.0))
            vb = float(sat_ports.get(b, 0.0))
            if not (math.isfinite(va) and math.isfinite(vb)):
                raise ValueError(f"Non-finite synergy input ({a!r}={va!r}, {b!r}={vb!r}) in pathway {self.module_id}.")
            boost += w * va * vb
        shunt = 1.0
        for v_id, w in self.vetoes:
            vv = float(sat_ports.get(v_id, 0.0))
            if not math.isfinite(vv):
                raise ValueError(f"Non-finite veto input sat_ports[{v_id!r}]={vv!r} in pathway {self.module_id}.")
            shunt += w * vv
        if not (math.isfinite(drive) and math.isfinite(boost) and math.isfinite(shunt)) or shunt <= 0.0:
            raise ValueError(f"Invalid pathway terms (drive={drive!r}, boost={boost!r}, shunt={shunt!r}) in {self.module_id}.")
        raw_tgt = drive * boost / shunt
        if not math.isfinite(raw_tgt):
            raise ValueError(f"Non-finite pathway target in {self.module_id}.")
        tgt = max(0.0, min(self.r_max_hz, raw_tgt))
        if self.module_id in silenced:
            eff_drop = self.lesion_drop_frac
        else:
            # Single-KO calibrated overlap bound: use max peer overlap (never double-counts overlapping peers)
            eff_drop = min(self.lesion_drop_frac, max((frac for peer, frac in self.shared_bottlenecks if peer in silenced), default=0.0))
        tgt *= max(0.0, 1.0 - eff_drop)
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
# 2. Auto-Discovered Blind Computational Brain (Declarative Organ Wiring)
# =============================================================================

class BlindSemanticBrain:
    """Strictly blind, array-free computational-semantic fly brain (zero biological labels)."""

    def __init__(self):
        self.latches: Dict[str, BistableLatch] = {
            'REC_00': BistableLatch(organ_id='REC_00', role='persistent_bistable_latch', hysteresis_hz=319.5, tau_ms=20.03, g_fb=2.664, theta=0.364, bias=0.331, exc_drivers=[('MOD_04', 0.62), ('MOD_09', 0.598)], reset_drivers=[('MOD_06', 0.601), ('MOD_07', 0.596), ('MOD_15', 0.565)]),
            'REC_02': BistableLatch(organ_id='REC_02', role='persistent_bistable_latch', hysteresis_hz=365.9, tau_ms=20.05, g_fb=3.547, theta=0.198, bias=0.0, exc_drivers=[('MOD_14', 0.625), ('MOD_12', 0.687), ('MOD_13', 0.37), ('MOD_09', 0.078)], reset_drivers=[]),
            'REC_09': BistableLatch(organ_id='REC_09', role='persistent_bistable_latch', hysteresis_hz=290.9, tau_ms=20.15, g_fb=2.738, theta=0.17, bias=0.0, exc_drivers=[('MOD_14', 0.696), ('MOD_12', 1.284), ('MOD_13', 0.873), ('MOD_09', 0.063)], reset_drivers=[]),
            'REC_13': BistableLatch(organ_id='REC_13', role='persistent_bistable_latch', hysteresis_hz=247.3, tau_ms=19.93, g_fb=1.891, theta=0.08, bias=0.0, exc_drivers=[('MOD_13', 1.708), ('MOD_14', 0.804), ('MOD_12', 1.212)], reset_drivers=[]),
            'REC_19': BistableLatch(organ_id='REC_19', role='persistent_bistable_latch', hysteresis_hz=155.1, tau_ms=20.09, g_fb=1.441, theta=0.601, bias=0.013, exc_drivers=[('MOD_04', 0.7), ('MOD_07', 0.313), ('MOD_06', 0.314)], reset_drivers=[('MOD_03', 0.772), ('MOD_05', 0.252), ('MOD_08', 0.054)]),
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
            'MOD_00': SensorimotorPathway(
                module_id='MOD_00', role='recurrent_modulated_relay', lesion_drop_frac=0.079, r_max_hz=138.7,
                tau_rise_ms=2.51, tau_fall_ms=2.0,
                exc_drivers=[('MOD_00', 55.9), ('MOD_14', 4.01), ('MOD_07', 18.92), ('MOD_11', 9.27)],
                latch_drivers=[('REC_00', 44.85), ('REC_09', 2.99)],
                synergies=[],
                vetoes=[('MOD_06', 0.279), ('MOD_09', 1.891), ('MOD_04', 0.481)],
                shared_bottlenecks=[('MOD_07', 0.034)],
            ),
            'MOD_01': SensorimotorPathway(
                module_id='MOD_01', role='synergy_integrator', lesion_drop_frac=0.923, r_max_hz=154.8,
                tau_rise_ms=6.85, tau_fall_ms=25.35,
                exc_drivers=[('MOD_01', 35.01), ('MOD_04', 77.88), ('MOD_06', 71.18), ('MOD_09', 41.37), ('MOD_14', 16.53), ('MOD_10', 20.15), ('MOD_05', 25.17), ('MOD_03', 21.86)],
                latch_drivers=[('REC_19', 26.19), ('REC_02', 12.34)],
                synergies=[('MOD_01', 'MOD_05', 0.157), ('MOD_01', 'MOD_10', 0.184)],
                vetoes=[('MOD_14', 0.479)],
                shared_bottlenecks=[('MOD_02', 0.369), ('MOD_03', 0.316), ('MOD_04', 0.29), ('MOD_05', 0.396), ('MOD_06', 0.316), ('MOD_09', 0.158), ('MOD_12', 0.158), ('MOD_13', 0.158), ('MOD_14', 0.158)],
            ),
            'MOD_02': SensorimotorPathway(
                module_id='MOD_02', role='persistent_modulated_pathway', lesion_drop_frac=0.739, r_max_hz=97.5,
                tau_rise_ms=5.16, tau_fall_ms=6.59,
                exc_drivers=[('MOD_02', 26.45), ('MOD_04', 48.54), ('MOD_06', 48.69), ('MOD_09', 8.39), ('MOD_07', 11.96), ('MOD_10', 7.73), ('MOD_03', 12.72), ('MOD_01', 9.54), ('MOD_11', 8.71)],
                latch_drivers=[('REC_19', 17.49), ('REC_02', 2.29)],
                synergies=[],
                vetoes=[('MOD_12', 0.289), ('MOD_14', 0.364), ('MOD_07', 0.708), ('MOD_13', 0.21)],
                shared_bottlenecks=[('MOD_03', 0.163), ('MOD_06', 0.158), ('MOD_07', 0.113)],
            ),
            'MOD_03': SensorimotorPathway(
                module_id='MOD_03', role='recurrent_modulated_relay', lesion_drop_frac=0.287, r_max_hz=121.7,
                tau_rise_ms=4.8, tau_fall_ms=2.0,
                exc_drivers=[('MOD_03', 90.55), ('MOD_06', 20.52), ('MOD_04', 8.5), ('MOD_09', 6.04), ('MOD_07', 5.5)],
                latch_drivers=[('REC_02', 4.09), ('REC_19', 12.22)],
                synergies=[],
                vetoes=[('MOD_14', 0.32)],
                shared_bottlenecks=[('MOD_02', 0.063)],
            ),
            'MOD_04': SensorimotorPathway(
                module_id='MOD_04', role='persistent_modulated_pathway', lesion_drop_frac=0.663, r_max_hz=250.6,
                tau_rise_ms=4.19, tau_fall_ms=12.8,
                exc_drivers=[('MOD_04', 131.62), ('MOD_14', 17.83), ('MOD_06', 57.3), ('MOD_09', 17.33), ('MOD_10', 16.37), ('MOD_01', 19.26), ('MOD_05', 22.65), ('MOD_11', 11.45)],
                latch_drivers=[('REC_02', 20.18), ('REC_19', 42.0)],
                synergies=[],
                vetoes=[('MOD_07', 0.512), ('MOD_14', 0.422), ('MOD_12', 0.217)],
                shared_bottlenecks=[('MOD_06', 0.181), ('MOD_09', 0.128), ('MOD_12', 0.115), ('MOD_13', 0.119), ('MOD_14', 0.119)],
            ),
            'MOD_05': SensorimotorPathway(
                module_id='MOD_05', role='persistent_modulated_pathway', lesion_drop_frac=0.723, r_max_hz=97.4,
                tau_rise_ms=5.79, tau_fall_ms=2.65,
                exc_drivers=[('MOD_05', 57.56), ('MOD_04', 52.52), ('MOD_10', 26.52), ('MOD_06', 23.51), ('MOD_09', 29.23), ('MOD_14', 9.69), ('MOD_01', 15.22), ('MOD_12', 7.11), ('MOD_07', 9.1)],
                latch_drivers=[('REC_19', 8.81), ('REC_02', 4.45)],
                synergies=[],
                vetoes=[('MOD_09', 0.711), ('MOD_07', 0.414), ('MOD_12', 0.615), ('MOD_14', 0.636)],
                shared_bottlenecks=[],
            ),
            'MOD_06': SensorimotorPathway(
                module_id='MOD_06', role='persistent_modulated_pathway', lesion_drop_frac=0.798, r_max_hz=205.6,
                tau_rise_ms=6.84, tau_fall_ms=41.76,
                exc_drivers=[('MOD_06', 117.01), ('MOD_04', 72.44), ('MOD_09', 55.13), ('MOD_14', 16.57), ('MOD_10', 15.65), ('MOD_01', 26.61)],
                latch_drivers=[('REC_02', 20.1), ('REC_19', 38.2)],
                synergies=[],
                vetoes=[('MOD_13', 0.542), ('MOD_14', 0.618), ('MOD_12', 0.372)],
                shared_bottlenecks=[('MOD_02', 0.17), ('MOD_04', 0.218)],
            ),
            'MOD_07': SensorimotorPathway(
                module_id='MOD_07', role='persistent_modulated_pathway', lesion_drop_frac=0.557, r_max_hz=160.6,
                tau_rise_ms=8.11, tau_fall_ms=75.31,
                exc_drivers=[('MOD_07', 69.0), ('MOD_00', 53.28), ('MOD_04', 60.03), ('MOD_09', 17.48), ('MOD_11', 30.47), ('MOD_06', 50.6), ('MOD_10', 8.31)],
                latch_drivers=[('REC_02', 22.79), ('REC_13', 2.01)],
                synergies=[],
                vetoes=[('MOD_09', 0.797), ('MOD_14', 0.204), ('MOD_12', 0.224), ('MOD_04', 1.019), ('MOD_06', 0.778)],
                shared_bottlenecks=[('MOD_00', 0.238), ('MOD_02', 0.085)],
            ),
            'MOD_08': SensorimotorPathway(
                module_id='MOD_08', role='direct_feedforward', lesion_drop_frac=0.0, r_max_hz=179.5,
                tau_rise_ms=3.5, tau_fall_ms=2.0,
                exc_drivers=[('MOD_08', 152.14)],
                latch_drivers=[],
                synergies=[],
                vetoes=[('MOD_11', 1.322), ('MOD_15', 0.359), ('MOD_13', 0.237)],
                shared_bottlenecks=[],
            ),
            'MOD_09': SensorimotorPathway(
                module_id='MOD_09', role='persistent_modulated_pathway', lesion_drop_frac=0.805, r_max_hz=196.0,
                tau_rise_ms=5.41, tau_fall_ms=120.0,
                exc_drivers=[('MOD_09', 70.26), ('MOD_04', 75.67), ('MOD_06', 43.6)],
                latch_drivers=[('REC_02', 32.49), ('REC_13', 3.59)],
                synergies=[],
                vetoes=[('MOD_13', 0.344), ('MOD_14', 0.27), ('MOD_12', 0.261)],
                shared_bottlenecks=[('MOD_04', 0.311), ('MOD_06', 0.225), ('MOD_12', 0.333), ('MOD_13', 0.301), ('MOD_14', 0.311)],
            ),
            'MOD_10': SensorimotorPathway(
                module_id='MOD_10', role='persistent_modulated_pathway', lesion_drop_frac=0.997, r_max_hz=183.2,
                tau_rise_ms=11.18, tau_fall_ms=29.64,
                exc_drivers=[('MOD_10', 167.4), ('MOD_04', 11.36), ('MOD_01', 7.71), ('MOD_07', 11.4), ('MOD_09', 22.82), ('MOD_05', 10.22), ('MOD_14', 11.63)],
                latch_drivers=[('REC_19', 4.24), ('REC_00', 7.98)],
                synergies=[],
                vetoes=[('MOD_09', 0.791), ('MOD_12', 0.342), ('MOD_14', 0.556), ('MOD_06', 0.095), ('MOD_04', 0.233)],
                shared_bottlenecks=[],
            ),
            'MOD_11': SensorimotorPathway(
                module_id='MOD_11', role='persistent_modulated_pathway', lesion_drop_frac=0.891, r_max_hz=152.0,
                tau_rise_ms=7.03, tau_fall_ms=2.0,
                exc_drivers=[('MOD_11', 109.35), ('MOD_13', 4.52), ('MOD_00', 21.97), ('MOD_07', 31.44), ('MOD_04', 22.66), ('MOD_09', 4.68), ('MOD_10', 4.62)],
                latch_drivers=[('REC_02', 8.01)],
                synergies=[],
                vetoes=[('MOD_04', 0.819), ('MOD_07', 0.726), ('MOD_09', 0.316)],
                shared_bottlenecks=[('MOD_00', 0.178)],
            ),
            'MOD_12': SensorimotorPathway(
                module_id='MOD_12', role='persistent_modulated_pathway', lesion_drop_frac=0.891, r_max_hz=240.3,
                tau_rise_ms=7.73, tau_fall_ms=120.0,
                exc_drivers=[('MOD_09', 50.75), ('MOD_04', 153.02), ('MOD_06', 94.76), ('MOD_10', 24.43), ('MOD_01', 26.37)],
                latch_drivers=[('REC_02', 47.9)],
                synergies=[],
                vetoes=[('MOD_13', 0.108)],
                shared_bottlenecks=[('MOD_01', 0.153), ('MOD_04', 0.662), ('MOD_06', 0.356), ('MOD_09', 0.789), ('MOD_13', 0.713), ('MOD_14', 0.815)],
            ),
            'MOD_13': SensorimotorPathway(
                module_id='MOD_13', role='persistent_modulated_pathway', lesion_drop_frac=0.911, r_max_hz=213.9,
                tau_rise_ms=5.29, tau_fall_ms=120.0,
                exc_drivers=[('MOD_09', 21.28), ('MOD_04', 76.99), ('MOD_06', 55.14), ('MOD_11', 28.64), ('MOD_07', 23.12), ('MOD_10', 21.27)],
                latch_drivers=[('REC_02', 41.95)],
                synergies=[],
                vetoes=[('MOD_14', 0.123), ('MOD_12', 0.116)],
                shared_bottlenecks=[('MOD_01', 0.156), ('MOD_04', 0.703), ('MOD_06', 0.364), ('MOD_09', 0.729), ('MOD_12', 0.729), ('MOD_14', 0.807)],
            ),
            'MOD_14': SensorimotorPathway(
                module_id='MOD_14', role='persistent_modulated_pathway', lesion_drop_frac=0.913, r_max_hz=210.3,
                tau_rise_ms=7.32, tau_fall_ms=120.0,
                exc_drivers=[('MOD_09', 21.47), ('MOD_04', 82.74), ('MOD_06', 57.96), ('MOD_11', 26.11), ('MOD_07', 21.08), ('MOD_10', 19.2)],
                latch_drivers=[('REC_02', 41.26)],
                synergies=[],
                vetoes=[('MOD_12', 0.099)],
                shared_bottlenecks=[('MOD_01', 0.157), ('MOD_04', 0.704), ('MOD_06', 0.339), ('MOD_09', 0.756), ('MOD_12', 0.835), ('MOD_13', 0.809)],
            ),
            'MOD_15': SensorimotorPathway(
                module_id='MOD_15', role='direct_feedforward', lesion_drop_frac=0.122, r_max_hz=113.2,
                tau_rise_ms=4.93, tau_fall_ms=2.0,
                exc_drivers=[('MOD_15', 87.93)],
                latch_drivers=[],
                synergies=[],
                vetoes=[('MOD_03', 1.186), ('MOD_12', 0.716), ('MOD_00', 0.4)],
                shared_bottlenecks=[],
            ),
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
        out = [f"BlindSemanticBrain ({len(self.pathways)} pathways, {len(self.latches)} latches, {len(self.rings)} rings, {len(self.normalizers)} normalizers)"]
        for lid, l in self.latches.items():
            out.append(f"  [Latch] {lid}: hyst={l.hysteresis_hz:.0f}Hz, exc={l.exc_drivers}, reset={l.reset_drivers}")
        for rid, rg in self.rings.items():
            out.append(f"  [Ring ] {rid}: n={rg.n_nodes}, circ_r={rg.circular_tracking_r:.3f}, readout=max(0, amp*({rg.readout_amp_hz:.1f}*cos(phi-{rg.preferred_phi:.2f})+{rg.readout_offset_hz:.1f}))Hz")
        for nid, nm in self.normalizers.items():
            out.append(f"  [Norm ] {nid} ({nm.role}): {nm.n_inh}->{nm.n_partners}n, KO={nm.ko_gain_explosion:.2f}x")
        for mid, pw in self.pathways.items():
            out.append(f"  [Path ] {mid} ({pw.role}, drop={pw.lesion_drop_frac*100:.0f}%): exc={pw.exc_drivers}, veto={pw.vetoes}, syn={pw.synergies}, latch={pw.latch_drivers}")
        return "\n".join(out)


if __name__ == "__main__":
    b = BlindSemanticBrain()
    print(b.describe())
    tr = b.run(200, 20, lambda t: {"MOD_06": 160.0} if t >= 20 else {})
    print("Self-test MOD_06 final Hz:", round(tr[-1][MODULE_IDS.index("MOD_06")], 2))
