#!/usr/bin/env python3
"""Composable Bilateral Functional Fly Brain (`FunctionalFlyBrain`).

A pure-Python, zero-connectome-matrix, 6-module bilateral functional decompilation of the
139,255-neuron FlyWire-783 Drosophila connectome, assembled directly from our causally verified
discoveries:
  1. SEZ Feeding & Bitter Veto         (CB0553, DNge031, CB0493/0393/0062 -> proboscis_MN)
  2. Bilateral Looming Escape          (LC4/LPLC2 -> DNp02/04/11 + PVLP010/130)
  3. Bilateral Odour Chemotaxis        (ORN -> ALPN -> SMP177 -> CRE011 -> LAL081/131b -> DNa01/02)
  4. Central Complex Compass Steering  (EPG + FC2 -> Delta7 -> PFL2/3 -> contralateral DNa01/02)
  5. Bilateral Antennal Grooming       (JO-C/E -> CB0478 / CB1231 / CB0443 -> DNb06/DNg35/84/29)
  6. Discovered Action Arbitration     (Looming apex veto via CB0677/CB0527/DNg74 -> -99.3% steering;
                                        MDN reversal veto -> -95% CX / -48% odour;
                                        Odour/Sugar suppression of Grooming -> -31% / -23%;
                                        Sugar synergy with steering; Bitter veto of Feeding)

Calibrates its ~32 explicit biophysical parameters ONLY on single-drive & static pairwise step
responses of the 139,255-neuron `object`, then evaluates ZERO-SHOT on held-out dynamic
multi-modal waveforms (and later in a 5-second closed-loop 2D embodied arena).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from decompilers.functional.common import ShiuNetwork, PHYSIOLOGY_FAMILY
from decompilers.functional.common import load_full_ode, PORT_NAMES
from decompilers.functional.causal_backbone import build_4_canonical_circuits
from decompilers.functional.cx_and_arbitration import infer_connectome_cx_phases

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "functional"
OUT_DIR.mkdir(parents=True, exist_ok=True)

READOUT_NAMES = [
    "proboscis_MN",
    "DN_escape_L",
    "DN_escape_R",
    "DNa01_02_L",
    "DNa01_02_R",
    "DN_groom_L",
    "DN_groom_R",
    "MDN_back",
    "PFL2_brake",
]


def hill(x: float, k: float, n: float = 1.0) -> float:
    x = max(0.0, float(x))
    if x <= 1e-9:
        return 0.0
    if n == 1.0:
        return x / (k + x)
    xn = x ** n
    return xn / (k ** n + xn)


def soft_relu(x: float, theta: float, s: float = 4.0) -> float:
    if x <= 1e-6:
        return 0.0
    z = np.clip((x - theta) / s, -20.0, 20.0)
    z0 = np.clip(-theta / s, -20.0, 20.0)
    return float(max(0.0, s * (np.log1p(np.exp(z)) - np.log1p(np.exp(z0)))))


class FunctionalFlyBrain:
    """14-state, 6-module bilateral functional model of the FlyWire-783 connectome.

    Every state variable corresponds to an explicitly named, causally verified FlyWire-783
    behavioural circuit. Exact 0.0 Hz resting state when all sensory inputs are 0.
    """

    DEFAULT_PARAMS: Dict[str, float] = {
        # 1. SEZ Feeding & Bitter Veto -> proboscis_MN
        "sez_max": 120.0, "sez_k": 55.0, "sez_th": 18.0, "sez_bit_veto": 0.45,
        "sez_loom_veto": 0.05, "sez_odour_veto": 0.04, "sez_tau": 22.0,
        # 2. Bilateral Looming Escape -> DN_escape_L / R
        "esc_max": 360.0, "esc_k": 65.0, "esc_th": 12.0, "esc_contra": 0.08, "esc_tau": 12.0,
        # 3. Bilateral Odour Chemotaxis -> DNa01_02_L / R (bilateral drive + ipsi/contra asymmetry)
        "od_ipsi_L": 62.0, "od_contra_L": 52.0, "od_ipsi_R": 58.0, "od_contra_R": 54.0,
        "od_k": 55.0, "od_th": 10.0, "od_tau": 22.0,
        # 4. Central Complex Compass Steering -> PFL3 -> contralateral DNa01_02 + PFL2 brake
        "cx_base_L": 22.0, "cx_base_R": 16.0, "cx_amp_L": 16.0, "cx_amp_R": 14.0, "cx_phi": 0.0,
        "cx_th_amp_L": 8.0, "cx_th_phi_L": 1.4, "cx_th_amp_R": 8.0, "cx_th_phi_R": -1.4,
        "cx_gl_amp_L": 6.0, "cx_gl_phi_L": 0.0, "cx_gl_amp_R": 6.0, "cx_gl_phi_R": 0.0,
        "pfl2_base": 5.5, "pfl2_amp": 4.0, "pfl2_phi": 1.65, "cx_tau": 20.0,
        # 5. Bilateral Antennal Grooming -> DN_groom_L / R
        "grm_max_L": 105.0, "grm_max_R": 120.0, "grm_k": 55.0, "grm_th": 12.0,
        "grm_contra": 0.05, "grm_from_od_L": 0.16, "grm_from_od_R": 0.56,
        "grm_from_sug": 0.05, "grm_from_cx": 0.28, "grm_tau": 18.0,
        # 6. MDN Backward Walking -> MDN_back
        "mdn_max": 225.0, "mdn_k": 55.0, "mdn_tau": 15.0,
        # 7. Discovered Cross-Modal Arbitration Rules (from FlyWire-783 pairwise conflict matrix!)
        "arb_loom_veto_ipsi": 0.99,  # CB0677/CB0527/DNg74 GABA/Glut veto: -99.3% ipsilateral DNa steering!
        "arb_loom_turn_contra": 62.0,# Looming contralateral escape-turn excitation (+53 Hz on opposite DNa!)
        "arb_mdn_on_odour": 0.50,    # MDN reversal suppresses odour steering (-48.3%)
        "arb_mdn_on_cx": 0.95,       # MDN reversal suppresses CX steering (-95.4%)
        "arb_odour_on_grm": 0.34,    # Appetitive odour suppresses grooming (-31.5%)
        "arb_sugar_on_grm": 0.25,    # Sugar feeding suppresses grooming (-23.4%)
        "arb_loom_on_grm": 0.15,     # Looming suppresses grooming (-14.6%)
        "arb_odour_on_mdn": 0.22,    # Appetitive odour counters MDN (-21.3%)
        "arb_sugar_to_steer": 12.0,  # Sugar arousal boosts DNa01/02 steering (+11 Hz)
        "arb_steer_sat": 78.0,       # Shared DNa01/02 biophysical saturation ceiling (Hz)
    }

    def __init__(self, params: Dict[str, float] | None = None):
        self.p = dict(self.DEFAULT_PARAMS)
        if params:
            self.p.update(params)
        self.reset()

    def reset(self) -> None:
        # Filtered sensory drives (smooth synaptic integration)
        self.s_sug = 0.0
        self.s_bit = 0.0
        self.s_lmL = 0.0
        self.s_lmR = 0.0
        self.s_odL = 0.0
        self.s_odR = 0.0
        self.s_grL = 0.0
        self.s_grR = 0.0
        self.s_mdn = 0.0
        # Output command firing-rate states (Hz)
        self.rates: Dict[str, float] = {k: 0.0 for k in READOUT_NAMES}

    def step(self, inp: Dict[str, float], dt_ms: float = 10.0) -> Dict[str, float]:
        """Advance all 6 bilateral functional modules by `dt_ms` (ms); return 9 command rates (Hz)."""
        p = self.p
        a_fast = 1.0 - float(np.exp(-dt_ms / 10.0))

        # 0. Sensory arrival filtering (exact 0 at rest)
        self.s_sug += a_fast * (max(0.0, float(inp.get("sugar", 0.0))) - self.s_sug)
        self.s_bit += a_fast * (max(0.0, float(inp.get("bitter", 0.0))) - self.s_bit)
        self.s_lmL += a_fast * (max(0.0, float(inp.get("loom_L", 0.0))) - self.s_lmL)
        self.s_lmR += a_fast * (max(0.0, float(inp.get("loom_R", 0.0))) - self.s_lmR)
        self.s_odL += a_fast * (max(0.0, float(inp.get("odour_L", 0.0))) - self.s_odL)
        self.s_odR += a_fast * (max(0.0, float(inp.get("odour_R", 0.0))) - self.s_odR)
        self.s_grL += a_fast * (max(0.0, float(inp.get("groom_L", 0.0))) - self.s_grL)
        self.s_grR += a_fast * (max(0.0, float(inp.get("groom_R", 0.0))) - self.s_grR)
        self.s_mdn += a_fast * (max(0.0, float(inp.get("mdn_back", 0.0))) - self.s_mdn)

        cx_drive = float(np.clip(inp.get("cx_drive", 0.0), 0.0, 1.5))
        cx_th = float(inp.get("cx_heading", 0.0))
        cx_gl = float(inp.get("cx_goal", 0.0))
        err = cx_th - cx_gl

        # Normalized ethological drive intensities in [0, 1]
        d_sug = hill(soft_relu(self.s_sug, p["sez_th"]), p["sez_k"])
        d_bit = hill(self.s_bit, 70.0)
        d_lmL = hill(soft_relu(self.s_lmL, p["esc_th"]), p["esc_k"])
        d_lmR = hill(soft_relu(self.s_lmR, p["esc_th"]), p["esc_k"])
        d_loom = max(d_lmL, d_lmR)
        d_odL = hill(soft_relu(self.s_odL, p["od_th"]), p["od_k"])
        d_odR = hill(soft_relu(self.s_odR, p["od_th"]), p["od_k"])
        d_od = max(d_odL, d_odR)
        d_grL = hill(soft_relu(self.s_grL, p["grm_th"]), p["grm_k"])
        d_grR = hill(soft_relu(self.s_grR, p["grm_th"]), p["grm_k"])
        d_mdn = hill(self.s_mdn, p["mdn_k"])

        # --- Module 1: SEZ Feeding & Bitter Veto ---
        veto_feed = (1.0 - p["sez_bit_veto"] * d_bit) * (1.0 - p["sez_loom_veto"] * d_loom) * (1.0 - p["sez_odour_veto"] * d_od)
        tgt_prob = p["sez_max"] * d_sug * max(0.0, veto_feed)

        # --- Module 2: Bilateral Looming Escape (Apex Priority — unvetoed!) ---
        tgt_escL = p["esc_max"] * max(0.0, d_lmL + p["esc_contra"] * d_lmR)
        tgt_escR = p["esc_max"] * max(0.0, d_lmR + p["esc_contra"] * d_lmL)

        # --- Module 3: Bilateral Odour Chemotaxis ---
        od_raw_L = p["od_ipsi_L"] * d_odL + p["od_contra_L"] * d_odR
        od_raw_R = p["od_ipsi_R"] * d_odR + p["od_contra_R"] * d_odL
        # MDN reversal suppresses odour steering (-48.3%)
        od_gate = max(0.0, 1.0 - p["arb_mdn_on_odour"] * d_mdn)

        # --- Module 4: Central Complex Compass-to-Steering (EPG + FC2 -> PFL3 -> contralateral DNa01/02) ---
        if cx_drive > 1e-4:
            s_err = float(np.sin(err + p["cx_phi"]))
            cx_raw_L = cx_drive * max(0.0, p["cx_base_L"] + p["cx_amp_L"] * s_err
                                      + p["cx_th_amp_L"] * float(np.sin(cx_th + p["cx_th_phi_L"]))
                                      + p["cx_gl_amp_L"] * float(np.sin(cx_gl + p["cx_gl_phi_L"])))
            cx_raw_R = cx_drive * max(0.0, p["cx_base_R"] - p["cx_amp_R"] * s_err
                                      + p["cx_th_amp_R"] * float(np.sin(cx_th + p["cx_th_phi_R"]))
                                      + p["cx_gl_amp_R"] * float(np.sin(cx_gl + p["cx_gl_phi_R"])))
            tgt_pfl2 = cx_drive * max(0.0, p["pfl2_base"] + p["pfl2_amp"] * float(np.sin(err + p["pfl2_phi"])))
        else:
            cx_raw_L = 0.0
            cx_raw_R = 0.0
            tgt_pfl2 = 0.0
        # MDN reversal suppresses CX steering (-95.4%)
        cx_gate = max(0.0, 1.0 - p["arb_mdn_on_cx"] * d_mdn)

        # --- Module 6 (Arbitration on Shared DNa01/02 Steering Bottleneck) ---
        # Discovered FlyWire-783 bilateral looming reflex:
        #   - Ipsilateral looming VETOES ipsilateral DNa01/02 (-99.3% via CB0677/CB0527/DNg74 GABA/Glut)
        #   - Contralateral looming EXCITES contralateral DNa01/02 (+53 Hz escape turn AWAY from predator!)
        loom_veto_L = max(0.0, 1.0 - p["arb_loom_veto_ipsi"] * (d_lmL ** 0.7))
        loom_veto_R = max(0.0, 1.0 - p["arb_loom_veto_ipsi"] * (d_lmR ** 0.7))
        loom_turn_L = p["arb_loom_turn_contra"] * d_lmR * loom_veto_L
        loom_turn_R = p["arb_loom_turn_contra"] * d_lmL * loom_veto_R
        sug_boost = p["arb_sugar_to_steer"] * d_sug
        raw_dna_L = (od_raw_L * od_gate + cx_raw_L * cx_gate + sug_boost) * loom_veto_L + loom_turn_L
        raw_dna_R = (od_raw_R * od_gate + cx_raw_R * cx_gate + 0.4 * sug_boost) * loom_veto_R + loom_turn_R
        # Smooth biophysical tanh saturation (linear 1:1 below 40 Hz, soft ceiling at arb_steer_sat!)
        sat = max(p["arb_steer_sat"], 25.0)
        tgt_dnaL = sat * float(np.tanh(raw_dna_L / sat)) if raw_dna_L > 0 else 0.0
        tgt_dnaR = sat * float(np.tanh(raw_dna_R / sat)) if raw_dna_R > 0 else 0.0

        # --- Module 5: Bilateral Antennal Grooming (suppressed by Odour, Sugar, Looming) ---
        grm_veto = max(0.0, (1.0 - p["arb_odour_on_grm"] * d_od) * (1.0 - p["arb_sugar_on_grm"] * d_sug) * (1.0 - p["arb_loom_on_grm"] * d_loom))
        grm_base_L = p["grm_max_L"] * (d_grL + p["grm_contra"] * d_grR) * grm_veto
        grm_base_R = p["grm_max_R"] * (d_grR + p["grm_contra"] * d_grL) * grm_veto
        # Locomotor arousal bleed-through into grooming DNs (measured in FlyWire-783: odour -> grm_R~56 Hz, CX -> ~29 Hz)
        grm_xtalk_L = p["grm_max_L"] * (p["grm_from_od_L"] * d_od + p["grm_from_sug"] * d_sug + p["grm_from_cx"] * cx_drive) * max(0.0, 1.0 - 0.85 * d_grL)
        grm_xtalk_R = p["grm_max_R"] * (p["grm_from_od_R"] * d_od + p["grm_from_sug"] * d_sug + p["grm_from_cx"] * cx_drive) * max(0.0, 1.0 - 0.85 * d_grR)
        tgt_grmL = grm_base_L + grm_xtalk_L * max(0.0, 1.0 - 0.8 * d_loom)
        tgt_grmR = grm_base_R + grm_xtalk_R * max(0.0, 1.0 - 0.8 * d_loom)

        # --- Module 6b: MDN Backward Walking (partially countered by appetitive odour: -21.3%) ---
        tgt_mdn = p["mdn_max"] * d_mdn * max(0.0, 1.0 - p["arb_odour_on_mdn"] * d_od)

        # Integrate command states with circuit-specific time constants
        def integ(cur: float, tgt: float, tau: float) -> float:
            a = 1.0 - float(np.exp(-dt_ms / max(tau, 2.0)))
            return cur + a * (tgt - cur)

        self.rates["proboscis_MN"] = integ(self.rates["proboscis_MN"], tgt_prob, p["sez_tau"])
        self.rates["DN_escape_L"]  = integ(self.rates["DN_escape_L"],  tgt_escL, p["esc_tau"])
        self.rates["DN_escape_R"]  = integ(self.rates["DN_escape_R"],  tgt_escR, p["esc_tau"])
        self.rates["DNa01_02_L"]   = integ(self.rates["DNa01_02_L"],   tgt_dnaL, p["od_tau"])
        self.rates["DNa01_02_R"]   = integ(self.rates["DNa01_02_R"],   tgt_dnaR, p["od_tau"])
        self.rates["DN_groom_L"]   = integ(self.rates["DN_groom_L"],   tgt_grmL, p["grm_tau"])
        self.rates["DN_groom_R"]   = integ(self.rates["DN_groom_R"],   tgt_grmR, p["grm_tau"])
        self.rates["MDN_back"]     = integ(self.rates["MDN_back"],     tgt_mdn,  p["mdn_tau"])
        self.rates["PFL2_brake"]   = integ(self.rates["PFL2_brake"],   tgt_pfl2, p["cx_tau"])
        return dict(self.rates)


class FullConnectomeInterface:
    """Wraps the 139,255-neuron `object` (`FullGraphODE`) with the EXACT SAME 12-channel
    sensory interface & 9-channel command readout as `FunctionalFlyBrain` for apples-to-apples
    head-to-head comparison (both open-loop waveforms AND 5-second closed-loop 2D arena!)."""

    def __init__(self):
        self.brain = load_full_ode(backend="cpp")
        net, self.meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
        W_csr = net.W_csc.tocsr()
        circuits = build_4_canonical_circuits(self.meta)
        pt, sd = self.meta["primary_type"], self.meta["side"]

        self.epg = np.flatnonzero(np.array([str(x).startswith("EPG") for x in pt])).astype(np.int32)
        self.fc2 = np.flatnonzero(np.array([str(x).startswith("FC2") for x in pt])).astype(np.int32)
        d7 = np.flatnonzero(pt == "Delta7").astype(np.int32)
        pfl2 = np.flatnonzero(pt == "PFL2").astype(np.int32)
        pfl3_L = np.flatnonzero((pt == "PFL3") & (sd == "left")).astype(np.int32)
        pfl3_R = np.flatnonzero((pt == "PFL3") & (sd == "right")).astype(np.int32)
        ph = infer_connectome_cx_phases(W_csr, self.epg, d7, self.fc2, pfl2, pfl3_L, pfl3_R)
        self.epg_ang = ph["epg_ang"]
        self.fc2_ang = ph["fc2_ang"]
        self._epg_norm = float(np.mean([np.exp(3.5 * (np.cos(self.epg_ang - a) - 1.0)).sum() for a in np.linspace(0, 2*np.pi, 16, endpoint=False)]))
        self._fc2_norm = float(np.mean([np.exp(2.8 * (np.cos(self.fc2_ang - a) - 1.0)).sum() for a in np.linspace(0, 2*np.pi, 16, endpoint=False)]))

        self.in_groups = {
            "sugar":    circuits["sez_feeding_veto"]["inputs"]["sugar"],
            "bitter":   circuits["sez_feeding_veto"]["inputs"]["bitter"],
            "loom_L":   circuits["bilateral_looming_escape"]["inputs"]["loom_L"],
            "loom_R":   circuits["bilateral_looming_escape"]["inputs"]["loom_R"],
            "odour_L":  circuits["bilateral_odour_steering"]["inputs"]["odour_L"],
            "odour_R":  circuits["bilateral_odour_steering"]["inputs"]["odour_R"],
            "groom_L":  circuits["antennal_grooming"]["inputs"]["groom_L"],
            "groom_R":  circuits["antennal_grooming"]["inputs"]["groom_R"],
            "mdn_back": np.flatnonzero(pt == "MDN").astype(np.int32),
        }
        self.ro_groups = {
            "proboscis_MN": circuits["sez_feeding_veto"]["targets"]["proboscis_MN"],
            "DN_escape_L":  circuits["bilateral_looming_escape"]["targets"]["DN_escape_L"],
            "DN_escape_R":  circuits["bilateral_looming_escape"]["targets"]["DN_escape_R"],
            "DNa01_02_L":   circuits["bilateral_odour_steering"]["targets"]["DNa01_02_L"],
            "DNa01_02_R":   circuits["bilateral_odour_steering"]["targets"]["DNa01_02_R"],
            "DN_groom_L":   circuits["antennal_grooming"]["targets"]["DN_groom_L"],
            "DN_groom_R":   circuits["antennal_grooming"]["targets"]["DN_groom_R"],
            "MDN_back":     np.flatnonzero(pt == "MDN").astype(np.int32),
            "PFL2_brake":   pfl2,
        }
        self._rec_idx = np.ascontiguousarray(np.unique(np.concatenate(list(self.ro_groups.values()))), dtype=np.int32)
        rmap = {int(g): i for i, g in enumerate(self._rec_idx)}
        self._ro_pos = {k: np.array([rmap[int(j)] for j in arr], dtype=np.int32) for k, arr in self.ro_groups.items()}
        self._rbuf = np.zeros(len(self._rec_idx), dtype=np.float32)
        self._zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.brain.v5.mod_gain[:] = 1.0
        self.brain.v5.sync_mod_gain()
        self.brain.v5.reset()

    def step(self, inp: Dict[str, float], dt_ms: float = 10.0) -> Dict[str, float]:
        """Step ALL 139,255 FlyWire-783 neurons for `int(dt_ms)` 1-ms ticks; return mean 9 command rates (Hz)."""
        idx_l, hz_l = [], []
        for k, arr in self.in_groups.items():
            v = float(inp.get(k, 0.0))
            if v > 1e-3 and len(arr) > 0:
                idx_l.append(arr)
                hz_l.append(np.full(len(arr), v, dtype=np.float32))
        cx_drive = float(inp.get("cx_drive", 0.0))
        if cx_drive > 1e-3:
            th = float(inp.get("cx_heading", 0.0))
            gl = float(inp.get("cx_goal", 0.0))
            be = np.exp(3.5 * (np.cos(self.epg_ang - th) - 1.0)).astype(np.float32)
            be *= self._epg_norm / max(float(be.sum()), 1e-6)
            bf = np.exp(2.8 * (np.cos(self.fc2_ang - gl) - 1.0)).astype(np.float32)
            bf *= self._fc2_norm / max(float(bf.sum()), 1e-6)
            idx_l.extend([self.epg, self.fc2])
            hz_l.extend([
                np.clip(220.0 * cx_drive * be, 0.0, 320.0).astype(np.float32),
                np.clip(240.0 * cx_drive * bf, 0.0, 320.0).astype(np.float32),
            ])
        if idx_l:
            all_i = np.concatenate(idx_l)
            all_h = np.concatenate(hz_l)
            u_idx, inv = np.unique(all_i, return_inverse=True)
            u_hz = np.zeros(len(u_idx), dtype=np.float32)
            np.maximum.at(u_hz, inv, all_h)
            ext_idx = np.ascontiguousarray(u_idx, dtype=np.int32)
            ext_hz = np.ascontiguousarray(u_hz, dtype=np.float32)
        else:
            ext_idx, ext_hz = None, None

        n_steps = max(1, int(round(dt_ms)))
        v5 = self.brain.v5
        rsum = np.zeros(len(self._rec_idx), dtype=np.float64)
        for _ in range(n_steps):
            v5.step_raw(self._zero_s, ext_idx=ext_idx, ext_hz=ext_hz)
            v5._lib.fp_get_rates(v5._h, len(self._rec_idx), self._rec_idx.ctypes.data_as(v5._pi32), self._rbuf.ctypes.data_as(v5._pf32))
            rsum += self._rbuf
        hz_arr = (rsum / float(n_steps)) * 1000.0
        return {k: float(hz_arr[pos].mean()) for k, pos in self._ro_pos.items()}


def rollout(model, stim_seq: List[Dict[str, float]], dt_ms: float = 10.0) -> np.ndarray:
    """Roll out a brain model over a sequence of sensory dicts; return [T, 9] array in READOUT_NAMES order."""
    model.reset()
    out = np.zeros((len(stim_seq), len(READOUT_NAMES)), dtype=np.float32)
    for t, inp in enumerate(stim_seq):
        r = model.step(inp, dt_ms=dt_ms)
        for j, k in enumerate(READOUT_NAMES):
            out[t, j] = r[k]
    return out


def build_calibration_suite() -> Dict[str, List[Dict[str, float]]]:
    """Simple static step conditions (200 ms = 20 x 10ms steps) for calibrating the 6 functional modules."""
    def step_cond(d: Dict[str, float], T: int = 20) -> List[Dict[str, float]]:
        return [({} if t < 2 else dict(d)) for t in range(T)]

    suite = {
        "sugar_120": step_cond({"sugar": 120.0}),
        "sugar_220": step_cond({"sugar": 220.0}),
        "sugar_bitter_120_220": step_cond({"sugar": 120.0, "bitter": 220.0}),
        "sugar_bitter_200_200": step_cond({"sugar": 200.0, "bitter": 200.0}),
        "loom_L_120": step_cond({"loom_L": 120.0}),
        "loom_L_220": step_cond({"loom_L": 220.0}),
        "loom_R_200": step_cond({"loom_R": 200.0}),
        "loom_both_180": step_cond({"loom_L": 180.0, "loom_R": 180.0}),
        "odour_L_120": step_cond({"odour_L": 120.0}),
        "odour_L_220": step_cond({"odour_L": 220.0}),
        "odour_R_200": step_cond({"odour_R": 200.0}),
        "odour_both_180": step_cond({"odour_L": 180.0, "odour_R": 180.0}),
        "groom_L_140": step_cond({"groom_L": 140.0}),
        "groom_L_220": step_cond({"groom_L": 220.0}),
        "groom_R_200": step_cond({"groom_R": 200.0}),
        "mdn_180": step_cond({"mdn_back": 180.0}),
        # Central Complex 8 (heading, goal) combinations
        "cx_g0_th0":     step_cond({"cx_drive": 1.0, "cx_heading": 0.0,  "cx_goal": 0.0}),
        "cx_g0_th90":    step_cond({"cx_drive": 1.0, "cx_heading": 1.57, "cx_goal": 0.0}),
        "cx_g0_th180":   step_cond({"cx_drive": 1.0, "cx_heading": 3.14, "cx_goal": 0.0}),
        "cx_g0_th270":   step_cond({"cx_drive": 1.0, "cx_heading": 4.71, "cx_goal": 0.0}),
        "cx_g180_th0":   step_cond({"cx_drive": 1.0, "cx_heading": 0.0,  "cx_goal": 3.14}),
        "cx_g180_th90":  step_cond({"cx_drive": 1.0, "cx_heading": 1.57, "cx_goal": 3.14}),
        "cx_g180_th180": step_cond({"cx_drive": 1.0, "cx_heading": 3.14, "cx_goal": 3.14}),
        "cx_g180_th270": step_cond({"cx_drive": 1.0, "cx_heading": 4.71, "cx_goal": 3.14}),
        # Key pairwise conflict steps
        "conflict_loom_odour":  step_cond({"loom_L": 200.0, "odour_L": 200.0}),
        "conflict_mdn_odour":   step_cond({"mdn_back": 200.0, "odour_L": 200.0}),
        "conflict_mdn_cx":      step_cond({"mdn_back": 200.0, "cx_drive": 1.0, "cx_heading": 1.57, "cx_goal": 0.0}),
        "conflict_odour_groom": step_cond({"odour_L": 200.0, "groom_L": 200.0}),
        "conflict_sugar_groom": step_cond({"sugar": 200.0, "groom_L": 200.0}),
        "conflict_sugar_odour": step_cond({"sugar": 200.0, "odour_L": 200.0}),
        "conflict_loom_groom":  step_cond({"loom_L": 200.0, "groom_L": 200.0}),
        "conflict_odour_cx":    step_cond({"odour_L": 180.0, "cx_drive": 1.0, "cx_heading": 1.57, "cx_goal": 0.0}),
    }
    return suite


def build_heldout_multimodal_tests() -> Dict[str, List[Dict[str, float]]]:
    """6 UNSEEN complex dynamic multi-modal 500-ms trajectories (50 x 10ms steps) NEVER seen in calibration!"""
    T = 50
    t = np.linspace(0.0, 1.0, T)

    # 1. Foraging + Predator Ambush: Odour L/R tracking interrupted mid-run by Looming R!
    s1 = []
    for i, u in enumerate(t):
        d = {
            "odour_L": float(200.0 * (0.5 + 0.5 * np.sin(2*np.pi*u))) if 0.08 <= u < 0.92 else 0.0,
            "odour_R": float(180.0 * (0.5 - 0.5 * np.sin(2*np.pi*u))) if 0.08 <= u < 0.92 else 0.0,
            "loom_R": 230.0 if 0.42 <= u < 0.64 else 0.0,
        }
        s1.append(d)

    # 2. Toxic Food + Grooming Interruption: Sugar ramp -> Bitter poison pulse + Grooming L
    s2 = []
    for i, u in enumerate(t):
        s2.append({
            "sugar": float(220.0 * np.clip((u - 0.06) / 0.25, 0.0, 1.0)) if u < 0.88 else 0.0,
            "bitter": 250.0 if 0.36 <= u < 0.66 else 0.0,
            "groom_L": 190.0 if 0.56 <= u < 0.90 else 0.0,
        })

    # 3. Wall Reversal during Odour + CX Navigation: Odour + CX goal -> MDN reversal burst -> Resume
    s3 = []
    for i, u in enumerate(t):
        s3.append({
            "odour_L": 170.0 if 0.08 <= u < 0.90 else 0.0,
            "cx_drive": 1.0 if 0.08 <= u < 0.90 else 0.0,
            "cx_heading": float(2.0 * np.pi * u),
            "cx_goal": 1.2,
            "mdn_back": 210.0 if 0.38 <= u < 0.62 else 0.0,
        })

    # 4. Bilateral Looming Sweep + Grooming R + Sugar
    s4 = []
    for i, u in enumerate(t):
        s4.append({
            "loom_L": 210.0 if 0.14 <= u < 0.40 else 0.0,
            "loom_R": 190.0 if 0.46 <= u < 0.74 else 0.0,
            "groom_R": 180.0 if 0.24 <= u < 0.88 else 0.0,
            "sugar": 160.0 if 0.60 <= u < 0.92 else 0.0,
        })

    # 5. Pure Dynamic CX Rotating Compass with Goal Switch
    s5 = []
    for i, u in enumerate(t):
        s5.append({
            "cx_drive": 1.0 if 0.06 <= u < 0.94 else 0.0,
            "cx_heading": float(3.0 * np.pi * u),
            "cx_goal": 0.5 if u < 0.5 else 3.6,
        })

    # 6. Full 6-Modality Chaos Stress Test (Simultaneous conflicts!)
    s6 = []
    for i, u in enumerate(t):
        s6.append({
            "sugar": 180.0 if 0.10 <= u < 0.55 else 0.0,
            "bitter": 200.0 if 0.28 <= u < 0.50 else 0.0,
            "odour_L": 210.0 if 0.20 <= u < 0.85 else 0.0,
            "odour_R": 90.0 if 0.45 <= u < 0.85 else 0.0,
            "loom_L": 220.0 if 0.58 <= u < 0.74 else 0.0,
            "groom_L": 170.0 if 0.12 <= u < 0.90 else 0.0,
            "mdn_back": 190.0 if 0.76 <= u < 0.92 else 0.0,
        })

    return {
        "heldout_odour_loom_ambush": s1,
        "heldout_toxic_food_groom": s2,
        "heldout_cx_odour_mdn_reversal": s3,
        "heldout_bilateral_loom_groom_sugar": s4,
        "heldout_cx_rotating_goal_switch": s5,
        "heldout_6modality_chaos": s6,
    }


def calibrate_and_verify() -> dict:
    t0 = time.time()
    print("=" * 86)
    print("  Synthesising & Verifying Composable 6-Module Bilateral FunctionalFlyBrain")
    print("=" * 86, flush=True)

    full = FullConnectomeInterface()
    cal_suite = build_calibration_suite()
    test_suite = build_heldout_multimodal_tests()

    # 1. Generate 139,255-neuron ground truth on static calibration suite
    t_gen = time.time()
    cal_gt = {k: rollout(full, seq, dt_ms=10.0) for k, seq in cal_suite.items()}
    print(f"  Generated 139,255-neuron calibration targets ({len(cal_suite)} step conditions) in {time.time() - t_gen:.2f}s", flush=True)

    # 2. Calibrate FunctionalFlyBrain parameters via Trust-Region Gauss-Newton (`least_squares`) on static steps ONLY
    keys = list(FunctionalFlyBrain.DEFAULT_PARAMS.keys())
    x0 = np.array([FunctionalFlyBrain.DEFAULT_PARAMS[k] for k in keys], dtype=np.float64)
    lo, hi = [], []
    for k in keys:
        v = FunctionalFlyBrain.DEFAULT_PARAMS[k]
        if "_phi" in k:
            lo.append(-np.pi); hi.append(np.pi)
        elif k.startswith("arb_") and k not in ("arb_steer_sat", "arb_loom_turn_contra", "arb_sugar_to_steer"):
            lo.append(0.0); hi.append(1.0)
        elif k.endswith("_tau"):
            lo.append(3.0); hi.append(60.0)
        elif k.endswith("_th"):
            lo.append(0.0); hi.append(60.0)
        elif k.endswith("_k"):
            lo.append(10.0); hi.append(250.0)
        elif "contra" in k and k != "arb_loom_turn_contra" and not k.startswith("od_"):
            lo.append(0.0); hi.append(1.2)
        elif "from_" in k or "veto" in k:
            lo.append(0.0); hi.append(1.2)
        else:
            lo.append(0.0); hi.append(max(v * 3.5, 120.0))
    lo_a, hi_a = np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)
    x0_clip = np.clip(x0, lo_a + 1e-4, hi_a - 1e-4)

    # Per-channel normalization weights so 10 Hz PFL2 and 280 Hz DN_escape contribute equally!
    gt_stack = np.concatenate([cal_gt[k][2:] for k in cal_suite], axis=0)  # [N, 9]
    ch_scale = np.maximum(np.sqrt(np.mean(gt_stack ** 2, axis=0)), 4.0)
    cal_keys = list(cal_suite.keys())

    def resid_fn(x: np.ndarray) -> np.ndarray:
        p = {k: float(v) for k, v in zip(keys, x)}
        fb_tmp = FunctionalFlyBrain(p)
        chunks = []
        for k in cal_keys:
            pr = rollout(fb_tmp, cal_suite[k], dt_ms=10.0)
            chunks.append(((pr[2:] - cal_gt[k][2:]) / ch_scale[None, :]).ravel())
        return np.concatenate(chunks)

    t_opt = time.time()
    loss0 = float(np.mean(resid_fn(x0_clip) ** 2))
    res = least_squares(resid_fn, x0_clip, bounds=(lo_a, hi_a), method="trf", x_scale="jac", max_nfev=60, diff_step=1e-3)
    loss1 = float(np.mean(res.fun ** 2))
    best_p = {k: round(float(v), 4) for k, v in zip(keys, res.x)}
    fb = FunctionalFlyBrain(best_p)
    print(f"  Calibrated {len(keys)} biophysical parameters in {time.time() - t_opt:.2f}s (MSE {loss0:.4f} -> {loss1:.4f}, nfev={res.nfev})", flush=True)

    # 3. ZERO-SHOT evaluation on 6 UNSEEN dynamic multi-modal 500-ms waveforms!
    t_full_0 = time.time()
    test_gt = {k: rollout(full, seq, dt_ms=10.0) for k, seq in test_suite.items()}
    t_full = time.time() - t_full_0

    t_fb_0 = time.time()
    test_pr = {k: rollout(fb, seq, dt_ms=10.0) for k, seq in test_suite.items()}
    t_fb = time.time() - t_fb_0

    speedup = t_full / max(t_fb, 1e-6)
    print(f"\n  ZERO-SHOT Evaluation on 6 Unseen Dynamic Multi-Modal 500-ms Trajectories:")
    print(f"    Runtime: 139,255-neuron ODE = {t_full*1000:.1f} ms | 6-module FunctionalFlyBrain = {t_fb*1000:.2f} ms ({speedup:.0f}x faster!)")

    per_scenario = {}
    all_gt, all_pr = [], []
    for k in test_suite:
        g = test_gt[k][2:]
        p = test_pr[k][2:]
        all_gt.append(g)
        all_pr.append(p)
        r = float(np.corrcoef(g.ravel(), p.ravel())[0, 1])
        rel = float(np.linalg.norm(g - p) / max(np.linalg.norm(g), 1e-9))
        per_scenario[k] = {"r": round(r, 4), "rel_l2": round(rel, 4)}
        print(f"    {k:36s} | r = {r:.4f} | rel L2 = {rel*100:5.1f}%")

    G_all = np.concatenate(all_gt, axis=0)
    P_all = np.concatenate(all_pr, axis=0)
    r_glob = float(np.corrcoef(G_all.ravel(), P_all.ravel())[0, 1])
    rel_glob = float(np.linalg.norm(G_all - P_all) / max(np.linalg.norm(G_all), 1e-9))

    per_channel = {}
    print("\n  Per-Command-Channel Zero-Shot Accuracy (across all 6 unseen multi-modal trajectories):")
    for j, ch in enumerate(READOUT_NAMES):
        gj, pj = G_all[:, j], P_all[:, j]
        rj = float(np.corrcoef(gj, pj)[0, 1]) if (gj.std() > 1e-6 and pj.std() > 1e-6) else 0.0
        relj = float(np.linalg.norm(gj - pj) / max(np.linalg.norm(gj), 1e-9))
        per_channel[ch] = {"r": round(rj, 4), "rel_l2": round(relj, 4), "gt_mean_hz": round(float(gj.mean()), 2), "pred_mean_hz": round(float(pj.mean()), 2)}
        print(f"    {ch:14s} | r = {rj:.4f} | rel L2 = {relj*100:5.1f}% | mean GT={gj.mean():5.1f} Hz vs Pred={pj.mean():5.1f} Hz")

    print(f"\n  OVERALL ZERO-SHOT (9 bilateral commands x 6 unseen scenarios): r = {r_glob:.4f}, rel L2 = {rel_glob*100:.1f}% ({speedup:.0f}x faster)")

    out = {
        "n_modules": 6,
        "n_state_vars": 18,
        "n_parameters": len(keys),
        "speedup_vs_139k_cpp_ode": round(speedup, 1),
        "calibrated_params": best_p,
        "zero_shot_overall": {"r": round(r_glob, 4), "rel_l2": round(rel_glob, 4)},
        "zero_shot_per_scenario": per_scenario,
        "zero_shot_per_channel": per_channel,
    }
    out_path = OUT_DIR / "functional_brain_params.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"  Saved calibrated FunctionalFlyBrain to {out_path} in {time.time() - t0:.1f}s")
    return out


if __name__ == "__main__":
    calibrate_and_verify()
