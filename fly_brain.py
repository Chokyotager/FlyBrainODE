#!/usr/bin/env python3
"""FlyBrainODE - Zero-Spiking Continuous-Time ODE Reduction of the FlyWire-783 Drosophila LIF Connectome.

Four transparent, zero-spiking continuous-time ODE scales in one clean Python interface:
  1. `mode="full"` (default):
       Full-resolution 139,255-neuron, 2,753,584-edge deterministic Brunel-Sergi (1998) / Fourcaud-Brunel
       (2002) + Campbell Poisson-overlap jump-diffusion approximation with ONLY 4 universal dimensionless
       constants (`gain = 1`, `ro_scales = 1`, `thr = 0`, `c_flux = 0`). Connectome-invariant; runs in
       pure NumPy/SciPy (`backend="numpy"`) or via optional C++ OpenMP accelerator (`cpp/flybrain_ode.so`).
  2. `mode="distilled"`:
       30 named Dale's-law neuropils (20 E + 10 I) loaded from plain JSON (`models/distilled_30neuropils.json`,
       no `.npz` connectome required, ~6 ms pure NumPy).
  3. `mode="symbolic"`:
       9 named anatomical Dale's-law compartments (6 E + 3 I) in standalone `symbolic_brain.py`
       (zero external files, ~5 ms, unseen Fresh-8 r = 0.984, OOD r = 0.992).
  4. `mode="high_level_symbolic"`:
       Zero-matrix, equation-only ODE in `models/high_level_symbolic.py` (sharing port names and
       behaviour classifier from `models/symbolic_brain.py`, 115 explicit scalar terms, ~2-3 ms,
       unseen OOD r = 0.984, Fresh-8 r = 0.969).

Quick CLI:
  python3 fly_brain.py --verify
  python3 fly_brain.py --decompile DNp02
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from models.symbolic_brain import (
    PORT_NAMES,
    RO_NAMES,
    SymbolicFlyBrain,
    classify_behaviour as _classify_behaviour,
)
from models.high_level_symbolic import HighLevelSymbolicBrain

REPO_ROOT = Path(__file__).resolve().parent

# Only 4 universal dimensionless physical constants (calibrated on 14 FlyWire train regimes;
# gain = 1.0, ro_scales = 1.0, thr = 0.0, c_flux = 0.0 strictly locked for all N neurons).
UNIVERSAL_PARAMS: Dict[str, float] = {
    "tau_base_ms": 11.2646,   # Baseline membrane relaxation (0.5632 * tau_m)
    "c_adapt_tau": 9.1266,    # Richardson rate-adaptive membrane relaxation
    "c_bs": 0.7916,           # Brunel-Sergi (1998) equal boundary shift (c_res == c_bs)
    "c_res": 0.7916,
    "c_var_scale": 0.5488,    # Resetting-LIF vs free-OU variance scaling
    "sigma_0": 0.0100,        # Minimal numerical diffusion floor
}


def _synaptic_peak_factor(tau_s: float, tau_m: float) -> float:
    """Exact continuous peak factor `(tau_s / tau_m) ^ (tau_m / (tau_m - tau_s))`.
    Uses Taylor / log1p near `ratio == 1` and `log(ratio) / (1 - ratio)` away from 1 so
    arbitrarily small `tau_s / tau_m` ratios never lose precision or hit `log1p(-1)`."""
    ratio = float(tau_s) / float(tau_m)
    if not (math.isfinite(ratio) and ratio > 0.0):
        raise ValueError(f"Invalid tau_s/tau_m ratio ({tau_s}/{tau_m}).")
    x = ratio - 1.0
    if abs(x) <= 1e-7:
        return math.exp(-(1.0 - 0.5 * x + (x * x) / 3.0))
    if abs(x) <= 1e-4:
        return math.exp(-math.log1p(x) / x)
    return math.exp(math.log(ratio) / (1.0 - ratio))

EXC_NEUROPILS: Tuple[str, ...] = (
    "AL_PN_app", "AL_PN_avr", "AL_PN_phe", "AL_PN_broad",
    "SEZ_Feed_E", "SEZ_Taste_E", "SEZ_Motor_E", "JO_Aud_E",
    "JO_Wind_E", "JO_Groom_E", "Optic_Loom_E", "Optic_Flow_E",
    "CX_Comp_E", "MB_LH_E", "Thermo_E", "Asc_VNC_E",
    "LAL_Left_E", "LAL_Right_E", "GNG_PreMot_E", "PI_Endo_E",
)
INH_NEUROPILS: Tuple[str, ...] = (
    "SEZ_Bitter_I", "Wedge_Brake_I", "AL_LN_I", "Optic_Inh_I",
    "GNG_FeedVeto_I", "LAL_CrossL_I", "LAL_CrossR_I", "Mech_Inh_I",
    "Adapt_Fast_I", "Adapt_Slow_I",
)

_NT_SIGN_FAST = np.array([+1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


# =============================================================================
# 1. Exact 2D Brunel-Sergi (1998) Coloured-Noise Siegert Lookup Table
# =============================================================================

class BrunelSergiSiegert:
    """2D bilinear lookup table for the Brunel-Sergi (1998) coloured-noise LIF Siegert rate."""

    N_MU = 401
    N_SG = 121
    SG_MIN = 0.25
    SG_BLEND = 0.35
    SG_MAX = 45.0
    SG_MAX_BLEND = 42.75
    MU_MIN = -20.0
    MU_MIN_BLEND = -19.0
    MU_MAX = 150.0
    MU_MAX_BLEND = 148.0

    def __init__(
        self,
        tau_m: float = 20.0,
        tau_ref: float = 2.2,
        v_thr: float = 7.0,
        c_bs: float = UNIVERSAL_PARAMS["c_bs"],
        c_res: float = UNIVERSAL_PARAMS["c_res"],
    ):
        self.tau_m = float(tau_m)
        self.tau_ref = float(tau_ref)
        self.v_thr = float(v_thr)
        self.c_bs = float(c_bs)
        self.c_res = float(c_res)
        self.mu_grid, self.sg_grid, self.rate_tab = self._build_table()

    @staticmethod
    def _siegert_rate_exact_rel(th_minus_mu: float, dv_eff: float, sg: float, tau_m: float, tau_ref: float) -> float:
        if not (math.isfinite(th_minus_mu) and math.isfinite(dv_eff) and math.isfinite(sg) and tau_m > 0.0 and tau_ref > 0.0):
            return 0.0
        if not (dv_eff > 0.0):
            return 1.0 / tau_ref
        if sg <= 0.0:
            if th_minus_mu >= 0.0:
                return 0.0
            neg_th = -th_minus_mu
            try:
                log_term = math.log1p(dv_eff / neg_th)
            except OverflowError:
                log_term = math.log(dv_eff) - math.log(neg_th)
            isi = tau_ref + tau_m * log_term
            return 1.0 / max(isi, tau_ref)
        sqrt2 = 1.4142135623730951
        sqrt_pi = 1.7724538509055159
        denom = sqrt2 * sg

        def _f(u: float) -> float:
            if u >= 0.0:
                return math.exp(u * u) * (2.0 - math.erfc(u))
            x = -u
            if x > 6.0:
                ix2 = 1.0 / (x * x)
                return (1.0 - 0.5 * ix2 + 0.75 * ix2 * ix2) / (sqrt_pi * x)
            return math.exp(x * x) * math.erfc(x)

        def _simpson(lo: float, hi: float) -> float:
            if not (hi > lo):
                return 0.0
            n_seg = 48
            h = (hi - lo) / n_seg
            s_acc = _f(lo) + _f(hi)
            for k in range(1, n_seg):
                s_acc += (4.0 if (k & 1) else 2.0) * _f(lo + k * h)
            return s_acc * (h / 3.0)

        try:
            dy = dv_eff / denom
        except OverflowError:
            dy = math.inf
        try:
            y_th = th_minus_mu / denom
        except OverflowError:
            y_th = math.copysign(math.inf, th_minus_mu) if th_minus_mu != 0.0 else 0.0
        try:
            y_r = (th_minus_mu - dv_eff) / denom
        except OverflowError:
            y_r = math.copysign(math.inf, th_minus_mu - dv_eff) if th_minus_mu != dv_eff else 0.0

        if not math.isfinite(y_th):
            if th_minus_mu > 0.0:
                return 0.0
            neg_th = -th_minus_mu
            try:
                log_term = math.log1p(dv_eff / neg_th)
            except OverflowError:
                log_term = math.log(dv_eff) - math.log(neg_th)
            isi = tau_ref + tau_m * log_term
            return 1.0 / max(isi, tau_ref)
        if not (math.isfinite(y_r) and math.isfinite(dy)):
            # y_th is finite while y_r == -inf (subnormal sg with th_minus_mu = O(sg)):
            # exact log-space left tail plus finite upper integral!
            if y_th > 6.5:
                if y_th > 1.0e6:
                    return 0.0
                s_max = 20.0 / y_th
                n_seg = 48
                h = s_max / n_seg

                def _g_inf(s_val: float) -> float:
                    return math.exp(-s_val * (2.0 * y_th - s_val)) * (2.0 - math.erfc(y_th - s_val))

                s_sum = _g_inf(0.0) + _g_inf(s_max)
                for k in range(1, n_seg):
                    s_sum += (4.0 if (k & 1) else 2.0) * _g_inf(k * h)
                i_scaled = s_sum * (h / 3.0)
                if not (i_scaled > 0.0):
                    return 1.0 / tau_ref
                log_tint = math.log(tau_m * sqrt_pi * i_scaled) + y_th * y_th
                if not math.isfinite(log_tint):
                    return 0.0
                log_tr = math.log(tau_ref)
                m_log = max(log_tr, log_tint)
                log_den = m_log + math.log1p(math.exp(-abs(log_tr - log_tint)))
                return 0.0 if log_den > 700.0 else math.exp(-log_den)
            log_neg_a = math.log(dv_eff) - math.log(sqrt2) - math.log(sg)
            if y_th <= -6.0:
                b_abs = -y_th
                integral = max(0.0, (log_neg_a - math.log(b_abs) - 0.25 / (b_abs * b_abs)) / sqrt_pi)
                return 1.0 / max(tau_ref + tau_m * sqrt_pi * integral, tau_ref)
            integral = max(0.0, (log_neg_a - math.log(6.0) - 0.25 / 36.0) / sqrt_pi)
            if y_th > 1.5:
                mid = y_th - 1.0
                integral += _simpson(-6.0, mid) + _simpson(mid, y_th)
            else:
                integral += _simpson(-6.0, y_th)
            return 1.0 / max(tau_ref + tau_m * sqrt_pi * integral, tau_ref)
        if not (dy > 0.0):
            return 1.0 / tau_ref
        if y_th > 6.5:
            if y_th > 1.0e6:
                return 0.0
            s_max = min(dy, 20.0 / y_th)
            n_seg = 48
            h = s_max / n_seg

            def _g(s_val: float) -> float:
                return math.exp(-s_val * (2.0 * y_th - s_val)) * (2.0 - math.erfc(y_th - s_val))

            s_sum = _g(0.0) + _g(s_max)
            for k in range(1, n_seg):
                s_sum += (4.0 if (k & 1) else 2.0) * _g(k * h)
            i_scaled = s_sum * (h / 3.0)
            if not (i_scaled > 0.0):
                return 1.0 / tau_ref
            log_tint = math.log(tau_m * sqrt_pi * i_scaled) + y_th * y_th
            if not math.isfinite(log_tint):
                return 0.0
            log_tr = math.log(tau_ref)
            m_log = max(log_tr, log_tint)
            log_den = m_log + math.log1p(math.exp(-abs(log_tr - log_tint)))
            return 0.0 if log_den > 700.0 else math.exp(-log_den)
        # Narrow integration width relative to |y_th|: integrate in exact offset coordinate s in [0, dy]
        if dy <= 1e-4 * max(1.0, abs(y_th)) and y_th > -20.0:
            n_seg = 8
            h = dy / n_seg
            s_acc = _f(y_th) + _f(y_th - dy)
            for k in range(1, n_seg):
                s_acc += (4.0 if (k & 1) else 2.0) * _f(y_th - k * h)
            integral = s_acc * (h / 3.0)
            return 1.0 / max(tau_ref + tau_m * sqrt_pi * integral, tau_ref)
        integral = 0.0
        a, b = y_r, y_th
        if a < -6.0:
            b_tail = min(b, -6.0)
            span_tail = dy if b <= -6.0 else max(0.0, b_tail - a)
            a_eff = b_tail - span_tail
            integral += (math.log1p(span_tail / (-b_tail)) - 0.25 * (1.0 / (b_tail * b_tail) - 1.0 / (a_eff * a_eff))) / sqrt_pi
            a = b_tail
        if b > a:
            if b > 1.5 and (b - a) > 1.5:
                mid = b - 1.0
                integral += _simpson(a, mid) + _simpson(mid, b)
            else:
                integral += _simpson(a, b)
        elif dy > 0.0 and y_r >= -6.0:
            integral += dy * _f(y_th)
        return 1.0 / max(tau_ref + tau_m * sqrt_pi * integral, tau_ref)

    @staticmethod
    def _siegert_rate_exact(
        mu: float, sg: float, tau_m: float, tau_ref: float, v_th: float, v_r: float, dv: Optional[float] = None
    ) -> float:
        dv_eff = (v_th - v_r) if dv is None else float(dv)
        return BrunelSergiSiegert._siegert_rate_exact_rel(v_th - mu, dv_eff, sg, tau_m, tau_ref)

    def _build_table(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_mu = np.linspace(0.0, 1.0, self.N_MU, dtype=np.float64)
        mu_grid = np.where(
            u_mu <= 0.15,
            -20.0 + (u_mu / 0.15) * 20.0,
            np.where(u_mu <= 0.70, ((u_mu - 0.15) / 0.55) * 25.0, 25.0 + ((u_mu - 0.70) / 0.30) * 125.0),
        ).astype(np.float32)
        u_sg = np.linspace(0.0, 1.0, self.N_SG, dtype=np.float64)
        sg_grid = (self.SG_MIN * np.exp(u_sg * math.log(self.SG_MAX / self.SG_MIN))).astype(np.float32)
        sg_grid[0] = np.float32(self.SG_MIN)
        sg_grid[-1] = np.float32(self.SG_MAX)
        tab = np.empty((self.N_SG, self.N_MU), dtype=np.float32)
        for j in range(self.N_SG):
            sg = float(sg_grid[j])
            dv_eff = max(0.5, self.v_thr + (self.c_bs - self.c_res) * sg)
            for i in range(self.N_MU):
                th_minus_mu = math.fsum((self.v_thr, self.c_bs * sg, -float(mu_grid[i])))
                tab[j, i] = self._siegert_rate_exact_rel(th_minus_mu, dv_eff, sg, self.tau_m, self.tau_ref)
        return mu_grid, sg_grid, tab

    def _eval_exact_scalar(self, mv: float, sv: float) -> float:
        th_minus_mu = math.fsum((self.v_thr, self.c_bs * sv, -mv))
        dv_eff = max(0.5, self.v_thr + (self.c_bs - self.c_res) * sv)
        if sv <= 0.0:
            if th_minus_mu >= 0.0:
                return 0.0
            neg_th = -th_minus_mu
            try:
                log_term = math.log1p(dv_eff / neg_th)
            except OverflowError:
                log_term = math.log(dv_eff) - math.log(neg_th)
            return 1.0 / max(self.tau_ref + self.tau_m * log_term, self.tau_ref)
        if th_minus_mu > 38.2 * sv:
            return 0.0
        return self._siegert_rate_exact_rel(th_minus_mu, dv_eff, sv, self.tau_m, self.tau_ref)

    def lookup_vec(self, mu: np.ndarray, sg: np.ndarray) -> np.ndarray:
        mu_f = np.asarray(mu, dtype=np.float64)
        sg_raw = np.asarray(sg, dtype=np.float64)
        out = np.zeros(len(mu_f), dtype=np.float32)
        # Check finiteness BEFORE clamping sg >= 0 so -inf is rejected consistently with C++!
        finite = np.isfinite(mu_f) & np.isfinite(sg_raw)
        if not np.any(finite):
            return out
        m, s = mu_f[finite], np.maximum(sg_raw[finite], 0.0)
        res = np.zeros(len(m), dtype=np.float64)
        # C0-continuous boundary collar matching C++ SiegertTable::lookup
        oob = (m <= self.MU_MIN) | (m >= self.MU_MAX) | (s <= self.SG_MIN) | (s >= self.SG_MAX)
        if np.any(oob):
            mo, so = m[oob], s[oob]
            res[oob] = np.array([self._eval_exact_scalar(float(mv), float(sv)) for mv, sv in zip(mo, so)], dtype=np.float64)
        mid = ~oob
        if np.any(mid):
            mm, sm = m[mid], s[mid]
            u_mu = np.where(
                mm <= 0.0, (mm + 20.0) * (0.15 / 20.0),
                np.where(mm <= 25.0, 0.15 + mm * (0.55 / 25.0), 0.70 + (mm - 25.0) * (0.30 / 125.0)),
            )
            fi = np.clip(u_mu * (self.N_MU - 1), 0.0, float(self.N_MU - 1))
            i0 = np.minimum(fi.astype(np.int32), self.N_MU - 2)
            wi = fi - i0
            u_sg = np.clip(np.log(sm / self.SG_MIN) / math.log(self.SG_MAX / self.SG_MIN), 0.0, 1.0)
            fj = np.clip(u_sg * (self.N_SG - 1), 0.0, float(self.N_SG - 1))
            j0 = np.minimum(fj.astype(np.int32), self.N_SG - 2)
            wj = fj - j0
            v0 = self.rate_tab[j0, i0] + wi * (self.rate_tab[j0, i0 + 1] - self.rate_tab[j0, i0])
            v1 = self.rate_tab[j0 + 1, i0] + wi * (self.rate_tab[j0 + 1, i0 + 1] - self.rate_tab[j0 + 1, i0])
            r_tab = (v0 + wj * (v1 - v0)).astype(np.float64)
            w_tab = np.ones(len(mm), dtype=np.float64)
            w_tab = np.minimum(w_tab, (sm - self.SG_MIN) / (self.SG_BLEND - self.SG_MIN))
            w_tab = np.minimum(w_tab, (self.SG_MAX - sm) / (self.SG_MAX - self.SG_MAX_BLEND))
            w_tab = np.minimum(w_tab, (mm - self.MU_MIN) / (self.MU_MIN_BLEND - self.MU_MIN))
            w_tab = np.minimum(w_tab, (self.MU_MAX - mm) / (self.MU_MAX - self.MU_MAX_BLEND))
            collar = w_tab < 1.0
            if np.any(collar):
                c_idx = np.flatnonzero(collar)
                r_ex = np.array([self._eval_exact_scalar(float(mm[k]), float(sm[k])) for k in c_idx], dtype=np.float64)
                r_tab[c_idx] = (1.0 - w_tab[c_idx]) * r_ex + w_tab[c_idx] * r_tab[c_idx]
            res[mid] = r_tab
        out[finite] = res.astype(np.float32)
        return out


def brunel_sergi_siegert(
    mu: float,
    sg: float,
    tau_m: float = 20.0,
    tau_ref: float = 2.2,
    v_thr: float = 7.0,
    c_bs: float = UNIVERSAL_PARAMS["c_bs"],
    c_res: float = UNIVERSAL_PARAMS["c_res"],
) -> float:
    """Standalone exact Brunel-Sergi / Fourcaud-Brunel coloured-noise LIF Siegert rate (spikes/ms)."""
    mu_f, sg_f = float(mu), float(sg)
    if not (math.isfinite(mu_f) and math.isfinite(sg_f)):
        return 0.0
    sg_c = max(0.0, sg_f)
    th_minus_mu = math.fsum((float(v_thr), float(c_bs) * sg_c, -mu_f))
    dv_eff = max(0.5, float(v_thr) + (float(c_bs) - float(c_res)) * sg_c)
    return float(BrunelSergiSiegert._siegert_rate_exact_rel(th_minus_mu, dv_eff, sg_c, float(tau_m), float(tau_ref)))


def poisson_overlap_jump(
    r_sieg: float,
    dJh_rec: float,
    dJm_rec: float,
    dJh_ext: float,
    dJm_ext: float,
    mu_norm: float,
    g: float,
    gv: float,
    w_jump_thr: float,
    w_poi: float,
    v_scale: float = 1.0,
    tau_s: float = 5.0,
    tau_ref: float = 2.2,
) -> float:
    """Standalone Campbell Poisson-overlap jump-diffusion closure matching FullGraphODE bit-for-bit."""
    tr = float(tau_ref)
    lam_floor = 1e-9 / tr
    dJh = float(dJh_rec) + float(dJh_ext)
    dJm = float(dJm_rec) + float(dJm_ext)
    r_out = float(r_sieg)
    if dJh <= lam_floor and dJm <= lam_floor:
        return r_out
    mu_n = float(mu_norm)
    lam_j = 0.0
    if dJh > lam_floor and mu_n > -12.0:
        lam_j += dJh / (1.0 + math.exp(-0.65 * (mu_n + 4.5)))
    if dJm > lam_floor and mu_n > -3.0:
        lam_j += 0.65 * dJm / (1.0 + math.exp(-0.75 * (mu_n - 1.1)))
    if lam_j <= lam_floor:
        return r_out
    r_jump = lam_j / (1.0 + tr * lam_j)
    r_out = max(r_out, r_jump)
    if dJh > lam_floor:
        ts_f = float(tau_s)
        p_ov = 1.0 - math.exp(-dJh * ts_f)
        wjh_d = float(w_jump_thr)
        wp = float(w_poi)
        g_jh = (float(dJh_rec) * wjh_d + float(dJh_ext) * wp) * ts_f
        gv_jh = (float(dJh_rec) * (wjh_d * wjh_d) + float(dJh_ext) * (wp * wp)) * (0.5 * ts_f)
        vs = float(v_scale)
        gi, gvi = float(g), float(gv)
        f_g = min(1.0, g_jh / max(gi, 1e-12)) if gi > 1e-5 * vs else 0.0
        f_v = min(1.0, gv_jh / max(gvi, 1e-12)) if gvi > 1e-8 * (vs * vs) else 0.0
        w_iso = max(f_g, f_v) * (1.0 - p_ov)
        r_out = max((1.0 - w_iso) * float(r_sieg) + w_iso * r_jump, r_jump)
    return float(r_out)


# =============================================================================
# 2. FlyWire-783 Connectome Loader & Anatomical Port / Command-Neuron Atlas
# =============================================================================

def _default_flywire_npz() -> Path:
    for p in (REPO_ROOT / "data" / "flywire_783.npz", Path("data/flywire_783.npz")):
        if p.exists():
            return p
    return REPO_ROOT / "data" / "flywire_783.npz"


def _default_cpp_so() -> Path:
    return REPO_ROOT / "cpp" / "flybrain_ode.so"


def _default_distilled_json() -> Path:
    return REPO_ROOT / "models" / "distilled_30neuropils.json"


def build_semantic_ports(meta: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    sc, cc, sub, pt, sd = meta["super_class"], meta["class"], meta["sub_class"], meta["primary_type"], meta["side"]
    is_olf = (sc == "sensory") & (cc == "olfactory")
    olf_app_t = {"ORN_DM1", "ORN_DM2", "ORN_DM3", "ORN_DM4", "ORN_VA2", "ORN_VM2", "ORN_VM5d", "ORN_VM7d", "ORN_DM5", "ORN_DM6"}
    olf_avr_t = {"ORN_V", "ORN_DA2", "ORN_DL4", "ORN_DC4", "ORN_DP1m", "ORN_DL5", "ORN_DC2"}
    olf_phe_t = {"ORN_DA1", "ORN_VA1d", "ORN_VA1v", "ORN_VL2a", "ORN_DL3", "ORN_VL1"}
    olf_app = np.flatnonzero(is_olf & np.isin(pt, list(olf_app_t))).astype(np.int32)
    olf_avr = np.flatnonzero(is_olf & np.isin(pt, list(olf_avr_t))).astype(np.int32)
    olf_phe = np.flatnonzero(is_olf & np.isin(pt, list(olf_phe_t))).astype(np.int32)
    olf_used = set(olf_app.tolist()) | set(olf_avr.tolist()) | set(olf_phe.tolist())
    olf_brd = np.array([i for i in np.flatnonzero(is_olf) if int(i) not in olf_used], dtype=np.int32)

    is_gus = (cc == "gustatory")
    sugar = np.flatnonzero(is_gus & np.isin(sub, ["sugar/water", "taste_peg", "low-salt"])).astype(np.int32)
    bitter = np.flatnonzero(is_gus & (~np.isin(sub, ["sugar/water", "taste_peg", "low-salt"]))).astype(np.int32)

    is_mec = (sc == "sensory") & (cc == "mechanosensory")
    auditory = np.flatnonzero(is_mec & (sub == "auditory")).astype(np.int32)
    wind_grav = np.flatnonzero(is_mec & (sub == "wind_gravity")).astype(np.int32)
    grooming = np.flatnonzero(is_mec & (~np.isin(sub, ["auditory", "wind_gravity"]))).astype(np.int32)

    thermo_hygro = np.flatnonzero(np.isin(cc, ["thermosensory", "hygrosensory"])).astype(np.int32)
    ascending_vnc = np.flatnonzero((sc == "ascending") | ((sc == "sensory_ascending") & (cc == "AN"))).astype(np.int32)

    is_vp = (sc == "visual_projection")
    loom_t = {"LC4", "LPLC2", "LC6", "LPLC1", "LC16", "LC15"}
    vis_loom = np.flatnonzero(is_vp & np.isin(pt, list(loom_t))).astype(np.int32)
    vis_comp = np.flatnonzero(is_vp & np.isin(pt, ["TuBu01", "TuBu02", "TuBu03", "TuBu04", "TuBu05", "TuBu06", "TuBu07", "TuBu08", "TuBu09", "TuBu10"])).astype(np.int32)
    vp_used = set(vis_loom.tolist()) | set(vis_comp.tolist())
    vis_obj = np.array([i for i in np.flatnonzero(is_vp) if int(i) not in vp_used], dtype=np.int32)

    sens_ports = {
        "sugar": sugar, "bitter": bitter,
        "olf_appetitive": olf_app, "olf_aversive": olf_avr, "olf_pheromone": olf_phe, "olf_broad": olf_brd,
        "auditory": auditory, "wind_gravity": wind_grav, "grooming_bristle": grooming,
        "thermo_hygro": thermo_hygro, "ascending_vnc": ascending_vnc,
        "vis_looming": vis_loom, "vis_object_flow": vis_obj, "vis_compass": vis_comp,
    }
    readout_ports = {
        "desc_left": np.flatnonzero((sc == "descending") & (sd == "left")).astype(np.int32),
        "desc_right": np.flatnonzero((sc == "descending") & (sd == "right")).astype(np.int32),
        "motor": np.flatnonzero(sc == "motor").astype(np.int32),
        "endocrine": np.flatnonzero(sc == "endocrine").astype(np.int32),
    }
    return sens_ports, readout_ports


def build_named_command_populations(meta: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    sc, sub, pt, sd = meta["super_class"], meta["sub_class"], meta["primary_type"], meta["side"]
    return {
        "proboscis_MN": np.flatnonzero((sc == "motor") & (sub == "proboscis_motor_neuron")).astype(np.int32),
        "DN_escape": np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"])).astype(np.int32),
        "DN_escape_L": np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"]) & (sd == "left")).astype(np.int32),
        "DN_escape_R": np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"]) & (sd == "right")).astype(np.int32),
        "DN_groom_ant": np.flatnonzero(np.isin(pt, ["aDN1", "aDN2", "DNa11", "DNa12"])).astype(np.int32),
        "MDN_back": np.flatnonzero(pt == "MDN").astype(np.int32),
        "DNa01_02_L": np.flatnonzero(np.isin(pt, ["DNa01", "DNa02"]) & (sd == "left")).astype(np.int32),
        "DNa01_02_R": np.flatnonzero(np.isin(pt, ["DNa01", "DNa02"]) & (sd == "right")).astype(np.int32),
        "desc_left": np.flatnonzero((sc == "descending") & (sd == "left")).astype(np.int32),
        "desc_right": np.flatnonzero((sc == "descending") & (sd == "right")).astype(np.int32),
    }


def _load_flywire_graph(npz_path: Path, w_syn: float = 0.275, seed: int = 20261204):
    d = np.load(npz_path, allow_pickle=False)
    roots_raw = np.asarray(d["roots"])
    if roots_raw.ndim != 1 or not np.issubdtype(roots_raw.dtype, np.integer):
        raise ValueError(f"Graph 'roots' must be a 1D integer array, got shape={roots_raw.shape}, dtype={roots_raw.dtype}.")
    n = int(len(roots_raw))
    if n <= 0 or n > 2_147_483_647:
        raise ValueError(f"Invalid node count n={n}.")
    if len(np.unique(roots_raw)) != n:
        raise ValueError("Graph 'roots' must contain unique integer neuron IDs.")
    meta_keys = ("roots", "neuron_nt", "nt_score", "primary_type", "flow", "super_class", "class", "sub_class", "hemilineage", "side", "nerve")
    text_meta_keys = {"primary_type", "flow", "super_class", "class", "sub_class", "hemilineage", "side", "nerve"}
    meta = {}
    for mk in meta_keys:
        mv = np.asarray(d[mk])
        if mv.shape != (n,):
            raise ValueError(f"Graph metadata field {mk!r} must have shape ({n},), got {mv.shape}.")
        if mk in text_meta_keys:
            if mv.dtype.kind == "S":
                mv = np.char.decode(mv, "utf-8")
            elif mv.dtype.kind != "U":
                raise ValueError(f"Graph text metadata field {mk!r} must be Unicode or UTF-8 bytes, got dtype {mv.dtype}.")
        meta[mk] = mv
    src_raw = np.asarray(d["src"])
    dst_raw = np.asarray(d["dst"])
    syn_raw = np.asarray(d["syn_count"])
    ent_raw = np.asarray(d["edge_nt"])
    if src_raw.ndim != 1 or dst_raw.ndim != 1 or syn_raw.ndim != 1 or ent_raw.ndim != 1:
        raise ValueError("Graph edge arrays (src, dst, syn_count, edge_nt) must be 1D.")
    if not (len(src_raw) == len(dst_raw) == len(syn_raw) == len(ent_raw)):
        raise ValueError("Graph edge arrays must have equal lengths.")
    if not (np.issubdtype(src_raw.dtype, np.integer) and np.issubdtype(dst_raw.dtype, np.integer) and np.issubdtype(ent_raw.dtype, np.integer)):
        raise ValueError("Graph src, dst, and edge_nt must have integer dtypes.")
    if len(src_raw) > 0:
        if int(src_raw.min()) < 0 or int(src_raw.max()) >= n or int(dst_raw.min()) < 0 or int(dst_raw.max()) >= n:
            raise ValueError(f"Graph endpoints out of bounds [0, {n}).")
        if int(ent_raw.min()) < 0 or int(ent_raw.max()) >= len(_NT_SIGN_FAST):
            raise ValueError(f"Invalid edge_nt codes outside [0, {len(_NT_SIGN_FAST) - 1}].")
    if len(syn_raw) > 0:
        if syn_raw.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"Graph syn_count must have a real numeric dtype, got {syn_raw.dtype}.")
        if syn_raw.dtype.kind == "f":
            if not np.all(np.isfinite(syn_raw)):
                raise ValueError("Graph syn_count contains non-finite values.")
            if np.any(syn_raw < 0.0) or not np.all(np.floor(syn_raw) == syn_raw):
                raise ValueError("Graph syn_count must contain non-negative integer counts.")
        elif np.any(syn_raw < 0):
            raise ValueError("Graph syn_count must contain non-negative integer counts.")
    with np.errstate(over="ignore"):
        syn = syn_raw.astype(np.float64)
    if len(syn) > 0 and not np.all(np.isfinite(syn)):
        raise ValueError("Graph syn_count contains non-finite values.")
    src, dst, ent = src_raw.astype(np.int32), dst_raw.astype(np.int32), ent_raw.astype(np.int32)
    signs = _NT_SIGN_FAST[ent].astype(np.float64)
    keep = (syn >= 1.0) & (signs != 0.0)
    src, dst, syn, signs = src[keep], dst[keep], syn[keep], signs[keep]
    with np.errstate(over="ignore"):
        w = (syn * signs * float(w_syn)).astype(np.float32)
    if len(w) > 0 and not (np.all(np.isfinite(w)) and np.all(np.isfinite(w * w))):
        raise ValueError("Computed synaptic weights or squared weights overflow float32.")
    # Draw delays in canonical stable root-ID order (invariant to BOTH edge-row and neuron-row permutations!)
    # When roots are strictly increasing (e.g. FlyWire-783), root-ID order equals positional (src, dst) order.
    roots_arr = meta["roots"]
    if len(src) > 0:
        dly_order = np.lexsort((w, roots_arr[dst], roots_arr[src]))
        rng = np.random.default_rng(seed)
        dly_by_root = rng.integers(2, 7, size=len(src), dtype=np.int32)
        dly_raw = np.empty(len(src), dtype=np.int32)
        dly_raw[dly_order] = dly_by_root
        csr_order = np.lexsort((w, dst, src))
        src_s = np.require(src[csr_order], dtype=np.int32, requirements=("C", "A"))
        dst_s = np.require(dst[csr_order], dtype=np.int32, requirements=("C", "A"))
        w_s = np.require(w[csr_order], dtype=np.float32, requirements=("C", "A"))
        dly_05ms = np.require(dly_raw[csr_order], dtype=np.int32, requirements=("C", "A"))
    else:
        src_s = np.empty(0, dtype=np.int32)
        dst_s = np.empty(0, dtype=np.int32)
        w_s = np.empty(0, dtype=np.float32)
        dly_05ms = np.empty(0, dtype=np.int32)
    return n, src_s, dst_s, w_s, dly_05ms, meta


@dataclass
class BrainStepOutput:
    desc_left: float
    desc_right: float
    motor: float
    endocrine: float
    proboscis_MN_hz: float
    DN_escape_hz: float
    DN_groom_hz: float
    MDN_back_hz: float
    DNa01_02_L_hz: float
    DNa01_02_R_hz: float
    behaviour: str


# `_classify_behaviour` is imported from `symbolic_brain.py`.


# =============================================================================
# 3. Full-Resolution Deterministic ODE Approximation (139,255 Neurons, 4 Universal Constants)
# =============================================================================

class FullGraphODE:
    """Full-resolution 139,255-neuron deterministic Brunel-Sergi + Poisson-overlap jump-diffusion ODE."""

    PROP_MIN_FRAC = 2.5e-5

    def __init__(
        self,
        flywire_npz: Optional[Union[str, Path]] = None,
        backend: str = "auto",
        langevin_scale: float = 0.0,
        seed: int = 12345,
        params: Optional[Dict[str, float]] = None,
        exact_parity: bool = True,
    ):
        if backend not in ("auto", "cpp", "numpy"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'cpp', or 'numpy'.")
        self.npz_path = Path(flywire_npz) if flywire_npz is not None else _default_flywire_npz()
        if not self.npz_path.exists():
            raise FileNotFoundError(
                f"FlyWire-783 connectome not found at {self.npz_path}. "
                "Run `python3 scripts/fetch_flywire.py`, or use `mode='distilled'` / `mode='symbolic'`."
            )
        merged = dict(UNIVERSAL_PARAMS)
        if params is not None:
            unknown_p = sorted(set(params.keys()) - set(UNIVERSAL_PARAMS.keys()))
            if unknown_p:
                raise ValueError(f"Unknown FullGraphODE parameter(s): {unknown_p}; supported: {sorted(UNIVERSAL_PARAMS.keys())}.")
            merged.update(params)
        for pk, pv in merged.items():
            fval = float(pv)
            if not (math.isfinite(fval) and np.isfinite(np.float32(fval))):
                raise ValueError(f"Parameter {pk!r} must be finite float32, got {pv!r}.")
            merged[pk] = fval
        self.params = merged
        self.dt_ms = 1.0
        self.sim_dt_ms = 0.5
        self.tau_m_phys = 20.0
        self.tau_s_phys = 5.0
        self.v_thr_phys = 7.0
        self.tau_ref_phys = 2.2
        self.w_poi_phys = 68.75
        ls_f = float(langevin_scale)
        with np.errstate(over="ignore"):
            ls_ok = math.isfinite(ls_f) and ls_f >= 0.0 and bool(np.isfinite(np.float32(ls_f)))
        if not ls_ok:
            raise ValueError(f"langevin_scale must be finite non-negative float32, got {langevin_scale!r}.")
        self.langevin_scale = float(np.float32(ls_f))
        self._seed = int(seed)
        self.exact_parity = bool(exact_parity)
        self._rng = np.random.default_rng(self._seed)
        self._lock = threading.RLock()

        n, src, dst, w, dly_05ms, meta = _load_flywire_graph(self.npz_path)
        self.n, self.nnz, self.meta = n, int(len(dst)), meta
        self.sens_ports, self.readout_ports = build_semantic_ports(meta)
        self.named_pops = build_named_command_populations(meta)

        port_of = np.full(n, -1, dtype=np.int8)
        for pi, pn in enumerate(PORT_NAMES):
            idx_p = self.sens_ports[pn]
            if len(idx_p) > 0 and np.any(port_of[idx_p] != -1):
                raise ValueError(f"Overlapping sensory port membership detected while assigning port {pn!r}.")
            port_of[idx_p] = pi
        ro_of = np.full(n, -1, dtype=np.int8)
        for ri, rn in enumerate(RO_NAMES):
            idx_r = self.readout_ports[rn]
            if len(idx_r) > 0 and np.any(ro_of[idx_r] != -1):
                raise ValueError(f"Overlapping readout port membership detected while assigning readout {rn!r}.")
            ro_of[idx_r] = ri

        self.port_locals = [self.sens_ports[pn] for pn in PORT_NAMES]
        self.ro_locals = [self.readout_ports[rn] for rn in RO_NAMES]
        self._graph_edges = (src, dst, w, dly_05ms)
        self._port_of, self._ro_of = port_of, ro_of
        self._root_to_idx: Optional[Dict[int, int]] = None
        self.mod_gain = np.ones(n, dtype=np.float32)

        so_path = _default_cpp_so()
        use_cpp = (backend == "cpp") or (backend == "auto" and so_path.exists())
        self.backend = "cpp" if use_cpp else "numpy"
        self._lib, self._h = None, None
        if use_cpp:
            self._init_cpp(so_path, src, dst, w, dly_05ms, port_of, ro_of)
        else:
            self._init_numpy(src, dst, w, dly_05ms)

    def _build_numpy_matrices_for(self, tau_s: float, tau_ref: float, w_jump_thr: float, w_mid_thr: float):
        src, dst, w, _ = self._graph_edges
        d1 = self._d1_cache
        W_d, W_pos_d, W_neg_d, W2_d, WJh_d, WJm_d = {}, {}, {}, {}, {}, {}
        wjh, wjm = float(w_jump_thr), float(w_mid_thr)
        for d in self._delays:
            m = (d1 == d)
            s_m, d_m, w_m = src[m], dst[m], w[m]
            # Exact coalescing: unique pairs take vector path; duplicate pairs use exact math.fsum (matching C++ Shewchuk!)
            if len(s_m) == 0:
                r_u = np.empty(0, dtype=np.int32)
                c_u = np.empty(0, dtype=np.int32)
                w_u = np.empty(0, dtype=np.float32)
            else:
                keys = s_m.astype(np.int64) * np.int64(self.n) + d_m.astype(np.int64)
                ord_k = np.argsort(keys, kind="mergesort")
                ks = keys[ord_k]
                ws = w_m[ord_k].astype(np.float64)
                ds = d_m[ord_k]
                ss = s_m[ord_k]
                if len(ks) > 1 and np.any(ks[1:] == ks[:-1]):
                    change = np.empty(len(ks), dtype=bool)
                    change[0] = True
                    change[1:] = ks[1:] != ks[:-1]
                    starts = np.flatnonzero(change)
                    ends = np.append(starts[1:], len(ks))
                    lens = ends - starts
                    sums = ws[starts].copy()
                    dup_groups = np.flatnonzero(lens > 1)
                    for gi in dup_groups:
                        sums[gi] = math.fsum(ws[starts[gi]:ends[gi]].tolist())
                    w32_all = sums.astype(np.float32)
                    keep_u = (sums != 0.0) & (w32_all != np.float32(0.0))
                    r_u = ds[starts[keep_u]]
                    c_u = ss[starts[keep_u]]
                    w_u = w32_all[keep_u]
                else:
                    w32_all = ws.astype(np.float32)
                    keep_u = (ws != 0.0) & (w32_all != np.float32(0.0))
                    r_u = ds[keep_u]
                    c_u = ss[keep_u]
                    w_u = w32_all[keep_u]
            with np.errstate(over="ignore"):
                w_ok = len(w_u) == 0 or (bool(np.all(np.isfinite(w_u))) and bool(np.all(np.isfinite(w_u * w_u))))
            if not w_ok:
                raise ValueError("Coalesced synaptic weights or squared weights overflow float32.")
            is_auto = (r_u == c_u)
            w_u64 = w_u.astype(np.float64)
            if np.any(is_auto):
                att = math.exp(-max(0.0, tau_ref - d * self.dt_ms) / tau_s)
                w_mean = np.where(is_auto, w_u64 * att, w_u64)
                w_var = np.where(is_auto, 0.0, w_u64 * w_u64)
                jh = w_mean >= wjh
                jm = (~is_auto) & (w_u > wjm) & (w_u < wjh)
            else:
                w_mean, w_var = w_u64, w_u64 * w_u64
                jh = w_u >= wjh
                jm = (w_u > wjm) & (w_u < wjh)
            W_d[d] = sp.csr_matrix((w_mean, (r_u, c_u)), shape=(self.n, self.n), dtype=np.float64)
            pos_m = w_mean > 0.0
            neg_m = w_mean < 0.0
            W_pos_d[d] = (
                sp.csr_matrix((w_mean[pos_m], (r_u[pos_m], c_u[pos_m])), shape=(self.n, self.n), dtype=np.float64)
                if np.any(pos_m) else sp.csr_matrix((self.n, self.n), dtype=np.float64)
            )
            W_neg_d[d] = (
                sp.csr_matrix((-w_mean[neg_m], (r_u[neg_m], c_u[neg_m])), shape=(self.n, self.n), dtype=np.float64)
                if np.any(neg_m) else sp.csr_matrix((self.n, self.n), dtype=np.float64)
            )
            W2_d[d] = sp.csr_matrix((w_var, (r_u, c_u)), shape=(self.n, self.n), dtype=np.float64)
            WJh_d[d] = (
                sp.csr_matrix((np.ones(int(jh.sum()), dtype=np.float64), (r_u[jh], c_u[jh])), shape=(self.n, self.n), dtype=np.float64)
                if np.any(jh) else sp.csr_matrix((self.n, self.n), dtype=np.float64)
            )
            if np.any(jm):
                u = (w_u64[jm] - wjm) / (wjh - wjm)
                WJm_d[d] = sp.csr_matrix((u * u, (r_u[jm], c_u[jm])), shape=(self.n, self.n), dtype=np.float64)
            else:
                WJm_d[d] = sp.csr_matrix((self.n, self.n), dtype=np.float64)
        return W_d, W_pos_d, W_neg_d, W2_d, WJh_d, WJm_d

    def _rebuild_numpy_matrices(self) -> None:
        self._W_d, self._W_pos_d, self._W_neg_d, self._W2_d, self._WJh_d, self._WJm_d = self._build_numpy_matrices_for(
            self.tau_s_phys, self.tau_ref_phys, float(self._w_jump_thr), float(self._w_mid_thr)
        )

    def _compute_derived_bundle(self, tm: float, ts: float, vt: float, tref: float, wp: float) -> dict:
        p, dt = self.params, self.dt_ms
        if tm < 0.5 or ts < 0.25 or vt < 0.5 or tref < 0.25 or wp < 0.0:
            raise ValueError(
                f"Biophysics out of supported domain (tau_m>=0.5, tau_s>=0.25, v_thr>=0.5, tau_ref>=0.25, w_poi>=0): "
                f"got ({tm}, {ts}, {vt}, {tref}, {wp})."
            )
        with np.errstate(over="ignore"):
            f32_vals = tuple(float(np.float32(x)) for x in (tm, ts, vt, tref, wp))
        if not all(math.isfinite(x) for x in f32_vals):
            raise ValueError(f"Biophysics parameters overflow float32: ({tm}, {ts}, {vt}, {tref}, {wp}).")
        if float(p["c_bs"]) < 0.0 or float(p["c_res"]) < 0.0:
            raise ValueError(f"c_bs ({p['c_bs']}) and c_res ({p['c_res']}) must be non-negative.")
        tm_32, ts_32, vt_32, tr_32, wp_32 = f32_vals
        wp2 = float(wp_32) * float(wp_32)
        k_peak = _synaptic_peak_factor(ts_32, tm_32)
        if not (math.isfinite(k_peak) and k_peak > 0.0):
            raise ValueError("Derived synaptic peak factor is non-finite.")
        with np.errstate(over="ignore"):
            w_jh_32 = float(np.float32(vt_32 / k_peak))
            w_jm_32 = float(np.float32(0.50 * w_jh_32))
            bs_scale = float(np.float32(math.sqrt((ts_32 / tm_32) / 0.25)))
            c_bs_eff = float(np.float32(float(p["c_bs"]) * bs_scale))
            c_res_eff = float(np.float32(float(p["c_res"]) * bs_scale))
        alpha_s = math.exp(-dt / ts_32)
        alpha_s2 = math.exp(-2.0 * dt / ts_32)
        one_m_as = -math.expm1(-dt / ts_32)
        one_m_as2 = -math.expm1(-2.0 * dt / ts_32)
        zoh_1 = ts_32 * one_m_as
        zoh_2 = 0.5 * ts_32 * one_m_as2
        tb = max(0.05 * tm_32, min(1.5, max(0.05, float(p["tau_base_ms"]) / 20.0)) * tm_32)
        inv_tm = 1.0 / tb
        c_adapt = max(0.0, float(p["c_adapt_tau"]))
        av2 = math.exp(-2.0 * dt / tb)
        one_m_av2 = -math.expm1(-2.0 * dt / tb)
        c_var_clamped = max(0.01, float(p["c_var_scale"]))
        sigma_clamped = min(0.15, max(0.005, float(p["sigma_0"])))
        cvv = (ts_32 / tm_32) * c_var_clamped
        v_scale = vt_32 / 7.0
        r_max = 1.0 / tr_32
        checks = (
            math.isfinite(wp2),
            math.isfinite(v_scale) and v_scale > 0.0,
            math.isfinite(r_max) and r_max > 0.0,
            math.isfinite(w_jh_32) and w_jh_32 > 0.0 and w_jm_32 < w_jh_32,
            math.isfinite(alpha_s) and alpha_s < 1.0,
            math.isfinite(alpha_s2) and alpha_s2 < 1.0,
            math.isfinite(zoh_1) and math.isfinite(zoh_2),
            math.isfinite(inv_tm) and inv_tm > 0.0,
            math.isfinite(av2) and av2 < 1.0 and math.isfinite(one_m_av2) and one_m_av2 > 0.0,
            math.isfinite(cvv) and cvv >= 0.0,
            math.isfinite(c_bs_eff) and math.isfinite(c_res_eff),
            math.isfinite(wp_32 * zoh_1) and math.isfinite(wp2 * zoh_2),
        )
        if not all(checks):
            raise ValueError("Derived biophysics coefficients are non-finite or unresolved for dt_ms.")
        siegert_new = BrunelSergiSiegert(tm_32, tr_32, 7.0, c_bs_eff, c_res_eff)
        if float(siegert_new.lookup_vec(np.array([0.0]), np.array([sigma_clamped]))[0]) != 0.0:
            raise ValueError("Parameters violate zero-rest invariance (resting Siegert rate is non-zero).")
        return {
            "tm": tm_32, "ts": ts_32, "vt": vt_32, "tr": tr_32, "wp": wp_32,
            "_v_scale": float(v_scale), "_inv_vs": float(1.0 / v_scale),
            "_r_max": np.float32(r_max),
            "_w_jump_thr": np.float32(w_jh_32), "_w_mid_thr": np.float32(w_jm_32),
            "_as": float(alpha_s), "_as2": float(alpha_s2),
            "_omas": float(one_m_as), "_omas2": float(one_m_as2),
            "_zoh_1": float(zoh_1), "_zoh_2": float(zoh_2),
            "_inv_tm": float(inv_tm), "_c_adapt": float(c_adapt),
            "_av2": float(av2), "_one_m_av2": float(one_m_av2),
            "_cvv": float(cvv), "_sigma_0": float(sigma_clamped),
            "_prop_min_rate": np.float32(self.PROP_MIN_FRAC * r_max),
            "_siegert": siegert_new,
        }

    def _apply_derived_bundle(self, bundle: dict) -> None:
        self.tau_m_phys = bundle["tm"]
        self.tau_s_phys = bundle["ts"]
        self.v_thr_phys = bundle["vt"]
        self.tau_ref_phys = bundle["tr"]
        self.w_poi_phys = bundle["wp"]
        for k in ("_v_scale", "_inv_vs", "_r_max", "_w_jump_thr", "_w_mid_thr", "_as", "_as2", "_omas", "_omas2", "_zoh_1", "_zoh_2",
                  "_inv_tm", "_c_adapt", "_av2", "_one_m_av2", "_cvv", "_sigma_0", "_prop_min_rate", "_siegert"):
            setattr(self, k, bundle[k])

    def _refresh_numpy_derived(self) -> None:
        bundle = self._compute_derived_bundle(self.tau_m_phys, self.tau_s_phys, self.v_thr_phys, self.tau_ref_phys, self.w_poi_phys)
        self._apply_derived_bundle(bundle)

    def _alloc_numpy_state(self) -> dict:
        n = self.n
        return {
            "_t": 0,
            "_rng": np.random.default_rng(self._seed),
            "_g": np.zeros(n, dtype=np.float64),
            "_gv": np.zeros(n, dtype=np.float64),
            "_mu_v": np.zeros(n, dtype=np.float64),
            "_var_v": np.zeros(n, dtype=np.float64),
            "rate": np.zeros(n, dtype=np.float32),
            "_ring_dI": [np.zeros(n, dtype=np.float64) for _ in range(self.RING)],
            "_ring_dI_pos": [np.zeros(n, dtype=np.float64) for _ in range(self.RING)],
            "_ring_dI_neg": [np.zeros(n, dtype=np.float64) for _ in range(self.RING)],
            "_ring_src_events": [[] for _ in range(self.RING)],
            "_ring_dV": [np.zeros(n, dtype=np.float64) for _ in range(self.RING)],
            "_ring_dJm": [np.zeros(n, dtype=np.float64) for _ in range(self.RING)],
            "_ring_dJh": [np.zeros(n, dtype=np.float64) for _ in range(self.RING)],
            "_slot_has_input": [False] * self.RING,
            "_brain_awake": False,
        }

    def _init_numpy(self, src: np.ndarray, dst: np.ndarray, w: np.ndarray, dly_05ms: np.ndarray) -> None:
        d1 = np.clip(np.floor(dly_05ms * (self.sim_dt_ms / self.dt_ms) + 0.5).astype(np.int32), 1, 254)
        self._d1_cache = d1
        self._delays = sorted(int(x) for x in np.unique(d1)) if len(d1) > 0 else [1]
        rsize = 4
        while rsize <= max(self._delays):
            rsize <<= 1
        self.RING, self._ring_mask = rsize, rsize - 1
        self._refresh_numpy_derived()
        self._rebuild_numpy_matrices()
        self.reset()

    def _init_cpp(self, so_path: Path, src: np.ndarray, dst: np.ndarray, w: np.ndarray, dly_05ms: np.ndarray, port_of: np.ndarray, ro_of: np.ndarray) -> None:
        counts = np.bincount(src, minlength=self.n)
        ip = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(counts, out=ip[1:])
        lib = ctypes.CDLL(str(so_path))
        pi64, pi32, pf32, pu8, pi8 = [ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8)]
        lib.fp_create_ex.restype = ctypes.c_void_p
        lib.fp_create_ex.argtypes = [ctypes.c_int32, ctypes.c_int64, pi64, pi32, pf32, pi32, pu8, ctypes.c_int32, pi8, ctypes.c_int32, pi8, ctypes.c_float, ctypes.c_float]
        for fn_name in ("fp_destroy", "fp_set_delta_eps", "fp_set_langevin", "fp_set_mod_gain", "fp_get_rates", "fp_reset"):
            getattr(lib, fn_name).restype = None
        for fn_name in ("fp_set_params", "fp_set_biophysics", "fp_step_custom", "fp_run_binned"):
            getattr(lib, fn_name).restype = ctypes.c_int32
        lib.fp_destroy.argtypes = [ctypes.c_void_p]
        lib.fp_set_params.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 11 + [pf32, pf32, pf32]
        lib.fp_set_biophysics.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 5
        lib.fp_set_delta_eps.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        lib.fp_set_langevin.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_uint64]
        lib.fp_set_mod_gain.argtypes = [ctypes.c_void_p, pf32]
        lib.fp_get_rates.argtypes = [ctypes.c_void_p, ctypes.c_int32, pi32, pf32]
        lib.fp_step_custom.argtypes = [ctypes.c_void_p, pf32, ctypes.c_int32, pi32, pf32, pf32]
        lib.fp_reset.argtypes = [ctypes.c_void_p]
        lib.fp_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, pf32, pf32]
        self._lib, self._pi32, self._pf32 = lib, pi32, pf32
        cc_zero = np.zeros(self.n, dtype=np.uint8)
        self._h = lib.fp_create_ex(
            self.n, self.nnz, ip.ctypes.data_as(pi64), dst.ctypes.data_as(pi32),
            w.ctypes.data_as(pf32), dly_05ms.ctypes.data_as(pi32), cc_zero.ctypes.data_as(pu8),
            len(PORT_NAMES), port_of.ctypes.data_as(pi8), len(RO_NAMES), ro_of.ctypes.data_as(pi8),
            ctypes.c_float(self.sim_dt_ms), ctypes.c_float(self.dt_ms),
        )
        if not self._h:
            raise RuntimeError("Native fp_create_ex failed to initialize (invalid graph parameters).")
        p = self.params
        ones4 = np.ones(4, dtype=np.float32)
        zeros4 = np.zeros(4, dtype=np.float32)
        eps_a, eps_r = (0.0, 0.0) if self.exact_parity else (5.0e-4, 0.02)
        lib.fp_set_delta_eps(self._h, ctypes.c_float(eps_a), ctypes.c_float(eps_r))
        rc_p = lib.fp_set_params(
            self._h, ctypes.c_float(p["tau_base_ms"]), ctypes.c_float(p["c_adapt_tau"]),
            ctypes.c_float(p["c_bs"]), ctypes.c_float(p["c_res"]),
            ctypes.c_float(p["c_var_scale"]), ctypes.c_float(p["c_var_scale"]),
            ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0),
            ctypes.c_float(0.0), ctypes.c_float(p["sigma_0"]),
            ones4.ctypes.data_as(pf32), zeros4.ctypes.data_as(pf32), ones4.ctypes.data_as(pf32),
        )
        if rc_p != 0:
            lib.fp_destroy(self._h)
            self._h = None
            raise ValueError("Native fp_set_params rejected universal parameters.")
        rc_b = lib.fp_set_biophysics(
            self._h, ctypes.c_float(self.tau_m_phys), ctypes.c_float(self.tau_s_phys),
            ctypes.c_float(self.v_thr_phys), ctypes.c_float(self.tau_ref_phys), ctypes.c_float(self.w_poi_phys),
        )
        if rc_b != 0:
            lib.fp_destroy(self._h)
            self._h = None
            raise ValueError("Native fp_set_biophysics rejected initial biophysics parameters.")
        if self.langevin_scale > 0.0:
            lib.fp_set_langevin(self._h, ctypes.c_float(self.langevin_scale), ctypes.c_uint64(self._seed))
        non_empty = [v for v in self.named_pops.values() if len(v) > 0]
        self._all_named_idx = np.ascontiguousarray(np.unique(np.concatenate(non_empty)) if non_empty else np.empty(0, dtype=np.int32), dtype=np.int32)
        self._named_map = {int(g): i for i, g in enumerate(self._all_named_idx)}
        self._named_buf = np.zeros(len(self._all_named_idx), dtype=np.float32)

    def __copy__(self):
        raise TypeError("FullGraphODE owns a native C++ handle and cannot be shallow-copied.")

    def __deepcopy__(self, memo):
        raise TypeError("FullGraphODE owns a native C++ handle and cannot be deep-copied.")

    def __del__(self):
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                if getattr(self, "_h", None) and getattr(self, "_lib", None):
                    self._lib.fp_destroy(self._h)
                    self._h = None
        elif getattr(self, "_h", None) and getattr(self, "_lib", None):
            self._lib.fp_destroy(self._h)
            self._h = None

    def set_biophysics(self, tau_m: float = 20.0, tau_s: float = 5.0, v_thr: float = 7.0, tau_ref: float = 2.2, w_poi: float = 68.75) -> None:
        vals = (float(tau_m), float(tau_s), float(v_thr), float(tau_ref), float(w_poi))
        if not all(math.isfinite(x) for x in vals):
            raise ValueError(f"Biophysics parameters must all be finite, got {vals}.")
        bundle = self._compute_derived_bundle(*vals)
        tm_32, ts_32, vt_32, tr_32, wp_32 = bundle["tm"], bundle["ts"], bundle["vt"], bundle["tr"], bundle["wp"]
        with self._lock:
            if self.backend == "cpp":
                rc = self._lib.fp_set_biophysics(
                    self._h, ctypes.c_float(tm_32), ctypes.c_float(ts_32),
                    ctypes.c_float(vt_32), ctypes.c_float(tr_32), ctypes.c_float(wp_32),
                )
                if rc != 0:
                    raise ValueError(f"Native fp_set_biophysics rejected parameters {vals}.")
                self.tau_m_phys = tm_32
                self.tau_s_phys = ts_32
                self.v_thr_phys = vt_32
                self.tau_ref_phys = tr_32
                self.w_poi_phys = wp_32
            else:
                new_mats = self._build_numpy_matrices_for(ts_32, tr_32, float(bundle["_w_jump_thr"]), float(bundle["_w_mid_thr"]))
                new_state = self._alloc_numpy_state()
                self._apply_derived_bundle(bundle)
                self._W_d, self._W_pos_d, self._W_neg_d, self._W2_d, self._WJh_d, self._WJm_d = new_mats
                for k, v in new_state.items():
                    setattr(self, k, v)

    def reset(self) -> None:
        with self._lock:
            if self.backend == "cpp":
                self._lib.fp_reset(self._h)
                return
            new_state = self._alloc_numpy_state()
            for k, v in new_state.items():
                setattr(self, k, v)

    def sync_mod_gain(self) -> None:
        with self._lock:
            mg = np.asarray(self.mod_gain, dtype=np.float32)
            if mg.ndim != 1 or len(mg) != self.n:
                raise ValueError(f"mod_gain must be 1D of length {self.n}, got shape {mg.shape}.")
            if not np.all(np.isfinite(mg)):
                raise ValueError("mod_gain contains non-finite values.")
            mg = np.require(np.maximum(mg, np.float32(0.0)), dtype=np.float32, requirements=("C", "A"))
            self.mod_gain = mg
            if self.backend == "cpp":
                self._lib.fp_set_mod_gain(self._h, mg.ctypes.data_as(self._pf32))

    def step_raw(self, sens_vec_hz: np.ndarray, ext_idx: Optional[np.ndarray] = None, ext_hz: Optional[np.ndarray] = None) -> np.ndarray:
        s_arr = np.require(sens_vec_hz, dtype=np.float32, requirements=("C", "A"))
        if s_arr.ndim != 1 or len(s_arr) != len(PORT_NAMES):
            raise ValueError(f"sens_vec_hz must be 1D of length {len(PORT_NAMES)}, got shape {s_arr.shape}.")
        if not np.all(np.isfinite(s_arr)):
            raise ValueError("sens_vec_hz contains non-finite values.")
        ei = None
        eh = None
        if (ext_idx is None) != (ext_hz is None):
            raise ValueError("ext_idx and ext_hz must both be provided or both be None.")
        if ext_idx is not None:
            ei_raw = np.asarray(ext_idx)
            eh_raw = np.asarray(ext_hz, dtype=np.float32)
            if ei_raw.ndim != 1 or eh_raw.ndim != 1:
                raise ValueError(f"ext_idx ({ei_raw.shape}) and ext_hz ({eh_raw.shape}) must be 1D.")
            if len(ei_raw) != len(eh_raw):
                raise ValueError(f"ext_idx ({len(ei_raw)}) and ext_hz ({len(eh_raw)}) lengths must match.")
            if len(ei_raw) > 2_147_483_647:
                raise ValueError(f"ext_idx length {len(ei_raw)} exceeds int32 ABI limit.")
            if len(ei_raw) > 0:
                if not np.issubdtype(ei_raw.dtype, np.integer):
                    raise ValueError(f"ext_idx must have an integer dtype, got {ei_raw.dtype}.")
                if int(ei_raw.min()) < 0 or int(ei_raw.max()) >= self.n:
                    raise ValueError(f"ext_idx out of bounds [0, {self.n}).")
                if not np.all(np.isfinite(eh_raw)):
                    raise ValueError("ext_hz contains non-finite values.")
                ei = np.require(ei_raw.copy(), dtype=np.int32, requirements=("C", "A"))
                eh = np.require(eh_raw.copy(), dtype=np.float32, requirements=("C", "A"))

        with self._lock:
            if self.backend == "cpp":
                ro_out = np.zeros(len(RO_NAMES), dtype=np.float32)
                if ei is not None:
                    rc = self._lib.fp_step_custom(self._h, s_arr.ctypes.data_as(self._pf32), len(ei), ei.ctypes.data_as(self._pi32), eh.ctypes.data_as(self._pf32), ro_out.ctypes.data_as(self._pf32))
                else:
                    empty_i, empty_f = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
                    rc = self._lib.fp_step_custom(self._h, s_arr.ctypes.data_as(self._pf32), 0, empty_i.ctypes.data_as(self._pi32), empty_f.ctypes.data_as(self._pf32), ro_out.ctypes.data_as(self._pf32))
                if rc != 0:
                    raise RuntimeError(f"Native fp_step_custom failed (rc={rc}).")
                return ro_out
            ro64 = self._step_raw_numpy(s_arr, ei, eh)
            with np.errstate(over="ignore"):
                ro32 = ro64.astype(np.float32)
            if not np.all(np.isfinite(ro32)):
                raise ValueError("FullGraphODE readout overflowed float32.")
            return ro32

    def _step_raw_numpy(self, sens_vec_hz: np.ndarray, ext_idx: Optional[np.ndarray], ext_hz: Optional[np.ndarray]) -> np.ndarray:

        dt = float(self.dt_ms)
        cur = self._t & self._ring_mask
        ac_dI, ac_dV, ac_dJm, ac_dJh = self._ring_dI[cur], self._ring_dV[cur], self._ring_dJm[cur], self._ring_dJh[cur]
        ac_dI_pos, ac_dI_neg = self._ring_dI_pos[cur], self._ring_dI_neg[cur]
        src_events = self._ring_src_events[cur]
        had_ring, has_sens = self._slot_has_input[cur], False
        if had_ring and src_events:
            # Exact order-invariant Shewchuk (math.fsum) accumulation for every destination receiving
            # mixed-sign arrivals (or all active destinations on small/medium graphs) so presynaptic
            # relabelling or multi-delay slot merging can NEVER erase small net currents!
            if self.n <= 8192:
                recomp = np.flatnonzero((ac_dI_pos > 0.0) | (ac_dI_neg > 0.0))
            else:
                recomp = np.flatnonzero((ac_dI_pos > 0.0) & (ac_dI_neg > 0.0))
            if len(recomp) > 0:
                for j in recomp:
                    terms = []
                    for d_ev, rp_ev in src_events:
                        W = self._W_d[d_ev]
                        p0, p1 = int(W.indptr[j]), int(W.indptr[j + 1])
                        if p0 < p1:
                            prod = W.data[p0:p1] * rp_ev[W.indices[p0:p1]]
                            nz = prod != 0.0
                            if np.any(nz):
                                terms.extend(prod[nz].tolist())
                    ac_dI[j] = math.fsum(terms) if terms else 0.0
        wp = float(self.w_poi_phys)
        wp2 = wp * wp
        wp_z1, wp2_z2 = wp * self._zoh_1, wp2 * self._zoh_2
        ext_is_jump = wp >= float(self._w_jump_thr)
        ext_is_mid = (not ext_is_jump) and (wp > float(self._w_mid_thr))
        ext_mid_u2 = (((wp - float(self._w_mid_thr)) / (float(self._w_jump_thr) - float(self._w_mid_thr))) ** 2) if ext_is_mid else 0.0
        lam_floor = 1e-9 * float(self._r_max)
        ex_dI = np.zeros(self.n, dtype=np.float64)
        ex_dV = np.zeros(self.n, dtype=np.float64)
        ex_dJh = np.zeros(self.n, dtype=np.float64)
        ex_dJm = np.zeros(self.n, dtype=np.float64)

        for p_i in range(len(PORT_NAMES)):
            lam = float(sens_vec_hz[p_i]) * 1e-3
            if lam > lam_floor:
                has_sens = True
                locs = self.port_locals[p_i]
                ex_dI[locs] += wp_z1 * lam
                ex_dV[locs] += wp2_z2 * lam
                if ext_is_jump:
                    ex_dJh[locs] += lam
                elif ext_is_mid:
                    ex_dJm[locs] += ext_mid_u2 * lam

        if ext_idx is not None and len(ext_idx) > 0:
            lam_e = np.asarray(ext_hz, dtype=np.float64) * 1e-3
            pos = lam_e > lam_floor
            if np.any(pos):
                has_sens = True
                ei = np.asarray(ext_idx, dtype=np.int32)[pos]
                le = lam_e[pos]
                np.add.at(ex_dI, ei, wp_z1 * le)
                np.add.at(ex_dV, ei, wp2_z2 * le)
                if ext_is_jump:
                    np.add.at(ex_dJh, ei, le)
                elif ext_is_mid:
                    np.add.at(ex_dJm, ei, ext_mid_u2 * le)

        if not had_ring and not has_sens and not self._brain_awake:
            self._t += 1
            return np.zeros(len(RO_NAMES), dtype=np.float64)
        self._brain_awake = True

        dI_tot = ac_dI * self._zoh_1 + ex_dI
        dV_tot = ac_dV * self._zoh_2 + ex_dV
        self._g = (self._g - self._omas * self._g + dI_tot) if self._as > 0.5 else (self._g * self._as + dI_tot)
        self._gv = np.maximum(0.0, (self._gv - self._omas2 * self._gv + dV_tot) if self._as2 > 0.5 else (self._gv * self._as2 + dV_tot))
        dJm, dJh = ac_dJm + ex_dJm, ac_dJh + ex_dJh

        r0 = self.rate.astype(np.float64)
        k_rel = np.minimum(0.85, (self._inv_tm + self._c_adapt * r0) * dt)
        mu_new = np.maximum(-25.0 * self._v_scale, self._mu_v + k_rel * (self._g - self._mu_v))
        self._mu_v = mu_new
        vv_new = np.maximum(0.0, self._av2 * self._var_v + self._one_m_av2 * (self._cvv * self._gv))
        self._var_v = vv_new

        sg_n = self._sigma_0 + np.sqrt(vv_new) * self._inv_vs
        mu_n = mu_new * self._inv_vs
        r_sieg = self._siegert.lookup_vec(mu_n, sg_n)

        r_tot = r_sieg.copy()
        jmask = (dJh > lam_floor) | (dJm > lam_floor)
        if np.any(jmask):
            idx_all = np.flatnonzero(jmask)
            mj, jh_v, jm_v = mu_n[idx_all], dJh[idx_all], dJm[idx_all]
            lam_j = np.zeros_like(mj, dtype=np.float64)
            hi_m = (jh_v > lam_floor) & (mj > -12.0)
            if np.any(hi_m):
                lam_j[hi_m] += jh_v[hi_m] / (1.0 + np.exp(-0.65 * (mj[hi_m] + 4.5)))
            md_m = (jm_v > lam_floor) & (mj > -3.0)
            if np.any(md_m):
                lam_j[md_m] += 0.65 * jm_v[md_m] / (1.0 + np.exp(-0.75 * (mj[md_m] - 1.1)))
            pos_j = lam_j > lam_floor
            if np.any(pos_j):
                idx_j, lj = idx_all[pos_j], lam_j[pos_j]
                r_jump = lj / (1.0 + float(self.tau_ref_phys) * lj)
                rs_p, jh_p = r_sieg[idx_j].astype(np.float64), dJh[idx_j]
                r_out = np.maximum(rs_p, r_jump)
                has_jh = jh_p > lam_floor
                if np.any(has_jh):
                    ij = idx_j[has_jh]
                    ts_f = float(self.tau_s_phys)
                    p_ov = 1.0 - np.exp(-jh_p[has_jh] * ts_f)
                    wjh_d = float(self._w_jump_thr)
                    g_jh = (ac_dJh[ij] * wjh_d + ex_dJh[ij] * wp) * ts_f
                    gv_jh = (ac_dJh[ij] * (wjh_d * wjh_d) + ex_dJh[ij] * wp2) * (0.5 * ts_f)
                    gi_j, gvi_j = self._g[ij], self._gv[ij]
                    f_g = np.where(gi_j > 1e-5 * self._v_scale, np.minimum(1.0, g_jh / np.maximum(gi_j, 1e-12)), 0.0)
                    f_v = np.where(gvi_j > 1e-8 * (self._v_scale ** 2), np.minimum(1.0, gv_jh / np.maximum(gvi_j, 1e-12)), 0.0)
                    w_iso = np.maximum(f_g, f_v) * (1.0 - p_ov)
                    r_out[has_jh] = np.maximum((1.0 - w_iso) * rs_p[has_jh] + w_iso * r_jump[has_jh], r_jump[has_jh])
                r_tot[idx_j] = r_out.astype(np.float32)

        r_tot = np.clip(r_tot * np.maximum(self.mod_gain, np.float32(0.0)), np.float32(0.0), self._r_max)
        if self.langevin_scale > 1e-6:
            f_pos = r_tot > np.float32(1e-5) * (self._r_max / np.float32(1.0 / 2.2))
            if np.any(f_pos):
                noise = self.langevin_scale * np.sqrt(r_tot[f_pos]) * (1.0 / math.sqrt(dt)) * self._rng.standard_normal(int(f_pos.sum())).astype(np.float32)
                r_tot[f_pos] = np.clip(r_tot[f_pos] + noise, np.float32(0.0), self._r_max)

        ac_dI.fill(0.0); ac_dI_pos.fill(0.0); ac_dI_neg.fill(0.0); src_events.clear()
        ac_dV.fill(0.0); ac_dJm.fill(0.0); ac_dJh.fill(0.0)
        self._slot_has_input[cur] = False
        self.rate = r_tot

        firing = r_tot > self._prop_min_rate
        if np.any(firing):
            r_prop = np.where(firing, r_tot.astype(np.float64), 0.0)
            for d in self._delays:
                slot = (self._t + d) & self._ring_mask
                self._ring_dI[slot] += self._W_d[d].dot(r_prop)
                self._ring_dI_pos[slot] += self._W_pos_d[d].dot(r_prop)
                self._ring_dI_neg[slot] += self._W_neg_d[d].dot(r_prop)
                self._ring_src_events[slot].append((d, r_prop))
                self._ring_dV[slot] += self._W2_d[d].dot(r_prop)
                if self._WJm_d[d].nnz > 0:
                    self._ring_dJm[slot] += self._WJm_d[d].dot(r_prop)
                if self._WJh_d[d].nnz > 0:
                    self._ring_dJh[slot] += self._WJh_d[d].dot(r_prop)
                self._slot_has_input[slot] = True

        ro_out = np.array([float(r_tot[locs].astype(np.float64).sum()) * dt for locs in self.ro_locals], dtype=np.float64)
        self._t += 1
        return ro_out

    def get_named_rates_hz(self) -> Dict[str, float]:
        with self._lock:
            if self.backend == "cpp":
                self._lib.fp_get_rates(self._h, len(self._all_named_idx), self._all_named_idx.ctypes.data_as(self._pi32), self._named_buf.ctypes.data_as(self._pf32))
                return {k: (float(np.mean([self._named_buf[self._named_map[int(g)]] for g in idxs])) * 1000.0 if len(idxs) > 0 else 0.0) for k, idxs in self.named_pops.items()}
            return {k: (float(self.rate[idxs].mean()) * 1000.0 if len(idxs) > 0 else 0.0) for k, idxs in self.named_pops.items()}

    def run_waves(self, waves: Dict[str, np.ndarray], bin_steps: int = 20) -> Dict[str, object]:
        if not waves:
            raise ValueError("waves dict must be non-empty.")
        unknown_keys = [k for k in waves if k not in PORT_NAMES]
        if unknown_keys:
            raise ValueError(f"Unknown stimulus port(s) in waves: {unknown_keys}; expected subset of {PORT_NAMES}.")
        if isinstance(bin_steps, bool) or not isinstance(bin_steps, (int, np.integer)):
            raise ValueError(f"FullGraphODE.run_waves requires positive even integer bin_steps (1 ms ODE step), got {bin_steps}.")
        bin_steps = int(bin_steps)
        if bin_steps <= 0 or (bin_steps % 2 != 0):
            raise ValueError(f"FullGraphODE.run_waves requires positive even integer bin_steps (1 ms ODE step), got {bin_steps}.")
        T = len(next(iter(waves.values())))
        if T % bin_steps != 0:
            raise ValueError(f"Wave length T={T} must be an exact multiple of bin_steps={bin_steps} so no requested simulation time is truncated.")
        for k, arr in waves.items():
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim != 1 or len(a) != T:
                raise ValueError(f"Wave {k!r} must be 1D of length {T}, got shape {a.shape}.")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"Wave {k!r} contains non-finite values.")
        T1, bs1 = T // 2, bin_steps // 2
        if T1 > 2_147_483_647 or bs1 > 2_147_483_647:
            raise ValueError(f"T1 ({T1}) and bs1 ({bs1}) must fit in signed int32.")
        n_bins = T1 // bs1
        if n_bins == 0:
            with self._lock:
                self.reset()
            return {"motor_bins": np.zeros((0, len(RO_NAMES)), dtype=np.float32), "spiking_neurons_used": 0, "backend": self.backend}
        S_t = np.require(
            np.column_stack([
                np.maximum(0.0, np.asarray(waves[k], dtype=np.float64)).reshape(T1, 2).mean(axis=1).astype(np.float32)
                if k in waves else np.zeros(T1, dtype=np.float32)
                for k in PORT_NAMES
            ]),
            dtype=np.float32,
            requirements=("C", "A"),
        )
        out_bins = np.zeros((n_bins, len(RO_NAMES)), dtype=np.float32)
        with self._lock:
            self.reset()
            if self.backend == "cpp":
                rc = self._lib.fp_run_binned(self._h, T1, bs1, S_t.ctypes.data_as(self._pf32), out_bins.ctypes.data_as(self._pf32))
                if rc != 0:
                    raise RuntimeError(f"Native fp_run_binned failed (rc={rc}, T1={T1}, bs1={bs1}).")
            else:
                out_acc = np.zeros((n_bins, len(RO_NAMES)), dtype=np.float64)
                for t in range(T1):
                    out_acc[t // bs1] += self._step_raw_numpy(S_t[t], None, None)
                with np.errstate(over="ignore"):
                    out_bins = out_acc.astype(np.float32)
                if not np.all(np.isfinite(out_bins)):
                    raise ValueError("FullGraphODE binned readout overflowed float32.")
        return {"motor_bins": out_bins, "spiking_neurons_used": 0, "backend": self.backend}

    def run_optogenetics(self, stim: Union[str, Sequence[int], np.ndarray], hz: float = 200.0, silence: Optional[Union[str, Sequence[int], np.ndarray]] = None, dur_ms: int = 250) -> Dict[str, float]:
        if isinstance(dur_ms, bool) or not math.isfinite(float(dur_ms)) or float(dur_ms) <= 0.0:
            raise ValueError(f"dur_ms must be finite and positive, got {dur_ms}.")
        n_steps_f = float(dur_ms) / self.dt_ms
        n_steps = int(round(n_steps_f))
        if n_steps < 1 or abs(n_steps_f - n_steps) > 1e-6:
            raise ValueError(f"dur_ms ({dur_ms}) must be a positive integer multiple of engine step {self.dt_ms} ms.")
        hz_f = float(hz)
        if not (math.isfinite(hz_f) and np.isfinite(np.float32(hz_f))):
            raise ValueError(f"hz must be finite float32, got {hz}.")
        ext_idx = self._resolve_indices(stim)
        sil_idx = self._resolve_indices(silence) if silence is not None else np.empty(0, dtype=np.int32)
        with self._lock:
            prev_gain = self.mod_gain.copy()
            try:
                # Preserve any pre-existing lesions in prev_gain while applying additional silencing
                if len(sil_idx) > 0:
                    self.mod_gain[sil_idx] = 0.0
                self.sync_mod_gain()
                self.reset()
                zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)
                ext_hz = np.full(len(ext_idx), hz_f, dtype=np.float32)
                acc = {k: 0.0 for k in self.named_pops}
                for _ in range(n_steps):
                    self.step_raw(zero_s, ext_idx=ext_idx, ext_hz=ext_hz)
                    cur = self.get_named_rates_hz()
                    for k in acc:
                        acc[k] += cur[k]
                return {k: round(acc[k] / float(n_steps), 2) for k in acc}
            finally:
                self.mod_gain[:] = prev_gain
                self.sync_mod_gain()

    def _resolve_indices(self, target: Union[str, Sequence[int], np.ndarray]) -> np.ndarray:
        if isinstance(target, str):
            if target in self.sens_ports:
                return self.sens_ports[target]
            if target in self.named_pops:
                return self.named_pops[target]
            m = np.flatnonzero(self.meta["primary_type"] == target).astype(np.int32)
            if len(m) > 0:
                return m
            raise KeyError(f"Unknown port / population / primary_type: {target!r}")
        arr_raw = np.asarray(target)
        if arr_raw.size > 0 and not np.issubdtype(arr_raw.dtype, np.integer):
            raise ValueError(f"Neuron indices must be integers, got dtype={arr_raw.dtype}.")
        arr = arr_raw.ravel()
        if len(arr) > 0 and (int(arr.min()) < 0 or int(arr.max()) >= self.n):
            raise ValueError(f"Neuron indices out of bounds [0, {self.n}).")
        return np.ascontiguousarray(arr, dtype=np.int32)

    def map_neuron_to_module(self, idx: int) -> Dict[str, str]:
        i = int(idx)
        sc, cl, sub, pt, sd = (str(self.meta[k][i]) for k in ("super_class", "class", "sub_class", "primary_type", "side"))
        nt_code = int(self.meta["neuron_nt"][i])
        nt_names = ("ACh (+)", "GABA (-)", "Glut (-)", "DA (mod)", "OCT (mod)", "SER (mod)", "UNK")
        nt_str = nt_names[nt_code] if 0 <= nt_code < len(nt_names) else "UNK"
        p_id, r_id = int(self._port_of[i]), int(self._ro_of[i])
        if p_id >= 0:
            exact_mod = f"sensory_port:{PORT_NAMES[p_id]}"
            rd_map = {
                "sugar": "SEZ_Taste_E", "bitter": "SEZ_Bitter_I", "olf_appetitive": "AL_PN_app",
                "olf_aversive": "AL_PN_avr", "olf_pheromone": "AL_PN_phe", "olf_broad": "AL_PN_broad",
                "auditory": "JO_Aud_E", "wind_gravity": "JO_Wind_E", "grooming_bristle": "JO_Groom_E",
                "thermo_hygro": "Thermo_E", "ascending_vnc": "Asc_VNC_E", "vis_looming": "Optic_Loom_E",
                "vis_object_flow": "Optic_Flow_E", "vis_compass": "CX_Comp_E",
            }
            rd_np = rd_map.get(PORT_NAMES[p_id], "Sensory_Input")
        elif r_id >= 0:
            exact_mod = f"output_port:{RO_NAMES[r_id]}"
            rd_np = {"desc_left": "LAL_Left_E", "desc_right": "LAL_Right_E", "motor": "GNG_PreMot_E", "endocrine": "PI_Endo_E"}[RO_NAMES[r_id]]
        elif sc == "optic":
            exact_mod = "visual_cortex:Optic_Relay"
            rd_np = "Optic_Inh_I" if nt_code in (1, 2) else "Optic_Flow_E"
        elif sc == "visual_projection":
            exact_mod = "visual_projection:Optic_VP_Bridge"
            rd_np = "Optic_Loom_E" if pt in ("LC4", "LPLC2", "LC6", "LPLC1", "LC16", "LC15") else "Optic_Flow_E"
        elif cl == "CX":
            exact_mod, rd_np = "central_complex:cx_compass_steering", "CX_Comp_E"
        elif cl == "Kenyon_Cell":
            exact_mod, rd_np = "mushroom_body:MB_Sparse_Hash", "MB_LH_E"
        elif cl in ("ALPN", "ALLN"):
            exact_mod, rd_np = f"antennal_lobe:{cl}", ("AL_LN_I" if cl == "ALLN" else "AL_PN_app")
        else:
            exact_mod = f"central_brain:FullGraphODE({cl or sc})"
            rd_np = "Wedge_Brake_I" if nt_code in (1, 2) else ("LAL_Left_E" if sd == "left" else ("LAL_Right_E" if sd == "right" else "SEZ_Feed_E"))
        return {
            "index": i, "root_id": int(self.meta["roots"][i]), "primary_type": pt, "super_class": sc,
            "class": cl, "sub_class": sub, "hemilineage": str(self.meta["hemilineage"][i]),
            "side": sd, "neurotransmitter": nt_str, "exact_module": exact_mod, "readable_neuropil": rd_np,
        }

    def decompile_neuron(self, target: Union[int, str], top_k: int = 8) -> Dict[str, object]:
        if isinstance(target, (int, np.integer)):
            val = int(target)
            if 0 <= val < self.n:
                idx = val
            else:
                if self._root_to_idx is None:
                    self._root_to_idx = {int(r): i for i, r in enumerate(self.meta["roots"])}
                if val not in self._root_to_idx:
                    raise KeyError(f"FlyWire root_id {val} not found.")
                idx = self._root_to_idx[val]
        elif isinstance(target, str):
            idx = int(self.decompile_neuron(int(target), top_k=top_k)["index"]) if target.isdigit() else int(self._resolve_indices(target)[0])
        else:
            raise TypeError(f"Unsupported target type: {type(target)}")

        info = self.map_neuron_to_module(idx)
        src, dst, w, dly_05ms = self._graph_edges
        in_mask, out_mask = (dst == idx), (src == idx)
        in_src, in_w = src[in_mask], w[in_mask]
        in_dly = np.clip(np.floor(dly_05ms[in_mask].astype(np.float64) * (self.sim_dt_ms / self.dt_ms) + 0.5).astype(np.int32), 1, 254)
        pt_arr = self.meta["primary_type"]

        def _san(s: object) -> str:
            return str(s).replace("\r", " ").replace("\n", " ")

        # Coalesce parallel incoming edges on (pre_idx, delay_ms) identically to the engine via exact math.fsum
        coal_lists: Dict[Tuple[int, int], List[float]] = {}
        for s_i, wk, d_ms in zip(in_src, in_w, in_dly):
            coal_lists.setdefault((int(s_i), int(d_ms)), []).append(float(wk))
        exc_list, inh_list = [], []
        for (s_i, d_ms), w_vals in sorted(coal_lists.items()):
            wk_sum = float(np.float32(math.fsum(w_vals)))
            if wk_sum == 0.0:
                continue
            entry = {"pre_idx": s_i, "pre_type": _san(pt_arr[s_i]) or f"neuron_{s_i}", "weight_mV": round(wk_sum, 3), "weight_exact_mV": wk_sum, "delay_ms": d_ms}
            (exc_list if wk_sum >= 0 else inh_list).append(entry)
        exc_list.sort(key=lambda x: -x["weight_exact_mV"])
        inh_list.sort(key=lambda x: x["weight_exact_mV"])

        # Snapshot all live engine parameters and mod_gain atomically under one lock!
        with self._lock:
            p = dict(self.params)
            p_id = int(self._port_of[idx])
            tm = float(self.tau_m_phys)
            ts = float(self.tau_s_phys)
            vt = float(self.v_thr_phys)
            tref = float(self.tau_ref_phys)
            wp = float(self.w_poi_phys)
            dt_snap = float(self.dt_ms)
            mg_i = max(0.0, float(self.mod_gain[idx]))
        v_scale = vt / 7.0
        bs_scale = math.sqrt((ts / tm) / 0.25)
        c_bs_eff = float(p["c_bs"]) * bs_scale
        c_res_eff = float(p["c_res"]) * bs_scale
        tb = max(0.05 * tm, min(1.5, max(0.05, float(p["tau_base_ms"]) / 20.0)) * tm)
        c_adapt_eff = max(0.0, float(p["c_adapt_tau"]))
        c_var_eff = max(0.01, float(p["c_var_scale"]))
        sigma_0_eff = min(0.15, max(0.005, float(p["sigma_0"])))
        k_peak = _synaptic_peak_factor(ts, tm)
        w_jh = float(np.float32(vt / k_peak))
        w_jm = float(np.float32(0.50 * w_jh))
        k_each = max(1, int(top_k) // 2)
        shown = exc_list[:k_each] + inh_list[:k_each]
        n_rem = (len(exc_list) + len(inh_list)) - len(shown)
        syn_lines = [
            f"        ({e['pre_idx']}, {e['weight_exact_mV']!r}, {e['delay_ms']}),  # {_san(e['pre_type'])}"
            for e in shown
        ]
        if n_rem > 0:
            syn_lines.append(f"        # ... plus {n_rem} additional coalesced synapses (summary view)")
        syn_block = "\n".join(syn_lines) if syn_lines else "        # no incoming recurrent synapses"
        ext_jh_line = "    dJh_ext += ext_lam\n" if wp >= w_jh else (
            f"    dJm_ext += {(((wp - w_jm) / (w_jh - w_jm)) ** 2)!r} * ext_lam\n" if wp > w_jm else ""
        )
        ext_block = (
            f"    ext_lam = max(0.0, float(sens_hz.get('{PORT_NAMES[p_id]}', 0.0))) * 1e-3\n"
            f"    dI += {wp!r} * zoh_1 * ext_lam\n"
            f"    dV += {(wp ** 2)!r} * zoh_2 * ext_lam\n"
            f"{ext_jh_line}"
            if p_id >= 0 else ""
        )
        py_code = (
            f"# Analytical single-neuron ODE summary for Neuron #{idx} (FlyWire root={info['root_id']})\n"
            f"# Type: {_san(info['primary_type'])} | Class: {_san(info['class'] or info['super_class'])} | Side: {_san(info['side'])} | NT: {_san(info['neurotransmitter'])}\n"
            f"# Module: {_san(info['exact_module'])}  |  Distilled Neuropil: {_san(info['readable_neuropil'])}\n"
            f"# Coalesced In-degree: {len(exc_list) + len(inh_list)} ({len(exc_list)} E, {len(inh_list)} I)  |  Out-degree: {int(out_mask.sum())}  |  mod_gain={mg_i!r}\n"
            f"from math import exp, expm1, sqrt\n"
            f"from fly_brain import brunel_sergi_siegert, poisson_overlap_jump\n"
            f"def step_neuron_{idx}(r_hist, g, gv, mu, var_v, sens_hz, dt={dt_snap!r}):\n"
            f"    \"\"\"Executable 1-tick single-neuron ODE step returning (rate_per_ms, g, gv, mu, var_v).\"\"\"\n"
            f"    # Top-{len(shown)} coalesced recurrent inputs: (pre_idx, weight_mV, delay_ticks)\n"
            f"    top_inputs = [\n{syn_block}\n    ]\n"
            f"    zoh_1 = {ts!r} * (-expm1(-dt / {ts!r}))\n"
            f"    zoh_2 = 0.5 * {ts!r} * (-expm1(-2.0 * dt / {ts!r}))\n"
            f"    w_jh, w_jm = {w_jh!r}, {w_jm!r}\n"
            f"    dI = dV = dJh_rec = dJm_rec = dJh_ext = dJm_ext = 0.0\n"
            f"    for pre, w, d in top_inputs:\n"
            f"        rp = r_hist(pre, d)\n"
            f"        if pre == {idx}:\n"
            f"            w_eff = w * exp(-max(0.0, {tref!r} - d * dt) / {ts!r})\n"
            f"            dI += w_eff * rp * zoh_1\n"
            f"            if w_eff >= w_jh: dJh_rec += rp\n"
            f"        else:\n"
            f"            dI += w * rp * zoh_1\n"
            f"            dV += (w * w) * rp * zoh_2\n"
            f"            if w >= w_jh: dJh_rec += rp\n"
            f"            elif w > w_jm: dJm_rec += (((w - w_jm) / (w_jh - w_jm)) ** 2) * rp\n"
            f"{ext_block}"
            f"    g = exp(-dt / {ts!r}) * g + dI\n"
            f"    gv = max(0.0, exp(-2.0 * dt / {ts!r}) * gv + dV)\n"
            f"    k_rel = min(0.85, (1.0 / {tb!r} + {c_adapt_eff!r} * r_hist({idx}, 1)) * dt)\n"
            f"    mu = max({(-25.0 * v_scale)!r}, mu + k_rel * (g - mu))\n"
            f"    var_v = max(0.0, exp(-2.0 * dt / {tb!r}) * var_v + (-expm1(-2.0 * dt / {tb!r})) * ({(ts / tm) * c_var_eff!r} * gv))\n"
            f"    mu_norm = mu / {v_scale!r}\n"
            f"    sg_norm = {sigma_0_eff!r} + sqrt(var_v) / {v_scale!r}\n"
            f"    r_sieg = brunel_sergi_siegert(mu_norm, sg_norm, tau_m={tm!r}, tau_ref={tref!r}, v_thr=7.0, c_bs={c_bs_eff!r}, c_res={c_res_eff!r})\n"
            f"    r_raw = poisson_overlap_jump(r_sieg, dJh_rec, dJm_rec, dJh_ext, dJm_ext, mu_norm, g=g, gv=gv, w_jump_thr=w_jh, w_poi={wp!r}, v_scale={v_scale!r}, tau_s={ts!r}, tau_ref={tref!r})\n"
            f"    r_out = max(0.0, min(1.0 / {tref!r}, r_raw * {mg_i!r}))\n"
            f"    return r_out, g, gv, mu, var_v\n"
        )
        return {**info, "in_degree": int(in_mask.sum()), "in_exc": len(exc_list), "in_inh": len(inh_list), "out_degree": int(out_mask.sum()), "top_exc_inputs": exc_list[:top_k], "top_inh_inputs": inh_list[:top_k], "python_code": py_code}


# =============================================================================
# 4. Distilled 30-Neuropil ODE (`SymbolicFlyBrain` lives in `symbolic_brain.py`)
# =============================================================================


class DistilledNeuropilODE:
    """Distilled 30-Neuropil (20 E + 10 I) Dale's-Law continuous ODE from plain JSON weights (~5.7 ms)."""

    _KEYS = ("K1", "K2", "tau_s", "tau_e", "tau_i", "W_se1", "W_se2", "W_ee", "W_ie_sub", "W_ie_sh",
             "W_si1", "W_si2", "W_ei", "W_ii_sub", "W_ii_sh", "W_eo", "W_so", "W_io_sub", "W_io_sh", "out_scale")

    def __init__(self, params_json: Optional[Union[str, Path]] = None):
        jp = Path(params_json) if params_json is not None else _default_distilled_json()
        raw = json.loads(jp.read_text())["params"]
        self.dt_internal_ms = float(raw.get("dt_ms", 2.0))
        sub_f = self.dt_internal_ms / 0.5
        sub_i = int(round(sub_f))
        if not math.isfinite(self.dt_internal_ms) or self.dt_internal_ms <= 0.0 or sub_i < 1 or abs(sub_f - sub_i) > 1e-6:
            raise ValueError(f"DistilledNeuropilODE dt_ms ({self.dt_internal_ms}) must be a positive multiple of 0.5 ms.")
        self._sub_05ms = sub_i
        n_p, n_e, n_i, n_o = len(PORT_NAMES), len(EXC_NEUROPILS), len(INH_NEUROPILS), len(RO_NAMES)
        expected_shapes = {
            "K1": (n_p,), "K2": (n_p,), "tau_s": (n_p,), "tau_e": (n_e,), "tau_i": (n_i,),
            "W_se1": (n_e, n_p), "W_se2": (n_e, n_p), "W_ee": (n_e, n_e),
            "W_ie_sub": (n_e, n_i), "W_ie_sh": (n_e, n_i),
            "W_si1": (n_i, n_p), "W_si2": (n_i, n_p), "W_ei": (n_i, n_e),
            "W_ii_sub": (n_i, n_i), "W_ii_sh": (n_i, n_i),
            "W_eo": (n_o, n_e), "W_so": (n_o, n_p), "W_io_sub": (n_o, n_i), "W_io_sh": (n_o, n_i),
            "out_scale": (n_o,),
        }
        self.A = {}
        for k in self._KEYS:
            if k not in raw:
                raise ValueError(f"Missing required DistilledNeuropilODE parameter {k!r}.")
            arr64 = np.asarray(raw[k], dtype=np.float64)
            if arr64.shape != expected_shapes[k]:
                raise ValueError(f"DistilledNeuropilODE parameter {k!r} must have shape {expected_shapes[k]}, got {arr64.shape}.")
            if not np.all(np.isfinite(arr64)):
                raise ValueError(f"DistilledNeuropilODE parameter {k!r} contains non-finite values.")
            if k in ("K1", "K2", "tau_s", "tau_e", "tau_i") and np.any(arr64 <= 0.0):
                raise ValueError(f"DistilledNeuropilODE parameter {k!r} must be strictly positive.")
            if (k.startswith("W_") or k == "out_scale") and np.any(arr64 < 0.0):
                raise ValueError(f"DistilledNeuropilODE parameter {k!r} must be non-negative (Dale's law).")
            self.A[k] = arr64
        # Exact dual-regime exponential coefficients in float64:
        # direct blend (`a * old + k * tgt`) for large decay (`a <= 0.5`), increment form (`old + k * (tgt - old)`) for small decay!
        self._a_s = np.exp(-self.dt_internal_ms / self.A["tau_s"])
        self._a_e = np.exp(-self.dt_internal_ms / self.A["tau_e"])
        self._a_i = np.exp(-self.dt_internal_ms / self.A["tau_i"])
        self._k_s = -np.expm1(-self.dt_internal_ms / self.A["tau_s"])
        self._k_e = -np.expm1(-self.dt_internal_ms / self.A["tau_e"])
        self._k_i = -np.expm1(-self.dt_internal_ms / self.A["tau_i"])
        if not (np.all(self._k_s > 0.0) and np.all(self._k_e > 0.0) and np.all(self._k_i > 0.0)):
            raise ValueError("DistilledNeuropilODE time constants are too large to resolve decay at dt_ms.")
        self._W = {k: self.A[k].T for k in self._KEYS if k.startswith("W_")}
        self.brake_gain = 1.0
        self.bitter_gain = 1.0
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.s1 = np.zeros(len(PORT_NAMES), dtype=np.float64)
            self.s2 = np.zeros(len(PORT_NAMES), dtype=np.float64)
            self._p1_prev = np.zeros(len(PORT_NAMES), dtype=np.float64)
            self._p2_prev = np.zeros(len(PORT_NAMES), dtype=np.float64)
            self.e = np.zeros(len(EXC_NEUROPILS), dtype=np.float64)
            self.inh = np.zeros(len(INH_NEUROPILS), dtype=np.float64)
            self.last_endocrine = 0.0

    @staticmethod
    def _exp_relax(old: np.ndarray, tgt: np.ndarray, a: np.ndarray, k: np.ndarray) -> np.ndarray:
        return np.where(a <= 0.5, a * old + k * tgt, old + k * (tgt - old))

    def _substep_2ms(self, s_vec_hz: np.ndarray) -> np.ndarray:
        u64 = np.maximum(0.0, np.asarray(s_vec_hz, dtype=np.float64)) * (1.0 / 200.0)
        K1, K2, W = self.A["K1"], self.A["K2"], self._W
        phi1 = u64 / (K1 + u64)
        with np.errstate(over="ignore", divide="ignore"):
            r2 = np.where(u64 > 0.0, K2 / u64, np.inf)
            phi2 = 1.0 / (1.0 + r2 * r2)
        s1_n = self._exp_relax(self.s1, self._p1_prev, self._a_s, self._k_s)
        s2_n = self._exp_relax(self.s2, self._p2_prev, self._a_s, self._k_s)
        btg, brg = float(self.bitter_gain), float(self.brake_gain)
        with np.errstate(over="ignore"):
            gains_ok = (
                math.isfinite(btg) and btg >= 0.0 and bool(np.isfinite(np.float32(btg)))
                and math.isfinite(brg) and brg >= 0.0 and bool(np.isfinite(np.float32(brg)))
            )
        if not gains_ok:
            raise ValueError(f"bitter_gain ({btg!r}) and brake_gain ({brg!r}) must be finite non-negative float32 values.")
        ie = self.inh.copy()
        ie[0] *= btg
        ie[1:] *= brg
        e_inf = np.maximum(0.0, s1_n @ W["W_se1"] + s2_n @ W["W_se2"] + self.e @ W["W_ee"] - ie @ W["W_ie_sub"]) / (1.0 + ie @ W["W_ie_sh"])
        i_inf = np.maximum(0.0, s1_n @ W["W_si1"] + s2_n @ W["W_si2"] + self.e @ W["W_ei"] - ie @ W["W_ii_sub"]) / (1.0 + ie @ W["W_ii_sh"])
        e_n = self._exp_relax(self.e, e_inf, self._a_e, self._k_e)
        inh_n = self._exp_relax(self.inh, i_inf, self._a_i, self._k_i)
        ie2 = inh_n.copy()
        ie2[0] *= btg
        ie2[1:] *= brg
        out = np.maximum(0.0, e_n @ W["W_eo"] + s1_n @ W["W_so"] - ie2 @ W["W_io_sub"]) / (1.0 + ie2 @ W["W_io_sh"])
        with np.errstate(over="ignore"):
            scaled = out * self.A["out_scale"]
            scaled32 = scaled.astype(np.float32)
        if not (np.all(np.isfinite(e_n)) and np.all(np.isfinite(inh_n)) and np.all(np.isfinite(scaled32))):
            raise ValueError("DistilledNeuropilODE state or readout overflowed float32.")
        self.s1, self.s2 = s1_n, s2_n
        self._p1_prev, self._p2_prev = phi1, phi2
        self.e, self.inh = e_n, inh_n
        return scaled

    def _step_with_endocrine(self, sens_hz: Dict[str, float], dt_ms: float = 10.0) -> Tuple[float, float, float, float, str]:
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms}.")
        if dt_ms == 0.0:
            with self._lock:
                self.last_endocrine = 0.0
            return 0.0, 0.0, 0.0, 0.0, "REST"
        n_sub_f = dt_ms / self.dt_internal_ms
        n_sub = int(round(n_sub_f))
        if n_sub < 1 or abs(n_sub_f - n_sub) > 1e-6:
            raise ValueError(f"dt_ms ({dt_ms}) must be a positive integer multiple of internal clock {self.dt_internal_ms} ms.")
        unknown_keys = [k for k in sens_hz if k not in PORT_NAMES]
        if unknown_keys:
            raise ValueError(f"Unknown stimulus port(s): {unknown_keys}; expected subset of {PORT_NAMES}.")
        raw_vals = [float(sens_hz.get(k, 0.0)) for k in PORT_NAMES]
        if not all(math.isfinite(v) for v in raw_vals):
            raise ValueError("sens_hz contains non-finite values.")
        with np.errstate(over="ignore"):
            s_vec = np.array([max(0.0, v) for v in raw_vals], dtype=np.float32)
        if not np.all(np.isfinite(s_vec)):
            raise ValueError("sens_hz overflows float32.")
        canon_sens = {k: float(s_vec[i]) for i, k in enumerate(PORT_NAMES)}
        with self._lock:
            acc = np.zeros(len(RO_NAMES), dtype=np.float64)
            for _ in range(n_sub):
                acc += self._substep_2ms(s_vec)
            with np.errstate(over="ignore"):
                acc32 = acc.astype(np.float32)
            if not np.all(np.isfinite(acc32)):
                raise ValueError("DistilledNeuropilODE accumulated step readout overflowed float32.")
            dl, dr, mot, endo = (float(acc32[i]) for i in range(4))
            self.last_endocrine = endo
        return dl, dr, mot, endo, _classify_behaviour(canon_sens, dl, dr, mot, window_ms=float(dt_ms))

    def step(self, sens_hz: Dict[str, float], dt_ms: float = 10.0) -> Tuple[float, float, float, str]:
        dl, dr, mot, _, beh = self._step_with_endocrine(sens_hz, dt_ms=dt_ms)
        return dl, dr, mot, beh

    def run_waves(self, waves: Dict[str, np.ndarray], bin_steps: int = 20) -> Dict[str, object]:
        if not waves:
            raise ValueError("waves dict must be non-empty.")
        unknown_keys = [k for k in waves if k not in PORT_NAMES]
        if unknown_keys:
            raise ValueError(f"Unknown stimulus port(s) in waves: {unknown_keys}; expected subset of {PORT_NAMES}.")
        sub = self._sub_05ms
        if isinstance(bin_steps, bool) or not isinstance(bin_steps, (int, np.integer)):
            raise ValueError(f"DistilledNeuropilODE.run_waves requires bin_steps to be a positive integer multiple of {sub}, got {bin_steps}.")
        bin_steps = int(bin_steps)
        if bin_steps <= 0 or (bin_steps % sub != 0):
            raise ValueError(f"DistilledNeuropilODE.run_waves requires bin_steps to be a positive integer multiple of {sub}, got {bin_steps}.")
        T = len(next(iter(waves.values())))
        if T % bin_steps != 0:
            raise ValueError(f"Wave length T={T} must be an exact multiple of bin_steps={bin_steps} so no requested simulation time is truncated.")
        for k, arr in waves.items():
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim != 1 or len(a) != T:
                raise ValueError(f"Wave {k!r} must be 1D of length {T}, got shape {a.shape}.")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"Wave {k!r} contains non-finite values.")
        n_bins, T2 = T // bin_steps, T // sub
        with self._lock:
            self.reset()
            if n_bins == 0:
                return {"motor_bins": np.zeros((0, len(RO_NAMES)), dtype=np.float32), "behavioural_modes": [], "spiking_neurons_used": 0, "backend": "distilled"}
            S_2ms = np.zeros((T2, len(PORT_NAMES)), dtype=np.float32)
            for i, k in enumerate(PORT_NAMES):
                if k in waves:
                    S_2ms[:, i] = np.maximum(0.0, np.asarray(waves[k], dtype=np.float64)).reshape(T2, sub).mean(axis=1).astype(np.float32)
            bs2 = bin_steps // sub
            mot_acc = np.zeros((n_bins, len(RO_NAMES)), dtype=np.float64)
            for t in range(T2):
                mot_acc[t // bs2] += self._substep_2ms(S_2ms[t])
            with np.errstate(over="ignore"):
                mot_bins = mot_acc.astype(np.float32)
            if not np.all(np.isfinite(mot_bins)):
                raise ValueError("DistilledNeuropilODE binned readout overflowed float32.")
            self.last_endocrine = float(mot_bins[-1, 3]) if n_bins > 0 else 0.0
        win_ms = float(bin_steps) * 0.5
        modes = [
            _classify_behaviour({k: float(np.maximum(0.0, np.asarray(waves[k][b * bin_steps:(b + 1) * bin_steps], dtype=np.float64)).mean()) if k in waves else 0.0 for k in PORT_NAMES},
                                float(mot_bins[b, 0]), float(mot_bins[b, 1]), float(mot_bins[b, 2]), window_ms=win_ms)
            for b in range(n_bins)
        ]
        return {"motor_bins": mot_bins, "behavioural_modes": modes, "spiking_neurons_used": 0, "backend": "distilled"}


# =============================================================================
# 5. Unified Facade (`FlyBrainODE`) & Self-Verification CLI
# =============================================================================

ExactWholeBrainODE = FullGraphODE  # backwards-compatible alias


class FlyBrainODE:
    """Unified interface across `full`, `distilled`, `symbolic`, and `high_level_symbolic`."""

    def __init__(
        self,
        mode: str = "full",
        backend: str = "auto",
        flywire_npz: Optional[Union[str, Path]] = None,
        distilled_json: Optional[Union[str, Path]] = None,
        langevin_scale: float = 0.0,
        seed: int = 12345,
    ):
        valid_modes = ("full", "exact", "distilled", "symbolic", "readable", "high_level_symbolic")
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {valid_modes}.")
        self.default_mode = "full" if mode == "exact" else ("symbolic" if mode == "readable" else mode)
        self._full_kwargs = dict(flywire_npz=flywire_npz, backend=backend, langevin_scale=langevin_scale, seed=seed)
        self._distilled_json = distilled_json
        self._init_lock = threading.RLock()
        self._symbolic: Optional[SymbolicFlyBrain] = SymbolicFlyBrain() if self.default_mode == "symbolic" else None
        self._high_level: Optional[HighLevelSymbolicBrain] = HighLevelSymbolicBrain() if self.default_mode == "high_level_symbolic" else None
        self._distilled: Optional[DistilledNeuropilODE] = DistilledNeuropilODE(distilled_json) if self.default_mode == "distilled" else None
        self._full: Optional[FullGraphODE] = FullGraphODE(**self._full_kwargs) if self.default_mode == "full" else None

    def _get_symbolic(self) -> SymbolicFlyBrain:
        if self._symbolic is None:
            with self._init_lock:
                if self._symbolic is None:
                    self._symbolic = SymbolicFlyBrain()
        return self._symbolic

    def _get_high_level(self) -> HighLevelSymbolicBrain:
        if self._high_level is None:
            with self._init_lock:
                if self._high_level is None:
                    self._high_level = HighLevelSymbolicBrain()
        return self._high_level

    def _get_distilled(self) -> DistilledNeuropilODE:
        if self._distilled is None:
            with self._init_lock:
                if self._distilled is None:
                    self._distilled = DistilledNeuropilODE(self._distilled_json)
        return self._distilled

    def _get_full(self) -> FullGraphODE:
        if self._full is None:
            with self._init_lock:
                if self._full is None:
                    self._full = FullGraphODE(**self._full_kwargs)
        return self._full

    @property
    def symbolic(self) -> SymbolicFlyBrain:
        return self._get_symbolic()

    @symbolic.setter
    def symbolic(self, val: Optional[SymbolicFlyBrain]) -> None:
        with self._init_lock:
            self._symbolic = val

    @property
    def high_level(self) -> HighLevelSymbolicBrain:
        return self._get_high_level()

    @high_level.setter
    def high_level(self, val: Optional[HighLevelSymbolicBrain]) -> None:
        with self._init_lock:
            self._high_level = val

    @property
    def distilled(self) -> Optional[DistilledNeuropilODE]:
        return self._distilled

    @distilled.setter
    def distilled(self, val: Optional[DistilledNeuropilODE]) -> None:
        with self._init_lock:
            self._distilled = val

    @property
    def full(self) -> Optional[FullGraphODE]:
        return self._full

    @full.setter
    def full(self, val: Optional[FullGraphODE]) -> None:
        with self._init_lock:
            self._full = val

    @property
    def exact(self) -> Optional[FullGraphODE]:
        return self._full

    def reset(self) -> None:
        with self._init_lock:
            sym, hl, dist, full = self._symbolic, self._high_level, self._distilled, self._full
        if sym is not None:
            sym.reset()
        if hl is not None:
            hl.reset()
        if dist is not None:
            dist.reset()
        if full is not None:
            full.reset()

    def step(
        self,
        sensory_hz: Dict[str, float],
        opto_stim: Optional[Union[str, Sequence[int], np.ndarray]] = None,
        opto_hz: float = 0.0,
        dt_ms: float = 10.0,
    ) -> BrainStepOutput:
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms}.")
        opto_hz_f = float(opto_hz)
        with np.errstate(over="ignore"):
            opto_ok = math.isfinite(opto_hz_f) and bool(np.isfinite(np.float32(opto_hz_f)))
        if not opto_ok:
            raise ValueError(f"opto_hz must be finite float32, got {opto_hz!r}.")
        if dt_ms == 0.0:
            return BrainStepOutput(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "REST")
        if self.default_mode != "full" and opto_stim is not None and opto_hz_f != 0.0:
            raise ValueError(f"opto_stim is only supported in mode='full', not mode={self.default_mode!r}.")
        if self.default_mode == "high_level_symbolic":
            dl, dr, mot, endo, beh = self._get_high_level()._step_with_endocrine(sensory_hz, dt_ms=dt_ms)
            return BrainStepOutput(dl, dr, mot, endo, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, beh)
        if self.default_mode == "distilled":
            dl, dr, mot, endo, beh = self._get_distilled()._step_with_endocrine(sensory_hz, dt_ms=dt_ms)
            return BrainStepOutput(dl, dr, mot, endo, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, beh)
        if self.default_mode == "symbolic":
            dl, dr, mot, endo, beh = self._get_symbolic()._step_with_endocrine(sensory_hz, dt_ms=dt_ms)
            return BrainStepOutput(dl, dr, mot, endo, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, beh)
        full = self._get_full()
        unknown_keys = [k for k in sensory_hz if k not in PORT_NAMES]
        if unknown_keys:
            raise ValueError(f"Unknown stimulus port(s): {unknown_keys}; expected subset of {PORT_NAMES}.")
        n_sub_f = dt_ms / full.dt_ms
        n_sub = int(round(n_sub_f))
        if n_sub < 1 or abs(n_sub_f - n_sub) > 1e-6:
            raise ValueError(f"dt_ms ({dt_ms}) must be a positive integer multiple of full ODE step {full.dt_ms} ms.")
        raw_vals = [float(sensory_hz.get(k, 0.0)) for k in PORT_NAMES]
        if not all(math.isfinite(v) for v in raw_vals):
            raise ValueError("sensory_hz contains non-finite values.")
        with np.errstate(over="ignore"):
            s_vec = np.array([max(0.0, v) for v in raw_vals], dtype=np.float32)
        if not np.all(np.isfinite(s_vec)):
            raise ValueError("sensory_hz overflows float32.")
        canon_sens = {k: float(s_vec[i]) for i, k in enumerate(PORT_NAMES)}
        ext_idx = full._resolve_indices(opto_stim) if (opto_stim is not None and opto_hz_f > 0.0) else None
        ext_hz = np.full(len(ext_idx), opto_hz_f, dtype=np.float32) if ext_idx is not None else None
        ro_acc = np.zeros(len(RO_NAMES), dtype=np.float64)
        with full._lock:
            for _ in range(n_sub):
                ro_acc += full.step_raw(s_vec, ext_idx=ext_idx, ext_hz=ext_hz)
            nr = full.get_named_rates_hz()
        dl, dr, mot, endo = (float(ro_acc[i]) for i in range(4))
        return BrainStepOutput(dl, dr, mot, endo, nr["proboscis_MN"], nr["DN_escape"], nr["DN_groom_ant"], nr["MDN_back"], nr["DNa01_02_L"], nr["DNa01_02_R"], _classify_behaviour(canon_sens, dl, dr, mot, window_ms=float(dt_ms)))

    def run(
        self,
        stim: Dict[str, Union[float, int, np.ndarray]],
        mode: Optional[str] = None,
        bin_steps: int = 20,
        duration_ms: float = 250.0,
    ) -> Dict[str, object]:
        if not math.isfinite(duration_ms) or duration_ms < 0.0:
            raise ValueError(f"duration_ms must be finite and non-negative, got {duration_ms}.")
        m = mode or self.default_mode
        if m not in ("high_level_symbolic", "symbolic", "readable", "distilled", "full", "exact"):
            raise ValueError(f"Unknown mode {m!r}.")
        unknown_keys = [k for k in stim if k not in PORT_NAMES]
        if unknown_keys:
            raise ValueError(f"Unknown stimulus port(s): {unknown_keys}; expected subset of {PORT_NAMES}.")
        seq_lens = [len(stim[k]) for k in PORT_NAMES if k in stim and isinstance(stim[k], (np.ndarray, list, tuple))]
        if seq_lens:
            if len(set(seq_lens)) != 1:
                raise ValueError(f"Stimulus waveforms have mismatched lengths: {seq_lens}.")
            T = seq_lens[0]
        else:
            T_f = duration_ms * 2.0
            T = int(round(T_f))
            if abs(T_f - T) > 1e-6:
                raise ValueError(f"duration_ms ({duration_ms}) must be an exact multiple of 0.5 ms.")
        waves: Dict[str, np.ndarray] = {}
        for k in PORT_NAMES:
            v = stim.get(k, 0.0)
            if isinstance(v, (np.ndarray, list, tuple)):
                a = np.asarray(v, dtype=np.float32)
                if a.ndim != 1 or len(a) != T:
                    raise ValueError(f"Wave {k!r} must be 1D of length {T}, got shape {a.shape}.")
                if not np.all(np.isfinite(a)):
                    raise ValueError(f"Wave {k!r} contains non-finite values.")
                waves[k] = a
            else:
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"Stimulus {k!r} must be finite, got {fv}.")
                waves[k] = np.full(T, fv, dtype=np.float32)
        if m == "high_level_symbolic":
            out = self._get_high_level().run_waves(waves, bin_steps=bin_steps)
        elif m in ("symbolic", "readable"):
            out = self._get_symbolic().run_waves(waves, bin_steps=bin_steps)
        elif m == "distilled":
            out = self._get_distilled().run_waves(waves, bin_steps=bin_steps)
        else:
            out = self._get_full().run_waves(waves, bin_steps=bin_steps)
        mb = out["motor_bins"]
        out["totals"] = {name: round(float(mb[:, i].sum(dtype=np.float64)), 2) for i, name in enumerate(RO_NAMES)}
        return out

    def run_optogenetics(self, stim: Union[str, Sequence[int], np.ndarray], hz: float = 200.0, silence: Optional[Union[str, Sequence[int], np.ndarray]] = None, dur_ms: int = 250) -> Dict[str, float]:
        full = self._full
        if full is None:
            raise RuntimeError("Optogenetics requires `mode='full'`.")
        return full.run_optogenetics(stim=stim, hz=hz, silence=silence, dur_ms=dur_ms)

    def silence_neurons(self, target: Union[str, Sequence[int], np.ndarray]) -> int:
        full = self._full
        if full is None:
            raise RuntimeError("Neuron-level silencing requires `mode='full'`.")
        idx = full._resolve_indices(target)
        with full._lock:
            full.mod_gain[idx] = 0.0
            full.sync_mod_gain()
        return int(len(idx))

    def set_biophysics(self, tau_m: float = 20.0, tau_s: float = 5.0, v_thr: float = 7.0, tau_ref: float = 2.2, w_poi: float = 68.75) -> None:
        full = self._full
        if full is None:
            raise RuntimeError("Biophysics configuration requires `mode='full'`.")
        full.set_biophysics(tau_m=tau_m, tau_s=tau_s, v_thr=v_thr, tau_ref=tau_ref, w_poi=w_poi)

    def decompile_neuron(self, target: Union[int, str], top_k: int = 8) -> Dict[str, object]:
        full = self._full
        if full is None:
            raise RuntimeError("1-to-1 neuron inspection requires `mode='full'`.")
        return full.decompile_neuron(target=target, top_k=top_k)

    def restore_all(self) -> None:
        with self._init_lock:
            sym, hl, dist, full = self._symbolic, self._high_level, self._distilled, self._full
        if sym is not None:
            with sym._lock:
                sym.brake_gain = sym.bitter_gain = 1.0
        if hl is not None:
            with hl._lock:
                hl.brake_gain = hl.bitter_gain = 1.0
        if dist is not None:
            with dist._lock:
                dist.brake_gain = dist.bitter_gain = 1.0
        if full is not None:
            with full._lock:
                full.mod_gain[:] = 1.0
                full.sync_mod_gain()

    @staticmethod
    def cx_compass_steering(heading_deg: float, goal_deg: float) -> Dict[str, object]:
        h_f, g_f = float(heading_deg), float(goal_deg)
        if not (math.isfinite(h_f) and math.isfinite(g_f)):
            raise ValueError(f"heading_deg ({heading_deg!r}) and goal_deg ({goal_deg!r}) must be finite.")
        h_mod = math.fmod(h_f, 360.0)
        g_mod = math.fmod(g_f, 360.0)
        delta_deg = (h_mod - g_mod + 62.0) % 360.0
        turn_bias = 1.7 * math.sin(math.radians(delta_deg)) + 2.0
        direction = "TURN_LEFT" if (turn_bias - 2.0) > 0.15 else ("TURN_RIGHT" if (turn_bias - 2.0) < -0.15 else "HOLD_HEADING")
        return {"heading_deg": h_f, "goal_deg": g_f, "lal_turn_bias": round(turn_bias, 3), "steering_direction": direction}


WholeFlyBrain = FlyBrainODE


def _run_self_verify(check_numpy_parity: bool = True) -> None:
    print("=" * 76)
    print("  FlyBrainODE — Zero-Spiking ODE Reduction of the FlyWire-783 Connectome")
    print("=" * 76)
    T = 500
    t = np.linspace(0.0, 1.0, T)
    w_silent = {k: np.zeros(T, dtype=np.float32) for k in PORT_NAMES}
    w_mm = {k: np.zeros(T, dtype=np.float32) for k in PORT_NAMES}
    w_mm["sugar"] = (160.0 * ((t > 0.10) & (t < 0.80))).astype(np.float32)
    w_mm["vis_looming"] = (180.0 * ((t > 0.45) & (t < 0.75))).astype(np.float32)

    def _check(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)

    # Always test zero-connectome modes first (verify BOTH exact silence AND nonzero stimulus-specific response!)
    hl = FlyBrainODE(mode="high_level_symbolic")
    _check(float(hl.run(w_silent)["motor_bins"].sum()) == 0.0, "High-level silent not zero")
    t0 = time.time()
    r_hl = hl.run(w_mm)
    _check(float(r_hl["motor_bins"].sum()) > 10.0 and float(r_hl["totals"]["motor"]) > 1.0, "High-level driven response vacuous")
    print(f"[0] High-Level Symbolic ODE: PASS (silent=0.0, {(time.time() - t0)*1000:.2f} ms, 0 matrices, 115 const)")

    sym = FlyBrainODE(mode="symbolic")
    _check(float(sym.run(w_silent)["motor_bins"].sum()) == 0.0, "Symbolic silent not zero")
    t0 = time.time()
    r_sym = sym.run(w_mm)
    _check(float(r_sym["motor_bins"].sum()) > 10.0 and float(r_sym["totals"]["motor"]) > 1.0, "Symbolic driven response vacuous")
    print(f"[1] Symbolic 9-comp ODE    : PASS (silent=0.0, {(time.time() - t0)*1000:.2f} ms, 0 external data files)")

    dist = FlyBrainODE(mode="distilled")
    _check(float(dist.run(w_silent)["motor_bins"].sum()) == 0.0, "Distilled silent not zero")
    t0 = time.time()
    r_dist = dist.run(w_mm)
    _check(float(r_dist["motor_bins"].sum()) > 10.0 and float(r_dist["totals"]["motor"]) > 1.0, "Distilled driven response vacuous")
    print(f"[2] Distilled 30-NP ODE    : PASS (silent=0.0, {(time.time() - t0)*1000:.2f} ms, plain JSON weights)")

    npz = _default_flywire_npz()
    if not npz.exists():
        print(f"[!] {npz} not found - run `python3 scripts/fetch_flywire.py` to also verify 139,255n full mode.")
        print("=" * 76)
        return

    t0 = time.time()
    brain = FlyBrainODE(mode="full", backend="auto")
    print(f"[3] Loaded Full 139k ODE   : PASS (backend={brain.full.backend}, {brain.full.n:,d}n, {brain.full.nnz:,d} edges, {time.time() - t0:.2f}s)")
    _check(float(brain.run(w_silent)["motor_bins"].sum()) == 0.0, "Full silent not zero")
    t0 = time.time()
    r_auto = brain.run(w_mm)
    mb_a = r_auto["motor_bins"]
    r_ed = float(np.corrcoef(mb_a[2:].ravel(), r_dist["motor_bins"][2:].ravel())[0, 1])
    _check(r_ed > 0.96, f"Distilled vs full drift: r={r_ed}")
    print(f"[4] Full Rollout & Parity  : PASS ({r_auto['backend']}, {(time.time() - t0)*1000:.1f} ms, distilled-vs-full r={r_ed:.4f})")

    skipped_checks: List[str] = []
    if check_numpy_parity:
        if brain.full.backend == "cpp":
            brain_np = FlyBrainODE(mode="full", backend="numpy")
            t0 = time.time()
            r_np = brain_np.run(w_mm)
            a, b = mb_a[2:].ravel(), r_np["motor_bins"][2:].ravel()
            r_par = float(np.corrcoef(a, b)[0, 1])
            rel_par = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-6))
            _check(r_par > 0.999 and rel_par < 0.015, f"C++ vs NumPy parity failed: r={r_par}, rel={rel_par}")
            print(f"[5] Pure-NumPy vs C++      : PASS (r={r_par:.6f}, rel={rel_par:.5f}, {(time.time() - t0)*1000:.0f} ms)")
        else:
            skipped_checks.append("Pure-NumPy vs C++ parity (cpp/flybrain_ode.so not built; run `make build`)")
            print("[5] Pure-NumPy vs C++      : SKIPPED (cpp/flybrain_ode.so not built; run `make build`)")
    else:
        skipped_checks.append("Pure-NumPy vs C++ parity (--fast)")
        print("[5] Pure-NumPy vs C++      : SKIPPED (--fast)")

    opto_sug = brain.run_optogenetics("sugar", hz=200.0)
    opto_bit = brain.run_optogenetics(np.concatenate([brain.full.sens_ports["sugar"], brain.full.sens_ports["bitter"]]), hz=200.0)
    opto_mdn = brain.run_optogenetics("MDN_back", hz=200.0)
    _check(opto_sug["proboscis_MN"] > 20.0 and opto_bit["proboscis_MN"] < opto_sug["proboscis_MN"] and opto_mdn["MDN_back"] > 100.0, "Optogenetics checks failed")
    print(f"[6] Shiu 2024 Optogenetics : PASS (Sugar={opto_sug['proboscis_MN']:.1f} Hz, +Bitter={opto_bit['proboscis_MN']:.1f} Hz, MDN={opto_mdn['MDN_back']:.1f} Hz)")

    dec = brain.decompile_neuron("DNp02")
    _check(bool(dec["exact_module"]) and "def step_neuron_" in dec["python_code"], "decompile_neuron failed")
    ns_dec: Dict[str, object] = {}
    exec(compile(dec["python_code"], "<decompiled_neuron>", "exec"), ns_dec)
    fn_dec = ns_dec[f"step_neuron_{dec['index']}"]
    r0, g0, gv0, mu0, vv0 = fn_dec(lambda _pre, _d: 0.0, 0.0, 0.0, 0.0, 0.0, {})
    _check(r0 == 0.0 and g0 == 0.0 and gv0 == 0.0 and mu0 == 0.0 and vv0 == 0.0, "decompile_neuron rest execution failed")
    print(f"[7] 1-to-1 Inspector DNp02 : PASS (idx={dec['index']}, in={dec['in_degree']}, mod={dec['exact_module']})")
    print("=" * 76)
    if skipped_checks:
        print(f"  EXECUTED CHECKS PASSED ({len(skipped_checks)} SKIPPED: {'; '.join(skipped_checks)})")
    else:
        print("  ALL VERIFICATION CHECKS PASSED!")
    print("=" * 76)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FlyBrainODE: Zero-Spiking ODE Reduction of the FlyWire-783 LIF Connectome")
    ap.add_argument("--verify", action="store_true", help="Run full self-verification suite")
    ap.add_argument("--fast", action="store_true", help="Skip pure-NumPy parity check")
    ap.add_argument("--decompile", type=str, default=None, help="Print 1-to-1 zero-spiking ODE summary for a neuron index, root_id, or cell type")
    args = ap.parse_args()
    if args.decompile is not None:
        print(FlyBrainODE(mode="full").decompile_neuron(args.decompile)["python_code"])
    elif args.verify or args.fast:
        _run_self_verify(check_numpy_parity=not args.fast)
    else:
        ap.print_help()
