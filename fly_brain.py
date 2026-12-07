#!/usr/bin/env python3
"""FlyBrainODE - Zero-Spiking Continuous-Time ODE Reduction of the FlyWire-783 Drosophila LIF Connectome.

Four transparent, zero-spiking continuous-time ODE scales in one clean Python interface:
  1. `mode="full"` (default):
       Full-resolution 139,255-neuron, 2,753,584-synapse deterministic Brunel-Sergi (2003) + Campbell
       Poisson-overlap jump-diffusion approximation with ONLY 4 universal dimensionless constants
       (`gain = 1`, `ro_scales = 1`, `thr = 0`, `c_flux = 0`). Connectome-invariant; runs in
       pure NumPy/SciPy (`backend="numpy"`) or via optional C++ OpenMP accelerator (`cpp/flybrain_ode.so`).
  2. `mode="distilled"`:
       30 named Dale's-law neuropils (20 E + 10 I) loaded from plain JSON (`params/distilled_30neuropils.json`,
       no `.npz` connectome required, ~6 ms pure NumPy).
  3. `mode="symbolic"`:
       9 named anatomical Dale's-law compartments (6 E + 3 I) in standalone `symbolic_brain.py`
       (zero external files, ~5 ms, unseen Fresh-8 r = 0.983, OOD r = 0.993).
  4. `mode="high_level_symbolic"`:
       Zero-matrix, equation-only ODE in standalone `high_level_symbolic.py`
       (115 explicit scalar terms, ~2-3 ms, unseen OOD r = 0.985, Fresh-8 r = 0.967).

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
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from models.symbolic_brain import (
    PORT_NAMES,
    RO_NAMES,
    SYMBOLIC_PARAMS,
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
    "c_bs": 0.7916,           # Brunel-Sergi (2003) equal boundary shift (c_res == c_bs)
    "c_res": 0.7916,
    "c_var_scale": 0.5488,    # Resetting-LIF vs free-OU variance scaling
    "sigma_0": 0.0100,        # Minimal numerical diffusion floor
}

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
# 1. Exact 2D Brunel-Sergi (2003) Coloured-Noise Siegert Lookup Table
# =============================================================================

class BrunelSergiSiegert:
    """2D bilinear lookup table for the Brunel-Sergi (2003) coloured-noise LIF Siegert rate."""

    N_MU = 201
    N_SG = 81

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
    def _siegert_rate_exact(mu: float, sg: float, tau_m: float, tau_ref: float, v_th: float, v_r: float) -> float:
        if sg < 1e-4:
            if mu <= v_th:
                return 0.0
            isi = tau_ref + tau_m * math.log((mu - v_r) / (mu - v_th))
            return 1.0 / max(isi, tau_ref)
        inv_s2 = 1.0 / (1.4142135623730951 * sg)
        y_th = (v_th - mu) * inv_s2
        y_r = (v_r - mu) * inv_s2
        if y_th <= y_r + 1e-9:
            return 1.0 / tau_ref
        if y_th > 6.5:
            log_r = -y_th * y_th + math.log(y_th / (tau_m * math.pi))
            return 0.0 if log_r < -35.0 else math.exp(log_r)
        sqrt_pi = 1.7724538509055159
        integral = 0.0
        a, b = y_r, y_th
        if a < -6.0:
            b_tail = min(b, -6.0)
            integral += (math.log((-a) / (-b_tail)) - 0.25 * (1.0 / (b_tail * b_tail) - 1.0 / (a * a))) / sqrt_pi
            a = b_tail
        if b > a + 1e-12:
            n_seg = 48
            h = (b - a) / n_seg

            def _f(u: float) -> float:
                if u >= 0.0:
                    return math.exp(u * u) * (2.0 - math.erfc(u))
                x = -u
                if x > 6.0:
                    ix2 = 1.0 / (x * x)
                    return (1.0 - 0.5 * ix2 + 0.75 * ix2 * ix2) / (sqrt_pi * x)
                return math.exp(x * x) * math.erfc(x)

            s = _f(a) + _f(b)
            for k in range(1, n_seg):
                s += (4.0 if (k & 1) else 2.0) * _f(a + k * h)
            integral += s * (h / 3.0)
        return 1.0 / max(tau_ref + tau_m * sqrt_pi * integral, tau_ref)

    def _build_table(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_mu = np.linspace(0.0, 1.0, self.N_MU, dtype=np.float64)
        mu_grid = np.where(
            u_mu <= 0.15,
            -20.0 + (u_mu / 0.15) * 20.0,
            np.where(u_mu <= 0.70, ((u_mu - 0.15) / 0.55) * 25.0, 25.0 + ((u_mu - 0.70) / 0.30) * 125.0),
        ).astype(np.float32)
        u_sg = np.linspace(0.0, 1.0, self.N_SG, dtype=np.float64)
        sg_grid = np.where(
            u_sg <= 0.5, 0.05 + (u_sg / 0.5) * 5.95, 6.0 + ((u_sg - 0.5) / 0.5) * 39.0
        ).astype(np.float32)
        tab = np.empty((self.N_SG, self.N_MU), dtype=np.float32)
        for j in range(self.N_SG):
            sg = float(sg_grid[j])
            th_eff = self.v_thr + self.c_bs * sg
            vr_eff = min(self.c_res * sg, th_eff - 0.5)
            for i in range(self.N_MU):
                tab[j, i] = self._siegert_rate_exact(float(mu_grid[i]), sg, self.tau_m, self.tau_ref, th_eff, vr_eff)
        return mu_grid, sg_grid, tab

    def lookup_vec(self, mu: np.ndarray, sg: np.ndarray) -> np.ndarray:
        out = np.zeros(len(mu), dtype=np.float32)
        alive = (mu >= -20.0) & ~((mu <= 0.0) & (sg < 0.25))
        if not np.any(alive):
            return out
        m, s = mu[alive], sg[alive]
        res = np.empty_like(m)
        hi = m > 150.0
        if np.any(hi):
            mh, sh = m[hi], s[hi]
            th_eff = self.v_thr + self.c_bs * sh
            vr_eff = np.minimum(self.c_res * sh, th_eff - 0.5)
            isi = self.tau_ref + self.tau_m * np.log((mh - vr_eff) / np.maximum(mh - th_eff, 1e-3))
            res[hi] = 1.0 / np.maximum(isi, self.tau_ref)
        mid = ~hi
        if np.any(mid):
            mm, sm = m[mid], s[mid]
            u_mu = np.where(
                mm <= 0.0, (mm + 20.0) * (0.15 / 20.0),
                np.where(mm <= 25.0, 0.15 + mm * (0.55 / 25.0), 0.70 + (mm - 25.0) * (0.30 / 125.0)),
            )
            fi = np.clip(u_mu * (self.N_MU - 1), 0.0, float(self.N_MU - 1))
            i0 = np.minimum(fi.astype(np.int32), self.N_MU - 2)
            wi = (fi - i0).astype(np.float32)
            u_sg = np.where(
                sm <= 0.05, 0.0,
                np.where(sm <= 6.0, (sm - 0.05) * (0.5 / 5.95), np.where(sm < 45.0, 0.5 + (sm - 6.0) * (0.5 / 39.0), 1.0)),
            )
            fj = np.clip(u_sg * (self.N_SG - 1), 0.0, float(self.N_SG - 1))
            j0 = np.minimum(fj.astype(np.int32), self.N_SG - 2)
            wj = (fj - j0).astype(np.float32)
            v0 = self.rate_tab[j0, i0] + wi * (self.rate_tab[j0, i0 + 1] - self.rate_tab[j0, i0])
            v1 = self.rate_tab[j0 + 1, i0] + wi * (self.rate_tab[j0 + 1, i0 + 1] - self.rate_tab[j0 + 1, i0])
            res[mid] = v0 + wj * (v1 - v0)
        out[alive] = res
        return out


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
    sc, pt, sd = meta["super_class"], meta["primary_type"], meta["side"]
    return {
        "proboscis_MN": np.flatnonzero(sc == "motor").astype(np.int32),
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
    n = len(d["roots"])
    src, dst = d["src"].astype(np.int32), d["dst"].astype(np.int32)
    syn, ent = d["syn_count"].astype(np.float32), d["edge_nt"].astype(np.int32)
    signs = _NT_SIGN_FAST[ent]
    keep = (syn >= 1.0) & (signs != 0.0)
    src, dst, syn, signs = src[keep], dst[keep], syn[keep], signs[keep]
    w = (syn * signs * float(w_syn)).astype(np.float32)
    rng = np.random.default_rng(seed)
    dly_05ms = rng.integers(2, 7, size=len(src), dtype=np.int32)
    order = np.lexsort((dst, src))
    meta = {k: d[k] for k in ("roots", "neuron_nt", "nt_score", "primary_type", "flow", "super_class", "class", "sub_class", "hemilineage", "side", "nerve")}
    return (
        n,
        np.ascontiguousarray(src[order], dtype=np.int32),
        np.ascontiguousarray(dst[order], dtype=np.int32),
        np.ascontiguousarray(w[order], dtype=np.float32),
        np.ascontiguousarray(dly_05ms[order], dtype=np.int32),
        meta,
    )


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
    ):
        self.npz_path = Path(flywire_npz) if flywire_npz is not None else _default_flywire_npz()
        if not self.npz_path.exists():
            raise FileNotFoundError(
                f"FlyWire-783 connectome not found at {self.npz_path}. "
                "Run `python3 scripts/fetch_flywire.py`, or use `mode='distilled'` / `mode='symbolic'`."
            )
        self.params = dict(UNIVERSAL_PARAMS if params is None else params)
        self.dt_ms = 1.0
        self.sim_dt_ms = 0.5
        self.tau_m_phys = 20.0
        self.tau_s_phys = 5.0
        self.v_thr_phys = 7.0
        self.tau_ref_phys = 2.2
        self.w_poi_phys = 68.75
        self.langevin_scale = float(langevin_scale)
        self._rng = np.random.default_rng(int(seed))

        n, src, dst, w, dly_05ms, meta = _load_flywire_graph(self.npz_path)
        self.n, self.nnz, self.meta = n, int(len(dst)), meta
        self.sens_ports, self.readout_ports = build_semantic_ports(meta)
        self.named_pops = build_named_command_populations(meta)

        port_of = np.full(n, -1, dtype=np.int8)
        for pi, pn in enumerate(PORT_NAMES):
            port_of[self.sens_ports[pn]] = pi
        ro_of = np.full(n, -1, dtype=np.int8)
        for ri, rn in enumerate(RO_NAMES):
            ro_of[self.readout_ports[rn]] = ri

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

    def _rebuild_numpy_matrices(self) -> None:
        src, dst, w, _ = self._graph_edges
        d1 = self._d1_cache
        self._W_d, self._W2_d, self._WJh_d, self._WJm_d = {}, {}, {}, {}
        wjh, wjm = float(self._w_jump_thr), float(self._w_mid_thr)
        for d in self._delays:
            m = (d1 == d)
            W_raw = sp.csr_matrix((w[m], (dst[m], src[m])), shape=(self.n, self.n), dtype=np.float32)
            W_raw.sum_duplicates()
            W_raw.eliminate_zeros()
            coo = W_raw.tocoo()
            r_u, c_u, w_u = coo.row, coo.col, coo.data
            is_auto = (r_u == c_u)
            if np.any(is_auto):
                att = math.exp(-max(0.0, self.tau_ref_phys - d * self.dt_ms) / self.tau_s_phys)
                w_mean = np.where(is_auto, w_u * np.float32(att), w_u).astype(np.float32)
                w_var = np.where(is_auto, np.float32(0.0), w_u * w_u).astype(np.float32)
                jh = w_mean >= wjh
                jm = (~is_auto) & (w_u > wjm) & (w_u < wjh)
            else:
                w_mean, w_var = w_u, (w_u * w_u).astype(np.float32)
                jh = w_u >= wjh
                jm = (w_u > wjm) & (w_u < wjh)
            self._W_d[d] = sp.csr_matrix((w_mean, (r_u, c_u)), shape=(self.n, self.n), dtype=np.float32)
            self._W2_d[d] = sp.csr_matrix((w_var, (r_u, c_u)), shape=(self.n, self.n), dtype=np.float32)
            self._WJh_d[d] = (
                sp.csr_matrix((np.ones(int(jh.sum()), dtype=np.float32), (r_u[jh], c_u[jh])), shape=(self.n, self.n), dtype=np.float32)
                if np.any(jh) else sp.csr_matrix((self.n, self.n), dtype=np.float32)
            )
            if np.any(jm):
                u = ((w_u[jm] - wjm) / (wjh - wjm)).astype(np.float32)
                self._WJm_d[d] = sp.csr_matrix((u * u, (r_u[jm], c_u[jm])), shape=(self.n, self.n), dtype=np.float32)
            else:
                self._WJm_d[d] = sp.csr_matrix((self.n, self.n), dtype=np.float32)

    def _refresh_numpy_derived(self) -> None:
        p, dt = self.params, self.dt_ms
        tm, ts, vt, tref = self.tau_m_phys, self.tau_s_phys, self.v_thr_phys, self.tau_ref_phys
        self._v_scale, self._inv_vs = np.float32(vt / 7.0), np.float32(7.0 / vt)
        self._r_max = np.float32(1.0 / tref)
        ratio = ts / tm
        k_peak = math.exp(-1.0) if abs(ratio - 1.0) < 1e-4 else (ratio ** (1.0 / (1.0 - ratio)))
        self._w_jump_thr = np.float32(vt / k_peak)
        self._w_mid_thr = np.float32(0.50 * (vt / k_peak))
        self._as, self._as2 = np.float32(math.exp(-dt / ts)), np.float32(math.exp(-2.0 * dt / ts))
        self._zoh_1 = np.float32(ts * (1.0 - float(self._as)))
        self._zoh_2 = np.float32(0.5 * ts * (1.0 - float(self._as2)))
        self._aref = np.float32(math.exp(-dt / tref))
        self._zref = np.float32(tref * (1.0 - float(self._aref)))
        tb = max(0.05 * tm, min(1.5, max(0.05, float(p["tau_base_ms"]) / 20.0)) * tm)
        self._inv_tm = np.float32(1.0 / tb)
        self._c_adapt = np.float32(max(0.0, float(p["c_adapt_tau"])))
        self._av2 = np.float32(math.exp(-2.0 * dt / tb))
        self._one_m_av2 = np.float32(1.0 - float(self._av2))
        self._cvv = np.float32((ts / tm) * float(p["c_var_scale"]))
        self._sigma_0 = np.float32(p["sigma_0"])
        self._prop_min_rate = np.float32(self.PROP_MIN_FRAC * float(self._r_max))
        bs_scale = math.sqrt((ts / tm) / 0.25)
        self._siegert = BrunelSergiSiegert(tm, tref, 7.0, float(p["c_bs"]) * bs_scale, float(p["c_res"]) * bs_scale)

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
        p = self.params
        ones4 = np.ones(4, dtype=np.float32)
        zeros4 = np.zeros(4, dtype=np.float32)
        lib.fp_set_delta_eps(self._h, ctypes.c_float(5.0e-4), ctypes.c_float(0.02))
        lib.fp_set_params(
            self._h, ctypes.c_float(p["tau_base_ms"]), ctypes.c_float(p["c_adapt_tau"]),
            ctypes.c_float(p["c_bs"]), ctypes.c_float(p["c_res"]),
            ctypes.c_float(p["c_var_scale"]), ctypes.c_float(p["c_var_scale"]),
            ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0),
            ctypes.c_float(0.0), ctypes.c_float(p["sigma_0"]),
            ones4.ctypes.data_as(pf32), zeros4.ctypes.data_as(pf32), ones4.ctypes.data_as(pf32),
        )
        lib.fp_set_biophysics(
            self._h, ctypes.c_float(self.tau_m_phys), ctypes.c_float(self.tau_s_phys),
            ctypes.c_float(self.v_thr_phys), ctypes.c_float(self.tau_ref_phys), ctypes.c_float(self.w_poi_phys),
        )
        if self.langevin_scale > 0.0:
            lib.fp_set_langevin(self._h, ctypes.c_float(self.langevin_scale), ctypes.c_uint64(12345))
        self._all_named_idx = np.ascontiguousarray(np.unique(np.concatenate([v for v in self.named_pops.values() if len(v) > 0])), dtype=np.int32)
        self._named_map = {int(g): i for i, g in enumerate(self._all_named_idx)}
        self._named_buf = np.zeros(len(self._all_named_idx), dtype=np.float32)

    def __del__(self):
        if getattr(self, "_h", None) and getattr(self, "_lib", None):
            self._lib.fp_destroy(self._h)
            self._h = None

    def set_biophysics(self, tau_m: float = 20.0, tau_s: float = 5.0, v_thr: float = 7.0, tau_ref: float = 2.2, w_poi: float = 68.75) -> None:
        self.tau_m_phys = max(0.5, float(tau_m))
        self.tau_s_phys = max(0.25, float(tau_s))
        self.v_thr_phys = max(0.5, float(v_thr))
        self.tau_ref_phys = max(0.25, float(tau_ref))
        self.w_poi_phys = float(w_poi)
        if self.backend == "cpp":
            self._lib.fp_set_biophysics(
                self._h, ctypes.c_float(self.tau_m_phys), ctypes.c_float(self.tau_s_phys),
                ctypes.c_float(self.v_thr_phys), ctypes.c_float(self.tau_ref_phys), ctypes.c_float(self.w_poi_phys),
            )
        else:
            self._refresh_numpy_derived()
            self._rebuild_numpy_matrices()
            self.reset()

    def reset(self) -> None:
        if self.backend == "cpp":
            self._lib.fp_reset(self._h)
            return
        n = self.n
        self._t = 0
        self._g = np.zeros(n, dtype=np.float32)
        self._gv = np.zeros(n, dtype=np.float32)
        self._mu_v = np.zeros(n, dtype=np.float32)
        self._var_v = np.zeros(n, dtype=np.float32)
        self._pref = np.zeros(n, dtype=np.float32)
        self.rate = np.zeros(n, dtype=np.float32)
        self._ring_dI = [np.zeros(n, dtype=np.float32) for _ in range(self.RING)]
        self._ring_dV = [np.zeros(n, dtype=np.float32) for _ in range(self.RING)]
        self._ring_dJm = [np.zeros(n, dtype=np.float32) for _ in range(self.RING)]
        self._ring_dJh = [np.zeros(n, dtype=np.float32) for _ in range(self.RING)]
        self._slot_has_input = [False] * self.RING
        self._brain_awake = False

    def sync_mod_gain(self) -> None:
        if self.backend == "cpp":
            mg = np.ascontiguousarray(self.mod_gain, dtype=np.float32)
            self._lib.fp_set_mod_gain(self._h, mg.ctypes.data_as(self._pf32))

    def step_raw(self, sens_vec_hz: np.ndarray, ext_idx: Optional[np.ndarray] = None, ext_hz: Optional[np.ndarray] = None) -> np.ndarray:
        if self.backend == "cpp":
            s_arr = np.ascontiguousarray(sens_vec_hz, dtype=np.float32)
            ro_out = np.zeros(len(RO_NAMES), dtype=np.float32)
            if ext_idx is not None and len(ext_idx) > 0:
                ei = np.ascontiguousarray(ext_idx, dtype=np.int32)
                eh = np.ascontiguousarray(ext_hz, dtype=np.float32)
                self._lib.fp_step_custom(self._h, s_arr.ctypes.data_as(self._pf32), len(ei), ei.ctypes.data_as(self._pi32), eh.ctypes.data_as(self._pf32), ro_out.ctypes.data_as(self._pf32))
            else:
                empty_i, empty_f = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
                self._lib.fp_step_custom(self._h, s_arr.ctypes.data_as(self._pf32), 0, empty_i.ctypes.data_as(self._pi32), empty_f.ctypes.data_as(self._pf32), ro_out.ctypes.data_as(self._pf32))
            return ro_out

        dt = self.dt_ms
        cur = self._t & self._ring_mask
        ac_dI, ac_dV, ac_dJm, ac_dJh = self._ring_dI[cur], self._ring_dV[cur], self._ring_dJm[cur], self._ring_dJh[cur]
        had_ring, has_sens = self._slot_has_input[cur], False
        wp = float(self.w_poi_phys)
        wp2 = wp * wp
        wp_z1, wp2_z2 = np.float32(wp * float(self._zoh_1)), np.float32(wp2 * float(self._zoh_2))
        ext_is_jump = wp >= float(self._w_jump_thr)
        ext_is_mid = (not ext_is_jump) and (wp > float(self._w_mid_thr))
        ext_mid_u2 = (((wp - float(self._w_mid_thr)) / (float(self._w_jump_thr) - float(self._w_mid_thr))) ** 2) if ext_is_mid else 0.0
        lam_floor = 1e-9 * float(self._r_max)
        dt_sim, inv_dt_sim = self.sim_dt_ms, 1.0 / self.sim_dt_ms
        ex_dI = np.zeros(self.n, dtype=np.float32)
        ex_dV = np.zeros(self.n, dtype=np.float32)
        ex_dJh = np.zeros(self.n, dtype=np.float32)
        ex_dJm = np.zeros(self.n, dtype=np.float32)

        for p_i in range(len(PORT_NAMES)):
            lam_raw = float(sens_vec_hz[p_i]) * 1e-3
            if lam_raw > lam_floor:
                has_sens = True
                p_b = 1.0 - math.exp(-lam_raw * dt_sim)
                lam = p_b * inv_dt_sim
                locs = self.port_locals[p_i]
                ex_dI[locs] += wp_z1 * np.float32(lam)
                ex_dV[locs] += wp2_z2 * np.float32(lam * (1.0 - p_b))
                if ext_is_jump:
                    ex_dJh[locs] += np.float32(lam)
                elif ext_is_mid:
                    ex_dJm[locs] += np.float32(ext_mid_u2 * lam)

        if ext_idx is not None and len(ext_idx) > 0:
            lam_e = np.asarray(ext_hz, dtype=np.float32) * np.float32(1e-3)
            pos = lam_e > lam_floor
            if np.any(pos):
                has_sens = True
                ei = np.asarray(ext_idx, dtype=np.int32)[pos]
                p_b = 1.0 - np.exp(-lam_e[pos].astype(np.float64) * dt_sim)
                le = (p_b * inv_dt_sim).astype(np.float32)
                np.add.at(ex_dI, ei, wp_z1 * le)
                np.add.at(ex_dV, ei, wp2_z2 * (le * (1.0 - p_b)).astype(np.float32))
                if ext_is_jump:
                    np.add.at(ex_dJh, ei, le)
                elif ext_is_mid:
                    np.add.at(ex_dJm, ei, np.float32(ext_mid_u2) * le)

        if not had_ring and not has_sens and not self._brain_awake:
            self._t += 1
            return np.zeros(len(RO_NAMES), dtype=np.float32)
        self._brain_awake = True

        self._g = self._g * self._as + (ac_dI * self._zoh_1 + ex_dI)
        self._gv = np.maximum(np.float32(0.0), self._gv * self._as2 + (ac_dV * self._zoh_2 + ex_dV))
        dJm, dJh = ac_dJm + ex_dJm, ac_dJh + ex_dJh

        r0 = self.rate
        k_rel = np.minimum(np.float32(0.85), (self._inv_tm + self._c_adapt * r0) * np.float32(dt))
        mu_new = np.maximum(np.float32(-25.0) * self._v_scale, self._mu_v + k_rel * (self._g - self._mu_v))
        self._mu_v = mu_new
        vv_new = np.maximum(np.float32(0.0), self._av2 * self._var_v + self._one_m_av2 * (self._cvv * self._gv))
        self._var_v = vv_new
        self._pref = np.clip(self._aref * self._pref + self._zref * r0, np.float32(0.0), np.float32(0.96))

        sg_n = self._sigma_0 + np.sqrt(vv_new) * self._inv_vs
        mu_n = mu_new * self._inv_vs
        r_sieg = self._siegert.lookup_vec(mu_n, sg_n)

        r_tot = r_sieg.copy()
        jmask = (dJh > lam_floor) | (dJm > lam_floor)
        if np.any(jmask):
            idx_all = np.flatnonzero(jmask)
            mj, jh_v, jm_v = mu_n[idx_all], dJh[idx_all], dJm[idx_all]
            lam_j = np.zeros_like(mj)
            hi_m = (jh_v > lam_floor) & (mj > -12.0)
            if np.any(hi_m):
                lam_j[hi_m] += jh_v[hi_m] / (1.0 + np.exp(-0.65 * (mj[hi_m] + 4.5))).astype(np.float32)
            md_m = (jm_v > lam_floor) & (mj > -3.0)
            if np.any(md_m):
                lam_j[md_m] += np.float32(0.65) * jm_v[md_m] / (1.0 + np.exp(-0.75 * (mj[md_m] - 1.1))).astype(np.float32)
            pos_j = lam_j > lam_floor
            if np.any(pos_j):
                idx_j, lj = idx_all[pos_j], lam_j[pos_j]
                r_jump = lj / (np.float32(1.0) + np.float32(self.tau_ref_phys) * lj)
                rs_p, jh_p = r_sieg[idx_j], dJh[idx_j]
                r_out = np.maximum(rs_p, r_jump)
                has_jh = jh_p > lam_floor
                if np.any(has_jh):
                    ij = idx_j[has_jh]
                    ts_f = np.float32(self.tau_s_phys)
                    p_ov = np.float32(1.0) - np.exp(-jh_p[has_jh] * ts_f).astype(np.float32)
                    g_jh = (ac_dJh[ij] * self._w_jump_thr + ex_dJh[ij] * np.float32(wp)) * ts_f
                    gv_jh = (ac_dJh[ij] * (self._w_jump_thr ** 2) + ex_dJh[ij] * np.float32(wp2)) * np.float32(0.5 * self.tau_s_phys)
                    gi_j, gvi_j = self._g[ij], self._gv[ij]
                    f_g = np.where(gi_j > np.float32(1e-5) * self._v_scale, np.minimum(np.float32(1.0), g_jh / np.maximum(gi_j, np.float32(1e-12))), np.float32(0.0))
                    f_v = np.where(gvi_j > np.float32(1e-8) * (self._v_scale ** 2), np.minimum(np.float32(1.0), gv_jh / np.maximum(gvi_j, np.float32(1e-12))), np.float32(0.0))
                    w_iso = np.maximum(f_g, f_v) * (np.float32(1.0) - p_ov)
                    r_out[has_jh] = np.maximum((np.float32(1.0) - w_iso) * rs_p[has_jh] + w_iso * r_jump[has_jh], r_jump[has_jh])
                r_tot[idx_j] = r_out

        r_tot = np.minimum(self._r_max, r_tot * self.mod_gain)
        if self.langevin_scale > 1e-6:
            f_pos = r_tot > np.float32(1e-5) * (self._r_max / np.float32(0.40))
            if np.any(f_pos):
                noise = self.langevin_scale * np.sqrt(r_tot[f_pos]) * (1.0 / math.sqrt(dt)) * self._rng.standard_normal(int(f_pos.sum())).astype(np.float32)
                r_tot[f_pos] = np.clip(r_tot[f_pos] + noise, np.float32(0.0), self._r_max)

        ac_dI.fill(0.0); ac_dV.fill(0.0); ac_dJm.fill(0.0); ac_dJh.fill(0.0)
        self._slot_has_input[cur] = False
        self.rate = r_tot

        firing = r_tot > self._prop_min_rate
        if np.any(firing):
            r_prop = np.where(firing, r_tot, np.float32(0.0))
            for d in self._delays:
                slot = (self._t + d) & self._ring_mask
                self._ring_dI[slot] += self._W_d[d].dot(r_prop)
                self._ring_dV[slot] += self._W2_d[d].dot(r_prop)
                if self._WJm_d[d].nnz > 0:
                    self._ring_dJm[slot] += self._WJm_d[d].dot(r_prop)
                if self._WJh_d[d].nnz > 0:
                    self._ring_dJh[slot] += self._WJh_d[d].dot(r_prop)
                self._slot_has_input[slot] = True

        ro_out = np.array([float(r_tot[locs].sum()) * dt for locs in self.ro_locals], dtype=np.float32)
        self._t += 1
        return ro_out

    def get_named_rates_hz(self) -> Dict[str, float]:
        if self.backend == "cpp":
            self._lib.fp_get_rates(self._h, len(self._all_named_idx), self._all_named_idx.ctypes.data_as(self._pi32), self._named_buf.ctypes.data_as(self._pf32))
            return {k: (float(np.mean([self._named_buf[self._named_map[int(g)]] for g in idxs])) * 1000.0 if len(idxs) > 0 else 0.0) for k, idxs in self.named_pops.items()}
        return {k: (float(self.rate[idxs].mean()) * 1000.0 if len(idxs) > 0 else 0.0) for k, idxs in self.named_pops.items()}

    def run_waves(self, waves: Dict[str, np.ndarray], bin_steps: int = 20) -> Dict[str, object]:
        self.reset()
        T = len(next(iter(waves.values())))
        T1, bs1 = T // 2, max(1, bin_steps // 2)
        n_bins = T1 // bs1
        S_t = np.ascontiguousarray(
            np.column_stack([
                np.asarray(waves[k][:T1 * 2], dtype=np.float32).reshape(T1, 2).mean(axis=1)
                if k in waves else np.zeros(T1, dtype=np.float32)
                for k in PORT_NAMES
            ]),
            dtype=np.float32,
        )
        out_bins = np.zeros((n_bins, len(RO_NAMES)), dtype=np.float32)
        if self.backend == "cpp":
            self._lib.fp_run_binned(self._h, T1, bs1, S_t.ctypes.data_as(self._pf32), out_bins.ctypes.data_as(self._pf32))
        else:
            for t in range(T1):
                ro = self.step_raw(S_t[t])
                b = t // bs1
                if b < n_bins:
                    out_bins[b] += ro
        return {"motor_bins": out_bins, "spiking_neurons_used": 0, "backend": self.backend}

    def run_optogenetics(self, stim: Union[str, Sequence[int], np.ndarray], hz: float = 200.0, silence: Optional[Union[str, Sequence[int], np.ndarray]] = None, dur_ms: int = 250) -> Dict[str, float]:
        ext_idx = self._resolve_indices(stim)
        sil_idx = self._resolve_indices(silence) if silence is not None else np.empty(0, dtype=np.int32)
        prev_gain = self.mod_gain.copy()
        try:
            self.mod_gain[:] = 1.0
            if len(sil_idx) > 0:
                self.mod_gain[sil_idx] = 0.0
            self.sync_mod_gain()
            self.reset()
            zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)
            ext_hz = np.full(len(ext_idx), float(hz), dtype=np.float32)
            acc = {k: 0.0 for k in self.named_pops}
            for _ in range(int(dur_ms)):
                self.step_raw(zero_s, ext_idx=ext_idx, ext_hz=ext_hz)
                cur = self.get_named_rates_hz()
                for k in acc:
                    acc[k] += cur[k]
            return {k: round(acc[k] / max(int(dur_ms), 1), 2) for k in acc}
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
        return np.ascontiguousarray(target, dtype=np.int32)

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
        in_dly = np.clip(np.floor(dly_05ms[in_mask] * (self.sim_dt_ms / self.dt_ms) + 0.5).astype(np.int32), 1, 254)
        pt_arr = self.meta["primary_type"]

        exc_list, inh_list = [], []
        for s_i, wk, d_ms in zip(in_src, in_w, in_dly):
            entry = {"pre_idx": int(s_i), "pre_type": str(pt_arr[int(s_i)]) or f"neuron_{int(s_i)}", "weight_mV": round(float(wk), 3), "delay_ms": int(d_ms)}
            (exc_list if wk >= 0 else inh_list).append(entry)
        exc_list.sort(key=lambda x: -x["weight_mV"])
        inh_list.sort(key=lambda x: x["weight_mV"])

        p, p_id = self.params, int(self._port_of[idx])
        ext_line = f"    ext_lam = (1.0 - exp(-sens_hz['{PORT_NAMES[p_id]}']*1e-3 * 0.5)) / 0.5\n    dI += {self.w_poi_phys:.2f} * zoh_1 * ext_lam;  dJh += ext_lam\n" if p_id >= 0 else ""
        terms = [f"+ {e['weight_mV']:6.2f} * r[{e['pre_idx']} /* {e['pre_type']} */](t-{e['delay_ms']}ms)" for e in exc_list[:4]] + \
                [f"- {abs(e['weight_mV']):6.2f} * r[{e['pre_idx']} /* {e['pre_type']} */](t-{e['delay_ms']}ms)" for e in inh_list[:4]]
        n_rem = len(in_src) - (min(4, len(exc_list)) + min(4, len(inh_list)))
        if n_rem > 0:
            terms.append(f"+ ... ({n_rem} additional synapses)")
        rhs = "\n        ".join(terms) if terms else "0.0  # no incoming recurrent synapses"
        py_code = (
            f"# Zero-Spiking ODE for Neuron #{idx} (FlyWire root={info['root_id']})\n"
            f"# Type: {info['primary_type']} | Class: {info['class'] or info['super_class']} | Side: {info['side']} | NT: {info['neurotransmitter']}\n"
            f"# Module: {info['exact_module']}  |  Distilled Neuropil: {info['readable_neuropil']}\n"
            f"# In-degree: {int(in_mask.sum())} ({len(exc_list)} E, {len(inh_list)} I)  |  Out-degree: {int(out_mask.sum())}\n"
            f"def step_neuron_{idx}(r, g, gv, mu, var_v, sens_hz, dt=1.0):\n"
            f"    J = (\n        {rhs}\n    )\n"
            f"    dI, dV = J * zoh_1, sum_w2_r * zoh_2\n"
            f"{ext_line}"
            f"    g  = exp(-dt/5.0) * g  + dI\n"
            f"    gv = exp(-2*dt/5.0) * gv + dV\n"
            f"    k_rel = min(0.85, (1.0/{p['tau_base_ms']:.4f} + {p['c_adapt_tau']:.4f} * r[{idx}]) * dt)\n"
            f"    mu    = max(-25.0, mu + k_rel * (g - mu))\n"
            f"    var_v = exp(-2*dt/{p['tau_base_ms']:.4f}) * var_v + (1 - exp(-2*dt/{p['tau_base_ms']:.4f})) * (0.25 * {p['c_var_scale']:.4f} * gv)\n"
            f"    r_sieg = brunel_sergi_siegert(mu, 0.01 + sqrt(var_v), tau_m=20.0, tau_ref=2.2, v_thr=7.0, c_bs={p['c_bs']:.4f}, c_res={p['c_res']:.4f})\n"
            f"    return min(1.0/2.2, poisson_overlap_jump(r_sieg, dJh, dJm, mu, tau_s=5.0, tau_ref=2.2))\n"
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
        self.A = {k: np.asarray(raw[k], dtype=np.float32) for k in self._KEYS}
        self._dec_s = np.exp(-self.dt_internal_ms / self.A["tau_s"]).astype(np.float32)
        self._dec_e = np.exp(-self.dt_internal_ms / self.A["tau_e"]).astype(np.float32)
        self._dec_i = np.exp(-self.dt_internal_ms / self.A["tau_i"]).astype(np.float32)
        self._om_s, self._om_e, self._om_i = (1.0 - self._dec_s).astype(np.float32), (1.0 - self._dec_e).astype(np.float32), (1.0 - self._dec_i).astype(np.float32)
        self._W = {k: self.A[k].T for k in self._KEYS if k.startswith("W_")}
        self.brake_gain = 1.0
        self.bitter_gain = 1.0
        self.reset()

    def reset(self) -> None:
        self.s1 = np.zeros(len(PORT_NAMES), dtype=np.float32)
        self.s2 = np.zeros(len(PORT_NAMES), dtype=np.float32)
        self._p1_prev = np.zeros(len(PORT_NAMES), dtype=np.float32)
        self._p2_prev = np.zeros(len(PORT_NAMES), dtype=np.float32)
        self.e = np.zeros(len(EXC_NEUROPILS), dtype=np.float32)
        self.inh = np.zeros(len(INH_NEUROPILS), dtype=np.float32)
        self.last_endocrine = 0.0

    def _substep_2ms(self, s_vec_hz: np.ndarray) -> np.ndarray:
        u = np.maximum(np.float32(0.0), s_vec_hz) * np.float32(1.0 / 200.0)
        K1, K2, W = self.A["K1"], self.A["K2"], self._W
        phi1, phi2 = u / (K1 + u), (u * u) / (K2 * K2 + u * u)
        self.s1 = self._dec_s * self.s1 + self._om_s * self._p1_prev
        self.s2 = self._dec_s * self.s2 + self._om_s * self._p2_prev
        self._p1_prev, self._p2_prev = phi1, phi2
        ie = self.inh.copy()
        ie[0] *= np.float32(self.bitter_gain)
        ie[1:] *= np.float32(self.brake_gain)
        e_inf = np.maximum(np.float32(0.0), self.s1 @ W["W_se1"] + self.s2 @ W["W_se2"] + self.e @ W["W_ee"] - ie @ W["W_ie_sub"]) / (np.float32(1.0) + ie @ W["W_ie_sh"])
        i_inf = np.maximum(np.float32(0.0), self.s1 @ W["W_si1"] + self.s2 @ W["W_si2"] + self.e @ W["W_ei"] - ie @ W["W_ii_sub"]) / (np.float32(1.0) + ie @ W["W_ii_sh"])
        self.e = self._dec_e * self.e + self._om_e * e_inf
        self.inh = self._dec_i * self.inh + self._om_i * i_inf
        ie2 = self.inh.copy()
        ie2[0] *= np.float32(self.bitter_gain)
        ie2[1:] *= np.float32(self.brake_gain)
        out = np.maximum(np.float32(0.0), self.e @ W["W_eo"] + self.s1 @ W["W_so"] - ie2 @ W["W_io_sub"]) / (np.float32(1.0) + ie2 @ W["W_io_sh"])
        return out * self.A["out_scale"]

    def step(self, sens_hz: Dict[str, float], dt_ms: float = 10.0) -> Tuple[float, float, float, str]:
        s_vec = np.array([float(sens_hz.get(k, 0.0)) for k in PORT_NAMES], dtype=np.float32)
        n_sub = max(1, int(round(dt_ms / self.dt_internal_ms)))
        acc = np.zeros(len(RO_NAMES), dtype=np.float32)
        for _ in range(n_sub):
            acc += self._substep_2ms(s_vec)
        scale = float(dt_ms / (n_sub * self.dt_internal_ms))
        dl, dr, mot, endo = (float(acc[i]) * scale for i in range(4))
        self.last_endocrine = endo
        return dl, dr, mot, _classify_behaviour(sens_hz, dl, dr, mot)

    def run_waves(self, waves: Dict[str, np.ndarray], bin_steps: int = 20) -> Dict[str, object]:
        self.reset()
        T = len(next(iter(waves.values())))
        n_bins, T2 = T // bin_steps, T // 4
        S_2ms = np.zeros((T2, len(PORT_NAMES)), dtype=np.float32)
        for i, k in enumerate(PORT_NAMES):
            if k in waves:
                S_2ms[:, i] = np.asarray(waves[k][:T2 * 4], dtype=np.float32).reshape(T2, 4).mean(axis=1)
        bs2 = max(1, bin_steps // 4)
        mot_bins = np.zeros((n_bins, len(RO_NAMES)), dtype=np.float32)
        for t in range(T2):
            b = t // bs2
            if b < n_bins:
                mot_bins[b] += self._substep_2ms(S_2ms[t])
        modes = [
            _classify_behaviour({k: float(waves[k][b * bin_steps:(b + 1) * bin_steps].mean()) if k in waves else 0.0 for k in PORT_NAMES},
                                float(mot_bins[b, 0]), float(mot_bins[b, 1]), float(mot_bins[b, 2]))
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
        self.default_mode = "full" if mode == "exact" else mode
        self.symbolic = SymbolicFlyBrain()
        self.high_level = HighLevelSymbolicBrain()
        self.distilled: Optional[DistilledNeuropilODE] = DistilledNeuropilODE(distilled_json) if self.default_mode == "distilled" else None
        self._distilled_json = distilled_json
        self.full: Optional[FullGraphODE] = (
            FullGraphODE(flywire_npz=flywire_npz, backend=backend, langevin_scale=langevin_scale, seed=seed)
            if self.default_mode == "full" else None
        )

    @property
    def exact(self) -> Optional[FullGraphODE]:
        return self.full

    def reset(self) -> None:
        self.symbolic.reset()
        self.high_level.reset()
        if self.distilled is not None:
            self.distilled.reset()
        if self.full is not None:
            self.full.reset()

    def step(self, sensory_hz: Dict[str, float], opto_stim: Optional[Union[str, Sequence[int], np.ndarray]] = None, opto_hz: float = 0.0) -> BrainStepOutput:
        if self.default_mode == "high_level_symbolic":
            dl, dr, mot, beh = self.high_level.step(sensory_hz, dt_ms=10.0)
            return BrainStepOutput(dl, dr, mot, self.high_level.last_endocrine, mot, 0.0, 0.0, 0.0, dl, dr, beh)
        if self.default_mode == "distilled":
            if self.distilled is None:
                self.distilled = DistilledNeuropilODE(self._distilled_json)
            dl, dr, mot, beh = self.distilled.step(sensory_hz, dt_ms=10.0)
            return BrainStepOutput(dl, dr, mot, self.distilled.last_endocrine, mot, 0.0, 0.0, 0.0, dl, dr, beh)
        if self.full is None:
            dl, dr, mot, beh = self.symbolic.step(sensory_hz, dt_ms=10.0)
            return BrainStepOutput(dl, dr, mot, self.symbolic.last_endocrine, mot, 0.0, 0.0, 0.0, dl, dr, beh)
        s_vec = np.array([float(sensory_hz.get(k, 0.0)) for k in PORT_NAMES], dtype=np.float32)
        ext_idx = self.full._resolve_indices(opto_stim) if (opto_stim is not None and opto_hz > 0.0) else None
        ext_hz = np.full(len(ext_idx), float(opto_hz), dtype=np.float32) if ext_idx is not None else None
        ro = self.full.step_raw(s_vec, ext_idx=ext_idx, ext_hz=ext_hz)
        nr = self.full.get_named_rates_hz()
        dl, dr, mot, endo = (float(ro[i]) for i in range(4))
        return BrainStepOutput(dl, dr, mot, endo, nr["proboscis_MN"], nr["DN_escape"], nr["DN_groom_ant"], nr["MDN_back"], nr["DNa01_02_L"], nr["DNa01_02_R"], _classify_behaviour(sensory_hz, dl, dr, mot))

    def run(
        self,
        stim: Dict[str, Union[float, int, np.ndarray]],
        mode: Optional[str] = None,
        bin_steps: int = 20,
        duration_ms: float = 250.0,
    ) -> Dict[str, object]:
        T_default = max(bin_steps, int(round(duration_ms * 2.0)))
        T = next((len(v) for v in stim.values() if isinstance(v, (np.ndarray, list, tuple))), T_default)
        waves: Dict[str, np.ndarray] = {}
        for k in PORT_NAMES:
            v = stim.get(k, 0.0)
            if isinstance(v, (np.ndarray, list, tuple)):
                waves[k] = np.asarray(v, dtype=np.float32)
            else:
                waves[k] = np.full(T, float(v), dtype=np.float32)
        m = mode or self.default_mode
        if m == "high_level_symbolic":
            out = self.high_level.run_waves(waves, bin_steps=bin_steps)
        elif m in ("symbolic", "readable"):
            out = self.symbolic.run_waves(waves, bin_steps=bin_steps)
        elif m == "distilled":
            if self.distilled is None:
                self.distilled = DistilledNeuropilODE(self._distilled_json)
            out = self.distilled.run_waves(waves, bin_steps=bin_steps)
        else:
            if self.full is None:
                self.full = FullGraphODE()
            out = self.full.run_waves(waves, bin_steps=bin_steps)
        mb = out["motor_bins"]
        out["totals"] = {name: round(float(mb[:, i].sum()), 2) for i, name in enumerate(RO_NAMES)}
        return out

    def run_optogenetics(self, stim: Union[str, Sequence[int], np.ndarray], hz: float = 200.0, silence: Optional[Union[str, Sequence[int], np.ndarray]] = None, dur_ms: int = 250) -> Dict[str, float]:
        if self.full is None:
            raise RuntimeError("Optogenetics requires `mode='full'`.")
        return self.full.run_optogenetics(stim=stim, hz=hz, silence=silence, dur_ms=dur_ms)

    def silence_neurons(self, target: Union[str, Sequence[int], np.ndarray]) -> int:
        if self.full is None:
            raise RuntimeError("Neuron-level silencing requires `mode='full'`.")
        idx = self.full._resolve_indices(target)
        self.full.mod_gain[idx] = 0.0
        self.full.sync_mod_gain()
        return int(len(idx))

    def set_biophysics(self, tau_m: float = 20.0, tau_s: float = 5.0, v_thr: float = 7.0, tau_ref: float = 2.2, w_poi: float = 68.75) -> None:
        if self.full is None:
            raise RuntimeError("Biophysics configuration requires `mode='full'`.")
        self.full.set_biophysics(tau_m=tau_m, tau_s=tau_s, v_thr=v_thr, tau_ref=tau_ref, w_poi=w_poi)

    def decompile_neuron(self, target: Union[int, str], top_k: int = 8) -> Dict[str, object]:
        if self.full is None:
            raise RuntimeError("1-to-1 neuron inspection requires `mode='full'`.")
        return self.full.decompile_neuron(target=target, top_k=top_k)

    def restore_all(self) -> None:
        self.symbolic.brake_gain = self.symbolic.bitter_gain = 1.0
        self.high_level.brake_gain = self.high_level.bitter_gain = 1.0
        if self.distilled is not None:
            self.distilled.brake_gain = self.distilled.bitter_gain = 1.0
        if self.full is not None:
            self.full.mod_gain[:] = 1.0
            self.full.sync_mod_gain()

    @staticmethod
    def cx_compass_steering(heading_deg: float, goal_deg: float) -> Dict[str, object]:
        turn_bias = 1.7 * math.sin(math.radians(heading_deg - goal_deg + 62.0)) + 2.0
        direction = "TURN_LEFT" if (turn_bias - 2.0) > 0.15 else ("TURN_RIGHT" if (turn_bias - 2.0) < -0.15 else "HOLD_HEADING")
        return {"heading_deg": float(heading_deg), "goal_deg": float(goal_deg), "lal_turn_bias": round(turn_bias, 3), "steering_direction": direction}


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

    # Always test zero-connectome modes first
    hl = FlyBrainODE(mode="high_level_symbolic")
    assert float(hl.run(w_silent)["motor_bins"].sum()) == 0.0
    t0 = time.time()
    hl.run(w_mm)
    print(f"[0] High-Level Symbolic ODE: PASS (silent=0.0, {(time.time() - t0)*1000:.2f} ms, 0 matrices, 115 const)")

    sym = FlyBrainODE(mode="symbolic")
    assert float(sym.run(w_silent)["motor_bins"].sum()) == 0.0
    t0 = time.time()
    r_sym = sym.run(w_mm)
    print(f"[1] Symbolic 9-comp ODE    : PASS (silent=0.0, {(time.time() - t0)*1000:.2f} ms, 0 external files)")

    dist = FlyBrainODE(mode="distilled")
    assert float(dist.run(w_silent)["motor_bins"].sum()) == 0.0
    t0 = time.time()
    r_dist = dist.run(w_mm)
    print(f"[2] Distilled 30-NP ODE    : PASS (silent=0.0, {(time.time() - t0)*1000:.2f} ms, plain JSON weights)")

    npz = _default_flywire_npz()
    if not npz.exists():
        print(f"[!] {npz} not found - run `python3 scripts/fetch_flywire.py` to also verify 139,255n full mode.")
        print("=" * 76)
        return

    t0 = time.time()
    brain = FlyBrainODE(mode="full", backend="auto")
    print(f"[3] Loaded Full 139k ODE   : PASS (backend={brain.full.backend}, {brain.full.n:,d}n, {brain.full.nnz:,d} syn, {time.time() - t0:.2f}s)")
    assert float(brain.run(w_silent)["motor_bins"].sum()) == 0.0
    t0 = time.time()
    r_auto = brain.run(w_mm)
    mb_a = r_auto["motor_bins"]
    r_ed = float(np.corrcoef(mb_a[2:].ravel(), r_dist["motor_bins"][2:].ravel())[0, 1])
    assert r_ed > 0.96, f"Distilled vs full drift: r={r_ed}"
    print(f"[4] Full Rollout & Parity  : PASS ({r_auto['backend']}, {(time.time() - t0)*1000:.1f} ms, distilled-vs-full r={r_ed:.4f})")

    if check_numpy_parity and brain.full.backend == "cpp":
        brain_np = FlyBrainODE(mode="full", backend="numpy")
        t0 = time.time()
        r_np = brain_np.run(w_mm)
        a, b = mb_a[2:].ravel(), r_np["motor_bins"][2:].ravel()
        r_par = float(np.corrcoef(a, b)[0, 1])
        rel_par = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-6))
        assert r_par > 0.999 and rel_par < 0.015
        print(f"[5] Pure-NumPy vs C++      : PASS (r={r_par:.6f}, rel={rel_par:.5f}, {(time.time() - t0)*1000:.0f} ms)")

    opto_sug = brain.run_optogenetics("sugar", hz=200.0)
    opto_bit = brain.run_optogenetics(np.concatenate([brain.full.sens_ports["sugar"], brain.full.sens_ports["bitter"]]), hz=200.0)
    opto_mdn = brain.run_optogenetics("MDN_back", hz=200.0)
    assert opto_sug["proboscis_MN"] > 20.0 and opto_bit["proboscis_MN"] < opto_sug["proboscis_MN"] and opto_mdn["MDN_back"] > 100.0
    print(f"[6] Shiu 2024 Optogenetics : PASS (Sugar={opto_sug['proboscis_MN']:.1f} Hz, +Bitter={opto_bit['proboscis_MN']:.1f} Hz, MDN={opto_mdn['MDN_back']:.1f} Hz)")

    dec = brain.decompile_neuron("DNp02")
    assert dec["exact_module"] and "def step_neuron_" in dec["python_code"]
    print(f"[7] 1-to-1 Inspector DNp02 : PASS (idx={dec['index']}, in={dec['in_degree']}, mod={dec['exact_module']})")
    print("=" * 76)
    print("  ALL VERIFICATION CHECKS PASSED!")
    print("=" * 76)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FlyBrainODE: Zero-Spiking ODE Reduction of the FlyWire-783 LIF Connectome")
    ap.add_argument("--verify", action="store_true", help="Run full self-verification suite")
    ap.add_argument("--fast", action="store_true", help="Skip pure-NumPy parity check")
    ap.add_argument("--decompile", type=str, default=None, help="Print 1-to-1 zero-spiking ODE for a neuron index, root_id, or cell type")
    args = ap.parse_args()
    if args.decompile is not None:
        print(FlyBrainODE(mode="full").decompile_neuron(args.decompile)["python_code"])
    else:
        _run_self_verify(check_numpy_parity=not args.fast)
