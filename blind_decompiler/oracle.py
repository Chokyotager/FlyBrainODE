#!/usr/bin/env python3
"""Strictly Label-Free Connectome Oracle (`blind_decompiler/oracle.py`).

Enforces **blindness by architecture**:
  - Reads ONLY the anonymous weighted directed graph `(src, dst, syn_count, edge_nt)` and node count `N`.
  - NEVER accesses `primary_type`, `super_class`, `class`, `sub_class`, `hemilineage`, `side`, `nerve`,
    `flow`, or `roots`, and NEVER imports semantic ports or biological labels.
  - Provides fast C++17 black-box access to:
      1. `run_ode(...)`            : Deterministic 139,255-node population ODE (`cpp/flybrain_ode.so`)
      2. `run_spiking(...)`        : Stochastic 139,255-node LIF spiking simulator (`cpp/shiu_sim.so`)
      3. `run_spiking_swapin(...)` : Live excision + runtime symbolic-expression substitution in `cpp/shiu_sim.so`
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_NPZ = REPO_ROOT / "data" / "flywire_783.npz"
ODE_SO = REPO_ROOT / "cpp" / "flybrain_ode.so"
SIM_SO = REPO_ROOT / "cpp" / "shiu_sim.so"

# Purely physical synapse polarity (excitatory = +1, inhibitory = -1, modulatory/neutral = 0)
SYN_POLARITY = np.array([+1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
W_SYN_MV = 0.275  # Single-synapse weight scale (mV)

# 4 universal dimensionless ODE physics constants (label-free, shared identically by all N nodes)
ODE_PHYSICS = {
    "tau_base_ms": 11.2646,
    "c_adapt_tau": 9.1266,
    "c_bs": 0.7916,
    "c_res": 0.7916,
    "c_var_scale": 0.5488,
    "sigma_0": 0.0100,
}


def _ptr(arr: Optional[np.ndarray], ctype):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


class BlindConnectomeOracle:
    """Zero-metadata connectome graph + C++17 ODE & live spiking Swap-In oracle."""

    def __init__(self, npz_path: Path = DATA_NPZ, ode_so: Path = ODE_SO, sim_so: Path = SIM_SO):
        d = np.load(npz_path, allow_pickle=False)
        # Strictly physical graph fields ONLY: node count + directed signed edges!
        self.n = int(len(d["neuron_nt"]))
        src = d["src"].astype(np.int32)
        dst = d["dst"].astype(np.int32)
        syn = d["syn_count"].astype(np.float32)
        ent = d["edge_nt"].astype(np.int32)
        w = syn * SYN_POLARITY[np.clip(ent, 0, 6)] * W_SYN_MV

        # Keep non-zero physical edges sorted canonically by (src, dst)
        nz = np.abs(w) > 0.0
        src, dst, w = src[nz], dst[nz], w[nz]
        # Deterministic heterogeneous axonal conduction delays (2..6 ticks @ 0.5 ms -> 1.0..3.0 ms)
        rng = np.random.default_rng(20261204)
        dly = rng.integers(2, 7, size=len(src), dtype=np.int32)

        order = np.lexsort((dst, src))
        self.src = np.ascontiguousarray(src[order], dtype=np.int32)
        self.dst = np.ascontiguousarray(dst[order], dtype=np.int32)
        self.w = np.ascontiguousarray(w[order], dtype=np.float32)
        self.dly = np.ascontiguousarray(dly[order], dtype=np.int32)
        self.nnz = int(len(self.src))

        self.ip = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(np.bincount(self.src, minlength=self.n), out=self.ip[1:])

        # Sparse matrices: W_out[u, v] = signed weight from u -> v
        self.W_out = sp.csr_matrix((self.w, (self.src, self.dst)), shape=(self.n, self.n))
        self.W_in = self.W_out.tocsc()
        self.W_abs_out = sp.csr_matrix((np.abs(self.w), (self.src, self.dst)), shape=(self.n, self.n))

        self.dt_sim = 0.5
        self.dt_ode = 1.0
        self.tau_m = 20.0
        self.tau_s = 5.0
        self.v_thr = 7.0
        self.tau_ref = 2.2
        self.w_poi = 68.75

        self._init_ode(ode_so)
        self._init_sim(sim_so)

    def _init_ode(self, so_path: Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        pi64, pi32, pf32, pu8, pi8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8))
        lib.fp_create_ex.restype = ctypes.c_void_p
        lib.fp_create_ex.argtypes = [ctypes.c_int32, ctypes.c_int64, pi64, pi32, pf32, pi32, pu8, ctypes.c_int32, pi8, ctypes.c_int32, pi8, ctypes.c_float, ctypes.c_float]
        lib.fp_destroy.argtypes = [ctypes.c_void_p]
        lib.fp_set_params.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 11 + [pf32, pf32, pf32]
        lib.fp_set_biophysics.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 5
        lib.fp_set_delta_eps.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        lib.fp_set_mod_gain.argtypes = [ctypes.c_void_p, pf32]
        lib.fp_get_rates.argtypes = [ctypes.c_void_p, ctypes.c_int32, pi32, pf32]
        lib.fp_step_custom.argtypes = [ctypes.c_void_p, pf32, ctypes.c_int32, pi32, pf32, pf32]
        lib.fp_reset.argtypes = [ctypes.c_void_p]

        cc_zero = np.zeros(self.n, dtype=np.uint8)
        port_none = np.full(self.n, -1, dtype=np.int8)
        ro_none = np.full(self.n, -1, dtype=np.int8)
        self._ode_lib = lib
        self._ode_h = lib.fp_create_ex(
            self.n, self.nnz, _ptr(self.ip, ctypes.c_int64), _ptr(self.dst, ctypes.c_int32),
            _ptr(self.w, ctypes.c_float), _ptr(self.dly, ctypes.c_int32), _ptr(cc_zero, ctypes.c_uint8),
            1, _ptr(port_none, ctypes.c_int8), 1, _ptr(ro_none, ctypes.c_int8),
            ctypes.c_float(self.dt_sim), ctypes.c_float(self.dt_ode),
        )
        p = ODE_PHYSICS
        ones4 = np.ones(4, dtype=np.float32)
        zeros4 = np.zeros(4, dtype=np.float32)
        lib.fp_set_delta_eps(self._ode_h, ctypes.c_float(5.0e-4), ctypes.c_float(0.02))
        lib.fp_set_params(
            self._ode_h, ctypes.c_float(p["tau_base_ms"]), ctypes.c_float(p["c_adapt_tau"]),
            ctypes.c_float(p["c_bs"]), ctypes.c_float(p["c_res"]),
            ctypes.c_float(p["c_var_scale"]), ctypes.c_float(p["c_var_scale"]),
            ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0),
            ctypes.c_float(0.0), ctypes.c_float(p["sigma_0"]),
            _ptr(ones4, ctypes.c_float), _ptr(zeros4, ctypes.c_float), _ptr(ones4, ctypes.c_float),
        )
        lib.fp_set_biophysics(
            self._ode_h, ctypes.c_float(self.tau_m), ctypes.c_float(self.tau_s),
            ctypes.c_float(self.v_thr), ctypes.c_float(self.tau_ref), ctypes.c_float(self.w_poi),
        )
        self._mod_gain = np.ones(self.n, dtype=np.float32)
        self._zero_s1 = np.zeros(1, dtype=np.float32)
        self._ro1 = np.zeros(1, dtype=np.float32)
        self._empty_i = np.empty(0, dtype=np.int32)
        self._empty_f = np.empty(0, dtype=np.float32)

    def _init_sim(self, so_path: Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        pi64, pi32, pf32, pu8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8))
        lib.sim_create.restype = ctypes.c_void_p
        lib.sim_create.argtypes = [ctypes.c_int32, ctypes.c_int64, pi64, pi32, pf32, pi32, ctypes.c_float, ctypes.c_float, pf32, pf32, pi32, ctypes.c_int32]
        lib.sim_destroy.argtypes = [ctypes.c_void_p]
        lib.sim_reset.argtypes = [ctypes.c_void_p, pf32, pf32, pu8, pu8, pu8, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        lib.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pf32, pi32, ctypes.c_int32]
        lib.sim_step.restype = ctypes.c_int32
        lib.sim_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, pi32, pf32, ctypes.c_float, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pi32]

        tm = np.full(self.n, self.tau_m, dtype=np.float32)
        vt = np.full(self.n, self.v_thr, dtype=np.float32)
        rf = np.full(self.n, max(1, int(round(self.tau_ref / self.dt_sim))), dtype=np.int32)
        self._sim_lib = lib
        self._sim_h = lib.sim_create(
            self.n, self.nnz, _ptr(self.ip, ctypes.c_int64), _ptr(self.dst, ctypes.c_int32),
            _ptr(self.w, ctypes.c_float), _ptr(self.dly, ctypes.c_int32),
            ctypes.c_float(self.dt_sim), ctypes.c_float(self.tau_s),
            _ptr(tm, ctypes.c_float), _ptr(vt, ctypes.c_float), _ptr(rf, ctypes.c_int32), ctypes.c_int32(8),
        )

    def __del__(self):
        if getattr(self, "_ode_h", None):
            self._ode_lib.fp_destroy(self._ode_h)
            self._ode_h = None
        if getattr(self, "_sim_h", None):
            self._sim_lib.sim_destroy(self._sim_h)
            self._sim_h = None

    def run_ode(
        self,
        T_ms: int,
        dt_bin_ms: int,
        stim_fn: Callable[[int], Tuple[Optional[np.ndarray], Optional[np.ndarray]]],
        rec_idx: np.ndarray,
        silenced_idx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run 139,255-node ODE for T_ms (dt=1 ms), returning [T_ms//dt_bin_ms, len(rec_idx)] rates in Hz."""
        self._ode_lib.fp_reset(self._ode_h)
        self._mod_gain[:] = 1.0
        if silenced_idx is not None and len(silenced_idx) > 0:
            self._mod_gain[silenced_idx] = 0.0
        self._ode_lib.fp_set_mod_gain(self._ode_h, _ptr(self._mod_gain, ctypes.c_float))

        rec_i32 = np.ascontiguousarray(rec_idx, dtype=np.int32)
        rbuf = np.zeros(len(rec_i32), dtype=np.float32)
        n_bins = T_ms // dt_bin_ms
        out = np.zeros((n_bins, len(rec_i32)), dtype=np.float32)
        p_rec = _ptr(rec_i32, ctypes.c_int32)
        p_rb = _ptr(rbuf, ctypes.c_float)
        p_s1 = _ptr(self._zero_s1, ctypes.c_float)
        p_ro = _ptr(self._ro1, ctypes.c_float)
        p_ei0 = _ptr(self._empty_i, ctypes.c_int32)
        p_ef0 = _ptr(self._empty_f, ctypes.c_float)

        scale = 1000.0 / float(dt_bin_ms)
        for t in range(T_ms):
            ei, eh = stim_fn(t)
            if ei is not None and eh is not None and len(ei) > 0:
                ei_c = np.ascontiguousarray(ei, dtype=np.int32)
                eh_c = np.ascontiguousarray(eh, dtype=np.float32)
                self._ode_lib.fp_step_custom(self._ode_h, p_s1, len(ei_c), _ptr(ei_c, ctypes.c_int32), _ptr(eh_c, ctypes.c_float), p_ro)
            else:
                self._ode_lib.fp_step_custom(self._ode_h, p_s1, 0, p_ei0, p_ef0, p_ro)
            self._ode_lib.fp_get_rates(self._ode_h, len(rec_i32), p_rec, p_rb)
            b = t // dt_bin_ms
            if b < n_bins:
                out[b] += rbuf * scale
        return out

    def run_spiking(
        self,
        T_ms: int,
        dt_bin_ms: int,
        poi_idx: np.ndarray,
        poi_hz_1ms: np.ndarray,
        rec_idx: np.ndarray,
        seed: int = 12345,
        silenced_idx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run live 139,255-node spiking simulator (`shiu_sim.so`), returning [n_bins, len(rec_idx)] rates in Hz."""
        T_steps = int(round(T_ms / self.dt_sim))
        bin_steps = int(round(dt_bin_ms / self.dt_sim))
        keep = None
        if silenced_idx is not None and len(silenced_idx) > 0:
            keep = np.ones(self.n, dtype=np.uint8)
            keep[silenced_idx] = 0
        self._sim_lib.sim_reset(
            self._sim_h, _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
            _ptr(keep, ctypes.c_uint8), _ptr(None, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
            1, -1, ctypes.c_uint64(seed),
        )
        # Upsample 1 ms schedule to 0.5 ms simulation steps
        p_hz = np.ascontiguousarray(np.repeat(poi_hz_1ms.astype(np.float32), 2, axis=0)[:T_steps], dtype=np.float32)
        p_idx = np.ascontiguousarray(poi_idx, dtype=np.int32)
        r_idx = np.ascontiguousarray(rec_idx, dtype=np.int32)
        n_bins = T_steps // bin_steps
        cnts = np.zeros((n_bins, len(r_idx)), dtype=np.int32)
        self._sim_lib.sim_run_binned(
            self._sim_h, T_steps, bin_steps,
            len(p_idx), _ptr(p_idx, ctypes.c_int32), _ptr(p_hz, ctypes.c_float), ctypes.c_float(self.w_poi),
            0, _ptr(None, ctypes.c_int32), _ptr(None, ctypes.c_float),
            len(r_idx), _ptr(r_idx, ctypes.c_int32), _ptr(cnts, ctypes.c_int32),
        )
        return cnts.astype(np.float32) * (1000.0 / float(dt_bin_ms))

    def run_spiking_swapin(
        self,
        T_ms: int,
        dt_bin_ms: int,
        poi_idx: np.ndarray,
        poi_hz_1ms: np.ndarray,
        excised_idx: np.ndarray,
        probe_in_groups: List[np.ndarray],
        inject_out_idx: np.ndarray,
        inject_out_w: np.ndarray,
        swap_step_fn: Callable[[np.ndarray, float], float],
        rec_idx: np.ndarray,
        seed: int = 12345,
    ) -> np.ndarray:
        """LIVE SPIKING SWAP-IN inside `cpp/shiu_sim.so`:
        Excises `excised_idx` (`deleted = 1`), measures incoming Poisson/synaptic flux on `probe_in_groups`
        every 0.5 ms tick, calls the blindly synthesized `swap_step_fn(u_groups, dt_ms) -> rate_hz`,
        and injects Poisson synaptic conductance `inject_out_w` directly into `inject_out_idx`!
        """
        T_steps = int(round(T_ms / self.dt_sim))
        bin_steps = int(round(dt_bin_ms / self.dt_sim))
        deleted = np.zeros(self.n, dtype=np.uint8)
        deleted[excised_idx] = 1
        self._sim_lib.sim_reset(
            self._sim_h, _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
            _ptr(None, ctypes.c_uint8), _ptr(deleted, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
            1, -1, ctypes.c_uint64(seed),
        )
        rng = np.random.default_rng(seed + 777)
        p_idx = np.ascontiguousarray(poi_idx, dtype=np.int32)
        p_hz_half = np.repeat(poi_hz_1ms.astype(np.float32), 2, axis=0)[:T_steps]
        inj_idx = np.ascontiguousarray(inject_out_idx, dtype=np.int32)
        inj_w = np.ascontiguousarray(inject_out_w, dtype=np.float32)

        # Build union of probe_in_groups for reading live bin_buf flux (or direct firing of non-deleted inputs!)
        probe_union = np.ascontiguousarray(np.unique(np.concatenate([g for g in probe_in_groups if len(g) > 0])), dtype=np.int32)
        probe_map = {int(g): i for i, g in enumerate(probe_union)}
        grp_local = [np.array([probe_map[int(x)] for x in g], dtype=np.int32) for g in probe_in_groups]

        # Track exponentially smoothed spike rate (Hz) of each input probe group from live emitted spikes!
        in_set_map = {}
        for gi, g in enumerate(probe_in_groups):
            for x in g:
                in_set_map[int(x)] = gi
        grp_sizes = np.array([max(len(g), 1) for g in probe_in_groups], dtype=np.float64)
        u_filt = np.zeros(len(probe_in_groups), dtype=np.float64)
        alpha_u = float(np.exp(-self.dt_sim / 2.5))

        rec_map = {int(x): i for i, x in enumerate(rec_idx)}
        n_bins = T_steps // bin_steps
        cnts = np.zeros((n_bins, len(rec_idx)), dtype=np.int32)
        out_sp = np.zeros(self.n, dtype=np.int32)
        null_i32 = ctypes.POINTER(ctypes.c_int32)()
        null_f32 = ctypes.POINTER(ctypes.c_float)()
        p_sp = _ptr(out_sp, ctypes.c_int32)

        dt_s = self.dt_sim * 1e-3
        for t in range(T_steps):
            # 1) External sensory Poisson arrivals
            g_idx_list, g_val_list = [], []
            if len(p_idx) > 0:
                probs = np.minimum(0.95, p_hz_half[t] * dt_s)
                fired = rng.random(len(p_idx)) < probs
                if np.any(fired):
                    g_idx_list.append(p_idx[fired])
                    g_val_list.append(np.full(int(fired.sum()), self.w_poi, dtype=np.float32))

            # 2) Step blindly synthesized ODE using live smoothed input group rates -> inject into downstream targets!
            out_rate_hz = float(max(0.0, swap_step_fn(u_filt, self.dt_sim)))
            if out_rate_hz > 1e-3 and len(inj_idx) > 0:
                # Expected conductance per tick = sum_pre(w_pre_post) * r_pre * dt_s (delivered stochastically or continuously)
                g_inj = inj_w * float(out_rate_hz * dt_s)
                g_idx_list.append(inj_idx)
                g_val_list.append(g_inj.astype(np.float32))

            if g_idx_list:
                gi_c = np.ascontiguousarray(np.concatenate(g_idx_list), dtype=np.int32)
                gv_c = np.ascontiguousarray(np.concatenate(g_val_list), dtype=np.float32)
                ns = self._sim_lib.sim_step(
                    self._sim_h, len(gi_c), _ptr(gi_c, ctypes.c_int32), _ptr(gv_c, ctypes.c_float),
                    0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n,
                )
            else:
                ns = self._sim_lib.sim_step(
                    self._sim_h, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n,
                )

            # 3) Update live input probe rates & record target spikes
            u_filt *= alpha_u
            if ns > 0:
                sp_arr = out_sp[:ns]
                b = t // bin_steps
                for nid in sp_arr:
                    ni = int(nid)
                    gi = in_set_map.get(ni)
                    if gi is not None:
                        u_filt[gi] += (1.0 - alpha_u) * (1000.0 / self.dt_sim) / grp_sizes[gi]
                    ri = rec_map.get(ni)
                    if ri is not None:
                        cnts[b, ri] += 1

        return cnts.astype(np.float32) * (1000.0 / float(dt_bin_ms))

    def run_spiking_multi_swapin(
        self,
        T_ms: int,
        dt_bin_ms: int,
        poi_idx: np.ndarray,
        poi_hz_1ms: np.ndarray,
        circuits: List[dict],
        rec_idx: np.ndarray,
        seed: int = 12345,
    ) -> np.ndarray:
        """Simultaneous Live Spiking Swap-In of K excised circuits inside `cpp/shiu_sim.so`.
        Each item in `circuits` is a dict with keys:
          `excised_idx`, `probe_in_groups`, `inject_out_idx`, `inject_out_w`, `swap_step_fn`.
        """
        T_steps = int(round(T_ms / self.dt_sim))
        bin_steps = int(round(dt_bin_ms / self.dt_sim))
        deleted = np.zeros(self.n, dtype=np.uint8)
        for c in circuits:
            deleted[c["excised_idx"]] = 1
        self._sim_lib.sim_reset(
            self._sim_h, _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
            _ptr(None, ctypes.c_uint8), _ptr(deleted, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
            1, -1, ctypes.c_uint64(seed),
        )
        rng = np.random.default_rng(seed + 777)
        p_idx = np.ascontiguousarray(poi_idx, dtype=np.int32)
        p_hz_half = np.repeat(poi_hz_1ms.astype(np.float32), 2, axis=0)[:T_steps]

        # Build per-circuit live input trackers
        node_to_trackers: dict = {}
        u_filts = []
        grp_sizes_list = []
        for ci, c in enumerate(circuits):
            grps = c["probe_in_groups"]
            u_filts.append(np.zeros(len(grps), dtype=np.float64))
            grp_sizes_list.append(np.array([max(len(g), 1) for g in grps], dtype=np.float64))
            for gi, g in enumerate(grps):
                for x in g:
                    node_to_trackers.setdefault(int(x), []).append((ci, gi))

        alpha_u = float(np.exp(-self.dt_sim / 2.5))
        rec_map = {int(x): i for i, x in enumerate(rec_idx)}
        n_bins = T_steps // bin_steps
        cnts = np.zeros((n_bins, len(rec_idx)), dtype=np.int32)
        out_sp = np.zeros(self.n, dtype=np.int32)
        null_i32 = ctypes.POINTER(ctypes.c_int32)()
        null_f32 = ctypes.POINTER(ctypes.c_float)()
        p_sp = _ptr(out_sp, ctypes.c_int32)
        dt_s = self.dt_sim * 1e-3

        for t in range(T_steps):
            g_idx_list, g_val_list = [], []
            if len(p_idx) > 0:
                probs = np.minimum(0.95, p_hz_half[t] * dt_s)
                fired = rng.random(len(p_idx)) < probs
                if np.any(fired):
                    g_idx_list.append(p_idx[fired])
                    g_val_list.append(np.full(int(fired.sum()), self.w_poi, dtype=np.float32))

            for ci, c in enumerate(circuits):
                out_rate_hz = float(max(0.0, c["swap_step_fn"](u_filts[ci], self.dt_sim)))
                inj_idx = c["inject_out_idx"]
                if out_rate_hz > 1e-3 and len(inj_idx) > 0:
                    g_idx_list.append(inj_idx)
                    g_val_list.append((c["inject_out_w"] * float(out_rate_hz * dt_s)).astype(np.float32))

            if g_idx_list:
                gi_c = np.ascontiguousarray(np.concatenate(g_idx_list), dtype=np.int32)
                gv_c = np.ascontiguousarray(np.concatenate(g_val_list), dtype=np.float32)
                ns = self._sim_lib.sim_step(
                    self._sim_h, len(gi_c), _ptr(gi_c, ctypes.c_int32), _ptr(gv_c, ctypes.c_float),
                    0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n,
                )
            else:
                ns = self._sim_lib.sim_step(
                    self._sim_h, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n,
                )

            for uf in u_filts:
                uf *= alpha_u
            if ns > 0:
                sp_arr = out_sp[:ns]
                b = t // bin_steps
                if b < n_bins:
                    for nid in sp_arr:
                        ni = int(nid)
                        tks = node_to_trackers.get(ni)
                        if tks is not None:
                            for ci, gi in tks:
                                u_filts[ci][gi] += (1.0 - alpha_u) * (1000.0 / self.dt_sim) / grp_sizes_list[ci][gi]
                        ri = rec_map.get(ni)
                        if ri is not None:
                            cnts[b, ri] += 1

        return cnts.astype(np.float32) * (1000.0 / float(dt_bin_ms))
