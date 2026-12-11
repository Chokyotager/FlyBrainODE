#!/usr/bin/env python3
"""Independent end-to-end reproduction of every headline claim in FlyBrainODE.

Reproduces from scratch with pinned random seeds:
  1. Unseen suites (`Held-Out-4`, `OOD-5 + silent`, `Fresh-8`) across all 4 zero-spiking ODE modes
     and a true **leave-one-out** single-trial spiking stochastic reference, reported on BOTH the
     active stimulus window (`20-250 ms`, excluding pre-onset baseline bins 0-1) AND the full
     `0-250 ms` rollout.
  2. Unpooled all-139,255 individual neuron firing-rate correlation on `fresh_random_14port_pink`.
  3. Shiu et al. (2024) 8 optogenetic activation & silencing assays.
  4. Zero-shot transfer to a synthetic 15,000-neuron mammalian-cortex E/I network (`tau_s = 2 ms`).
  5. Systematic wall-clock runtime measurements across all 4 ODE modes and 1-seed spiking.
  6. Full environment metadata, git commit hash, raw JSON metrics (`results/benchmark_results.json`),
     and underlying binned simulation trajectories (`results/benchmark_trajectories.npz`).

Usage:
  make build
  python3 scripts/fetch_flywire.py
  python3 scripts/benchmark.py --out results/benchmark_results.json --traj-out results/benchmark_trajectories.npz
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fly_brain import FlyBrainODE, PORT_NAMES, RO_NAMES, UNIVERSAL_PARAMS, _default_cpp_so, _default_flywire_npz

NT_SIGN_FAST = np.array([+1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

# Pinned seeds used across all reported benchmark tables
SEEDS = {
    "het_delay_graph": 20261204,
    "train_base": 3000,
    "heldout_base": 4000,
    "ood_base": 5000,
    "fresh8_base": 6000,
    "fresh8_pink_stimulus": 99999,
    "unpooled_139k_base": 7100,
    "optogenetics_base": 1000,
    "mammalian_cortex_graph": 314159,
    "mammalian_cortex_base": 8200,
    "seed_stride_regime": 100,
    "seed_stride_trial": 17,
}


def corr_and_rel(gt: np.ndarray, pred: np.ndarray) -> Tuple[float, float]:
    a = np.asarray(gt, dtype=np.float64).ravel()
    b = np.asarray(pred, dtype=np.float64).ravel()
    r = float(np.corrcoef(a, b)[0, 1]) if (a.std() > 1e-12 and b.std() > 1e-12) else 0.0
    rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))
    return r, rel


def _ptr(arr: Optional[np.ndarray], ctype):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def _load_shiu_lib(so_path: Optional[Path] = None):
    so = Path(so_path) if so_path is not None else (REPO_ROOT / "cpp" / "shiu_sim.so")
    if not so.exists():
        raise FileNotFoundError(f"Missing {so}. Compile first with `make build`.")
    lib = ctypes.CDLL(str(so))
    pi64, pi32, pf32, pu8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8))
    lib.sim_create.restype = ctypes.c_void_p
    lib.sim_create.argtypes = [
        ctypes.c_int32, ctypes.c_int64, pi64, pi32, pf32, pi32,
        ctypes.c_float, ctypes.c_float, pf32, pf32, pi32, ctypes.c_int32,
    ]
    lib.sim_destroy.argtypes = [ctypes.c_void_p]
    lib.sim_reset.argtypes = [
        ctypes.c_void_p, pf32, pf32, pu8, pu8, pu8,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.sim_run_binned.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, pi32, pf32, ctypes.c_float,
        ctypes.c_int32, pi32, pf32,
        ctypes.c_int32, pi32, pi32,
    ]
    lib.sim_run_binned.restype = ctypes.c_int32
    return lib


class ShiuSpikingSim:
    """Thin ctypes interface to `cpp/shiu_sim.so` (Shiu et al. 2024 LIF with heterogeneous delays)."""

    def __init__(
        self,
        npz_path: Optional[Path] = None,
        so_path: Optional[Path] = None,
        custom_graph: Optional[dict] = None,
    ):
        self._lib = _load_shiu_lib(so_path)
        if custom_graph is not None:
            self.n = int(custom_graph["n"])
            self.dt = float(custom_graph.get("dt", 0.5))
            self.tau_m = float(custom_graph.get("tau_m", 20.0))
            self.tau_s = float(custom_graph.get("tau_s", 5.0))
            self.v_thr = float(custom_graph.get("v_thr", 7.0))
            self.tau_ref = float(custom_graph.get("tau_ref", 2.2))
            self.w_poi = float(custom_graph.get("w_poi", 68.75))
            src = np.asarray(custom_graph["src"], dtype=np.int32)
            dst = np.asarray(custom_graph["dst"], dtype=np.int32)
            w = np.asarray(custom_graph["w"], dtype=np.float32)
            dly = np.asarray(custom_graph["dly"], dtype=np.int32)
        else:
            npz = Path(npz_path) if npz_path is not None else _default_flywire_npz()
            if not npz.exists():
                raise FileNotFoundError(f"Missing {npz}. Fetch first with `python3 scripts/fetch_flywire.py`.")
            d = np.load(npz, allow_pickle=False)
            self.n = int(len(d["roots"]))
            self.dt, self.tau_m, self.tau_s, self.v_thr, self.tau_ref = 0.5, 20.0, 5.0, 7.0, 2.2
            self.w_poi = 68.75  # 250 * 0.275 mV (Shiu et al. 2024 external Poisson drive)
            src = d["src"].astype(np.int32)
            dst = d["dst"].astype(np.int32)
            syn = d["syn_count"].astype(np.float32)
            signs = NT_SIGN_FAST[d["edge_nt"].astype(np.int32)]
            keep_e = (syn >= 1.0) & (signs != 0.0)
            src, dst, syn, signs = src[keep_e], dst[keep_e], syn[keep_e], signs[keep_e]
            w = (syn * signs * 0.275).astype(np.float32)
            rng = np.random.default_rng(SEEDS["het_delay_graph"])
            dly = rng.integers(2, 7, size=len(src), dtype=np.int32)

        order = np.lexsort((dst, src))
        src = np.ascontiguousarray(src[order], dtype=np.int32)
        dst = np.ascontiguousarray(dst[order], dtype=np.int32)
        w = np.ascontiguousarray(w[order], dtype=np.float32)
        dly = np.ascontiguousarray(dly[order], dtype=np.int32)
        ip = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(np.bincount(src, minlength=self.n), out=ip[1:])
        self.ip, self.ix, self.w, self.dly = ip, dst, w, dly
        self.W_csr = sp.csc_matrix((w, dst, ip), shape=(self.n, self.n)).tocsr()

        tm_arr = np.full(self.n, self.tau_m, dtype=np.float32)
        vt_arr = np.full(self.n, self.v_thr, dtype=np.float32)
        # Brian2 2.10.1 `timestep(tau_ref, dt) - 1`: floor(tau_ref / dt + 1e-3) - 1
        refr_ticks = max(0, int(math.floor(self.tau_ref / self.dt + 1e-3)) - 1)
        rf_arr = np.full(self.n, refr_ticks, dtype=np.int32)
        self._h = self._lib.sim_create(
            self.n, len(dst),
            _ptr(ip, ctypes.c_int64), _ptr(dst, ctypes.c_int32),
            _ptr(w, ctypes.c_float), _ptr(dly, ctypes.c_int32),
            ctypes.c_float(self.dt), ctypes.c_float(self.tau_s),
            _ptr(tm_arr, ctypes.c_float), _ptr(vt_arr, ctypes.c_float),
            _ptr(rf_arr, ctypes.c_int32), ctypes.c_int32(8),
        )

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.sim_destroy(self._h)
            self._h = None

    def run_binned(
        self,
        T: int,
        bin_steps: int,
        rec_idx: np.ndarray,
        poi_idx: np.ndarray,
        poi_hz: np.ndarray,
        seed: int = 12345,
        silenced_idx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        keep = None
        if silenced_idx is not None and len(silenced_idx) > 0:
            keep = np.ones(self.n, dtype=np.uint8)
            keep[silenced_idx] = 0
        self._lib.sim_reset(
            self._h,
            _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
            _ptr(keep, ctypes.c_uint8), _ptr(None, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
            ctypes.c_int32(1), ctypes.c_int32(-1), ctypes.c_uint64(seed),
        )
        p_idx = np.ascontiguousarray(poi_idx, dtype=np.int32)
        p_hz = np.ascontiguousarray(poi_hz, dtype=np.float32)
        r_idx = np.ascontiguousarray(rec_idx, dtype=np.int32)
        n_bins = (T + bin_steps - 1) // bin_steps
        out = np.zeros((n_bins, len(r_idx)), dtype=np.int32)
        rc = self._lib.sim_run_binned(
            self._h, ctypes.c_int32(T), ctypes.c_int32(bin_steps),
            ctypes.c_int32(len(p_idx)), _ptr(p_idx, ctypes.c_int32), _ptr(p_hz, ctypes.c_float),
            ctypes.c_float(self.w_poi),
            ctypes.c_int32(0), _ptr(None, ctypes.c_int32), _ptr(None, ctypes.c_float),
            ctypes.c_int32(len(r_idx)), _ptr(r_idx, ctypes.c_int32), _ptr(out, ctypes.c_int32),
        )
        if rc != 0:
            raise RuntimeError(f"Native sim_run_binned failed (rc={rc}).")
        return out


def make_port_stim(sens_ports: Dict[str, np.ndarray], waves: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    idx_list, hz_list = [], []
    T = len(next(iter(waves.values())))
    for k, arr in waves.items():
        if float(np.max(arr)) <= 0.0:
            continue
        pidx = sens_ports[k]
        if len(pidx) == 0:
            continue
        idx_list.append(pidx)
        hz_list.append(np.repeat(arr.astype(np.float32)[:, None], len(pidx), axis=1))
    if not idx_list:
        return np.empty(0, dtype=np.int32), np.zeros((T, 0), dtype=np.float32)
    return np.concatenate(idx_list).astype(np.int32), np.concatenate(hz_list, axis=1).astype(np.float32)


def build_repertoire_suite(T: int = 500) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]]]:
    """24-regime whole-brain suite: 14 Train + 4 Held-Out Test + 5 Active OOD (+ 1 Silent)."""
    t = np.linspace(0.0, 1.0, T)
    z = np.zeros(T, dtype=np.float32)
    def empty(): return {k: z.copy() for k in PORT_NAMES}
    step = ((t >= 0.10) & (t < 0.80)).astype(np.float32)
    early = ((t >= 0.08) & (t < 0.55)).astype(np.float32)
    late = ((t >= 0.42) & (t < 0.88)).astype(np.float32)

    train: Dict[str, Dict[str, np.ndarray]] = {}
    for k, rate in [
        ("sugar", 180), ("bitter", 180),
        ("olf_appetitive", 170), ("olf_aversive", 170), ("olf_pheromone", 170), ("olf_broad", 150),
        ("auditory", 180), ("wind_gravity", 170), ("grooming_bristle", 160), ("thermo_hygro", 170),
    ]:
        w = empty(); w[k] = rate * step; train[f"pure_{k}"] = w
    w = empty(); w["ascending_vnc"] = 140 * early; w["wind_gravity"] = 140 * late; train["walk_wind"] = w
    w = empty()
    w["vis_looming"] = (200 * np.clip((t - 0.15) / 0.45, 0.0, 1.0) * (t < 0.72)).astype(np.float32)
    w["wind_gravity"] = 120 * ((t >= 0.45) & (t < 0.80)).astype(np.float32)
    train["looming_escape"] = w
    w = empty()
    w["vis_object_flow"] = 130 * early; w["vis_compass"] = 140 * step
    w["auditory"] = 160 * late; w["olf_pheromone"] = 150 * step
    train["courtship_visual_song"] = w
    w = empty()
    w["sugar"] = 140 * early; w["bitter"] = 140 * late
    w["olf_appetitive"] = 130 * early; w["olf_aversive"] = 130 * late
    w["grooming_bristle"] = 120 * ((t >= 0.25) & (t < 0.75)).astype(np.float32)
    w["ascending_vnc"] = 110 * late; w["vis_object_flow"] = 110 * early; w["thermo_hygro"] = 110 * late
    train["train_multimodal_A"] = w

    held: Dict[str, Dict[str, np.ndarray]] = {}
    w = empty()
    w["sugar"] = 135 * ((t > 0.06) & (t < 0.56)).astype(np.float32)
    w["bitter"] = 140 * ((t > 0.44) & (t < 0.88)).astype(np.float32)
    w["olf_appetitive"] = 125 * ((t > 0.08) & (t < 0.62)).astype(np.float32)
    w["olf_broad"] = 120 * ((t > 0.34) & (t < 0.84)).astype(np.float32)
    w["wind_gravity"] = 115 * ((t > 0.20) & (t < 0.72)).astype(np.float32)
    w["auditory"] = 130 * ((t > 0.40) & (t < 0.86)).astype(np.float32)
    w["vis_looming"] = 160 * ((t > 0.55) & (t < 0.82)).astype(np.float32)
    w["ascending_vnc"] = 105 * ((t > 0.15) & (t < 0.78)).astype(np.float32)
    w["thermo_hygro"] = 100 * (t > 0.50).astype(np.float32)
    held["heldout_wholebrain_mm"] = w

    w = empty()
    w["vis_object_flow"] = 145 * ((t > 0.05) & (t < 0.85)).astype(np.float32)
    w["vis_compass"] = 135 * ((t > 0.05) & (t < 0.85)).astype(np.float32)
    w["wind_gravity"] = 130 * ((t > 0.10) & (t < 0.80)).astype(np.float32)
    w["vis_looming"] = 210 * ((t > 0.45) & (t < 0.65)).astype(np.float32)
    held["heldout_flight_looming"] = w

    w = empty()
    w["sugar"] = 175 * ((t > 0.08) & (t < 0.82)).astype(np.float32)
    w["grooming_bristle"] = 155 * ((t > 0.35) & (t < 0.75)).astype(np.float32)
    w["olf_aversive"] = 150 * ((t > 0.48) & (t < 0.88)).astype(np.float32)
    held["heldout_feed_groom_conflict"] = w

    w = empty()
    w["olf_pheromone"] = 160 * ((t > 0.10) & (t < 0.75)).astype(np.float32)
    w["auditory"] = 170 * ((t > 0.25) & (t < 0.85)).astype(np.float32)
    w["ascending_vnc"] = 130 * ((t > 0.08) & (t < 0.80)).astype(np.float32)
    held["heldout_social_walk"] = w

    ood: Dict[str, Dict[str, np.ndarray]] = {}
    w = empty()
    w["olf_appetitive"] = (180 * (((t * 12).astype(int) % 2) == 0)).astype(np.float32)
    w["sugar"] = (180 * (((t * 12).astype(int) % 2) == 1)).astype(np.float32)
    w["vis_looming"] = (190 * (((t * 8).astype(int) % 3) == 0)).astype(np.float32)
    w["grooming_bristle"] = (160 * (((t * 7).astype(int) % 3) == 1)).astype(np.float32)
    ood["ood_rapid_switch"] = w

    w = empty()
    w["olf_appetitive"] = (170 * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    w["vis_object_flow"] = (160 * (0.5 - 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    w["ascending_vnc"] = (140 * (0.5 + 0.5 * np.cos(2 * np.pi * 2 * t))).astype(np.float32)
    ood["ood_antiphase_osc"] = w

    pulse = (((t > 0.15) & (t < 0.27)) | ((t > 0.58) & (t < 0.70))).astype(np.float32)
    w = empty(); w["vis_looming"] = 220 * pulse; w["wind_gravity"] = 180 * pulse; w["auditory"] = 170 * pulse
    ood["ood_double_startle"] = w

    w = empty()
    w["olf_broad"] = (200 * np.clip((t - 0.10) / 0.80, 0.0, 1.0)).astype(np.float32)
    w["thermo_hygro"] = (180 * np.clip((t - 0.20) / 0.70, 0.0, 1.0)).astype(np.float32)
    ood["ood_slow_ramp"] = w

    w = empty()
    for k in ("sugar", "olf_appetitive", "wind_gravity", "vis_object_flow", "ascending_vnc", "auditory"):
        w[k] = 220 * ((t > 0.12) & (t < 0.82)).astype(np.float32)
    ood["ood_overdrive"] = w
    ood["ood_silent"] = empty()

    return train, held, ood


def build_fresh8_suite(T: int = 500) -> Dict[str, Dict[str, np.ndarray]]:
    """8 unseen adversarial regimes never used during calibration or distillation."""
    t = np.linspace(0.0, 1.0, T)
    z = np.zeros(T, dtype=np.float32)
    def empty(): return {k: z.copy() for k in PORT_NAMES}
    reg: Dict[str, Dict[str, np.ndarray]] = {}

    w = empty()
    w["sugar"] = (170 * (0.5 + 0.5 * np.sin(2 * np.pi * (1.5 + 5.0 * t) * t)) * (t > 0.05)).astype(np.float32)
    w["olf_appetitive"] = (150 * (0.5 + 0.5 * np.cos(2 * np.pi * (1.0 + 4.0 * t) * t)) * (t > 0.05)).astype(np.float32)
    w["vis_looming"] = (160 * (0.5 + 0.5 * np.sin(2 * np.pi * (2.0 + 3.0 * t) * t)) * (t > 0.10)).astype(np.float32)
    w["grooming_bristle"] = (130 * (0.5 - 0.5 * np.cos(2 * np.pi * 3.0 * t)) * (t > 0.15)).astype(np.float32)
    reg["fresh_chirp_sweeps"] = w

    w = empty()
    b1 = ((t >= 0.10) & (t < 0.16)) | ((t >= 0.40) & (t < 0.46)) | ((t >= 0.70) & (t < 0.76))
    b2 = ((t >= 0.25) & (t < 0.31)) | ((t >= 0.55) & (t < 0.61))
    w["sugar"] = (220 * b1).astype(np.float32)
    w["vis_looming"] = (210 * b2).astype(np.float32)
    w["auditory"] = (190 * b1).astype(np.float32)
    reg["fresh_sparse_microbursts"] = w

    w = empty()
    w["sugar"] = (55 * ((t > 0.08) & (t < 0.85))).astype(np.float32)
    w["olf_appetitive"] = (45 * ((t > 0.15) & (t < 0.80))).astype(np.float32)
    w["vis_object_flow"] = (40 * ((t > 0.20) & (t < 0.75))).astype(np.float32)
    w["ascending_vnc"] = (35 * ((t > 0.10) & (t < 0.90))).astype(np.float32)
    w["wind_gravity"] = (30 * ((t > 0.05) & (t < 0.95))).astype(np.float32)
    reg["fresh_low_rate_threshold"] = w

    w = empty()
    w["sugar"] = (220 * ((t > 0.05) & (t < 0.92))).astype(np.float32)
    w["bitter"] = (240 * (((t > 0.25) & (t < 0.42)) | ((t > 0.60) & (t < 0.78)))).astype(np.float32)
    reg["fresh_bitter_override_pulses"] = w

    w = empty()
    w["thermo_hygro"] = (180 * ((t > 0.10) & (t < 0.80))).astype(np.float32)
    w["ascending_vnc"] = (170 * ((t > 0.05) & (t < 0.65))).astype(np.float32)
    w["auditory"] = (190 * ((t > 0.20) & (t < 0.85))).astype(np.float32)
    w["olf_pheromone"] = (180 * ((t > 0.30) & (t < 0.90))).astype(np.float32)
    reg["fresh_thermo_asc_courtship"] = w

    rng = np.random.default_rng(SEEDS["fresh8_pink_stimulus"])
    w = empty()
    kern = np.exp(-0.5 * (np.linspace(-2.5, 2.5, 41) ** 2))
    kern /= kern.sum()
    for k in PORT_NAMES:
        raw = rng.uniform(0.0, 260.0, size=T)
        sm = np.convolve(raw, kern, mode="same")
        gate = rng.random() > 0.25
        w[k] = (sm * (t > 0.05) if gate else np.zeros(T)).astype(np.float32)
    reg["fresh_random_14port_pink"] = w

    w = empty()
    w["sugar"] = (350 * ((t > 0.08) & (t < 0.82))).astype(np.float32)
    w["vis_looming"] = (350 * ((t > 0.25) & (t < 0.70))).astype(np.float32)
    w["olf_aversive"] = (350 * ((t > 0.15) & (t < 0.88))).astype(np.float32)
    w["grooming_bristle"] = (300 * ((t > 0.40) & (t < 0.90))).astype(np.float32)
    reg["fresh_ultra_high_350hz"] = w

    w = empty()
    w["olf_aversive"] = (200 * np.clip((t - 0.10) / 0.35, 0, 1) * (t < 0.85)).astype(np.float32)
    w["wind_gravity"] = (180 * ((t > 0.05) & (t < 0.90))).astype(np.float32)
    w["vis_compass"] = (190 * ((t > 0.15) & (t < 0.85))).astype(np.float32)
    w["vis_object_flow"] = (160 * ((t > 0.20) & (t < 0.80))).astype(np.float32)
    reg["fresh_flight_avoidance"] = w

    return reg


def run_gt_suite(
    sim: ShiuSpikingSim,
    sens_ports: Dict[str, np.ndarray],
    ro_ports: Dict[str, np.ndarray],
    suite: Dict[str, Dict[str, np.ndarray]],
    n_seeds: int,
    seed_base: int,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    ro_arrs = [ro_ports[k] for k in RO_NAMES]
    rec_ro = np.concatenate(ro_arrs).astype(np.int32)
    offs = np.cumsum([0] + [len(g) for g in ro_arrs])
    names = list(suite.keys())
    trials_all = []
    for idx, rn in enumerate(names):
        p_idx, p_hz = make_port_stim(sens_ports, suite[rn])
        trials = []
        for s in range(n_seeds):
            sd = seed_base + idx * SEEDS["seed_stride_regime"] + s * SEEDS["seed_stride_trial"]
            m = sim.run_binned(500, 20, rec_ro, p_idx, p_hz, seed=sd)
            trials.append(np.column_stack([m[:, offs[g]:offs[g + 1]].sum(1) for g in range(4)]).astype(np.float32))
        trials_all.append(np.stack(trials, axis=0))
    arr = np.stack(trials_all, axis=0)  # [N_reg, n_seeds, 25, 4]
    return names, arr.mean(axis=1), arr


def single_trial_loo_ref(trials_arr: np.ndarray, idx_slice: Optional[List[int]] = None, start_bin: int = 2) -> Tuple[float, float]:
    """True leave-one-out single-trial spiking reference (never includes trial s in its own mean)."""
    tr = trials_arr if idx_slice is None else trials_arr[idx_slice]
    n_s = tr.shape[1]
    rs, rels = [], []
    for s in range(n_s):
        loo_mean = np.delete(tr, s, axis=1).mean(axis=1)
        r, rel = corr_and_rel(loo_mean[:, start_bin:], tr[:, s, start_bin:])
        rs.append(r); rels.append(rel)
    return round(float(np.mean(rs)), 4), round(float(np.mean(rels)), 4)


def run_optogenetic_suite(sim: ShiuSpikingSim, exact_brain: FlyBrainODE, n_seeds: int = 3) -> Dict[str, object]:
    meta = exact_brain.exact.meta
    sc, cc, sub, pt, sd, nt = (meta[k] for k in ("super_class", "class", "sub_class", "primary_type", "side", "neuron_nt"))

    sugar_grn = np.flatnonzero((cc == "gustatory") & (sub == "sugar/water")).astype(np.int32)
    bitter_grn = np.flatnonzero((cc == "gustatory") & (sub == "bitter")).astype(np.int32)
    groom_jo = np.flatnonzero((sc == "sensory") & (np.isin(pt, ["JO-C", "JO-E"]) | (sub == "grooming"))).astype(np.int32)
    lc4_lplc2 = np.flatnonzero(np.isin(pt, ["LC4", "LPLC2"])).astype(np.int32)
    lc4_lplc2_R = np.flatnonzero(np.isin(pt, ["LC4", "LPLC2"]) & (sd == "right")).astype(np.int32)
    olf_app_t = ["ORN_DM1", "ORN_DM2", "ORN_DM3", "ORN_DM4", "ORN_VA2", "ORN_VM2", "ORN_VM5d", "ORN_VM7d", "ORN_DM5", "ORN_DM6"]
    olf_app_L = np.flatnonzero((sc == "sensory") & np.isin(pt, olf_app_t) & (sd == "left")).astype(np.int32)

    rec_groups = {
        "proboscis_MN": np.flatnonzero((sc == "motor") & (sub == "proboscis_motor_neuron")).astype(np.int32),
        "haustellum_MN": np.flatnonzero((sc == "motor") & (sub == "haustellum_motor_neuron")).astype(np.int32),
        "DNp01_GF_chem": np.flatnonzero(pt == "DNp01").astype(np.int32),
        "DN_escape": np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"])).astype(np.int32),
        "DN_escape_L": np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"]) & (sd == "left")).astype(np.int32),
        "DN_escape_R": np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"]) & (sd == "right")).astype(np.int32),
        "DN_groom_ant": np.flatnonzero(np.isin(pt, ["DNb06", "DNg35", "DNg84", "DNg29"])).astype(np.int32),
        "DNa01_02_L": np.flatnonzero(np.isin(pt, ["DNa01", "DNa02"]) & (sd == "left")).astype(np.int32),
        "DNa01_02_R": np.flatnonzero(np.isin(pt, ["DNa01", "DNa02"]) & (sd == "right")).astype(np.int32),
        "DNp09_walk": np.flatnonzero(pt == "DNp09").astype(np.int32),
        "MDN_back": np.flatnonzero(pt == "MDN").astype(np.int32),
        "DNg02_flight": np.flatnonzero(np.array([x.startswith("DNg02") for x in pt])).astype(np.int32),
        "desc_L": np.flatnonzero((sc == "descending") & (sd == "left")).astype(np.int32),
        "desc_R": np.flatnonzero((sc == "descending") & (sd == "right")).astype(np.int32),
    }

    in_from_sug = np.asarray(sim.W_csr[:, sugar_grn].maximum(0).sum(axis=1)).ravel()
    out_to_prob = np.asarray(sim.W_csr[rec_groups["proboscis_MN"], :].maximum(0).sum(axis=0)).ravel()
    relay_score = in_from_sug * out_to_prob * (nt == 0) * (sc == "central")
    sez_relays = np.argsort(-relay_score)[:25].astype(np.int32)
    sez_relays = sez_relays[relay_score[sez_relays] > 0]

    assays = [
        ("1_sugar_proboscis_activation", sugar_grn, 200.0, None, "proboscis_MN"),
        ("2_bitter_suppresses_feeding", np.concatenate([sugar_grn, bitter_grn]), 200.0, None, "proboscis_MN"),
        ("3_sez_relay_silencing_blocks_feeding", sugar_grn, 200.0, sez_relays, "proboscis_MN"),
        ("4_antennal_grooming_circuit", groom_jo, 200.0, None, "DN_groom_ant"),
        ("5_looming_escape_takeoff", lc4_lplc2, 200.0, None, "DN_escape"),
        ("6_unilateral_right_looming_asymmetry", lc4_lplc2_R, 200.0, None, "DN_escape_R"),
        ("7_unilateral_left_odour_steering", olf_app_L, 200.0, None, "DNa01_02_L"),
        ("8_direct_mdn_moonwalker_activation", rec_groups["MDN_back"], 200.0, None, "MDN_back"),
    ]

    all_rec = np.ascontiguousarray(np.unique(np.concatenate(list(rec_groups.values()))), dtype=np.int32)
    rmap = {int(g): i for i, g in enumerate(all_rec)}
    ex_ode = exact_brain.exact
    rbuf = np.zeros(len(all_rec), dtype=np.float32)
    zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)

    def run_exact_opto(stim_idx, hz, sil_idx):
        prev_gain = ex_ode.mod_gain.copy()
        try:
            ex_ode.mod_gain[:] = 1.0
            if sil_idx is not None and len(sil_idx) > 0:
                ex_ode.mod_gain[sil_idx] = 0.0
            ex_ode.sync_mod_gain()
            ex_ode.reset()
            ext_hz = np.full(len(stim_idx), float(hz), dtype=np.float32)
            rsum = np.zeros(len(all_rec), dtype=np.float64)
            for _ in range(250):
                ex_ode.step_raw(zero_s, ext_idx=stim_idx, ext_hz=ext_hz)
                if ex_ode.backend == "cpp":
                    ex_ode._lib.fp_get_rates(ex_ode._h, len(all_rec), all_rec.ctypes.data_as(ex_ode._pi32), rbuf.ctypes.data_as(ex_ode._pf32))
                    rsum += rbuf
                else:
                    rsum += ex_ode.rate[all_rec]
            hz_arr = (rsum / 250.0) * 1000.0
            return {g: round(float(np.mean([hz_arr[rmap[int(j)]] for j in idx])), 2) if len(idx) else 0.0 for g, idx in rec_groups.items()}
        finally:
            ex_ode.mod_gain[:] = prev_gain
            ex_ode.sync_mod_gain()

    rows, gt_vec, ex_vec = [], [], []
    for a_i, (name, stim_idx, hz, sil_idx, key_ro) in enumerate(assays):
        poi_hz = np.full((500, len(stim_idx)), float(hz), dtype=np.float32)
        acc = np.zeros(len(all_rec), dtype=np.float64)
        for s in range(n_seeds):
            cnt = sim.run_binned(500, 500, all_rec, stim_idx, poi_hz, seed=SEEDS["optogenetics_base"] + a_i * 50 + s + 1, silenced_idx=sil_idx)[0]
            acc += cnt / (0.25 * n_seeds)
        gt_r = {g: round(float(np.mean([acc[rmap[int(j)]] for j in idx])), 2) if len(idx) else 0.0 for g, idx in rec_groups.items()}
        ex_r = run_exact_opto(stim_idx, hz, sil_idx)
        for g in rec_groups:
            gt_vec.append(gt_r[g]); ex_vec.append(ex_r[g])
        rows.append({"assay": name, "key_readout": key_ro, "gt_key_hz": gt_r[key_ro], "exact_key_hz": ex_r[key_ro], "gt_hz": gt_r, "exact_hz": ex_r})

    rm = {r["assay"]: r for r in rows}
    def _chk(label, g_ok, e_ok):
        return {"check": label, "gt_pass": bool(g_ok), "exact_pass": bool(e_ok), "agree": bool(g_ok) == bool(e_ok)}

    s_g, s_e = rm["1_sugar_proboscis_activation"]["gt_hz"]["proboscis_MN"], rm["1_sugar_proboscis_activation"]["exact_hz"]["proboscis_MN"]
    b_g, b_e = rm["2_bitter_suppresses_feeding"]["gt_hz"]["proboscis_MN"], rm["2_bitter_suppresses_feeding"]["exact_hz"]["proboscis_MN"]
    z_g, z_e = rm["3_sez_relay_silencing_blocks_feeding"]["gt_hz"]["proboscis_MN"], rm["3_sez_relay_silencing_blocks_feeding"]["exact_hz"]["proboscis_MN"]
    g_g, g_e = rm["4_antennal_grooming_circuit"]["gt_hz"]["DN_groom_ant"], rm["4_antennal_grooming_circuit"]["exact_hz"]["DN_groom_ant"]
    l_g, l_e = rm["5_looming_escape_takeoff"]["gt_hz"]["DN_escape"], rm["5_looming_escape_takeoff"]["exact_hz"]["DN_escape"]
    r6_g, r6_e = rm["6_unilateral_right_looming_asymmetry"]["gt_hz"], rm["6_unilateral_right_looming_asymmetry"]["exact_hz"]
    r7_g, r7_e = rm["7_unilateral_left_odour_steering"]["gt_hz"], rm["7_unilateral_left_odour_steering"]["exact_hz"]
    r8_g, r8_e = rm["8_direct_mdn_moonwalker_activation"]["gt_hz"], rm["8_direct_mdn_moonwalker_activation"]["exact_hz"]

    checks = [
        _chk("1. Sugar drives proboscis MNs (>20 Hz)", s_g > 20, s_e > 20),
        _chk("2. Bitter suppresses sugar feeding", b_g < s_g, b_e < s_e),
        _chk("3. SEZ relay silencing drops feeding (>20%)", z_g < 0.8 * s_g, z_e < 0.8 * s_e),
        _chk("4. Antennal JO-C/E recruits grooming DNs (>40 Hz)", g_g > 40, g_e > 40),
        _chk("5. LC4+LPLC2 activates DNp02/04/11 (>150 Hz)", l_g > 150, l_e > 150),
        _chk("6. Unilateral R-looming lateralises escape (R > L)", r6_g["DN_escape_R"] > r6_g["DN_escape_L"] + 50, r6_e["DN_escape_R"] > r6_e["DN_escape_L"] + 50),
        _chk("7. Unilateral L-odour drives bilateral asymmetry (desc_R > desc_L)", r7_g["desc_R"] > r7_g["desc_L"], r7_e["desc_R"] > r7_e["desc_L"]),
        _chk("8. Direct MDN drives MDN (>100 Hz) with zero feeding cross-talk (<2 Hz)", r8_g["MDN_back"] > 100 and r8_g["proboscis_MN"] < 2, r8_e["MDN_back"] > 100 and r8_e["proboscis_MN"] < 2),
    ]
    r_opto, rel_opto = corr_and_rel(np.array(gt_vec), np.array(ex_vec))
    return {
        "passed": sum(int(c["agree"] and c["exact_pass"]) for c in checks),
        "total": len(checks),
        "named_neuron_pearson_r": round(r_opto, 4),
        "named_neuron_rel_l2": round(rel_opto, 4),
        "checks": checks,
        "assays": rows,
    }


def run_mammalian_cortex_transfer(n_seeds: int = 6) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    """Zero-shot transfer to a synthetic 15,000-neuron E/I mammalian cortex (`tau_m=10, tau_s=2, v_thr=15, tau_ref=2ms`)."""
    rng = np.random.default_rng(SEEDS["mammalian_cortex_graph"])
    n_c = 15000
    nt_c = (rng.random(n_c) >= 0.80).astype(np.int32)
    nt_c[:800] = 0
    sp_c = {f"c{k}": np.arange(k * 200, (k + 1) * 200, dtype=np.int32) for k in range(4)}
    rp_c = {f"o{k}": np.arange(n_c - (4 - k) * 250, n_c - (3 - k) * 250, dtype=np.int32) for k in range(4)}
    s_c = np.repeat(np.arange(n_c, dtype=np.int32), 20)
    d_c = rng.integers(0, n_c, size=len(s_c), dtype=np.int32)
    syn_c = np.clip(np.round(np.exp(rng.normal(1.2, 0.9, len(s_c)))), 1.0, 150.0).astype(np.float32)
    w_c = (syn_c * np.where(nt_c[s_c] == 0, 1.0, -1.0) * 1.90).astype(np.float32)
    dl_c = rng.integers(2, 7, size=len(s_c), dtype=np.int32)

    sim_c = ShiuSpikingSim(custom_graph=dict(n=n_c, src=s_c, dst=d_c, w=w_c, dly=dl_c, dt=0.5, tau_m=10.0, tau_s=2.0, v_thr=15.0, tau_ref=2.0, w_poi=150.0))
    t_m = np.linspace(0.0, 1.0, 500)
    w_mam = {
        "c0": (180 * ((t_m > 0.08) & (t_m < 0.78))).astype(np.float32),
        "c1": (160 * (0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t_m)) * (t_m > 0.10)).astype(np.float32),
        "c2": (200 * ((t_m > 0.30) & (t_m < 0.85))).astype(np.float32),
        "c3": (140 * ((t_m > 0.15) & (t_m < 0.65))).astype(np.float32),
    }

    ro_arrs = [rp_c[f"o{k}"] for k in range(4)]
    rec_ro = np.concatenate(ro_arrs).astype(np.int32)
    offs = np.cumsum([0] + [len(g) for g in ro_arrs])
    p_idx, p_hz = make_port_stim(sp_c, w_mam)
    trials = []
    for s in range(n_seeds):
        m = sim_c.run_binned(500, 20, rec_ro, p_idx, p_hz, seed=SEEDS["mammalian_cortex_base"] + s * SEEDS["seed_stride_trial"])
        trials.append(np.column_stack([m[:, offs[g]:offs[g + 1]].sum(1) for g in range(4)]).astype(np.float32))
    tr_arr = np.stack(trials, axis=0)  # [n_seeds, 25, 4]
    gt_mean = tr_arr.mean(axis=0)

    # Run `cpp/flybrain_ode.so` directly with the SAME 4 universal constants (zero refit!)
    lib = ctypes.CDLL(str(_default_cpp_so()))
    pi64, pi32, pf32, pu8, pi8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8))
    lib.fp_create_ex.restype = ctypes.c_void_p
    lib.fp_create_ex.argtypes = [ctypes.c_int32, ctypes.c_int64, pi64, pi32, pf32, pi32, pu8, ctypes.c_int32, pi8, ctypes.c_int32, pi8, ctypes.c_float, ctypes.c_float]
    lib.fp_destroy.argtypes = [ctypes.c_void_p]
    lib.fp_set_delta_eps.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.fp_set_biophysics.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 5
    lib.fp_set_biophysics.restype = ctypes.c_int32
    lib.fp_set_params.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 11 + [pf32, pf32, pf32]
    lib.fp_set_params.restype = ctypes.c_int32
    lib.fp_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, pf32, pf32]
    lib.fp_run_binned.restype = ctypes.c_int32

    po = np.full(n_c, -1, dtype=np.int8)
    for k in range(4): po[sp_c[f"c{k}"]] = k
    ro = np.full(n_c, -1, dtype=np.int8)
    for k in range(4): ro[rp_c[f"o{k}"]] = k
    cc = np.zeros(n_c, dtype=np.uint8)
    h = lib.fp_create_ex(
        n_c, len(sim_c.ix),
        sim_c.ip.ctypes.data_as(pi64), sim_c.ix.ctypes.data_as(pi32),
        sim_c.w.ctypes.data_as(pf32), sim_c.dly.ctypes.data_as(pi32),
        cc.ctypes.data_as(pu8), 4, po.ctypes.data_as(pi8), 4, ro.ctypes.data_as(pi8),
        ctypes.c_float(0.5), ctypes.c_float(1.0),
    )
    lib.fp_set_delta_eps(h, ctypes.c_float(5e-4), ctypes.c_float(0.02))
    if lib.fp_set_biophysics(h, ctypes.c_float(10.0), ctypes.c_float(2.0), ctypes.c_float(15.0), ctypes.c_float(2.0), ctypes.c_float(150.0)) != 0:
        raise RuntimeError("Native fp_set_biophysics failed in mammalian generalization check.")
    ones4, zeros4 = np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)
    p = UNIVERSAL_PARAMS
    if lib.fp_set_params(
        h,
        ctypes.c_float(p["tau_base_ms"]), ctypes.c_float(p["c_adapt_tau"]),
        ctypes.c_float(p["c_bs"]), ctypes.c_float(p["c_res"]),
        ctypes.c_float(p["c_var_scale"]), ctypes.c_float(1.0),
        ctypes.c_float(0.0), ctypes.c_float(1.0), ctypes.c_float(1.0), ctypes.c_float(0.0),
        ctypes.c_float(p["sigma_0"]),
        ones4.ctypes.data_as(pf32), zeros4.ctypes.data_as(pf32), ones4.ctypes.data_as(pf32),
    ) != 0:
        raise RuntimeError("Native fp_set_params failed in mammalian generalization check.")
    S_1ms = np.ascontiguousarray(np.column_stack([w_mam[f"c{k}"].reshape(250, 2).mean(1) for k in range(4)]), dtype=np.float32)
    pred = np.zeros((25, 4), dtype=np.float32)
    if lib.fp_run_binned(h, 250, 10, S_1ms.ctypes.data_as(pf32), pred.ctypes.data_as(pf32)) != 0:
        raise RuntimeError("Native fp_run_binned failed in mammalian generalization check.")
    lib.fp_destroy(h)

    r20, e20 = corr_and_rel(gt_mean[2:], pred[2:])
    r0, e0 = corr_and_rel(gt_mean, pred)
    loo20 = single_trial_loo_ref(tr_arr[None], start_bin=2)
    loo0 = single_trial_loo_ref(tr_arr[None], start_bin=0)
    res = {
        "n_neurons": n_c,
        "biophysics": {"tau_m_ms": 10.0, "tau_s_ms": 2.0, "v_thr_mv": 15.0, "tau_ref_ms": 2.0, "w_poi_mv": 150.0},
        "window_20_250ms": {"exact_r": round(r20, 4), "exact_rel_l2": round(e20, 4), "loo_ref_r": loo20[0], "loo_ref_rel_l2": loo20[1]},
        "window_0_250ms": {"exact_r": round(r0, 4), "exact_rel_l2": round(e0, 4), "loo_ref_r": loo0[0], "loo_ref_rel_l2": loo0[1]},
    }
    return res, gt_mean, tr_arr, pred


def benchmark_runtimes(sim: ShiuSpikingSim, modes: Dict[str, FlyBrainODE], sp_ports, ro_ports, w_probe: Dict[str, np.ndarray], n_runs: int = 5) -> Dict[str, Dict[str, float]]:
    """Measure median wall-clock rollout time (ms) for 250 ms simulation across all modes + 1-seed spiking."""
    ro_arrs = [ro_ports[k] for k in RO_NAMES]
    rec_ro = np.concatenate(ro_arrs).astype(np.int32)
    p_idx, p_hz = make_port_stim(sp_ports, w_probe)

    # Warmup + timed runs for 1-seed spiking simulator
    sim.run_binned(500, 20, rec_ro, p_idx, p_hz, seed=991)
    ts_spk = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        sim.run_binned(500, 20, rec_ro, p_idx, p_hz, seed=992 + i)
        ts_spk.append((time.perf_counter() - t0) * 1000.0)
    out: Dict[str, Dict[str, float]] = {"spiking_1seed_cpp": {"median_ms": round(float(np.median(ts_spk)), 2), "min_ms": round(float(np.min(ts_spk)), 2)}}

    for mname, mdl in modes.items():
        mdl.run(w_probe)  # warmup
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            mdl.run(w_probe)
            ts.append((time.perf_counter() - t0) * 1000.0)
        out[mname] = {"median_ms": round(float(np.median(ts)), 2), "min_ms": round(float(np.min(ts)), 2)}
    return out


def collect_environment() -> Dict[str, object]:
    def _git(args):
        try:
            return subprocess.check_output(["git", *args], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }


def main():
    ap = argparse.ArgumentParser(description="Reproduce all FlyBrainODE benchmark suites from scratch.")
    ap.add_argument("--out", type=str, default=str(REPO_ROOT / "results" / "benchmark_results.json"), help="Output JSON path")
    ap.add_argument("--traj-out", type=str, default=str(REPO_ROOT / "results" / "benchmark_trajectories.npz"), help="Output NPZ trajectories path")
    ap.add_argument("--skip-opto", action="store_true", help="Skip the 8 Shiu optogenetic assays")
    ap.add_argument("--skip-139k", action="store_true", help="Skip the 139,255 individual neuron scatter")
    ap.add_argument("--skip-cortex", action="store_true", help="Skip synthetic mammalian cortex transfer")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 84)
    print("  FlyBrainODE Independent Benchmark Reproduction (Pinned Seeds, True LOO Reference)")
    print("=" * 84, flush=True)

    sim = ShiuSpikingSim()
    full_brain = FlyBrainODE(mode="full", backend="auto")
    modes = {
        "full": full_brain,
        "distilled": FlyBrainODE(mode="distilled"),
        "symbolic": FlyBrainODE(mode="symbolic"),
        "high_level_symbolic": FlyBrainODE(mode="high_level_symbolic"),
    }
    sp_ports, ro_ports = full_brain.full.sens_ports, full_brain.full.readout_ports
    _, held_reg, ood_reg = build_repertoire_suite(T=500)
    fresh_reg = build_fresh8_suite(T=500)

    print("[1] Generating multi-seed 139,255-neuron spiking ground truth...", flush=True)
    ho_names, Y_ho_gt, Y_ho_tr = run_gt_suite(sim, sp_ports, ro_ports, held_reg, n_seeds=6, seed_base=SEEDS["heldout_base"])
    ood_names, Y_ood_gt, Y_ood_tr = run_gt_suite(sim, sp_ports, ro_ports, ood_reg, n_seeds=6, seed_base=SEEDS["ood_base"])
    fr_names, Y_fr_gt, Y_fr_tr = run_gt_suite(sim, sp_ports, ro_ports, fresh_reg, n_seeds=8, seed_base=SEEDS["fresh8_base"])

    act_ood = [i for i, nm in enumerate(ood_names) if nm != "ood_silent"]
    sil_idx = ood_names.index("ood_silent")

    # True leave-one-out single-trial spiking stochastic reference on BOTH windows (20-250ms & 0-250ms)
    loo_ho_20, loo_ho_0 = single_trial_loo_ref(Y_ho_tr, start_bin=2), single_trial_loo_ref(Y_ho_tr, start_bin=0)
    loo_ood_20, loo_ood_0 = single_trial_loo_ref(Y_ood_tr, act_ood, start_bin=2), single_trial_loo_ref(Y_ood_tr, act_ood, start_bin=0)
    loo_fr_20, loo_fr_0 = single_trial_loo_ref(Y_fr_tr, start_bin=2), single_trial_loo_ref(Y_fr_tr, start_bin=0)

    print("\n[2] Active window 20-250 ms (bins 2..24, excluding pre-onset baseline 0-20 ms):", flush=True)
    hdr = f"  {'Model':22s} | {'Fresh-8 (r / L2)':18s} | {'OOD-5 (r / L2)':18s} | {'Held-Out-4 (r / L2)':19s} | {'Silent':8s}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    print(f"  {'Single-trial LOO ref':22s} | {loo_fr_20[0]:.4f} ({loo_fr_20[1]*100:5.2f}%)   | {loo_ood_20[0]:.4f} ({loo_ood_20[1]*100:5.2f}%)   | {loo_ho_20[0]:.4f} ({loo_ho_20[1]*100:5.2f}%)    | 0.000000")

    suite_summary: Dict[str, dict] = {
        "single_trial_spiking_loo_reference": {
            "window_20_250ms": {
                "fresh_8": {"r": loo_fr_20[0], "rel_l2": loo_fr_20[1]},
                "ood_5": {"r": loo_ood_20[0], "rel_l2": loo_ood_20[1]},
                "held_out_4": {"r": loo_ho_20[0], "rel_l2": loo_ho_20[1]},
            },
            "window_0_250ms": {
                "fresh_8": {"r": loo_fr_0[0], "rel_l2": loo_fr_0[1]},
                "ood_5": {"r": loo_ood_0[0], "rel_l2": loo_ood_0[1]},
                "held_out_4": {"r": loo_ho_0[0], "rel_l2": loo_ho_0[1]},
            },
        }
    }

    traj_archive: Dict[str, np.ndarray] = {
        "heldout_names": np.asarray(ho_names),
        "ood_names": np.asarray(ood_names),
        "fresh8_names": np.asarray(fr_names),
        "heldout_gt_mean": Y_ho_gt, "heldout_gt_trials": Y_ho_tr,
        "ood_gt_mean": Y_ood_gt, "ood_gt_trials": Y_ood_tr,
        "fresh8_gt_mean": Y_fr_gt, "fresh8_gt_trials": Y_fr_tr,
    }
    full_win_rows = []

    for mname, mdl in modes.items():
        y_ho = np.stack([mdl.run(w)["motor_bins"] for w in held_reg.values()], 0)
        y_ood = np.stack([mdl.run(w)["motor_bins"] for w in ood_reg.values()], 0)
        y_fr = np.stack([mdl.run(w)["motor_bins"] for w in fresh_reg.values()], 0)
        traj_archive[f"heldout_{mname}"] = y_ho
        traj_archive[f"ood_{mname}"] = y_ood
        traj_archive[f"fresh8_{mname}"] = y_fr

        r_ho, e_ho = corr_and_rel(Y_ho_gt[:, 2:], y_ho[:, 2:])
        r_ood, e_ood = corr_and_rel(Y_ood_gt[act_ood, 2:], y_ood[act_ood, 2:])
        r_fr, e_fr = corr_and_rel(Y_fr_gt[:, 2:], y_fr[:, 2:])

        r_ho0, e_ho0 = corr_and_rel(Y_ho_gt, y_ho)
        r_ood0, e_ood0 = corr_and_rel(Y_ood_gt[act_ood], y_ood[act_ood])
        r_fr0, e_fr0 = corr_and_rel(Y_fr_gt, y_fr)
        sil_max = float(np.abs(y_ood[sil_idx]).max())

        print(f"  {mname:22s} | {r_fr:.4f} ({e_fr*100:5.2f}%)   | {r_ood:.4f} ({e_ood*100:5.2f}%)   | {r_ho:.4f} ({e_ho*100:5.2f}%)    | {sil_max:.6f}", flush=True)
        full_win_rows.append((mname, r_fr0, e_fr0, r_ood0, e_ood0, r_ho0, e_ho0, sil_max))

        per_reg = {}
        for s_lbl, r_names, y_g, y_p in [("held_out", ho_names, Y_ho_gt, y_ho), ("ood", ood_names, Y_ood_gt, y_ood), ("fresh_8", fr_names, Y_fr_gt, y_fr)]:
            per_reg[s_lbl] = {}
            for i, rn in enumerate(r_names):
                rr20, ee20 = corr_and_rel(y_g[i, 2:], y_p[i, 2:])
                rr0, ee0 = corr_and_rel(y_g[i], y_p[i])
                per_reg[s_lbl][rn] = {"r_20_250ms": round(rr20, 4), "rel_l2_20_250ms": round(ee20, 4), "r_0_250ms": round(rr0, 4), "rel_l2_0_250ms": round(ee0, 4)}

        suite_summary[mname] = {
            "window_20_250ms": {
                "fresh_8": {"r": round(r_fr, 4), "rel_l2": round(e_fr, 4)},
                "ood_5": {"r": round(r_ood, 4), "rel_l2": round(e_ood, 4)},
                "held_out_4": {"r": round(r_ho, 4), "rel_l2": round(e_ho, 4)},
            },
            "window_0_250ms": {
                "fresh_8": {"r": round(r_fr0, 4), "rel_l2": round(e_fr0, 4)},
                "ood_5": {"r": round(r_ood0, 4), "rel_l2": round(e_ood0, 4)},
                "held_out_4": {"r": round(r_ho0, 4), "rel_l2": round(e_ho0, 4)},
            },
            "silent_max": sil_max,
            "per_regime": per_reg,
        }

    print("\n[2b] Full window 0-250 ms (all 25 bins including onset transient):", flush=True)
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    print(f"  {'Single-trial LOO ref':22s} | {loo_fr_0[0]:.4f} ({loo_fr_0[1]*100:5.2f}%)   | {loo_ood_0[0]:.4f} ({loo_ood_0[1]*100:5.2f}%)   | {loo_ho_0[0]:.4f} ({loo_ho_0[1]*100:5.2f}%)    | 0.000000")
    for mname, r_fr0, e_fr0, r_ood0, e_ood0, r_ho0, e_ho0, sil_max in full_win_rows:
        print(f"  {mname:22s} | {r_fr0:.4f} ({e_fr0*100:5.2f}%)   | {r_ood0:.4f} ({e_ood0*100:5.2f}%)   | {r_ho0:.4f} ({e_ho0*100:5.2f}%)    | {sil_max:.6f}")

    report: Dict[str, object] = {
        "environment": collect_environment(),
        "seeds": SEEDS,
        "window_note": "window_20_250ms excludes pre-onset baseline bins 0-1 (stimuli start at 12.5-25 ms); window_0_250ms includes all 25 bins.",
        "suites": suite_summary,
    }

    if not args.skip_139k:
        print("\n[3] Unpooled all-139,255 individual neuron check (`fresh_random_14port_pink`)...", flush=True)
        w_pink = fresh_reg["fresh_random_14port_pink"]
        p_idx, p_hz = make_port_stim(sp_ports, w_pink)
        all_idx = np.arange(sim.n, dtype=np.int32)
        gt_139k = np.zeros(sim.n, dtype=np.float64)
        for s in range(6):
            gt_139k += sim.run_binned(500, 500, all_idx, p_idx, p_hz, seed=SEEDS["unpooled_139k_base"] + s * SEEDS["seed_stride_trial"])[0] / 6.0
        full_brain.reset()
        S_pink_1ms = np.column_stack([w_pink[k][:500].reshape(250, 2).mean(1).astype(np.float32) for k in PORT_NAMES])
        ex_139k = np.zeros(sim.n, dtype=np.float64)
        rb = np.zeros(sim.n, dtype=np.float32)
        for t_step in range(250):
            full_brain.full.step_raw(S_pink_1ms[t_step])
            if full_brain.full.backend == "cpp":
                full_brain.full._lib.fp_get_rates(full_brain.full._h, sim.n, all_idx.ctypes.data_as(full_brain.full._pi32), rb.ctypes.data_as(full_brain.full._pf32))
                ex_139k += rb
            else:
                ex_139k += full_brain.full._r
        r_all, rel_all = corr_and_rel(gt_139k, ex_139k)
        within_1 = float(np.mean(np.abs(gt_139k - ex_139k) <= 1.0) * 100.0)
        print(f"  All 139,255 individual neurons (250 ms accumulated counts): r = {r_all:.4f}, rel L2 = {rel_all*100:.2f}%, within 1 spike = {within_1:.1f}%", flush=True)
        report["unpooled_139255_neurons"] = {"regime": "fresh_random_14port_pink", "metric": "250ms_accumulated_counts", "r": round(r_all, 4), "rel_l2": round(rel_all, 4), "pct_within_1_spike": round(within_1, 2)}

    if not args.skip_opto:
        print("\n[4] Shiu et al. (2024) 8 optogenetic activation & silencing assays...", flush=True)
        opto = run_optogenetic_suite(sim, full_brain, n_seeds=3)
        for row in opto["assays"]:
            print(f"  {row['assay']:38s} | {row['key_readout']:12s} | GT={row['gt_key_hz']:6.1f} Hz | Full={row['exact_key_hz']:6.1f} Hz")
        print(f"  Summary: {opto['passed']}/{opto['total']} passed, named-neuron r = {opto['named_neuron_pearson_r']:.4f}", flush=True)
        report["optogenetics_shiu_2024"] = opto

    if not args.skip_cortex:
        print("\n[5] Synthetic 15,000-neuron mammalian-cortex zero-shot transfer (tau_s=2ms, zero refit)...", flush=True)
        mam_res, mam_gt, mam_tr, mam_pr = run_mammalian_cortex_transfer(n_seeds=6)
        w20, w0 = mam_res["window_20_250ms"], mam_res["window_0_250ms"]
        print(f"  20-250 ms: Full ODE r={w20['exact_r']:.4f} ({w20['exact_rel_l2']*100:.2f}%) | Single-trial LOO ref r={w20['loo_ref_r']:.4f} ({w20['loo_ref_rel_l2']*100:.2f}%)")
        print(f"   0-250 ms: Full ODE r={w0['exact_r']:.4f} ({w0['exact_rel_l2']*100:.2f}%) | Single-trial LOO ref r={w0['loo_ref_r']:.4f} ({w0['loo_ref_rel_l2']*100:.2f}%)", flush=True)
        report["mammalian_cortex_zero_shot"] = mam_res
        traj_archive["cortex_gt_mean"] = mam_gt
        traj_archive["cortex_gt_trials"] = mam_tr
        traj_archive["cortex_full"] = mam_pr

    print("\n[6] Systematic wall-clock runtime benchmark (median of 5 rollouts, 250 ms sim)...", flush=True)
    rt = benchmark_runtimes(sim, modes, sp_ports, ro_ports, fresh_reg["fresh_random_14port_pink"], n_runs=5)
    for k, v in rt.items():
        print(f"  {k:22s}: median = {v['median_ms']:6.2f} ms (min = {v['min_ms']:6.2f} ms)")
    report["runtimes_250ms"] = rt

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    traj_path = Path(args.traj_out)
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(traj_path, **traj_archive)
    print(f"\nSaved metrics to {out_path} and trajectories ({traj_path.stat().st_size:,} bytes) to {traj_path} in {time.time() - t0:.1f}s")
    print("=" * 84)


if __name__ == "__main__":
    main()
