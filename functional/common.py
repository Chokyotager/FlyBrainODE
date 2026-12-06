#!/usr/bin/env python3
"""Self-contained FlyBrainODE adapter for Rung 3 (Functional) and Rung 4 (Semantic) decompilation.

Provides a clean interface to:
  - `load_full_ode()`: loads `FlyBrainODE(mode="full", backend="cpp")` from `fly_brain.py`
  - `ShiuNetwork`: wraps `cpp/shiu_sim.so` + `data/flywire_783.npz` for live spiking
    rollouts (`run_binned`) and tick-by-tick Live Modular Swap-In (`run_swap_in`)
  - `RateLIFCircuitDSL`: zero-spike continuous firing-rate lift for large structured organs (CX, MB)
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
FUNC_RESULTS_DIR = REPO_ROOT / "results" / "functional"
SEM_RESULTS_DIR = REPO_ROOT / "results" / "semantic"

import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fly_brain import FlyBrainODE, PORT_NAMES  # noqa: E402

PHYSIOLOGY_FAMILY: Dict[str, dict] = {
    "het_delay": {
        "dt_ms": 0.5,
        "tau_m_ms": 20.0,
        "tau_s_ms": 5.0,
        "v_thr_mv": 7.0,
        "t_ref_ms": 2.2,
        "w_syn_mv": 0.275,
        "w_poi_mv": 25.0,
        "delay_ms": 1.8,
    }
}

_NT_SIGN = np.array([+1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def load_full_ode(backend: str = "cpp") -> FlyBrainODE:
    """Load the full 139,255-neuron deterministic ODE (`mode='full'`)."""
    brain = FlyBrainODE(mode="full", backend=backend)
    # Alias `.v5` -> `.full` for drop-in compatibility with Rung 3/4 decompiler scripts
    brain.v5 = brain.full
    return brain


def load_flywire_npz() -> Tuple[sp.csc_matrix, dict]:
    """Load FlyWire-783 signed weight matrix `W_csc` (in mV/spike) and neuron metadata dict."""
    npz_path = DATA_DIR / "flywire_783.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing {npz_path}. Run `python3 scripts/fetch_flywire.py` first."
        )
    d = np.load(npz_path, allow_pickle=False)
    n = int(len(d["roots"]))
    src = d["src"].astype(np.int32)
    dst = d["dst"].astype(np.int32)
    syn = d["syn_count"].astype(np.float32)
    ent = d["edge_nt"].astype(np.int8)
    w_mv = syn * _NT_SIGN[ent] * np.float32(0.275)
    nz = w_mv != 0.0
    W_csc = sp.csc_matrix((w_mv[nz], (dst[nz], src[nz])), shape=(n, n), dtype=np.float32)
    meta = {
        "roots": d["roots"],
        "neuron_nt": d["neuron_nt"].astype(np.int8),
        "primary_type": d["primary_type"].astype(str),
        "super_class": d["super_class"].astype(str),
        "class": d["class"].astype(str),
        "sub_class": d["sub_class"].astype(str),
        "hemilineage": d["hemilineage"].astype(str),
        "side": d["side"].astype(str),
    }
    return W_csc, meta


class ShiuNetwork:
    """C++17 spiking LIF connectome engine (`cpp/shiu_sim.so`) with live modular `run_swap_in`."""

    def __init__(self, W_csc: sp.csc_matrix, meta: dict, phys: dict):
        self.W_csc = W_csc.tocsc().astype(np.float32)
        self.meta = meta
        self.n = int(W_csc.shape[0])
        self.dt = float(phys["dt_ms"])
        self.w_poi = float(phys["w_poi_mv"])
        self.phys = dict(phys)

        so_path = REPO_ROOT / "cpp" / "shiu_sim.so"
        if not so_path.exists():
            raise FileNotFoundError(f"Missing {so_path}. Run `make build` first.")
        self._lib = ctypes.CDLL(str(so_path))
        self._bind_ctypes()

        ip = np.ascontiguousarray(self.W_csc.indptr, dtype=np.int64)
        ix = np.ascontiguousarray(self.W_csc.indices, dtype=np.int32)
        w = np.ascontiguousarray(self.W_csc.data, dtype=np.float32)
        dly_ticks = max(1, int(round(float(phys["delay_ms"]) / self.dt)))
        dly = np.full(len(w), dly_ticks, dtype=np.int32)
        tau_m = np.full(self.n, float(phys["tau_m_ms"]), dtype=np.float32)
        v_thr = np.full(self.n, float(phys["v_thr_mv"]), dtype=np.float32)
        t_ref = np.full(self.n, float(phys["t_ref_ms"]), dtype=np.float32)
        self._keepalive = (ip, ix, w, dly, tau_m, v_thr, t_ref)
        self._h = self._lib.sim_create(
            self.n, len(w),
            ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ix.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dly.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_float(self.dt),
            ctypes.c_float(float(phys["tau_s_ms"])),
            tau_m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_thr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            t_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def _bind_ctypes(self) -> None:
        pi32 = ctypes.POINTER(ctypes.c_int32)
        pi64 = ctypes.POINTER(ctypes.c_int64)
        pu8 = ctypes.POINTER(ctypes.c_uint8)
        pf32 = ctypes.POINTER(ctypes.c_float)
        L = self._lib
        L.sim_create.argtypes = [ctypes.c_int32, ctypes.c_int64, pi64, pi32, pf32, pi32, ctypes.c_float, ctypes.c_float, pf32, pf32, pf32]
        L.sim_create.restype = ctypes.c_void_p
        L.sim_destroy.argtypes = [ctypes.c_void_p]
        L.sim_reset.argtypes = [ctypes.c_void_p, pu8, pu8, pu8, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        L.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pf32, pi32, ctypes.c_int32]
        L.sim_step.restype = ctypes.c_int32
        L.sim_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, pi32, pf32, ctypes.c_float, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pi32]

    def __del__(self):
        if getattr(self, "_h", None):
            try:
                self._lib.sim_destroy(self._h)
            except Exception:
                pass
            self._h = None

    @classmethod
    def from_flywire(cls, phys: dict | None = None) -> Tuple["ShiuNetwork", dict]:
        W_csc, meta = load_flywire_npz()
        net = cls(W_csc, meta, phys or PHYSIOLOGY_FAMILY["het_delay"])
        return net, meta

    def run_binned(
        self,
        T: int,
        bin_steps: int,
        rec_idx: np.ndarray,
        poi_idx: np.ndarray | None = None,
        poi_hz: np.ndarray | None = None,
        deleted: np.ndarray | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        pu8 = ctypes.POINTER(ctypes.c_uint8)
        pi32 = ctypes.POINTER(ctypes.c_int32)
        pf32 = ctypes.POINTER(ctypes.c_float)
        d_ptr = None
        if deleted is not None:
            d_arr = np.ascontiguousarray(deleted, dtype=np.uint8)
            d_ptr = d_arr.ctypes.data_as(pu8)
        self._lib.sim_reset(self._h, None, d_ptr, None, 1, -1, ctypes.c_uint64(seed))

        rec = np.ascontiguousarray(rec_idx, dtype=np.int32)
        n_bins = (T + bin_steps - 1) // bin_steps
        out = np.zeros((n_bins, len(rec)), dtype=np.int32)

        if poi_idx is not None and len(poi_idx) > 0:
            pi = np.ascontiguousarray(poi_idx, dtype=np.int32)
            ph = np.ascontiguousarray(poi_hz, dtype=np.float32)
            n_p, pi_ptr, ph_ptr = len(pi), pi.ctypes.data_as(pi32), ph.ctypes.data_as(pf32)
        else:
            n_p, pi_ptr, ph_ptr = 0, None, None

        self._lib.sim_run_binned(
            self._h, int(T), int(bin_steps),
            n_p, pi_ptr, ph_ptr, ctypes.c_float(self.w_poi),
            0, None, None,
            len(rec), rec.ctypes.data_as(pi32), out.ctypes.data_as(pi32),
        )
        return out

    def run_swap_in(
        self,
        T: int,
        bin_steps: int,
        rec_idx: np.ndarray,
        deleted_idx: np.ndarray,
        step_fn: Callable[[int, np.ndarray], Tuple[np.ndarray, np.ndarray]],
        poi_idx: np.ndarray | None = None,
        poi_hz: np.ndarray | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        """Live tick-by-tick Modular Swap-In inside the 139,255-neuron spiking brain."""
        pu8 = ctypes.POINTER(ctypes.c_uint8)
        pi32 = ctypes.POINTER(ctypes.c_int32)
        pf32 = ctypes.POINTER(ctypes.c_float)

        del_arr = np.ascontiguousarray(deleted_idx, dtype=np.int32)
        dmask = np.zeros(self.n, dtype=np.uint8)
        dmask[del_arr] = 1
        self._lib.sim_reset(self._h, None, dmask.ctypes.data_as(pu8), None, 1, -1, ctypes.c_uint64(seed))

        rec = np.ascontiguousarray(rec_idx, dtype=np.int32)
        rec_map = np.full(self.n, -1, dtype=np.int32)
        rec_map[rec] = np.arange(len(rec), dtype=np.int32)
        n_bins = (T + bin_steps - 1) // bin_steps
        counts = np.zeros((n_bins, len(rec)), dtype=np.int32)

        bin_out = np.zeros(len(del_arr), dtype=np.float32)
        spk_buf = np.zeros(self.n, dtype=np.int32)
        rng = np.random.default_rng(seed + 101)
        has_poi = poi_idx is not None and len(poi_idx) > 0
        if has_poi:
            pi_arr = np.ascontiguousarray(poi_idx, dtype=np.int32)
            ph_arr = np.ascontiguousarray(poi_hz, dtype=np.float32)

        ext_d = np.empty(0, dtype=np.int32)
        ext_v = np.empty(0, dtype=np.float32)

        for t in range(T):
            idx_parts, val_parts = [], []
            if len(ext_d) > 0:
                idx_parts.append(ext_d)
                val_parts.append(ext_v)
            if has_poi:
                p_fire = 1.0 - np.exp(-ph_arr[t] * (self.dt * 1e-3))
                fired = rng.random(len(pi_arr)) < p_fire
                if np.any(fired):
                    fi = pi_arr[fired]
                    idx_parts.append(fi)
                    val_parts.append(np.full(len(fi), self.w_poi, dtype=np.float32))
            if idx_parts:
                eg_i = np.ascontiguousarray(np.concatenate(idx_parts), dtype=np.int32)
                eg_v = np.ascontiguousarray(np.concatenate(val_parts), dtype=np.float32)
                n_eg, egi_p, egv_p = len(eg_i), eg_i.ctypes.data_as(pi32), eg_v.ctypes.data_as(pf32)
            else:
                n_eg, egi_p, egv_p = 0, None, None

            n_spk = self._lib.sim_step(
                self._h, n_eg, egi_p, egv_p, 0, None, None,
                len(del_arr), del_arr.ctypes.data_as(pi32), bin_out.ctypes.data_as(pf32),
                spk_buf.ctypes.data_as(pi32), self.n,
            )
            if n_spk > 0:
                rm = rec_map[spk_buf[:n_spk]]
                valid = rm[rm >= 0]
                if len(valid) > 0:
                    np.add.at(counts[t // bin_steps], valid, 1)
            ext_d, ext_v = step_fn(t, bin_out)
        return counts


class RateLIFCircuitDSL:
    """Zero-spike continuous firing-rate structural lift for large organs (CX, MB) in live Swap-In."""

    def __init__(
        self,
        name: str,
        deleted_idx: np.ndarray,
        is_exc: np.ndarray,
        W_int: sp.csr_matrix,
        out_live_idx: np.ndarray,
        W_out: sp.csr_matrix,
        dt_ms: float = 0.5,
        theta_e: float = 6.0, gain_e: float = 0.014,
        theta_i: float = 6.0, gain_i: float = 0.014,
        delay_steps: int = 3,
    ):
        self.name = name
        self.deleted_idx = np.ascontiguousarray(deleted_idx, dtype=np.int32)
        self.n = int(len(deleted_idx))
        self.is_exc = np.asarray(is_exc, dtype=bool)
        self.W_int = W_int.tocsr().astype(np.float32)
        self.out_live_idx = np.ascontiguousarray(out_live_idx, dtype=np.int32)
        self.W_out = W_out.tocsr().astype(np.float32)
        self.dt = float(dt_ms)
        self.alpha_s = float(np.exp(-dt_ms / 5.0))
        self.alpha_m = float(np.exp(-dt_ms / 20.0))
        self.theta = np.where(self.is_exc, theta_e, theta_i).astype(np.float32)
        self.gain = np.where(self.is_exc, gain_e, gain_i).astype(np.float32)
        self.delay_steps = max(1, int(delay_steps))
        self.out_scale = 1.0
        self.reset()

    def reset(self):
        self.g = np.zeros(self.n, dtype=np.float32)
        self.v = np.zeros(self.n, dtype=np.float32)
        self.delay_q = [np.zeros(self.n, dtype=np.float32) for _ in range(self.delay_steps)]

    def step(self, t: int, bin_in: np.ndarray):
        emit = self.delay_q.pop(0)
        dI = bin_in.copy()
        if np.any(emit > 1e-6):
            dI += self.W_int.dot(emit) * self.dt
        self.g = self.g * self.alpha_s + dI
        self.v = self.v * self.alpha_m + (1.0 - self.alpha_m) * self.g
        rate = np.minimum(0.35, (self.gain * self.out_scale) * np.maximum(0.0, self.v - self.theta)).astype(np.float32)
        self.delay_q.append(rate)
        if not np.any(emit > 1e-6):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        inj = self.W_out.dot(emit) * self.dt
        nz = np.abs(inj) > 1e-6
        if not np.any(nz):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        return self.out_live_idx[nz], inj[nz].astype(np.float32)
