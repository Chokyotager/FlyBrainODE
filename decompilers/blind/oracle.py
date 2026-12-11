#!/usr/bin/env python3
"""Strictly Label-Free Connectome Oracle (`blind_decompiler/oracle.py`).

Enforces **blindness by architecture**:
  - Reads ONLY a graph-only archive (by default `data/blind_graph_only.npz`) validated to contain
    exact unique keys `(n_nodes, src, dst, weight_mv)` and rejects any archive carrying extra columns
    (including `data/flywire_783.npz`, whose filename is also rejected before reading).
  - NEVER accesses `primary_type`, `super_class`, `class`, `sub_class`, `hemilineage`, `side`,
    `nerve`, `flow`, or `roots`, and NEVER imports semantic ports or biological labels.
  - Provides fast C++17 black-box access to:
      1. `run_ode(...)`            : Deterministic 139,255-node population ODE (`cpp/flybrain_ode.so`)
      2. `run_spiking(...)`        : Stochastic 139,255-node LIF spiking simulator (`cpp/shiu_sim.so`)
      3. `run_spiking_swapin(...)` : Live excision + runtime symbolic-expression substitution in `cpp/shiu_sim.so`
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import math
import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
BLIND_GRAPH_NPZ = REPO_ROOT / "data" / "blind_graph_only.npz"
REQUIRED_GRAPH_KEYS = frozenset({"n_nodes", "src", "dst", "weight_mv"})
ODE_SO = REPO_ROOT / "cpp" / "flybrain_ode.so"
SIM_SO = REPO_ROOT / "cpp" / "shiu_sim.so"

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


def _bin_scales_hz(T_steps: int, bin_steps: int, dt_sim: float) -> np.ndarray:
    """Return per-bin Hz scale factors accounting for a shorter trailing partial bin."""
    n_bins = (T_steps + bin_steps - 1) // bin_steps
    ticks = np.full(n_bins, bin_steps, dtype=np.float64)
    rem = T_steps % bin_steps
    if rem != 0:
        ticks[-1] = rem
    return (1000.0 / (ticks * dt_sim)).astype(np.float32)[:, None]


class BlindConnectomeOracle:
    """Zero-metadata connectome graph + C++17 ODE & live spiking Swap-In oracle."""

    def __init__(self, npz_path: Optional[Path] = None, ode_so: Path = ODE_SO, sim_so: Path = SIM_SO):
        # Strictly require the physically isolated graph-only archive (exact schema, zero metadata columns)
        path = Path(npz_path) if npz_path is not None else BLIND_GRAPH_NPZ
        if path.name == "flywire_783.npz":
            raise ValueError(f"Refusing to open labeled archive {path}; pass a graph-only archive.")
        if not path.exists():
            raise FileNotFoundError(
                f"Missing isolated blind graph archive {path}. "
                "Generate it via `python scripts/fetch_flywire.py` (never fall back to flywire_783.npz)."
            )
        raw_bytes = path.read_bytes()
        self.graph_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
            files = list(d.files)
            keys = set(files)
            if len(files) != len(REQUIRED_GRAPH_KEYS) or keys != REQUIRED_GRAPH_KEYS:
                raise ValueError(
                    f"Blind graph archive {path} must have exact unique keys {sorted(REQUIRED_GRAPH_KEYS)}, got {files}."
                )
            n_raw = np.asarray(d["n_nodes"])
            if n_raw.ndim != 0 or not np.issubdtype(n_raw.dtype, np.integer):
                raise ValueError("n_nodes must be a scalar integer.")
            self._n = int(n_raw)
            if self._n <= 0 or self._n > 2_147_483_647:
                raise ValueError(f"n_nodes={self._n} out of int32 range.")
            src_raw = np.asarray(d["src"])
            dst_raw = np.asarray(d["dst"])
            w_in_raw = np.array(d["weight_mv"], copy=True)
            if w_in_raw.dtype.kind not in ("i", "u", "f"):
                raise ValueError(f"weight_mv must have a real numeric dtype, got {w_in_raw.dtype}.")
            if w_in_raw.dtype.kind == "f" and len(w_in_raw) > 0 and not np.all(np.isfinite(w_in_raw)):
                raise ValueError("weight_mv contains non-finite values.")
            with np.errstate(over="ignore"):
                w_raw = np.array(w_in_raw, dtype=np.float32, copy=True)

        if src_raw.ndim != 1 or dst_raw.ndim != 1 or w_raw.ndim != 1:
            raise ValueError("src, dst, and weight_mv must be 1D arrays.")
        if not (len(src_raw) == len(dst_raw) == len(w_raw)):
            raise ValueError("src, dst, and weight_mv must have identical lengths.")
        if not (np.issubdtype(src_raw.dtype, np.integer) and np.issubdtype(dst_raw.dtype, np.integer)):
            raise ValueError("src and dst must have integer dtypes.")
        if not np.all(np.isfinite(w_raw)):
            raise ValueError("weight_mv contains values that overflow float32.")
        if len(src_raw) > 0:
            if int(src_raw.min()) < 0 or int(src_raw.max()) >= self.n or int(dst_raw.min()) < 0 or int(dst_raw.max()) >= self.n:
                raise ValueError(f"Edge endpoints out of bounds for n_nodes={self.n}.")

        src = src_raw.astype(np.int32)
        dst = dst_raw.astype(np.int32)
        w = w_raw

        # Keep non-zero physical edges for native float32 simulator, sorted canonically by (src, dst, weight_mv)
        # BEFORE drawing delays so row order cannot alter physics.
        nz = np.abs(w) > 0.0
        src_p, dst_p, w_p = src[nz], dst[nz], w[nz]
        order = np.lexsort((w_p, dst_p, src_p))
        self.src = np.require(src_p[order], dtype=np.int32, requirements=("C", "A"))
        self.dst = np.require(dst_p[order], dtype=np.int32, requirements=("C", "A"))
        self.w = np.require(w_p[order], dtype=np.float32, requirements=("C", "A"))

        # Deterministic heterogeneous axonal conduction delays (2..6 ticks @ 0.5 ms -> 1.0..3.0 ms)
        rng = np.random.default_rng(20261204)
        self.dly = np.require(rng.integers(2, 7, size=len(self.src), dtype=np.int32), dtype=np.int32, requirements=("C", "A"))
        self.nnz = int(len(self.src))

        self.ip = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(np.bincount(self.src, minlength=self.n), out=self.ip[1:])

        # Sparse matrices: W_out[u, v] = exact source-precision coalesced signed weight built directly from
        # original unmasked rows (filtering only exact zero in source dtype, NEVER discarding sub-float32
        # parallel edges whose sum is representable in float32!)
        nz_src = w_in_raw != 0
        src_ex, dst_ex, w_ex = src[nz_src], dst[nz_src], w_in_raw[nz_src]
        def _coalesce_csr(r_arr: np.ndarray, c_arr: np.ndarray, v_arr: np.ndarray, take_abs: bool = False) -> sp.csr_matrix:
            if len(r_arr) == 0:
                return sp.csr_matrix((self._n, self._n), dtype=np.float32)
            keys = r_arr.astype(np.int64) * np.int64(self._n) + c_arr.astype(np.int64)
            ord_k = np.argsort(keys, kind="mergesort")
            ks = keys[ord_k]
            rs = r_arr[ord_k]
            cs = c_arr[ord_k]
            vs = v_arr[ord_k]
            is_new = np.empty(len(ks), dtype=bool)
            is_new[0] = True
            is_new[1:] = ks[1:] != ks[:-1]
            starts = np.flatnonzero(is_new)
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = len(ks)
            if vs.dtype.kind in ("i", "u"):
                w32 = np.empty(len(starts), dtype=np.float32)
                for gi in range(len(starts)):
                    s0, s1 = int(starts[gi]), int(ends[gi])
                    if take_abs:
                        exact_s = sum(abs(int(x)) for x in vs[s0:s1].tolist())
                    else:
                        exact_s = int(vs[s0]) if (s1 - s0 == 1) else sum(int(x) for x in vs[s0:s1].tolist())
                    with np.errstate(over="ignore"):
                        w32[gi] = np.float32(float(exact_s))
            else:
                vs64 = np.abs(vs.astype(np.float64, copy=False)) if take_abs else vs.astype(np.float64, copy=False)
                sums = vs64[starts].copy()
                for gi in np.flatnonzero((ends - starts) > 1):
                    sums[gi] = math.fsum(vs64[starts[gi]:ends[gi]].tolist())
                with np.errstate(over="ignore"):
                    w32 = sums.astype(np.float32)
            if not np.all(np.isfinite(w32)):
                raise ValueError("Coalesced blind graph weights overflowed float32.")
            nz_c = w32 != np.float32(0.0)
            mat = sp.csr_matrix((w32[nz_c], (rs[starts[nz_c]], cs[starts[nz_c]])), shape=(self._n, self._n), dtype=np.float32)
            mat.sort_indices()
            return mat

        self.W_out = _coalesce_csr(src_ex, dst_ex, w_ex, take_abs=False)
        self.W_in = self.W_out.tocsc()
        self.W_abs_out = _coalesce_csr(src_ex, dst_ex, w_ex, take_abs=True)

        self._dt_sim = 0.5
        self._dt_ode = 1.0
        self.tau_m = 20.0
        self.tau_s = 5.0
        self.v_thr = 7.0
        self.tau_ref = 2.2
        self.w_poi = 68.75

        self._ode_lock = threading.Lock()
        self._sim_lock = threading.Lock()
        self._init_ode(ode_so)
        self._init_sim(sim_so)

    def _init_ode(self, so_path: Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        pi64, pi32, pf32, pu8, pi8 = (ctypes.POINTER(t) for t in (ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint8, ctypes.c_int8))
        lib.fp_create_ex.restype = ctypes.c_void_p
        lib.fp_create_ex.argtypes = [ctypes.c_int32, ctypes.c_int64, pi64, pi32, pf32, pi32, pu8, ctypes.c_int32, pi8, ctypes.c_int32, pi8, ctypes.c_float, ctypes.c_float]
        for fn_name in ("fp_destroy", "fp_set_delta_eps", "fp_set_mod_gain", "fp_get_rates", "fp_reset"):
            getattr(lib, fn_name).restype = None
        for fn_name in ("fp_set_params", "fp_set_biophysics", "fp_step_custom"):
            getattr(lib, fn_name).restype = ctypes.c_int32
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
        if not self._ode_h:
            raise RuntimeError("Native fp_create_ex failed to initialize BlindConnectomeOracle ODE.")
        p = ODE_PHYSICS
        ones4 = np.ones(4, dtype=np.float32)
        zeros4 = np.zeros(4, dtype=np.float32)
        lib.fp_set_delta_eps(self._ode_h, ctypes.c_float(0.0), ctypes.c_float(0.0))
        if lib.fp_set_params(
            self._ode_h, ctypes.c_float(p["tau_base_ms"]), ctypes.c_float(p["c_adapt_tau"]),
            ctypes.c_float(p["c_bs"]), ctypes.c_float(p["c_res"]),
            ctypes.c_float(p["c_var_scale"]), ctypes.c_float(p["c_var_scale"]),
            ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0),
            ctypes.c_float(0.0), ctypes.c_float(p["sigma_0"]),
            _ptr(ones4, ctypes.c_float), _ptr(zeros4, ctypes.c_float), _ptr(ones4, ctypes.c_float),
        ) != 0:
            raise RuntimeError("Native fp_set_params failed in BlindConnectomeOracle.")
        if lib.fp_set_biophysics(
            self._ode_h, ctypes.c_float(self.tau_m), ctypes.c_float(self.tau_s),
            ctypes.c_float(self.v_thr), ctypes.c_float(self.tau_ref), ctypes.c_float(self.w_poi),
        ) != 0:
            raise RuntimeError("Native fp_set_biophysics failed in BlindConnectomeOracle.")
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
        lib.sim_destroy.restype = None
        lib.sim_reset.restype = ctypes.c_int32
        lib.sim_destroy.argtypes = [ctypes.c_void_p]
        lib.sim_reset.argtypes = [ctypes.c_void_p, pf32, pf32, pu8, pu8, pu8, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        lib.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pf32, pi32, ctypes.c_int32]
        lib.sim_step.restype = ctypes.c_int32
        lib.sim_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, pi32, pf32, ctypes.c_float, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pi32]
        lib.sim_run_binned.restype = ctypes.c_int32

        tm = np.full(self.n, self.tau_m, dtype=np.float32)
        vt = np.full(self.n, self.v_thr, dtype=np.float32)
        # Exact Brian2 2.10.1 timestep(tau_ref, dt) - 1 = floor(tau_ref / dt + 1e-3) - 1
        refr_ticks = max(0, int(math.floor(self.tau_ref / self.dt_sim + 1e-3)) - 1)
        rf = np.full(self.n, refr_ticks, dtype=np.int32)
        self._sim_lib = lib
        self._sim_h = lib.sim_create(
            self.n, self.nnz, _ptr(self.ip, ctypes.c_int64), _ptr(self.dst, ctypes.c_int32),
            _ptr(self.w, ctypes.c_float), _ptr(self.dly, ctypes.c_int32),
            ctypes.c_float(self.dt_sim), ctypes.c_float(self.tau_s),
            _ptr(tm, ctypes.c_float), _ptr(vt, ctypes.c_float), _ptr(rf, ctypes.c_int32), ctypes.c_int32(8),
        )
        if not self._sim_h:
            raise RuntimeError("Native sim_create failed to initialize BlindConnectomeOracle LIF sim.")

    def __copy__(self):
        raise TypeError("BlindConnectomeOracle owns native C++ handles and cannot be copied.")

    def __deepcopy__(self, memo):
        raise TypeError("BlindConnectomeOracle owns native C++ handles and cannot be deep-copied.")

    def __del__(self):
        if getattr(self, "_ode_h", None):
            self._ode_lib.fp_destroy(self._ode_h)
            self._ode_h = None
        if getattr(self, "_sim_h", None):
            self._sim_lib.sim_destroy(self._sim_h)
            self._sim_h = None

    @staticmethod
    def _validate_pos_int(val: int, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{name} must be a positive integer, got {type(val).__name__} ({val!r}).")
        iv = int(val)
        if iv <= 0:
            raise ValueError(f"{name} must be positive, got {iv}.")
        return iv

    @staticmethod
    def _reset_callback(fn) -> None:
        if hasattr(fn, "reset") and callable(fn.reset):
            fn.reset()
        else:
            owner = getattr(fn, "__self__", None)
            if owner is not None and hasattr(owner, "reset") and callable(owner.reset):
                owner.reset()

    @staticmethod
    def _check_i32_len(val: int, name: str) -> int:
        iv = int(val)
        if iv < 0 or iv > 2_147_483_647:
            raise ValueError(f"{name} length {iv} exceeds native int32 ABI limit (2147483647).")
        return iv

    @property
    def n(self) -> int:
        return self._n

    @property
    def dt_sim(self) -> float:
        return self._dt_sim

    @property
    def dt_ode(self) -> float:
        return self._dt_ode

    def _validate_indices(self, arr: np.ndarray, name: str) -> np.ndarray:
        raw = np.array(arr, copy=True)
        if raw.ndim > 1:
            raise ValueError(f"{name} must be 1D, got shape {raw.shape}.")
        if raw.size == 0:
            return np.empty(0, dtype=np.int32)
        self._check_i32_len(len(raw), name)
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}.")
        if int(raw.min()) < 0 or int(raw.max()) >= self._n:
            raise ValueError(f"{name} contains out-of-bounds indices for n={self._n}.")
        return np.array(raw, dtype=np.int32, copy=True, order="C")

    @staticmethod
    def _validate_real_f32(arr, name: str) -> np.ndarray:
        raw = np.array(arr, copy=True)
        if raw.size > 0 and raw.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{name} must have a real numeric dtype, got {raw.dtype}.")
        with np.errstate(over="ignore"):
            val = np.array(raw, dtype=np.float32, copy=True, order="C")
        return val

    def _validate_index_value_pair(self, idx_arr, val_arr, idx_name: str, val_name: str) -> Tuple[np.ndarray, np.ndarray]:
        idx = self._validate_indices(idx_arr, idx_name)
        val = self._validate_real_f32(val_arr, val_name)
        if val.ndim != 1:
            raise ValueError(f"{val_name} must be 1D, got shape {val.shape}.")
        if len(idx) != len(val):
            raise ValueError(f"{idx_name} ({len(idx)}) and {val_name} ({len(val)}) lengths must match.")
        if len(val) > 0 and not np.all(np.isfinite(val)):
            raise ValueError(f"{val_name} contains non-finite values.")
        return idx, val

    def run_ode(
        self,
        T_ms: int,
        dt_bin_ms: int,
        stim_fn: Callable[[int], Tuple[Optional[np.ndarray], Optional[np.ndarray]]],
        rec_idx: np.ndarray,
        silenced_idx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run 139,255-node ODE for T_ms (dt=1 ms), returning [T_ms//dt_bin_ms, len(rec_idx)] rates in Hz."""
        T_ms = self._validate_pos_int(T_ms, "T_ms")
        dt_bin_ms = self._validate_pos_int(dt_bin_ms, "dt_bin_ms")
        sil = self._validate_indices(silenced_idx, "silenced_idx") if (silenced_idx is not None and len(silenced_idx) > 0) else None
        rec_i32 = self._validate_indices(rec_idx, "rec_idx")
        n_rec = self._check_i32_len(len(rec_i32), "rec_idx")

        if not self._ode_lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or re-entrant run_ode call on active BlindConnectomeOracle ODE handle is not allowed.")
        try:
            self._ode_lib.fp_reset(self._ode_h)
            self._mod_gain[:] = 1.0
            if sil is not None:
                self._mod_gain[sil] = 0.0
            self._ode_lib.fp_set_mod_gain(self._ode_h, _ptr(self._mod_gain, ctypes.c_float))

            rbuf = np.zeros(n_rec, dtype=np.float32)
            n_bins = T_ms // dt_bin_ms
            out = np.zeros((n_bins, n_rec), dtype=np.float32)
            p_rec = _ptr(rec_i32, ctypes.c_int32)
            p_rb = _ptr(rbuf, ctypes.c_float)
            p_s1 = _ptr(self._zero_s1, ctypes.c_float)
            p_ro = _ptr(self._ro1, ctypes.c_float)
            p_ei0 = _ptr(self._empty_i, ctypes.c_int32)
            p_ef0 = _ptr(self._empty_f, ctypes.c_float)

            scale = 1000.0 / float(dt_bin_ms)
            for t in range(T_ms):
                ei, eh = stim_fn(t)
                if (ei is None) != (eh is None):
                    raise ValueError(f"stim_fn({t}) returned one-sided pair (ei={ei is not None}, eh={eh is not None}).")
                if ei is not None:
                    ei_c, eh_c = self._validate_index_value_pair(ei, eh, "stim_idx", "stim_hz")
                    n_ei = self._check_i32_len(len(ei_c), "stim_idx")
                    if n_ei > 0:
                        rc_step = self._ode_lib.fp_step_custom(self._ode_h, p_s1, n_ei, _ptr(ei_c, ctypes.c_int32), _ptr(eh_c, ctypes.c_float), p_ro)
                    else:
                        rc_step = self._ode_lib.fp_step_custom(self._ode_h, p_s1, 0, p_ei0, p_ef0, p_ro)
                else:
                    rc_step = self._ode_lib.fp_step_custom(self._ode_h, p_s1, 0, p_ei0, p_ef0, p_ro)
                if rc_step != 0:
                    raise RuntimeError(f"Native fp_step_custom failed at tick {t} (rc={rc_step}).")
                self._ode_lib.fp_get_rates(self._ode_h, n_rec, p_rec, p_rb)
                b = t // dt_bin_ms
                if b < n_bins:
                    out[b] += rbuf * scale
            return out
        finally:
            self._ode_lock.release()

    def _upsample_poi_schedule(self, poi_idx: np.ndarray, poi_hz_1ms: np.ndarray, T_steps: int) -> Tuple[np.ndarray, np.ndarray]:
        p_idx = self._validate_indices(poi_idx, "poi_idx")
        arr_view = np.asarray(poi_hz_1ms)
        if arr_view.ndim != 2 or arr_view.shape[1] != len(p_idx):
            raise ValueError(f"poi_hz_1ms must have shape (T_ms, {len(p_idx)}), got {arr_view.shape}.")
        if arr_view.size > 0 and arr_view.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"poi_hz_1ms must have a real numeric dtype, got {arr_view.dtype}.")
        if len(p_idx) == 0:
            return p_idx, np.zeros((T_steps, 0), dtype=np.float32)
        n_rows_need = (T_steps + 1) // 2
        if arr_view.shape[0] < n_rows_need:
            raise ValueError(f"poi_hz_1ms provides {arr_view.shape[0] * 2} half-ms ticks, fewer than T_steps={T_steps}.")
        # Copy and repeat ONLY the required prefix so short rollouts never allocate/retain a huge archive!
        with np.errstate(over="ignore"):
            p_pref = np.array(arr_view[:n_rows_need], dtype=np.float32, copy=True, order="C")
        if not np.all(np.isfinite(p_pref)):
            raise ValueError("poi_hz_1ms contains non-finite values.")
        rep = np.repeat(np.maximum(p_pref, np.float32(0.0)), 2, axis=0)
        return p_idx, np.array(rep[:T_steps], dtype=np.float32, copy=True, order="C")

    def run_spiking(
        self,
        T_ms: int,
        dt_bin_ms: int,
        poi_idx: np.ndarray,
        poi_hz_1ms: np.ndarray,
        rec_idx: np.ndarray,
        seed: int = 12345,
        silenced_idx: Optional[np.ndarray] = None,
        matched_swap_rng: bool = False,
    ) -> np.ndarray:
        """Run live 139,255-node spiking simulator (`shiu_sim.so`), returning [n_bins, len(rec_idx)] rates in Hz.

        When `matched_swap_rng=True`, uses the identical Python Poisson tape (`seed + 777`) and `deleted` mask
        as `run_spiking_swapin`, enabling exact paired intact/lesion/swap sensory-noise replay.
        """
        if not self._sim_lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or re-entrant spiking rollout on active BlindConnectomeOracle handle is not allowed.")
        try:
            T_ms = self._validate_pos_int(T_ms, "T_ms")
            dt_bin_ms = self._validate_pos_int(dt_bin_ms, "dt_bin_ms")
            T_steps = int(round(T_ms / self.dt_sim))
            bin_steps = int(round(dt_bin_ms / self.dt_sim))
            if T_steps <= 0 or bin_steps <= 0 or T_steps > 2_147_483_647 or bin_steps > 2_147_483_647:
                raise ValueError(f"T_steps ({T_steps}) and bin_steps ({bin_steps}) must fit in positive int32.")
            p_idx, p_hz = self._upsample_poi_schedule(poi_idx, poi_hz_1ms, T_steps)
            r_idx = self._validate_indices(rec_idx, "rec_idx")
            sil_v = self._validate_indices(silenced_idx, "silenced_idx") if (silenced_idx is not None and len(silenced_idx) > 0) else None
            n_p = self._check_i32_len(len(p_idx), "poi_idx")
            n_r = self._check_i32_len(len(r_idx), "rec_idx")
            n_bins = (T_steps + bin_steps - 1) // bin_steps
            scales = _bin_scales_hz(T_steps, bin_steps, self.dt_sim)
            if matched_swap_rng:
                deleted = None
                if sil_v is not None:
                    deleted = np.zeros(self.n, dtype=np.uint8)
                    deleted[sil_v] = 1
                rc_rst = self._sim_lib.sim_reset(
                    self._sim_h, _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
                    _ptr(None, ctypes.c_uint8), _ptr(deleted, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
                    1, -1, ctypes.c_uint64(seed),
                )
                if rc_rst != 0:
                    raise RuntimeError(f"Native sim_reset failed (rc={rc_rst}).")
                rng = np.random.default_rng(seed + 777)
                rec_cols: dict = {}
                for col, nid in enumerate(r_idx):
                    rec_cols.setdefault(int(nid), []).append(col)
                cnts = np.zeros((n_bins, n_r), dtype=np.int32)
                out_sp = np.zeros(self.n, dtype=np.int32)
                null_i32 = ctypes.POINTER(ctypes.c_int32)()
                null_f32 = ctypes.POINTER(ctypes.c_float)()
                p_sp = _ptr(out_sp, ctypes.c_int32)
                dt_s = self.dt_sim * 1e-3
                for t in range(T_steps):
                    if n_p > 0:
                        k_arr = rng.poisson(p_hz[t].astype(np.float64) * dt_s)
                        fired = k_arr > 0
                        if np.any(fired):
                            gi = np.array(p_idx[fired], dtype=np.int32, copy=True, order="C")
                            with np.errstate(over="ignore"):
                                gv = np.array(k_arr[fired].astype(np.float64) * float(self.w_poi), dtype=np.float32, copy=True, order="C")
                            if not np.all(np.isfinite(gv)):
                                raise ValueError(f"Poisson conductance injection overflowed float32 at tick {t}.")
                            n_gi = self._check_i32_len(len(gi), "ext_g")
                            ns = self._sim_lib.sim_step(self._sim_h, n_gi, _ptr(gi, ctypes.c_int32), _ptr(gv, ctypes.c_float), 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n)
                        else:
                            ns = self._sim_lib.sim_step(self._sim_h, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n)
                    else:
                        ns = self._sim_lib.sim_step(self._sim_h, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n)
                    if ns < 0:
                        raise RuntimeError("Native sim_step failed during run_spiking.")
                    if ns > 0:
                        b = t // bin_steps
                        for nid in out_sp[:ns]:
                            cols = rec_cols.get(int(nid))
                            if cols is not None:
                                for c in cols:
                                    cnts[b, c] += 1
                return cnts.astype(np.float32) * scales

            keep = None
            if sil_v is not None:
                keep = np.ones(self.n, dtype=np.uint8)
                keep[sil_v] = 0
            rc_rst = self._sim_lib.sim_reset(
                self._sim_h, _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
                _ptr(keep, ctypes.c_uint8), _ptr(None, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
                1, -1, ctypes.c_uint64(seed),
            )
            if rc_rst != 0:
                raise RuntimeError(f"Native sim_reset failed (rc={rc_rst}).")
            cnts = np.zeros((n_bins, n_r), dtype=np.int32)
            rc = self._sim_lib.sim_run_binned(
                self._sim_h, T_steps, bin_steps,
                n_p, _ptr(p_idx, ctypes.c_int32), _ptr(p_hz, ctypes.c_float), ctypes.c_float(self.w_poi),
                0, _ptr(None, ctypes.c_int32), _ptr(None, ctypes.c_float),
                n_r, _ptr(r_idx, ctypes.c_int32), _ptr(cnts, ctypes.c_int32),
            )
            if rc != 0:
                raise RuntimeError(f"Native sim_run_binned failed (rc={rc}).")
            return cnts.astype(np.float32) * scales
        finally:
            self._sim_lock.release()

    def run_spiking_with_probe_trace(
        self,
        T_ms: int,
        dt_bin_ms: int,
        poi_idx: np.ndarray,
        poi_hz_1ms: np.ndarray,
        probe_in_groups: List[np.ndarray],
        rec_idx: np.ndarray,
        seed: int = 12345,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run intact spiking rollout (`matched_swap_rng=True`) and record BOTH:
          - `rates_hz`: `[n_bins, len(rec_idx)]` binned rates (Hz)
          - `u_filt_trace`: `[T_steps, len(probe_in_groups)]` live 0.5 ms smoothed probe traces
            recorded in the EXACT deployed order of `run_spiking_swapin` (sampled BEFORE stepping
            `sim_step` and updated AFTER `sim_step` from that tick's spikes).
        """
        if not self._sim_lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or re-entrant spiking rollout on active BlindConnectomeOracle handle is not allowed.")
        try:
            T_ms = self._validate_pos_int(T_ms, "T_ms")
            dt_bin_ms = self._validate_pos_int(dt_bin_ms, "dt_bin_ms")
            T_steps = int(round(T_ms / self.dt_sim))
            bin_steps = int(round(dt_bin_ms / self.dt_sim))
            if T_steps <= 0 or bin_steps <= 0 or T_steps > 2_147_483_647 or bin_steps > 2_147_483_647:
                raise ValueError(f"T_steps ({T_steps}) and bin_steps ({bin_steps}) must fit in positive int32.")
            p_idx, p_hz = self._upsample_poi_schedule(poi_idx, poi_hz_1ms, T_steps)
            r_idx = self._validate_indices(rec_idx, "rec_idx")
            val_probe_groups = [self._validate_indices(g, f"probe_in_groups[{i}]") for i, g in enumerate(probe_in_groups)]
            n_p = self._check_i32_len(len(p_idx), "poi_idx")
            n_r = self._check_i32_len(len(r_idx), "rec_idx")
            n_bins = (T_steps + bin_steps - 1) // bin_steps
            scales = _bin_scales_hz(T_steps, bin_steps, self.dt_sim)
            rc_rst = self._sim_lib.sim_reset(
                self._sim_h, _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
                _ptr(None, ctypes.c_uint8), _ptr(None, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
                1, -1, ctypes.c_uint64(seed),
            )
            if rc_rst != 0:
                raise RuntimeError(f"Native sim_reset failed (rc={rc_rst}).")
            rng = np.random.default_rng(seed + 777)
            in_set_map: dict = {}
            for gi, g in enumerate(val_probe_groups):
                for x in g:
                    in_set_map.setdefault(int(x), []).append(gi)
            grp_sizes = np.array([max(len(g), 1) for g in val_probe_groups], dtype=np.float64)
            u_filt = np.zeros(len(val_probe_groups), dtype=np.float64)
            u_trace = np.zeros((T_steps, len(val_probe_groups)), dtype=np.float64)
            alpha_u = float(np.exp(-self.dt_sim / 2.5))

            rec_cols: dict = {}
            for col, nid in enumerate(r_idx):
                rec_cols.setdefault(int(nid), []).append(col)
            cnts = np.zeros((n_bins, n_r), dtype=np.int32)
            out_sp = np.zeros(self.n, dtype=np.int32)
            null_i32 = ctypes.POINTER(ctypes.c_int32)()
            null_f32 = ctypes.POINTER(ctypes.c_float)()
            p_sp = _ptr(out_sp, ctypes.c_int32)
            dt_s = self.dt_sim * 1e-3

            for t in range(T_steps):
                # Exact deployed order: snapshot u_filt BEFORE stepping sim_step at tick t!
                u_trace[t] = u_filt
                if n_p > 0:
                    k_arr = rng.poisson(p_hz[t].astype(np.float64) * dt_s)
                    fired = k_arr > 0
                    if np.any(fired):
                        gi = np.array(p_idx[fired], dtype=np.int32, copy=True, order="C")
                        with np.errstate(over="ignore"):
                            gv = np.array(k_arr[fired].astype(np.float64) * float(self.w_poi), dtype=np.float32, copy=True, order="C")
                        if not np.all(np.isfinite(gv)):
                            raise ValueError(f"Poisson conductance injection overflowed float32 at tick {t}.")
                        n_gi = self._check_i32_len(len(gi), "ext_g")
                        ns = self._sim_lib.sim_step(self._sim_h, n_gi, _ptr(gi, ctypes.c_int32), _ptr(gv, ctypes.c_float), 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n)
                    else:
                        ns = self._sim_lib.sim_step(self._sim_h, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n)
                else:
                    ns = self._sim_lib.sim_step(self._sim_h, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n)
                if ns < 0:
                    raise RuntimeError("Native sim_step failed during run_spiking_with_probe_trace.")
                u_filt *= alpha_u
                if ns > 0:
                    sp_arr = out_sp[:ns]
                    b = t // bin_steps
                    for nid in sp_arr:
                        ni = int(nid)
                        gis = in_set_map.get(ni)
                        if gis is not None:
                            for gi in gis:
                                u_filt[gi] += (1.0 - alpha_u) * (1000.0 / self.dt_sim) / grp_sizes[gi]
                        if b < n_bins:
                            cols = rec_cols.get(ni)
                            if cols is not None:
                                for ri in cols:
                                    cnts[b, ri] += 1
            return cnts.astype(np.float32) * scales, u_trace
        finally:
            self._sim_lock.release()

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
        """Probe-rate-driven live spiking Swap-In inside `cpp/shiu_sim.so`:
        Excises `excised_idx` (`deleted = 1`), tracks exponentially smoothed outgoing firing rates
        of `probe_in_groups` every 0.5 ms tick, steps `swap_step_fn(u_groups, dt_ms) -> rate_hz`,
        and injects expected synaptic conductance `inject_out_w * rate_hz * dt` into `inject_out_idx`.
        """
        if not self._sim_lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or re-entrant spiking rollout on active BlindConnectomeOracle handle is not allowed.")
        try:
            T_ms = self._validate_pos_int(T_ms, "T_ms")
            dt_bin_ms = self._validate_pos_int(dt_bin_ms, "dt_bin_ms")
            T_steps = int(round(T_ms / self.dt_sim))
            bin_steps = int(round(dt_bin_ms / self.dt_sim))
            if T_steps <= 0 or bin_steps <= 0 or T_steps > 2_147_483_647 or bin_steps > 2_147_483_647:
                raise ValueError(f"T_steps ({T_steps}) and bin_steps ({bin_steps}) must fit in positive int32.")
            exc = self._validate_indices(excised_idx, "excised_idx")
            p_idx, p_hz_half = self._upsample_poi_schedule(poi_idx, poi_hz_1ms, T_steps)
            r_idx = self._validate_indices(rec_idx, "rec_idx")
            inj_idx, inj_w = self._validate_index_value_pair(inject_out_idx, inject_out_w, "inject_out_idx", "inject_out_w")
            val_probe_groups = [self._validate_indices(g, f"probe_in_groups[{i}]") for i, g in enumerate(probe_in_groups)]
            self._reset_callback(swap_step_fn)
            deleted = np.zeros(self.n, dtype=np.uint8)
            deleted[exc] = 1
            rc_rst = self._sim_lib.sim_reset(
                self._sim_h, _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
                _ptr(None, ctypes.c_uint8), _ptr(deleted, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
                1, -1, ctypes.c_uint64(seed),
            )
            if rc_rst != 0:
                raise RuntimeError(f"Native sim_reset failed (rc={rc_rst}).")
            rng = np.random.default_rng(seed + 777)

            in_set_map: dict = {}
            for gi, g in enumerate(val_probe_groups):
                for x in g:
                    in_set_map.setdefault(int(x), []).append(gi)
            grp_sizes = np.array([max(len(g), 1) for g in val_probe_groups], dtype=np.float64)
            u_filt = np.zeros(len(val_probe_groups), dtype=np.float64)
            alpha_u = float(np.exp(-self.dt_sim / 2.5))

            rec_cols: dict = {}
            for col, nid in enumerate(r_idx):
                rec_cols.setdefault(int(nid), []).append(col)
            n_bins = (T_steps + bin_steps - 1) // bin_steps
            scales = _bin_scales_hz(T_steps, bin_steps, self.dt_sim)
            cnts = np.zeros((n_bins, len(r_idx)), dtype=np.int32)
            out_sp = np.zeros(self.n, dtype=np.int32)
            null_i32 = ctypes.POINTER(ctypes.c_int32)()
            null_f32 = ctypes.POINTER(ctypes.c_float)()
            p_sp = _ptr(out_sp, ctypes.c_int32)

            dt_s = self.dt_sim * 1e-3
            for t in range(T_steps):
                g_idx_list, g_val_list = [], []
                if len(p_idx) > 0:
                    k_arr = rng.poisson(np.maximum(0.0, p_hz_half[t].astype(np.float64)) * dt_s)
                    fired = k_arr > 0
                    if np.any(fired):
                        with np.errstate(over="ignore"):
                            gv_p = (k_arr[fired].astype(np.float64) * float(self.w_poi)).astype(np.float32)
                        if not np.all(np.isfinite(gv_p)):
                            raise ValueError(f"Poisson conductance injection overflowed float32 at tick {t}.")
                        g_idx_list.append(p_idx[fired])
                        g_val_list.append(gv_p)

                raw_rate = float(swap_step_fn(u_filt.copy(), self.dt_sim))
                if not math.isfinite(raw_rate):
                    raise ValueError(f"swap_step_fn returned non-finite rate {raw_rate!r} at tick {t}.")
                out_rate_hz = max(0.0, raw_rate)
                if out_rate_hz > 0.0 and len(inj_idx) > 0:
                    with np.errstate(over="ignore"):
                        g_inj = (inj_w.astype(np.float64) * (out_rate_hz * dt_s)).astype(np.float32)
                    if not np.all(np.isfinite(g_inj)):
                        raise ValueError(f"Scaled injection conductance overflowed float32 at tick {t} (rate={out_rate_hz}).")
                    nz_g = np.abs(g_inj) > 1e-9
                    if np.any(nz_g):
                        g_idx_list.append(inj_idx[nz_g])
                        g_val_list.append(g_inj[nz_g])

                if g_idx_list:
                    gi_c = np.array(np.concatenate(g_idx_list), dtype=np.int32, copy=True, order="C")
                    gv_c = np.array(np.concatenate(g_val_list), dtype=np.float32, copy=True, order="C")
                    n_gi = self._check_i32_len(len(gi_c), "ext_g")
                    ns = self._sim_lib.sim_step(
                        self._sim_h, n_gi, _ptr(gi_c, ctypes.c_int32), _ptr(gv_c, ctypes.c_float),
                        0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n,
                    )
                else:
                    ns = self._sim_lib.sim_step(
                        self._sim_h, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n,
                    )
                if ns < 0:
                    raise RuntimeError("Native sim_step failed during run_spiking_swapin.")

                u_filt *= alpha_u
                if ns > 0:
                    sp_arr = out_sp[:ns]
                    b = t // bin_steps
                    for nid in sp_arr:
                        ni = int(nid)
                        gis = in_set_map.get(ni)
                        if gis is not None:
                            for gi in gis:
                                u_filt[gi] += (1.0 - alpha_u) * (1000.0 / self.dt_sim) / grp_sizes[gi]
                        if b < n_bins:
                            cols = rec_cols.get(ni)
                            if cols is not None:
                                for ri in cols:
                                    cnts[b, ri] += 1

            return cnts.astype(np.float32) * scales
        finally:
            self._sim_lock.release()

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
        if not self._sim_lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or re-entrant spiking rollout on active BlindConnectomeOracle handle is not allowed.")
        try:
            T_ms = self._validate_pos_int(T_ms, "T_ms")
            dt_bin_ms = self._validate_pos_int(dt_bin_ms, "dt_bin_ms")
            T_steps = int(round(T_ms / self.dt_sim))
            bin_steps = int(round(dt_bin_ms / self.dt_sim))
            if T_steps <= 0 or bin_steps <= 0 or T_steps > 2_147_483_647 or bin_steps > 2_147_483_647:
                raise ValueError(f"T_steps ({T_steps}) and bin_steps ({bin_steps}) must fit in positive int32.")
            p_idx, p_hz_half = self._upsample_poi_schedule(poi_idx, poi_hz_1ms, T_steps)
            r_idx = self._validate_indices(rec_idx, "rec_idx")
            deleted = np.zeros(self.n, dtype=np.uint8)
            validated_circuits = []
            for ci, c in enumerate(circuits):
                exc_c = self._validate_indices(c["excised_idx"], f"circuits[{ci}].excised_idx")
                deleted[exc_c] = 1
                inj_i, inj_w = self._validate_index_value_pair(
                    c["inject_out_idx"], c["inject_out_w"],
                    f"circuits[{ci}].inject_out_idx", f"circuits[{ci}].inject_out_w",
                )
                val_grps = [self._validate_indices(g, f"circuits[{ci}].probe_in_groups[{gi}]") for gi, g in enumerate(c["probe_in_groups"])]
                validated_circuits.append({
                    "probe_in_groups": val_grps,
                    "inject_out_idx": inj_i,
                    "inject_out_w": inj_w,
                    "swap_step_fn": c["swap_step_fn"],
                })
            for c in validated_circuits:
                self._reset_callback(c["swap_step_fn"])
            rc_rst = self._sim_lib.sim_reset(
                self._sim_h, _ptr(None, ctypes.c_float), _ptr(None, ctypes.c_float),
                _ptr(None, ctypes.c_uint8), _ptr(deleted, ctypes.c_uint8), _ptr(None, ctypes.c_uint8),
                1, -1, ctypes.c_uint64(seed),
            )
            if rc_rst != 0:
                raise RuntimeError(f"Native sim_reset failed (rc={rc_rst}).")
            rng = np.random.default_rng(seed + 777)

            node_to_trackers: dict = {}
            u_filts = []
            grp_sizes_list = []
            for ci, c in enumerate(validated_circuits):
                grps = c["probe_in_groups"]
                u_filts.append(np.zeros(len(grps), dtype=np.float64))
                grp_sizes_list.append(np.array([max(len(g), 1) for g in grps], dtype=np.float64))
                for gi, g in enumerate(grps):
                    for x in g:
                        node_to_trackers.setdefault(int(x), []).append((ci, gi))

            alpha_u = float(np.exp(-self.dt_sim / 2.5))
            rec_cols: dict = {}
            for col, nid in enumerate(r_idx):
                rec_cols.setdefault(int(nid), []).append(col)
            n_bins = (T_steps + bin_steps - 1) // bin_steps
            scales = _bin_scales_hz(T_steps, bin_steps, self.dt_sim)
            cnts = np.zeros((n_bins, len(r_idx)), dtype=np.int32)
            out_sp = np.zeros(self.n, dtype=np.int32)
            null_i32 = ctypes.POINTER(ctypes.c_int32)()
            null_f32 = ctypes.POINTER(ctypes.c_float)()
            p_sp = _ptr(out_sp, ctypes.c_int32)
            dt_s = self.dt_sim * 1e-3

            for t in range(T_steps):
                g_idx_list, g_val_list = [], []
                if len(p_idx) > 0:
                    k_arr = rng.poisson(np.maximum(0.0, p_hz_half[t].astype(np.float64)) * dt_s)
                    fired = k_arr > 0
                    if np.any(fired):
                        with np.errstate(over="ignore"):
                            gv_p = (k_arr[fired].astype(np.float64) * float(self.w_poi)).astype(np.float32)
                        if not np.all(np.isfinite(gv_p)):
                            raise ValueError(f"Poisson conductance injection overflowed float32 at tick {t}.")
                        g_idx_list.append(p_idx[fired])
                        g_val_list.append(gv_p)

                for ci, c in enumerate(validated_circuits):
                    raw_rate = float(c["swap_step_fn"](u_filts[ci].copy(), self.dt_sim))
                    if not math.isfinite(raw_rate):
                        raise ValueError(f"circuits[{ci}].swap_step_fn returned non-finite rate {raw_rate!r} at tick {t}.")
                    out_rate_hz = max(0.0, raw_rate)
                    inj_idx = c["inject_out_idx"]
                    if out_rate_hz > 0.0 and len(inj_idx) > 0:
                        with np.errstate(over="ignore"):
                            g_inj = (c["inject_out_w"].astype(np.float64) * (out_rate_hz * dt_s)).astype(np.float32)
                        if not np.all(np.isfinite(g_inj)):
                            raise ValueError(f"circuits[{ci}] injection conductance overflowed float32 at tick {t}.")
                        nz_g = np.abs(g_inj) > 1e-9
                        if np.any(nz_g):
                            g_idx_list.append(inj_idx[nz_g])
                            g_val_list.append(g_inj[nz_g])

                if g_idx_list:
                    gi_c = np.array(np.concatenate(g_idx_list), dtype=np.int32, copy=True, order="C")
                    gv_c = np.array(np.concatenate(g_val_list), dtype=np.float32, copy=True, order="C")
                    n_gi = self._check_i32_len(len(gi_c), "ext_g")
                    ns = self._sim_lib.sim_step(
                        self._sim_h, n_gi, _ptr(gi_c, ctypes.c_int32), _ptr(gv_c, ctypes.c_float),
                        0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n,
                    )
                else:
                    ns = self._sim_lib.sim_step(
                        self._sim_h, 0, null_i32, null_f32, 0, null_i32, null_f32, 0, null_i32, null_f32, p_sp, self.n,
                    )
                if ns < 0:
                    raise RuntimeError("Native sim_step failed during run_spiking_multi_swapin.")

                for uf in u_filts:
                    uf *= alpha_u
                if ns > 0:
                    sp_arr = out_sp[:ns]
                    b = t // bin_steps
                    for nid in sp_arr:
                        ni = int(nid)
                        tks = node_to_trackers.get(ni)
                        if tks is not None:
                            for ci, gi in tks:
                                u_filts[ci][gi] += (1.0 - alpha_u) * (1000.0 / self.dt_sim) / grp_sizes_list[ci][gi]
                        if b < n_bins:
                            cols = rec_cols.get(ni)
                            if cols is not None:
                                for ri in cols:
                                    cnts[b, ri] += 1

            return cnts.astype(np.float32) * scales
        finally:
            self._sim_lock.release()
