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
import math
import threading
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
FUNC_RESULTS_DIR = REPO_ROOT / "results" / "functional"
SEM_RESULTS_DIR = REPO_ROOT / "results" / "semantic"

import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fly_brain import FlyBrainODE  # noqa: E402

PHYSIOLOGY_FAMILY: Dict[str, dict] = {
    "het_delay": {
        "dt_ms": 0.5,
        "tau_m_ms": 20.0,
        "tau_s_ms": 5.0,
        "v_thr_mv": 7.0,
        "t_ref_ms": 2.2,
        "w_syn_mv": 0.275,
        "w_poi_mv": 68.75,   # Shiu et al. (2024): 250 * 0.275 mV
        "delay_ms": 1.8,
        "het_delay_seed": 20261204,
    }
}

_NT_SIGN = np.array([+1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def load_full_ode(backend: str = "cpp") -> FlyBrainODE:
    """Load the full 139,255-neuron deterministic ODE (`mode='full'`)."""
    brain = FlyBrainODE(mode="full", backend=backend)
    # Alias `.v5` -> `.full` for drop-in compatibility with Rung 3/4 decompiler scripts
    brain.v5 = brain.full
    return brain


def _coalesce_exact_sparse(
    rows: np.ndarray,
    cols: np.ndarray,
    vals_raw: np.ndarray,
    shape: Tuple[int, int],
    fmt: str = "csc",
    label: str = "matrix",
) -> sp.spmatrix:
    """Coalesce duplicate (row, col) edges preserving full source precision (exact Python int
    summation for integer dtypes, exact `math.fsum` for floats) BEFORE narrowing to float32."""
    n_rows, n_cols = shape
    if len(rows) == 0:
        return sp.csc_matrix(shape, dtype=np.float32) if fmt == "csc" else sp.csr_matrix(shape, dtype=np.float32)
    keys = rows.astype(np.int64) * np.int64(max(n_cols, 1)) + cols.astype(np.int64)
    ord_k = np.argsort(keys, kind="mergesort")
    ks = keys[ord_k]
    rs = rows[ord_k]
    cs = cols[ord_k]
    vs = vals_raw[ord_k]
    is_new = np.empty(len(ks), dtype=bool)
    is_new[0] = True
    is_new[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(ks)
    is_int_dtype = vs.dtype.kind in ("i", "u")
    if is_int_dtype:
        w32 = np.empty(len(starts), dtype=np.float32)
        for gi in range(len(starts)):
            s0, s1 = int(starts[gi]), int(ends[gi])
            exact_s = int(vs[s0]) if (s1 - s0 == 1) else sum(int(x) for x in vs[s0:s1].tolist())
            try:
                f_val = float(exact_s)
            except OverflowError as exc:
                raise ValueError(f"{label} integer weights overflowed float32 after exact summation.") from exc
            with np.errstate(over="ignore"):
                w32[gi] = np.float32(f_val)
    else:
        vs64 = vs.astype(np.float64, copy=False)
        sums = vs64[starts].copy()
        for gi in np.flatnonzero((ends - starts) > 1):
            sums[gi] = math.fsum(vs64[starts[gi]:ends[gi]].tolist())
        with np.errstate(over="ignore"):
            w32 = sums.astype(np.float32)
    if not np.all(np.isfinite(w32)):
        raise ValueError(f"{label} weights overflowed float32 after exact duplicate summation.")
    nz = w32 != np.float32(0.0)
    cls_sp = sp.csc_matrix if fmt == "csc" else sp.csr_matrix
    mat = cls_sp((w32[nz], (rs[starts[nz]].astype(np.int32), cs[starts[nz]].astype(np.int32))), shape=shape, dtype=np.float32)
    mat.sort_indices()
    return mat


def _validate_real_f32_copy(arr, name: str) -> np.ndarray:
    raw = np.array(arr, copy=True)
    if raw.size > 0 and raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must have a real numeric dtype, got {raw.dtype}.")
    with np.errstate(over="ignore"):
        return np.array(raw, dtype=np.float32, copy=True, order="C")


def load_flywire_npz(w_syn_mv: float = 0.275) -> Tuple[sp.csc_matrix, dict]:
    """Load FlyWire-783 signed weight matrix `W_csc` (in mV/spike, coalesced per `(dst, src)` pair)
    and neuron metadata dict."""
    npz_path = DATA_DIR / "flywire_783.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing {npz_path}. Run `python3 scripts/fetch_flywire.py` first."
        )
    if not math.isfinite(w_syn_mv):
        raise ValueError(f"w_syn_mv must be finite, got {w_syn_mv}.")
    with np.load(npz_path, allow_pickle=False) as d:
        n = int(len(d["roots"]))
        if n <= 0 or n > 2_147_483_647:
            raise ValueError(f"Invalid node count n={n}.")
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
        if np.issubdtype(syn_raw.dtype, np.bool_) or not (np.issubdtype(syn_raw.dtype, np.integer) or np.issubdtype(syn_raw.dtype, np.floating)):
            raise ValueError(f"syn_count must have a real numeric dtype, got {syn_raw.dtype}.")
        if len(src_raw) > 0:
            if int(src_raw.min()) < 0 or int(src_raw.max()) >= n or int(dst_raw.min()) < 0 or int(dst_raw.max()) >= n:
                raise ValueError(f"Graph endpoints out of bounds [0, {n}).")
            if int(ent_raw.min()) < 0 or int(ent_raw.max()) >= len(_NT_SIGN):
                raise ValueError(f"Invalid edge_nt codes outside [0, {len(_NT_SIGN) - 1}].")
            if not np.all(np.isfinite(syn_raw)) or float(syn_raw.min()) < 0.0:
                raise ValueError("syn_count must be finite and non-negative.")
        src = src_raw.astype(np.int32)
        dst = dst_raw.astype(np.int32)
        ent = ent_raw.astype(np.int32)
        nt_sign_i = np.array([+1, -1, -1, 0, 0, 0, 0], dtype=np.int64)
        signs_i = nt_sign_i[ent]
        if syn_raw.dtype.kind in ("i", "u"):
            # Aggregate signed integer counts in exact Python int precision BEFORE multiplying by w_syn_mv!
            nz_e = (syn_raw != 0) & (signs_i != 0)
            d_nz, s_nz = dst[nz_e], src[nz_e]
            c_nz, sg_nz = syn_raw[nz_e], signs_i[nz_e]
            if len(d_nz) == 0:
                W_csc = sp.csc_matrix((n, n), dtype=np.float32)
            else:
                keys = d_nz.astype(np.int64) * np.int64(max(n, 1)) + s_nz.astype(np.int64)
                ord_k = np.argsort(keys, kind="mergesort")
                ks, ds_o, ss_o, cs_o, sgs_o = keys[ord_k], d_nz[ord_k], s_nz[ord_k], c_nz[ord_k], sg_nz[ord_k]
                is_new = np.empty(len(ks), dtype=bool)
                is_new[0] = True
                is_new[1:] = ks[1:] != ks[:-1]
                starts = np.flatnonzero(is_new)
                ends = np.empty_like(starts)
                ends[:-1] = starts[1:]
                ends[-1] = len(ks)
                w32 = np.empty(len(starts), dtype=np.float32)
                ws_f = float(w_syn_mv)
                for gi in range(len(starts)):
                    s0, s1 = int(starts[gi]), int(ends[gi])
                    if s1 - s0 == 1:
                        cnt_exact = int(cs_o[s0]) * int(sgs_o[s0])
                    else:
                        cnt_exact = sum(int(c) * int(sg) for c, sg in zip(cs_o[s0:s1].tolist(), sgs_o[s0:s1].tolist()))
                    try:
                        val_f = float(cnt_exact) * ws_f
                    except OverflowError as exc:
                        raise ValueError("FlyWire CSC weights overflowed float32 after exact integer summation.") from exc
                    with np.errstate(over="ignore"):
                        w32[gi] = np.float32(val_f)
                if not np.all(np.isfinite(w32)):
                    raise ValueError("FlyWire CSC weights overflowed float32 after exact integer summation.")
                nz_w = w32 != np.float32(0.0)
                W_csc = sp.csc_matrix((w32[nz_w], (ds_o[starts[nz_w]], ss_o[starts[nz_w]])), shape=(n, n), dtype=np.float32)
                W_csc.sort_indices()
        else:
            syn64 = syn_raw.astype(np.float64)
            w_mv64 = syn64 * _NT_SIGN[ent].astype(np.float64) * float(w_syn_mv)
            if len(w_mv64) > 0 and not np.all(np.isfinite(w_mv64)):
                raise ValueError("Computed synaptic weights contain non-finite values.")
            nz = w_mv64 != 0.0
            W_csc = _coalesce_exact_sparse(dst[nz], src[nz], w_mv64[nz], (n, n), fmt="csc", label="FlyWire CSC")
        nnt_raw = np.asarray(d["neuron_nt"])
        if nnt_raw.shape != (n,) or not np.issubdtype(nnt_raw.dtype, np.integer):
            raise ValueError(f"neuron_nt must have integer dtype and shape ({n},), got shape={nnt_raw.shape}, dtype={nnt_raw.dtype}.")
        if int(nnt_raw.min()) < 0 or int(nnt_raw.max()) >= len(_NT_SIGN):
            raise ValueError(f"neuron_nt codes outside [0, {len(_NT_SIGN) - 1}].")
        meta = {
            "roots": np.asarray(d["roots"]),
            "neuron_nt": nnt_raw.astype(np.int8),
            "primary_type": np.asarray(d["primary_type"]).astype(str),
            "super_class": np.asarray(d["super_class"]).astype(str),
            "class": np.asarray(d["class"]).astype(str),
            "sub_class": np.asarray(d["sub_class"]).astype(str),
            "hemilineage": np.asarray(d["hemilineage"]).astype(str),
            "side": np.asarray(d["side"]).astype(str),
        }
        for k_meta, v_meta in meta.items():
            if v_meta.shape != (n,):
                raise ValueError(f"Metadata column {k_meta!r} must have shape ({n},), got {v_meta.shape}.")
    return W_csc, meta


class ShiuNetwork:
    """C++17 spiking LIF connectome engine (`cpp/shiu_sim.so`) with live modular `run_swap_in`.

    Expects a coalesced square CSC matrix `W_csc` (one weight per `(dst, src)` edge).
    """

    @staticmethod
    def _check_i32_len(val: int, name: str) -> int:
        iv = int(val)
        if iv < 0 or iv > 2_147_483_647:
            raise ValueError(f"{name} length {iv} exceeds native int32 ABI limit (2147483647).")
        return iv

    @staticmethod
    def _validate_compressed_storage(
        ip_in,
        ix_in,
        w_in,
        n_outer: int,
        n_inner: int,
        label: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Copy all three storage arrays FIRST so concurrent caller edits cannot race validation vs conversion!
        ip_raw = np.array(ip_in, copy=True)
        ix_raw = np.array(ix_in, copy=True)
        w_raw = np.array(w_in, copy=True)
        if ip_raw.ndim != 1 or len(ip_raw) != n_outer + 1 or not np.issubdtype(ip_raw.dtype, np.integer):
            raise ValueError(f"Invalid {label} indptr shape={ip_raw.shape}, dtype={ip_raw.dtype} for outer={n_outer}.")
        if ix_raw.ndim != 1 or w_raw.ndim != 1 or not np.issubdtype(ix_raw.dtype, np.integer):
            raise ValueError(f"{label} indices/data must be 1D with integer indices.")
        if np.issubdtype(w_raw.dtype, np.bool_) or not (np.issubdtype(w_raw.dtype, np.integer) or np.issubdtype(w_raw.dtype, np.floating)):
            raise ValueError(f"{label} data must have a real numeric dtype, got {w_raw.dtype}.")
        nnz = len(ix_raw)
        if len(w_raw) != nnz:
            raise ValueError(f"{label} indices length ({nnz}) != data length ({len(w_raw)}).")
        if int(ip_raw[0]) != 0 or int(ip_raw[-1]) != nnz:
            raise ValueError(f"Corrupted {label} offsets: require indptr[0]==0 and indptr[-1]==len(indices).")
        if np.any(ip_raw[1:] < ip_raw[:-1]):
            raise ValueError(f"{label} indptr must be monotonically non-decreasing.")
        if int(ip_raw.min()) < 0 or int(ip_raw.max()) > nnz:
            raise ValueError(f"{label} indptr entries must all lie in [0, {nnz}].")
        if nnz > 0 and (int(ix_raw.min()) < 0 or int(ix_raw.max()) >= n_inner):
            raise ValueError(f"{label} indices out of bounds [0, {n_inner}).")
        if w_raw.dtype.kind == "f":
            with np.errstate(over="ignore"):
                w_out = np.array(w_raw, dtype=np.float64, copy=True)
            if nnz > 0 and not np.all(np.isfinite(w_out)):
                raise ValueError(f"{label} weights contain non-finite values.")
        else:
            w_out = w_raw
        return ip_raw.astype(np.int64, copy=False), ix_raw.astype(np.int32, copy=False), w_out

    def __init__(self, W_csc: sp.csc_matrix, meta: dict, phys: dict):
        if sp.issparse(W_csc):
            if W_csc.ndim != 2 or W_csc.shape[0] != W_csc.shape[1] or W_csc.shape[0] <= 0 or W_csc.shape[0] > 2_147_483_647:
                raise ValueError(f"W_csc must be a non-empty square matrix fitting int32, got shape {W_csc.shape}.")
            n_nodes = int(W_csc.shape[0])
            # Copy & validate storage FIRST, then coalesce exact sums in float64 BEFORE narrowing to float32
            if isinstance(W_csc, (sp.csc_matrix, sp.csc_array)):
                ip_c, ix_c, w_f64 = self._validate_compressed_storage(
                    W_csc.indptr, W_csc.indices, W_csc.data, n_nodes, n_nodes, "CSC"
                )
                cols = np.repeat(np.arange(n_nodes, dtype=np.int32), np.diff(ip_c))
                W_in = _coalesce_exact_sparse(ix_c, cols, w_f64, (n_nodes, n_nodes), fmt="csc", label="CSC")
            elif isinstance(W_csc, (sp.csr_matrix, sp.csr_array)):
                ip_c, ix_c, w_f64 = self._validate_compressed_storage(
                    W_csc.indptr, W_csc.indices, W_csc.data, n_nodes, n_nodes, "CSR"
                )
                rows = np.repeat(np.arange(n_nodes, dtype=np.int32), np.diff(ip_c))
                W_in = _coalesce_exact_sparse(rows, ix_c, w_f64, (n_nodes, n_nodes), fmt="csc", label="CSR")
            elif isinstance(W_csc, (sp.coo_matrix, sp.coo_array)):
                rr = np.array(W_csc.row, copy=True)
                cc = np.array(W_csc.col, copy=True)
                dd = np.array(W_csc.data, copy=True)
                if rr.ndim != 1 or cc.ndim != 1 or dd.ndim != 1 or not (len(rr) == len(cc) == len(dd)):
                    raise ValueError("COO row/col/data must be 1D arrays of equal length.")
                if not (np.issubdtype(rr.dtype, np.integer) and np.issubdtype(cc.dtype, np.integer)):
                    raise ValueError("COO row/col must have integer dtypes.")
                if np.issubdtype(dd.dtype, np.bool_) or not (np.issubdtype(dd.dtype, np.integer) or np.issubdtype(dd.dtype, np.floating)):
                    raise ValueError(f"COO data must have a real numeric dtype, got {dd.dtype}.")
                if len(rr) > 0 and (int(rr.min()) < 0 or int(rr.max()) >= n_nodes or int(cc.min()) < 0 or int(cc.max()) >= n_nodes):
                    raise ValueError(f"COO indices out of bounds [0, {n_nodes}).")
                if dd.dtype.kind == "f":
                    with np.errstate(over="ignore"):
                        dd_exact = np.array(dd, dtype=np.float64, copy=True)
                    if len(dd_exact) > 0 and not np.all(np.isfinite(dd_exact)):
                        raise ValueError("COO weights contain non-finite values.")
                else:
                    dd_exact = dd
                W_in = _coalesce_exact_sparse(rr.astype(np.int32), cc.astype(np.int32), dd_exact, (n_nodes, n_nodes), fmt="csc", label="COO")
            else:
                raise TypeError(f"Unsupported sparse matrix format {type(W_csc).__name__}; pass CSC, CSR, COO, or dense array.")
        else:
            dense = np.array(W_csc, copy=True)
            if dense.ndim != 2 or dense.shape[0] != dense.shape[1] or dense.shape[0] <= 0 or dense.shape[0] > 2_147_483_647:
                raise ValueError(f"W_csc must be a non-empty square matrix fitting int32, got shape {dense.shape}.")
            if np.issubdtype(dense.dtype, np.bool_) or not (np.issubdtype(dense.dtype, np.integer) or np.issubdtype(dense.dtype, np.floating)):
                raise ValueError(f"Dense weight matrix must have a real numeric dtype, got {dense.dtype}.")
            with np.errstate(over="ignore"):
                dense_f32 = np.array(dense, dtype=np.float32, copy=True)
            if not np.all(np.isfinite(dense_f32)):
                raise ValueError("Dense weight matrix contains non-finite or float32-overflowing values.")
            n_nodes = int(dense.shape[0])
            W_in = sp.csc_matrix(dense_f32, dtype=np.float32)
            W_in.eliminate_zeros()
            W_in.sort_indices()

        raw_ip, raw_ix, raw_w = self._validate_compressed_storage(W_in.indptr, W_in.indices, W_in.data, n_nodes, n_nodes, "CSC")

        # Validate physiology parameters BEFORE allocating/invoking native sim_create
        dt_ms = float(phys["dt_ms"])
        tau_s_ms = float(phys["tau_s_ms"])
        tau_m_ms = float(phys["tau_m_ms"])
        v_thr_mv = float(phys["v_thr_mv"])
        t_ref_ms = float(phys["t_ref_ms"])
        w_poi_mv = float(phys["w_poi_mv"])
        for pname, pval in (("dt_ms", dt_ms), ("tau_s_ms", tau_s_ms), ("tau_m_ms", tau_m_ms)):
            if not (math.isfinite(pval) and pval > 0.0 and np.isfinite(np.float32(pval)) and float(np.float32(pval)) > 0.0):
                raise ValueError(f"Physiology {pname} must be finite positive float32, got {pval!r}.")
        for pname, pval in (("v_thr_mv", v_thr_mv), ("w_poi_mv", w_poi_mv)):
            if not (math.isfinite(pval) and np.isfinite(np.float32(pval))):
                raise ValueError(f"Physiology {pname} must be finite float32, got {pval!r}.")
        if not (math.isfinite(t_ref_ms) and t_ref_ms >= 0.0):
            raise ValueError(f"Physiology t_ref_ms must be finite and non-negative, got {t_ref_ms!r}.")
        if not (float(np.float32(math.exp(-dt_ms / tau_s_ms))) < 1.0 and float(np.float32(math.exp(-dt_ms / tau_m_ms))) < 1.0):
            raise ValueError(f"dt_ms/tau ratio too small for float32 exponential decay (dt={dt_ms}, tau_s={tau_s_ms}, tau_m={tau_m_ms}).")
        refr_f = t_ref_ms / dt_ms + 1e-3
        if not math.isfinite(refr_f) or refr_f > 2_147_483_647.0:
            raise ValueError(f"Derived refractory tick count overflows int32 (t_ref_ms={t_ref_ms}, dt_ms={dt_ms}).")
        refr_ticks = max(0, int(math.floor(refr_f)) - 1)

        W_c = W_in.astype(np.float32)
        self.W_csc = W_c
        self.meta = meta
        self._n = n_nodes
        self._dt = dt_ms
        self.w_poi = w_poi_mv
        self.phys = dict(phys)
        self._lock = threading.Lock()

        so_path = REPO_ROOT / "cpp" / "shiu_sim.so"
        if not so_path.exists():
            raise FileNotFoundError(f"Missing {so_path}. Run `make build` first.")
        self._lib = ctypes.CDLL(str(so_path))
        self._bind_ctypes()

        ip = np.require(raw_ip, dtype=np.int64, requirements=("C", "A"))
        ix = np.require(raw_ix, dtype=np.int32, requirements=("C", "A"))
        w = np.require(raw_w, dtype=np.float32, requirements=("C", "A"))
        if "het_delay_seed" in phys and phys["het_delay_seed"] is not None:
            rng_d = np.random.default_rng(int(phys["het_delay_seed"]))
            dly = np.require(rng_d.integers(2, 7, size=len(w), dtype=np.int32), dtype=np.int32, requirements=("C", "A"))
        else:
            delay_ms = float(phys["delay_ms"])
            if not (math.isfinite(delay_ms) and delay_ms >= 0.0):
                raise ValueError(f"Physiology delay_ms must be finite and non-negative, got {delay_ms!r}.")
            dly_f = delay_ms / self.dt + 0.5
            if not math.isfinite(dly_f) or dly_f > 9_999_980.0:
                raise ValueError(f"Derived synaptic delay ticks ({dly_f}) exceed ring limit.")
            dly_ticks = max(0, int(math.floor(dly_f)))
            dly = np.require(np.full(len(w), dly_ticks, dtype=np.int32), dtype=np.int32, requirements=("C", "A"))
        tau_m = np.require(np.full(self.n, tau_m_ms, dtype=np.float32), dtype=np.float32, requirements=("C", "A"))
        v_thr = np.require(np.full(self.n, v_thr_mv, dtype=np.float32), dtype=np.float32, requirements=("C", "A"))
        refr_steps = np.require(np.full(self.n, refr_ticks, dtype=np.int32), dtype=np.int32, requirements=("C", "A"))
        self._keepalive = (ip, ix, w, dly, tau_m, v_thr, refr_steps)
        self._h = self._lib.sim_create(
            self.n, len(w),
            ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ix.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dly.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_float(self.dt),
            ctypes.c_float(tau_s_ms),
            tau_m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_thr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            refr_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(8),
        )
        if not self._h:
            raise RuntimeError("Native sim_create failed to initialize ShiuNetwork.")

    def _bind_ctypes(self) -> None:
        pi32 = ctypes.POINTER(ctypes.c_int32)
        pi64 = ctypes.POINTER(ctypes.c_int64)
        pu8 = ctypes.POINTER(ctypes.c_uint8)
        pf32 = ctypes.POINTER(ctypes.c_float)
        L = self._lib
        L.sim_create.argtypes = [
            ctypes.c_int32, ctypes.c_int64, pi64, pi32, pf32, pi32,
            ctypes.c_float, ctypes.c_float, pf32, pf32, pi32, ctypes.c_int32,
        ]
        L.sim_create.restype = ctypes.c_void_p
        L.sim_destroy.argtypes = [ctypes.c_void_p]
        L.sim_destroy.restype = None
        L.sim_reset.argtypes = [
            ctypes.c_void_p, pf32, pf32, pu8, pu8, pu8,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        ]
        L.sim_reset.restype = ctypes.c_int32
        L.sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pf32, pi32, ctypes.c_int32]
        L.sim_step.restype = ctypes.c_int32
        L.sim_run_binned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, pi32, pf32, ctypes.c_float, ctypes.c_int32, pi32, pf32, ctypes.c_int32, pi32, pi32]
        L.sim_run_binned.restype = ctypes.c_int32

    def __copy__(self):
        raise TypeError("ShiuNetwork owns a native C++ handle and cannot be copied.")

    def __deepcopy__(self, memo):
        raise TypeError("ShiuNetwork owns a native C++ handle and cannot be deep-copied.")

    def __del__(self):
        if getattr(self, "_h", None):
            try:
                self._lib.sim_destroy(self._h)
            except Exception:
                pass
            self._h = None

    @classmethod
    def from_flywire(cls, phys: dict | None = None) -> Tuple["ShiuNetwork", dict]:
        cfg = phys or PHYSIOLOGY_FAMILY["het_delay"]
        W_csc, meta = load_flywire_npz(w_syn_mv=float(cfg["w_syn_mv"]))
        net = cls(W_csc, meta, cfg)
        return net, meta

    @property
    def n(self) -> int:
        return self._n

    @property
    def dt(self) -> float:
        return self._dt

    def _validate_idx(self, arr: np.ndarray, name: str) -> np.ndarray:
        raw = np.array(arr, copy=True)
        if raw.size > 0 and not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"{name} must contain integers, got dtype={raw.dtype}.")
        flat = raw.ravel()
        self._check_i32_len(len(flat), name)
        if len(flat) > 0 and (int(flat.min()) < 0 or int(flat.max()) >= self._n):
            raise ValueError(f"{name} contains out-of-bounds indices for n={self._n}.")
        return np.array(flat, dtype=np.int32, copy=True, order="C")

    @staticmethod
    def _validate_i32_pos(val: int, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, got {type(val).__name__} ({val!r}).")
        iv = int(val)
        if iv <= 0 or iv > 2147483647:
            raise ValueError(f"{name} must be in [1, 2147483647], got {val}.")
        return iv

    def run_binned(
        self,
        T: int,
        bin_steps: int,
        rec_idx: np.ndarray,
        poi_idx: np.ndarray | None = None,
        poi_hz: np.ndarray | None = None,
        deleted: np.ndarray | None = None,
        seed: int = 0,
        matched_swap_rng: bool = False,
    ) -> np.ndarray:
        """Run spiking LIF rollout. Set `matched_swap_rng=True` to replay the identical NumPy
        Poisson sensory tape (`seed + 101`) used by `run_swap_in` for paired intact/swap comparisons."""
        T = self._validate_i32_pos(T, "T")
        bin_steps = self._validate_i32_pos(bin_steps, "bin_steps")
        pu8 = ctypes.POINTER(ctypes.c_uint8)
        pi32 = ctypes.POINTER(ctypes.c_int32)
        pf32 = ctypes.POINTER(ctypes.c_float)
        d_arr = None
        if deleted is not None:
            d_raw = np.array(deleted, copy=True).ravel()
            if len(d_raw) != self.n:
                raise ValueError(f"deleted mask must have length n={self.n}, got {len(d_raw)}.")
            if np.issubdtype(d_raw.dtype, np.bool_):
                d_arr = np.ascontiguousarray(d_raw.astype(np.uint8))
            elif np.issubdtype(d_raw.dtype, np.integer):
                if np.any((d_raw != 0) & (d_raw != 1)):
                    raise ValueError("deleted mask must contain only binary {0, 1} values.")
                d_arr = np.ascontiguousarray(d_raw.astype(np.uint8))
            else:
                raise ValueError(f"deleted mask must have bool or integer dtype with binary {{0, 1}} values, got {d_raw.dtype}.")
        rec = self._validate_idx(rec_idx, "rec_idx")
        n_bins = (T + bin_steps - 1) // bin_steps
        out = np.zeros((n_bins, len(rec)), dtype=np.int32)

        if (poi_idx is None) != (poi_hz is None):
            raise ValueError("poi_idx and poi_hz must both be provided or both be None.")
        if poi_idx is not None:
            pi = self._validate_idx(poi_idx, "poi_idx")
            ph = _validate_real_f32_copy(poi_hz, "poi_hz")
            if ph.ndim != 2 or ph.shape[0] < T or ph.shape[1] != len(pi):
                raise ValueError(f"poi_hz must have shape (>={T}, {len(pi)}), got {ph.shape}.")
            if len(pi) > 0 and not np.all(np.isfinite(ph[:T])):
                raise ValueError("poi_hz contains non-finite values.")
            n_p, pi_ptr, ph_ptr = self._check_i32_len(len(pi), "poi_idx"), pi.ctypes.data_as(pi32), ph.ctypes.data_as(pf32)
        else:
            pi = np.empty(0, dtype=np.int32)
            ph = np.zeros((T, 0), dtype=np.float32)
            n_p, pi_ptr, ph_ptr = 0, None, None

        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or re-entrant rollout on active ShiuNetwork handle is not allowed.")
        try:
            d_ptr = d_arr.ctypes.data_as(pu8) if d_arr is not None else None
            rc_rst = self._lib.sim_reset(self._h, None, None, None, d_ptr, None, 1, -1, ctypes.c_uint64(seed))
            if rc_rst != 0:
                raise RuntimeError(f"Native sim_reset failed (rc={rc_rst}).")

            if matched_swap_rng:
                rec_cols: dict = {}
                for col, nid in enumerate(rec):
                    rec_cols.setdefault(int(nid), []).append(col)
                spk_buf = np.zeros(self.n, dtype=np.int32)
                rng = np.random.default_rng(seed + 101)
                for t in range(T):
                    if n_p > 0:
                        k_arr = rng.poisson(np.maximum(0.0, ph[t].astype(np.float64)) * (self.dt * 1e-3))
                        fired = k_arr > 0
                        if np.any(fired):
                            eg_i = np.array(pi[fired], dtype=np.int32, copy=True, order="C")
                            with np.errstate(over="ignore"):
                                eg_v = np.array(k_arr[fired].astype(np.float64) * float(self.w_poi), dtype=np.float32, copy=True, order="C")
                            if not np.all(np.isfinite(eg_v)):
                                raise ValueError(f"Poisson conductance injection overflowed float32 at tick {t}.")
                            n_eg = self._check_i32_len(len(eg_i), "ext_g")
                            n_spk = self._lib.sim_step(self._h, n_eg, eg_i.ctypes.data_as(pi32), eg_v.ctypes.data_as(pf32), 0, None, None, 0, None, None, spk_buf.ctypes.data_as(pi32), self.n)
                        else:
                            n_spk = self._lib.sim_step(self._h, 0, None, None, 0, None, None, 0, None, None, spk_buf.ctypes.data_as(pi32), self.n)
                    else:
                        n_spk = self._lib.sim_step(self._h, 0, None, None, 0, None, None, 0, None, None, spk_buf.ctypes.data_as(pi32), self.n)
                    if n_spk < 0:
                        raise RuntimeError("Native sim_step failed during matched_swap_rng rollout.")
                    if n_spk > 0:
                        b = t // bin_steps
                        for nid in spk_buf[:n_spk]:
                            cols = rec_cols.get(int(nid))
                            if cols is not None:
                                for c in cols:
                                    out[b, c] += 1
                return out

            rc = self._lib.sim_run_binned(
                self._h, int(T), int(bin_steps),
                n_p, pi_ptr, ph_ptr, ctypes.c_float(self.w_poi),
                0, None, None,
                self._check_i32_len(len(rec), "rec_idx"), rec.ctypes.data_as(pi32), out.ctypes.data_as(pi32),
            )
            if rc != 0:
                raise RuntimeError(f"Native sim_run_binned failed (rc={rc}).")
            return out
        finally:
            self._lock.release()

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
        T = self._validate_i32_pos(T, "T")
        bin_steps = self._validate_i32_pos(bin_steps, "bin_steps")
        pu8 = ctypes.POINTER(ctypes.c_uint8)
        pi32 = ctypes.POINTER(ctypes.c_int32)
        pf32 = ctypes.POINTER(ctypes.c_float)
        del_arr = self._validate_idx(deleted_idx, "deleted_idx")
        rec = self._validate_idx(rec_idx, "rec_idx")
        if (poi_idx is None) != (poi_hz is None):
            raise ValueError("poi_idx and poi_hz must both be provided or both be None.")
        has_poi = poi_idx is not None and len(poi_idx) > 0
        if poi_idx is not None:
            pi_arr = self._validate_idx(poi_idx, "poi_idx")
            ph_arr = _validate_real_f32_copy(poi_hz, "poi_hz")
            if ph_arr.ndim != 2 or ph_arr.shape[0] < T or ph_arr.shape[1] != len(pi_arr):
                raise ValueError(f"poi_hz must have shape (>={T}, {len(pi_arr)}), got {ph_arr.shape}.")
            if len(pi_arr) > 0 and not np.all(np.isfinite(ph_arr[:T])):
                raise ValueError("poi_hz contains non-finite values.")

        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or re-entrant rollout on active ShiuNetwork handle is not allowed.")
        cb_lock = None
        owner = getattr(step_fn, "__self__", None)
        cand_lock = getattr(step_fn, "_rollout_lock", None) or (getattr(owner, "_rollout_lock", None) if owner is not None else None)
        if cand_lock is not None:
            if not cand_lock.acquire(blocking=False):
                self._lock.release()
                raise RuntimeError("Concurrent rollout sharing the same stateful Swap-In circuit instance is not allowed.")
            cb_lock = cand_lock
        try:
            if hasattr(step_fn, "reset"):
                step_fn.reset()
            elif owner is not None and hasattr(owner, "reset"):
                owner.reset()

            dmask = np.zeros(self.n, dtype=np.uint8)
            dmask[del_arr] = 1
            rc_rst = self._lib.sim_reset(self._h, None, None, None, dmask.ctypes.data_as(pu8), None, 1, -1, ctypes.c_uint64(seed))
            if rc_rst != 0:
                raise RuntimeError(f"Native sim_reset failed (rc={rc_rst}).")

            rec_cols: dict = {}
            for col, nid in enumerate(rec):
                rec_cols.setdefault(int(nid), []).append(col)
            n_bins = (T + bin_steps - 1) // bin_steps
            counts = np.zeros((n_bins, len(rec)), dtype=np.int32)

            bin_out = np.zeros(len(del_arr), dtype=np.float32)
            spk_buf = np.zeros(self.n, dtype=np.int32)
            rng = np.random.default_rng(seed + 101)
            ext_d = np.empty(0, dtype=np.int32)
            ext_v = np.empty(0, dtype=np.float32)

            for t in range(T):
                idx_parts, val_parts = [], []
                if len(ext_d) > 0:
                    idx_parts.append(ext_d)
                    val_parts.append(ext_v)
                if has_poi:
                    k_arr = rng.poisson(np.maximum(0.0, ph_arr[t].astype(np.float64)) * (self.dt * 1e-3))
                    fired = k_arr > 0
                    if np.any(fired):
                        fi = pi_arr[fired]
                        with np.errstate(over="ignore"):
                            fv = (k_arr[fired].astype(np.float64) * float(self.w_poi)).astype(np.float32)
                        if not np.all(np.isfinite(fv)):
                            raise ValueError(f"Poisson conductance injection overflowed float32 at tick {t}.")
                        idx_parts.append(fi)
                        val_parts.append(fv)
                if idx_parts:
                    eg_i = np.array(np.concatenate(idx_parts), dtype=np.int32, copy=True, order="C")
                    eg_v = np.array(np.concatenate(val_parts), dtype=np.float32, copy=True, order="C")
                    if not np.all(np.isfinite(eg_v)):
                        raise ValueError(f"Non-finite conductance injection at tick {t}.")
                    n_eg = self._check_i32_len(len(eg_i), "ext_g")
                    egi_p, egv_p = eg_i.ctypes.data_as(pi32), eg_v.ctypes.data_as(pf32)
                else:
                    n_eg, egi_p, egv_p = 0, None, None

                n_spk = self._lib.sim_step(
                    self._h, n_eg, egi_p, egv_p, 0, None, None,
                    self._check_i32_len(len(del_arr), "deleted_idx"), del_arr.ctypes.data_as(pi32), bin_out.ctypes.data_as(pf32),
                    spk_buf.ctypes.data_as(pi32), self.n,
                )
                if n_spk < 0:
                    raise RuntimeError("Native sim_step failed during run_swap_in.")
                if n_spk > 0:
                    b = t // bin_steps
                    for nid in spk_buf[:n_spk]:
                        cols = rec_cols.get(int(nid))
                        if cols is not None:
                            for c in cols:
                                counts[b, c] += 1
                # Pass an owned snapshot so step_fn cannot resize or alias the native output buffer
                ext_d_raw, ext_v_raw = step_fn(t, bin_out.copy())
                ext_d = self._validate_idx(ext_d_raw, "step_fn.ext_d")
                ext_v = _validate_real_f32_copy(ext_v_raw, "step_fn.ext_v")
                if ext_v.ndim != 1 or ext_v.shape != ext_d.shape or not np.all(np.isfinite(ext_v)):
                    raise ValueError(f"step_fn returned invalid injection values shape={ext_v.shape} vs idx shape={ext_d.shape}.")
            return counts
        finally:
            if cb_lock is not None:
                cb_lock.release()
            self._lock.release()


class RateLIFCircuitDSL:
    """Zero-spike continuous firing-rate structural lift for large organs (CX, MB) in live Swap-In."""

    @staticmethod
    def _validate_to_csr(mat, expected_shape: Tuple[int, int], label: str) -> sp.csr_matrix:
        n_rows, n_cols = expected_shape
        if sp.issparse(mat):
            if mat.ndim != 2 or mat.shape != expected_shape:
                raise ValueError(f"{label} must have shape {expected_shape}, got {mat.shape}.")
            if isinstance(mat, (sp.csr_matrix, sp.csr_array)):
                ip_c, ix_c, w_f64 = ShiuNetwork._validate_compressed_storage(
                    mat.indptr, mat.indices, mat.data, n_rows, n_cols, label
                )
                rows = np.repeat(np.arange(n_rows, dtype=np.int32), np.diff(ip_c))
                return _coalesce_exact_sparse(rows, ix_c, w_f64, expected_shape, fmt="csr", label=label)
            elif isinstance(mat, (sp.csc_matrix, sp.csc_array)):
                ip_c, ix_c, w_f64 = ShiuNetwork._validate_compressed_storage(
                    mat.indptr, mat.indices, mat.data, n_cols, n_rows, label
                )
                cols = np.repeat(np.arange(n_cols, dtype=np.int32), np.diff(ip_c))
                return _coalesce_exact_sparse(ix_c, cols, w_f64, expected_shape, fmt="csr", label=label)
            elif isinstance(mat, (sp.coo_matrix, sp.coo_array)):
                rr = np.array(mat.row, copy=True)
                cc = np.array(mat.col, copy=True)
                dd = np.array(mat.data, copy=True)
                if rr.ndim != 1 or cc.ndim != 1 or dd.ndim != 1 or not (len(rr) == len(cc) == len(dd)):
                    raise ValueError(f"{label} COO row/col/data must be 1D arrays of equal length.")
                if not (np.issubdtype(rr.dtype, np.integer) and np.issubdtype(cc.dtype, np.integer)):
                    raise ValueError(f"{label} COO row/col must have integer dtypes.")
                if np.issubdtype(dd.dtype, np.bool_) or not (np.issubdtype(dd.dtype, np.integer) or np.issubdtype(dd.dtype, np.floating)):
                    raise ValueError(f"{label} COO data must have a real numeric dtype, got {dd.dtype}.")
                if len(rr) > 0 and (int(rr.min()) < 0 or int(rr.max()) >= n_rows or int(cc.min()) < 0 or int(cc.max()) >= n_cols):
                    raise ValueError(f"{label} COO indices out of bounds for shape {expected_shape}.")
                if dd.dtype.kind == "f":
                    with np.errstate(over="ignore"):
                        dd_exact = np.array(dd, dtype=np.float64, copy=True)
                    if len(dd_exact) > 0 and not np.all(np.isfinite(dd_exact)):
                        raise ValueError(f"{label} COO weights contain non-finite values.")
                else:
                    dd_exact = dd
                return _coalesce_exact_sparse(rr.astype(np.int32), cc.astype(np.int32), dd_exact, expected_shape, fmt="csr", label=label)
            else:
                raise TypeError(f"{label} uses unsupported sparse format {type(mat).__name__}; pass CSR, CSC, COO, or dense.")
        else:
            arr = np.array(mat, copy=True)
            if arr.ndim != 2 or arr.shape != expected_shape:
                raise ValueError(f"{label} must have shape {expected_shape}, got {arr.shape}.")
            if np.issubdtype(arr.dtype, np.bool_) or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
                raise ValueError(f"{label} dense data must have a real numeric dtype, got {arr.dtype}.")
            with np.errstate(over="ignore"):
                arr_f32 = np.array(arr, dtype=np.float32, copy=True)
            if not np.all(np.isfinite(arr_f32)):
                raise ValueError(f"{label} contains non-finite or float32-overflowing values.")
            out = sp.csr_matrix(arr_f32, dtype=np.float32)
            out.eliminate_zeros()
            out.sort_indices()
            return out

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
        del_raw = np.array(deleted_idx, copy=True)
        if del_raw.ndim != 1 or (del_raw.size > 0 and not np.issubdtype(del_raw.dtype, np.integer)):
            raise ValueError(f"deleted_idx must be 1D integer array, got shape={del_raw.shape}, dtype={del_raw.dtype}.")
        if del_raw.size > 0 and (int(del_raw.min()) < 0 or int(del_raw.max()) > 2_147_483_647):
            raise ValueError("deleted_idx entries must lie in [0, 2147483647].")
        out_raw = np.array(out_live_idx, copy=True)
        if out_raw.ndim != 1 or (out_raw.size > 0 and not np.issubdtype(out_raw.dtype, np.integer)):
            raise ValueError(f"out_live_idx must be 1D integer array, got shape={out_raw.shape}, dtype={out_raw.dtype}.")
        if out_raw.size > 0 and (int(out_raw.min()) < 0 or int(out_raw.max()) > 2_147_483_647):
            raise ValueError("out_live_idx entries must lie in [0, 2147483647].")
        self.deleted_idx = np.ascontiguousarray(del_raw, dtype=np.int32)
        self.n = int(len(self.deleted_idx))
        exc_raw = np.asarray(is_exc)
        if exc_raw.shape != (self.n,):
            raise ValueError(f"is_exc must have shape ({self.n},), got {exc_raw.shape}.")
        if np.issubdtype(exc_raw.dtype, np.bool_):
            self.is_exc = exc_raw.copy()
        elif np.issubdtype(exc_raw.dtype, np.integer) and not np.any((exc_raw != 0) & (exc_raw != 1)):
            self.is_exc = exc_raw.astype(bool)
        else:
            raise ValueError(f"is_exc must be boolean or binary {{0, 1}}, got dtype={exc_raw.dtype}.")
        self.out_live_idx = np.ascontiguousarray(out_raw, dtype=np.int32)
        self.W_int = self._validate_to_csr(W_int, (self.n, self.n), "W_int")
        self.W_out = self._validate_to_csr(W_out, (len(self.out_live_idx), self.n), "W_out")
        self.dt = float(dt_ms)
        if not (math.isfinite(self.dt) and self.dt > 0.0):
            raise ValueError(f"dt_ms must be finite and positive, got {dt_ms!r}.")
        for pname, pval in (("theta_e", theta_e), ("theta_i", theta_i), ("gain_e", gain_e), ("gain_i", gain_i)):
            fv = float(pval)
            with np.errstate(over="ignore"):
                ok_f32 = math.isfinite(fv) and bool(np.isfinite(np.float32(fv)))
            if not ok_f32:
                raise ValueError(f"{pname} must be finite float32, got {pval!r}.")
            if pname in ("gain_e", "gain_i") and fv < 0.0:
                raise ValueError(f"{pname} must be non-negative, got {pval!r}.")
        self.alpha_s = float(math.exp(-self.dt / 5.0))
        self.alpha_m = float(math.exp(-self.dt / 20.0))
        self.one_m_alpha_m = float(-math.expm1(-self.dt / 20.0))
        if not (self.alpha_s < 1.0 and self.alpha_m < 1.0 and self.one_m_alpha_m > 0.0):
            raise ValueError(f"RateLIFCircuitDSL dt_ms ({dt_ms}) is too small to resolve membrane/synaptic decay.")
        self.theta = np.where(self.is_exc, float(theta_e), float(theta_i)).astype(np.float32)
        self.gain = np.where(self.is_exc, float(gain_e), float(gain_i)).astype(np.float32)
        self.delay_steps = max(1, int(delay_steps))
        self.out_scale = 1.0
        self._rollout_lock = threading.Lock()
        self.reset()

    def reset(self):
        self.g = np.zeros(self.n, dtype=np.float32)
        self.v = np.zeros(self.n, dtype=np.float32)
        self.delay_q = [np.zeros(self.n, dtype=np.float32) for _ in range(self.delay_steps)]

    def step(self, t: int, bin_in: np.ndarray):
        # Validate input shape, dtype, finiteness, and effective float32 gain BEFORE mutating state or popping delay_q!
        os_f = float(self.out_scale)
        with np.errstate(over="ignore"):
            os_f32 = np.float32(os_f)
            eff_gain = self.gain * os_f32
        if not (math.isfinite(os_f) and os_f >= 0.0 and bool(np.isfinite(os_f32)) and (self.n == 0 or bool(np.all(np.isfinite(eff_gain))))):
            raise ValueError(f"RateLIFCircuitDSL.out_scale ({self.out_scale!r}) is invalid or overflows float32 effective gain.")
        dI = _validate_real_f32_copy(bin_in, "bin_in")
        if dI.shape != (self.n,):
            raise ValueError(f"bin_in must have shape ({self.n},), got {dI.shape}.")
        if self.n > 0 and not np.all(np.isfinite(dI)):
            raise ValueError("bin_in contains non-finite values.")
        emit_int = self.delay_q[0]
        if np.any(emit_int != 0.0):
            with np.errstate(over="ignore", invalid="ignore"):
                dI = dI + self.W_int.dot(emit_int) * np.float32(self.dt)
        with np.errstate(over="ignore", invalid="ignore"):
            g_next = (self.g.astype(np.float64) * self.alpha_s + dI.astype(np.float64)).astype(np.float32)
            v_next = (self.v.astype(np.float64) * self.alpha_m + self.one_m_alpha_m * g_next.astype(np.float64)).astype(np.float32)
            rate = np.clip(eff_gain * np.maximum(np.float32(0.0), v_next - self.theta), np.float32(0.0), np.float32(0.35)).astype(np.float32)
        if self.n > 0 and not (np.all(np.isfinite(g_next)) and np.all(np.isfinite(v_next)) and np.all(np.isfinite(rate))):
            raise ValueError("RateLIFCircuitDSL state or firing rate became non-finite during step().")
        # Compute and validate outgoing injection BEFORE committing state or mutating delay_q!
        emit_out = self.delay_q[1] if len(self.delay_q) > 1 else rate
        if np.any(emit_out != 0.0):
            with np.errstate(over="ignore", invalid="ignore"):
                inj = (self.W_out.dot(emit_out) * np.float32(self.dt)).astype(np.float32)
            if len(inj) > 0 and not np.all(np.isfinite(inj)):
                raise ValueError("RateLIFCircuitDSL outgoing injection overflowed float32.")
            nz = np.abs(inj) > 1e-6
            out_pair = (self.out_live_idx[nz], inj[nz]) if np.any(nz) else (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
        else:
            out_pair = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
        self.delay_q.pop(0)
        self.g = g_next
        self.v = v_next
        self.delay_q.append(rate)
        return out_pair
