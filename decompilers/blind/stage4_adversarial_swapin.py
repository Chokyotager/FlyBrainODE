#!/usr/bin/env python3
"""STAGE 4: Adversarial Active-Probing & Multi-Mode Live 139,255-Neuron Spiking Swap-In.

Strictly blind (ZERO biological labels, ZERO hand-coded circuit templates!).
Principled physical upgrades (100% label-free, zero test leakage):
  1. Direct Live-Spiking Calibration: probes excised bottlenecks directly inside `shiu_sim.so`
     on calibration seeds `42..53` (step transient: `42..43`; adversarial steady-state: `70..81`;
     strictly disjoint from test seeds `101, 202, 303`), eliminating mean-field ODE vs. spiking bias.
  2. Unsupervised Rank-K (K=1 or 2) NMF Bottleneck Decomposition: fits BOTH Rank-1 and Rank-2
     under the identical NMF objective on training rows. Rank-2 is attempted when `n_excised >= 20`,
     `>= 6` active training rows (`mean > 1 Hz`), and `val_err_rank1 > 1e-6`, and is selected when
     validation MSE drops by > 20% AND both training mode peaks exceed 5 Hz.
  3. Deployed-Matched Delay-Cascade Filter `(delay_ms, tau_rise, tau_fall)` per mode: replays
     the fitted GP over the live filtered probe trace at 0.5 ms resolution, explicitly searches
     integer 0.5 ms delay ticks, and scores 2 ms bin averages against per-seed NNLS-projected
     calibration transients. Outgoing synaptic weights are collapsed into one instantaneous
     per-mode injection map (rather than per-edge 2–6 tick outgoing queues), so reported scores
     measure this single-delay instantaneous-output approximation.
  4. Adversarial Active-Probing Refinement (Round 2): scans 6 dynamic waveforms on `seed=777`,
     selects the 2 worst failure regimes, runs steady-state active probing (`seeds=70..81`) with a
     regime-stratified 4+4 train / 2+2 val split, re-evolves GP expressions, calibrates a scalar
     target-rate gain (applied before the 420 Hz cap) on `seed=777`, and applies a strict-improvement
     acceptance gate on an independent validation seed (`seed=778`).
  5. Untouched Final Evaluation: evaluates Intact vs. Lesion vs. Round-1 Swap-In vs. Selected
     Swap-In ONCE on 4 held-out amplitude/seed dynamic waveforms (seeds `101, 202, 303`) AND
     simultaneous 4-circuit Live Spiking Swap-In, reporting seed-averaged trace RMSE recovery,
     pooled paired-seed RMSE recovery, and individual per-seed RMSEs!

Outputs: `results/blind/stage4_adversarial_swapin_results.json`
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decompilers.blind.oracle import BlindConnectomeOracle
from decompilers.blind.stage3_symbolic_gp import eval_safe_expr, run_symbolic_gp

RESULTS_DIR = REPO_ROOT / "results" / "blind"


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=path.suffix, dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _nmf_k(V: np.ndarray, rank: int, n_iter: int = 120, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy multiplicative-updates Rank-K NMF: V [N, M] ~ W [N, K] @ H [K, M]."""
    rng = np.random.default_rng(seed)
    V64 = np.maximum(V.astype(np.float64), 0.0)
    m, n = V64.shape
    W = rng.uniform(0.05, 1.0, size=(m, rank))
    H = rng.uniform(0.05, 1.0, size=(rank, n))
    eps = 1e-9
    for _ in range(n_iter):
        H *= (W.T @ V64) / (W.T @ W @ H + eps)
        W *= (V64 @ H.T) / (W @ (H @ H.T) + eps)
    # Normalise each spatial basis H[k] to have mean = 1.0 so W[:, k] is in exact Hz units!
    for k in range(rank):
        hm = float(H[k].mean())
        if hm > 1e-9:
            H[k] /= hm
            W[:, k] *= hm
    return W, H


def _build_waveform(T_ms: int, kind: str, amp0: float, amp1: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.arange(T_ms, dtype=np.float32)
    u0 = np.zeros(T_ms, dtype=np.float32)
    u1 = np.zeros(T_ms, dtype=np.float32)
    if kind == "step":
        u0[(t >= 20) & (t < 180)] = amp0
        u1[(t >= 20) & (t < 180)] = amp1
    elif kind == "veto_interrupt":
        u0[(t >= 15) & (t < 190)] = amp0
        u1[(t >= 85) & (t < 155)] = amp1
    elif kind == "ramp":
        m = (t >= 20) & (t < 180)
        u0[m] = amp0 * (t[m] - 20.0) / 160.0
        u1[(t >= 100) & (t < 180)] = amp1
    elif kind == "double_pulse":
        u0[((t >= 20) & (t < 80)) | ((t >= 120) & (t < 180))] = amp0
        u1[(t >= 120) & (t < 180)] = amp1
    elif kind == "sine_wave":
        m = t >= 15
        u0[m] = amp0 * (0.55 + 0.45 * np.sin(2.0 * np.pi * (t[m] - 15.0) / 90.0))
        u1[m] = amp1 * (0.5 + 0.5 * np.cos(2.0 * np.pi * (t[m] - 15.0) / 120.0))
    return u0, u1


def _project_nonneg(R: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Exact closed-form nonnegative least-squares projection Z >= 0 minimizing ||R - Z @ H||_F^2
    for K=1 or K=2 nonnegative spatial basis rows H [K, N]."""
    R64 = np.asarray(R, dtype=np.float64)
    H64 = np.asarray(H, dtype=np.float64)
    K = H64.shape[0]
    if K == 1:
        v = H64[0]
        denom = float(np.dot(v, v))
        if denom <= 1e-12:
            return np.zeros((R64.shape[0], 1), dtype=np.float64)
        return np.maximum(0.0, (R64 @ v) / denom)[:, None]
    if K == 2:
        h0, h1 = H64[0], H64[1]
        g00 = float(np.dot(h0, h0))
        g11 = float(np.dot(h1, h1))
        b0 = R64 @ h0
        b1 = R64 @ h1
        # Boundary candidates: (a0, 0) and (0, a1)
        a0 = np.maximum(0.0, b0 / max(g00, 1e-12))
        a1 = np.maximum(0.0, b1 / max(g11, 1e-12))
        # Rank-revealing SVD least-squares interior candidate; always compare actual Frobenius residuals
        # in the original firing-rate space so nearly collinear modes can never pick a worse candidate!
        Z_int, _, rank_h, _ = np.linalg.lstsq(H64.T, R64.T, rcond=None)
        Z_int = Z_int.T  # [N, 2]
        Z_b0 = np.column_stack([a0, np.zeros_like(a0)])
        Z_b1 = np.column_stack([np.zeros_like(a1), a1])
        err_b0 = np.sum((R64 - Z_b0 @ H64) ** 2, axis=1)
        err_b1 = np.sum((R64 - Z_b1 @ H64) ** 2, axis=1)
        choose_b0 = err_b0 <= err_b1
        Z = np.where(choose_b0[:, None], Z_b0, Z_b1)
        best_err = np.minimum(err_b0, err_b1)
        if rank_h == 2:
            interior_ok = (Z_int[:, 0] >= 0.0) & (Z_int[:, 1] >= 0.0) & np.all(np.isfinite(Z_int), axis=1)
            if np.any(interior_ok):
                err_int = np.sum((R64[interior_ok] - Z_int[interior_ok] @ H64) ** 2, axis=1)
                idx_ok = np.flatnonzero(interior_ok)
                better = err_int < best_err[idx_ok]
                if np.any(better):
                    Z[idx_ok[better]] = Z_int[idx_ok[better]]
        return Z
    raise ValueError(f"_project_nonneg supports K=1 or K=2, got K={K}.")


def _safe_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if len(a) < 2 or len(b) < 2:
        return None
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    if float(np.std(a)) <= 1e-6 or float(np.std(b)) <= 1e-6:
        return None
    r = float(np.corrcoef(a, b)[0, 1])
    return r if math.isfinite(r) else None


def _assemble_poi(in0: np.ndarray, in1: np.ndarray, u0_1ms: np.ndarray, u1_1ms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T_ms = len(u0_1ms)
    if len(in1) == 0:
        poi_idx = np.unique(in0).astype(np.int32)
        poi_hz = np.broadcast_to(u0_1ms[:, None], (T_ms, len(poi_idx))).copy()
        return poi_idx, poi_hz
    poi_idx = np.unique(np.concatenate([in0, in1])).astype(np.int32)
    idx_map = {int(n): i for i, n in enumerate(poi_idx)}
    poi_hz = np.zeros((T_ms, len(poi_idx)), dtype=np.float32)
    if len(in0) > 0:
        loc0 = np.array([idx_map[int(n)] for n in in0], dtype=np.int32)
        poi_hz[:, loc0] = np.maximum(poi_hz[:, loc0], u0_1ms[:, None])
    if len(in1) > 0:
        loc1 = np.array([idx_map[int(n)] for n in in1], dtype=np.int32)
        poi_hz[:, loc1] = np.maximum(poi_hz[:, loc1], u1_1ms[:, None])
    return poi_idx, poi_hz


def _make_cascade_step_fn(py_expr: str, delay_ms: float, tau_rise: float, tau_fall: float, has_u1: bool, gain: float = 1.0):
    """Delayed asymmetric-tau 1st-order cascade running live at 0.5 ms resolution (with `.reset()`)."""
    state = [0.0]
    n_dly = max(1, int(round(delay_ms / 0.5)))
    buf = collections.deque([0.0] * n_dly, maxlen=n_dly)

    def reset() -> None:
        state[0] = 0.0
        buf.clear()
        buf.extend([0.0] * n_dly)

    def step(u_filt: np.ndarray, dt_ms: float) -> float:
        u0 = float(u_filt[0]) / 100.0
        if has_u1 and len(u_filt) > 1:
            u1 = float(u_filt[1]) / 100.0
            raw = eval_safe_expr(py_expr, {"u0": u0, "u1": u1})
        else:
            raw = eval_safe_expr(py_expr, {"u0": u0})
        tgt = max(0.0, min(420.0, raw * 100.0 * gain))
        delayed_tgt = buf[0]
        buf.append(tgt)
        tau = tau_rise if delayed_tgt >= state[0] else tau_fall
        alpha = math.exp(-dt_ms / max(tau, 2.0))
        state[0] = alpha * state[0] + (1.0 - alpha) * delayed_tgt
        return state[0]

    step.reset = reset
    return step


def _validate_json_indices(
    oracle: BlindConnectomeOracle,
    raw_vals,
    name: str,
    unique: bool = True,
    non_empty: bool = True,
) -> np.ndarray:
    if not isinstance(raw_vals, list):
        raise ValueError(f"{name} must be a JSON list of integers, got {type(raw_vals).__name__}.")
    if non_empty and len(raw_vals) == 0:
        raise ValueError(f"{name} must be non-empty.")
    seen = set()
    for idx_pos, v in enumerate(raw_vals):
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{name}[{idx_pos}] must be an exact integer, got {type(v).__name__} ({v!r}).")
        if unique:
            if v in seen:
                raise ValueError(f"{name} contains duplicate node ID {v} at index {idx_pos}.")
            seen.add(v)
    return oracle._validate_indices(np.array(raw_vals, dtype=np.int64), name)


def _fit_delay_cascade(
    trace_2ms: np.ndarray,
    u_traces_half: List[np.ndarray],
    py_expr: str,
    has_u1: bool,
) -> Tuple[float, float, float, bool]:
    """Fit deployed 0.5 ms delay-cascade `(delay_ms, tau_rise, tau_fall)` by replaying the exact
    per-tick, per-seed deployed probe histories (`u_filt` sampled before tick `t`'s spikes, observing
    all live probe groups), binning each seed's prediction to 2 ms, averaging across seeds, and
    scoring the exact rounded parameters that will be stored and deployed.
    Returns `(delay_ms, tau_rise_ms, tau_fall_ms, timing_fallback)`."""
    T_bins = len(trace_2ms)
    ss = float(trace_2ms[30:55].mean()) if T_bins >= 55 else float(trace_2ms.mean())
    if ss < 1e-3 or not u_traces_half:
        return 2.0, 10.0, 10.0, True

    T_half = T_bins * 4
    n_seeds = len(u_traces_half)
    tgt_half = np.zeros((n_seeds, T_half), dtype=np.float64)
    for si, ut in enumerate(u_traces_half):
        for t in range(T_half):
            u0 = float(ut[t, 0]) / 100.0
            if has_u1 and ut.shape[1] > 1:
                env = {"u0": u0, "u1": float(ut[t, 1]) / 100.0}
            else:
                env = {"u0": u0}
            tgt_half[si, t] = max(0.0, min(420.0, eval_safe_expr(py_expr, env) * 100.0))

    # Normalise both curves to unit scale so delay/tau fit is independent of steady-state gain calibration
    t_ss = float(tgt_half[:, 120:220].mean()) if T_half >= 220 else float(tgt_half.mean())
    if t_ss < 1e-3:
        return 2.0, 10.0, 10.0, True
    tgt_n = tgt_half / t_ss
    yn = trace_2ms / ss

    def _sim_for_dly(n_dly: int, tr: float, tf: float) -> float:
        if tr < 2.0 or tr > 80.0 or tf < 2.0 or tf > 80.0:
            return 1e6
        ar = math.exp(-0.5 / tr)
        af = math.exp(-0.5 / tf)
        pred_avg = np.zeros(T_bins, dtype=np.float64)
        for si in range(n_seeds):
            trow = tgt_n[si]
            s = 0.0
            for b in range(T_bins):
                bsum = 0.0
                base = b * 4
                for k in range(4):
                    ti = base + k
                    dtgt = trow[ti - n_dly] if ti >= n_dly else 0.0
                    a = ar if dtgt >= s else af
                    s = a * s + (1.0 - a) * dtgt
                    bsum += s
                pred_avg[b] += bsum * 0.25
        pred_avg /= float(n_seeds)
        diff = pred_avg - yn
        return float(np.mean(diff * diff))

    # Explicit search over integer 0.5 ms delay ticks (0.5..14.0 ms) + coarse tau grid
    best_dly, best_tr, best_tf, best_e = 4, 10.0, 10.0, float("inf")
    for n_dly in range(1, 29, 2):
        for t0 in (4.0, 12.0, 30.0):
            e = _sim_for_dly(n_dly, t0, t0)
            if e < best_e:
                best_e, best_dly, best_tr, best_tf = e, n_dly, t0, t0
    # Refine around winning integer delay ticks (+/- 1 tick) and score the exact rounded parameters to deploy
    cand_dlys = sorted(set(max(1, min(30, best_dly + dd)) for dd in (-1, 0, 1)))
    final_dly, final_tr, final_tf = best_dly, round(max(2.0, best_tr), 1), round(max(2.0, best_tf), 1)
    final_e = _sim_for_dly(final_dly, final_tr, final_tf)
    for nd in cand_dlys:
        res = minimize(lambda p: _sim_for_dly(nd, float(p[0]), float(p[1])), (best_tr, best_tf), method="Nelder-Mead", options={"maxiter": 60})
        tr_r = round(min(80.0, max(2.0, float(res.x[0]))), 1)
        tf_r = round(min(80.0, max(2.0, float(res.x[1]))), 1)
        e_r = _sim_for_dly(nd, tr_r, tf_r)
        if e_r < final_e:
            final_e, final_dly, final_tr, final_tf = e_r, nd, tr_r, tf_r
    return round(float(final_dly * 0.5), 1), final_tr, final_tf, False


def _compute_outgoing_synaptic_map(
    oracle: BlindConnectomeOracle,
    excised: np.ndarray,
    spatial_vec: np.ndarray,
    exclude_nodes: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute instantaneous summed outgoing synaptic weight vector
    `w_out[j] = sum_{i in excised} W[i, j] * v_i` (collapsing per-edge outgoing delays into
    each mode's cascade delay)."""
    if len(excised) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    sub_rows = oracle.W_out[excised, :]
    weighted = np.asarray(spatial_vec @ sub_rows).ravel().astype(np.float32)
    weighted[excised] = 0.0
    if exclude_nodes is not None and len(exclude_nodes) > 0:
        weighted[exclude_nodes] = 0.0
    nz = np.flatnonzero(np.abs(weighted) > 1e-4).astype(np.int32)
    return nz, weighted[nz]


def _probe_bottleneck_spiking(
    oracle: BlindConnectomeOracle,
    in0: np.ndarray,
    in1: np.ndarray,
    excised: np.ndarray,
    pts: List[Tuple[float, float]],
    cal_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Probe live input firing rates (r_in0, r_in1) -> per-neuron excised firing matrix R_exc [P, n_exc]
    DIRECTLY inside the live 139,255-neuron spiking simulator (`shiu_sim.so`, calibration seed=42)!
    """
    n0, n1, ne = len(in0), len(in1), len(excised)
    rec = np.concatenate([in0, in1, excised])
    X = np.zeros((len(pts), 2 if n1 > 0 else 1), dtype=np.float64)
    R_exc = np.zeros((len(pts), ne), dtype=np.float64)
    T_p = 140
    for idx, (u0, u1) in enumerate(pts):
        u0_env = np.zeros(T_p, dtype=np.float32)
        u1_env = np.zeros(T_p, dtype=np.float32)
        u0_env[15:] = u0
        u1_env[15:] = u1
        poi_idx, poi_hz = _assemble_poi(in0, in1, u0_env, u1_env)
        tr = oracle.run_spiking(T_p, 20, poi_idx, poi_hz, rec, seed=cal_seed + idx)
        r_ss = tr[-3:].mean(axis=0)  # t = 80..140 ms steady state
        r_in0 = float(r_ss[:n0].mean())
        if n1 > 0:
            r_in1 = float(r_ss[n0 : n0 + n1].mean())
            X[idx] = [r_in0 / 100.0, r_in1 / 100.0]
        else:
            X[idx] = [r_in0 / 100.0]
        R_exc[idx] = r_ss[n0 + n1 :]
    return X, R_exc


def _fit_modes_and_gp(
    oracle: BlindConnectomeOracle,
    in0: np.ndarray,
    in1: np.ndarray,
    excised: np.ndarray,
    X_all: np.ndarray,
    R_all: np.ndarray,
    tr_slice: slice,
    val_slice: slice,
    var_names: List[str],
    seed_base: int,
    step_tr_exc_seeds: List[np.ndarray],
    step_u_traces_half: List[np.ndarray],
    step_tr_exc_in1_seeds: Optional[List[np.ndarray]] = None,
    step_u_traces_in1_half: Optional[List[np.ndarray]] = None,
) -> Tuple[List[dict], dict]:
    """Automatically decompose excised bottleneck into K=1 or K=2 NMF spatial-temporal modes
    (fitting BOTH K=1 and K=2 under the identical training NMF objective) and synthesize an
    independent Open-Ended GP symbolic equation + deployed-matched delay-cascade filter for each mode!
    """
    R_tr = R_all[tr_slice]
    R_val = R_all[val_slice]
    n_active_tr = int(np.sum(R_tr.mean(axis=1) > 1.0))
    # Equal-footing Rank-1 NMF vs Rank-2 NMF strictly on training rows `R_tr`
    _, H1 = _nmf_k(R_tr, rank=1, n_iter=120, seed=seed_base)
    v1 = H1[0]
    z1_tr = _project_nonneg(R_tr, H1)[:, 0]
    z1_val = _project_nonneg(R_val, H1)[:, 0]
    val_err1 = float(np.mean((R_val - np.outer(z1_val, v1)) ** 2))

    eligible_r2 = bool(R_tr.shape[1] >= 20 and n_active_tr >= 6 and val_err1 > 1e-6)
    val_err2: Optional[float] = None
    use_rank2 = False
    selection_reason = "rank2_ineligible"
    if eligible_r2:
        _, H2 = _nmf_k(R_tr, rank=2, n_iter=120, seed=seed_base)
        Z2_tr = _project_nonneg(R_tr, H2)
        Z2_val = _project_nonneg(R_val, H2)
        val_err2 = float(np.mean((R_val - Z2_val @ H2) ** 2))
        if val_err2 < 0.80 * val_err1:
            if float(Z2_tr[:, 0].max()) > 5.0 and float(Z2_tr[:, 1].max()) > 5.0:
                use_rank2 = True
                selection_reason = "rank2_selected_val_mse_drop_gt_20pct"
            else:
                selection_reason = "rank1_kept_rank2_mode_peak_le_5hz"
        else:
            selection_reason = "rank1_kept_val_mse_drop_le_20pct"

    rank_info = {
        "eligible_for_rank2": eligible_r2,
        "n_excised": int(R_tr.shape[1]),
        "n_active_train_rows": n_active_tr,
        "val_err_rank1": round(val_err1, 4),
        "val_err_rank2": round(val_err2, 4) if val_err2 is not None else None,
        "selected_rank": 2 if use_rank2 else 1,
        "selection_reason": selection_reason,
    }

    if use_rank2:
        mode_Z_tr = [Z2_tr[:, 0], Z2_tr[:, 1]]
        mode_Z_val = [Z2_val[:, 0], Z2_val[:, 1]]
        mode_V = [H2[0], H2[1]]
    else:
        mode_Z_tr = [z1_tr]
        mode_Z_val = [z1_val]
        mode_V = [v1]

    # Project EACH calibration seed separately onto frozen training bases before averaging mode targets
    H_mat = np.vstack(mode_V)  # [K, n_exc]
    mode_step_traces = np.mean([_project_nonneg(tr_s, H_mat).T for tr_s in step_tr_exc_seeds], axis=0)
    mode_step_traces_in1 = (
        np.mean([_project_nonneg(tr_s, H_mat).T for tr_s in step_tr_exc_in1_seeds], axis=0)
        if step_tr_exc_in1_seeds
        else None
    )

    has_u1 = len(in1) > 0
    modes = []
    for k in range(len(mode_V)):
        yk_tr = mode_Z_tr[k] / 100.0
        yk_val = mode_Z_val[k] / 100.0
        gp = run_symbolic_gp(
            X_all[tr_slice], yk_tr, X_all[val_slice], yk_val, X_all[val_slice], yk_val,
            var_names, pop_size=64, n_gen=22, max_nodes=12, seed=seed_base + 17 * k, polish_top_k=10,
        )
        dly, tr_ms, tf_ms, fb = _fit_delay_cascade(np.maximum(mode_step_traces[k], 0.0), step_u_traces_half, gp["python_expr"], has_u1)
        if fb and mode_step_traces_in1 is not None and step_u_traces_in1_half:
            dly, tr_ms, tf_ms, fb = _fit_delay_cascade(np.maximum(mode_step_traces_in1[k], 0.0), step_u_traces_in1_half, gp["python_expr"], has_u1)
        inj_idx, inj_w = _compute_outgoing_synaptic_map(oracle, excised, mode_V[k])
        modes.append({
            "mode_idx": k,
            "py_expr": gp["python_expr"],
            "sympy_expr": gp["sympy_expr"],
            "delay_ms": dly,
            "tau_rise_ms": tr_ms,
            "tau_fall_ms": tf_ms,
            "timing_fallback": fb,
            "spatial_vec": mode_V[k],
            "inj_idx": inj_idx,
            "inj_w": inj_w,
            "gain": 1.0,
        })
    return modes, rank_info


_ANON_MOD_ID_RE = re.compile(r"^MOD_\d+$")


def _require_exact_int(val, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an exact JSON integer, got {type(val).__name__} ({val!r}).")
    return val


def _validate_anon_mod_id(val, name: str) -> str:
    if not isinstance(val, str) or not _ANON_MOD_ID_RE.match(val):
        raise ValueError(f"{name} must match anonymous format 'MOD_<digits>', got {val!r}.")
    return val


def _fmt_opt(val: Optional[float], spec: str, suffix: str = "") -> str:
    return "N/A" if val is None else f"{format(val, spec)}{suffix}"


def _eval_spiking_modes(
    oracle: BlindConnectomeOracle,
    in0: np.ndarray,
    in1: np.ndarray,
    out_nodes: np.ndarray,
    excised: np.ndarray,
    modes: List[dict],
    waveforms: List[Tuple[str, float, float]],
    seeds: Tuple[int, ...] = (101, 202, 303),
    T_ms: int = 200,
    dt_bin: int = 10,
    gain_override: Optional[float] = None,
    control_cache: Optional[dict] = None,
) -> dict:
    has_u1 = len(in1) > 0
    probe_groups = [in0, in1] if has_u1 else [in0]
    T_steps = int(round(T_ms / oracle.dt_sim))
    bin_steps = int(round(dt_bin / oracle.dt_sim))
    n_bins = (T_steps + bin_steps - 1) // bin_steps
    intact_traces, lesion_traces, swap_traces = [], [], []
    per_wave_rmse = []
    per_wave_r = []
    seed_les_sq = []
    seed_swp_sq = []
    per_seed_les_sq = {sd: [] for sd in seeds}
    per_seed_swp_sq = {sd: [] for sd in seeds}

    for wi, (kind, amp0, amp1) in enumerate(waveforms):
        u0_1ms, u1_1ms = _build_waveform(T_ms, kind, amp0, amp1)
        poi_idx, poi_hz = _assemble_poi(in0, in1, u0_1ms, u1_1ms)
        acc_int = np.zeros(n_bins, dtype=np.float64)
        acc_les = np.zeros(n_bins, dtype=np.float64)
        acc_swp = np.zeros(n_bins, dtype=np.float64)

        for sd in seeds:
            # Matched sensory Poisson tape & `deleted` mask across intact, lesion, and swap-in arms
            ckey = (wi, kind, amp0, amp1, sd)
            if control_cache is not None and ckey in control_cache:
                ti_s, tl_s = control_cache[ckey]
            else:
                ti_s = oracle.run_spiking(T_ms, dt_bin, poi_idx, poi_hz, out_nodes, seed=sd, matched_swap_rng=True).mean(axis=1)
                tl_s = oracle.run_spiking(T_ms, dt_bin, poi_idx, poi_hz, out_nodes, seed=sd, silenced_idx=excised, matched_swap_rng=True).mean(axis=1)
                if control_cache is not None:
                    control_cache[ckey] = (ti_s, tl_s)
            ckts = []
            for m in modes:
                g_use = m["gain"] if gain_override is None else gain_override
                ckts.append({
                    "excised_idx": excised,
                    "probe_in_groups": probe_groups,
                    "inject_out_idx": m["inj_idx"],
                    "inject_out_w": m["inj_w"],
                    "swap_step_fn": _make_cascade_step_fn(m["py_expr"], m["delay_ms"], m["tau_rise_ms"], m["tau_fall_ms"], has_u1, gain=g_use),
                })
            ts_s = oracle.run_spiking_multi_swapin(T_ms, dt_bin, poi_idx, poi_hz, ckts, out_nodes, seed=sd).mean(axis=1)
            acc_int += ti_s
            acc_les += tl_s
            acc_swp += ts_s
            sq_l = float(np.mean((ti_s - tl_s) ** 2))
            sq_s = float(np.mean((ti_s - ts_s) ** 2))
            seed_les_sq.append(sq_l)
            seed_swp_sq.append(sq_s)
            per_seed_les_sq[sd].append(sq_l)
            per_seed_swp_sq[sd].append(sq_s)

        acc_int /= len(seeds)
        acc_les /= len(seeds)
        acc_swp /= len(seeds)
        intact_traces.append(acc_int)
        lesion_traces.append(acc_les)
        swap_traces.append(acc_swp)
        per_wave_rmse.append(float(np.sqrt(np.mean((acc_int - acc_swp) ** 2))))
        r_w = _safe_corr(acc_int, acc_swp)
        if r_w is not None:
            per_wave_r.append(r_w)

    ci = np.concatenate(intact_traces)
    cl = np.concatenate(lesion_traces)
    cs = np.concatenate(swap_traces)
    les_rmse = float(np.sqrt(np.mean((ci - cl) ** 2)))
    swp_rmse = float(np.sqrt(np.mean((ci - cs) ** 2)))
    paired_les_rmse = float(np.sqrt(np.mean(seed_les_sq)))
    paired_swp_rmse = float(np.sqrt(np.mean(seed_swp_sq)))
    int_mean, les_mean, swp_mean = float(ci.mean()), float(cl.mean()), float(cs.mean())
    les_drop_pct = ((int_mean - les_mean) / int_mean * 100.0) if int_mean > 1e-6 else None
    rmse_recovery_pct = ((1.0 - swp_rmse / les_rmse) * 100.0) if les_rmse > 1e-6 else None
    paired_rmse_recovery_pct = ((1.0 - paired_swp_rmse / paired_les_rmse) * 100.0) if paired_les_rmse > 1e-6 else None
    rate_recovery_pct = ((1.0 - abs(int_mean - swp_mean) / abs(int_mean - les_mean)) * 100.0) if abs(int_mean - les_mean) > 1e-6 else None
    temp_r_les = _safe_corr(ci, cl)
    temp_r_swp = _safe_corr(ci, cs)
    within_wave_r = float(np.mean(per_wave_r)) if per_wave_r else None

    return {
        "intact_mean_hz": round(int_mean, 2),
        "lesion_mean_hz": round(les_mean, 2),
        "swap_mean_hz": round(swp_mean, 2),
        "lesion_drop_pct": round(les_drop_pct, 1) if les_drop_pct is not None else None,
        "lesion_rmse_hz": round(les_rmse, 2),
        "swap_rmse_hz": round(swp_rmse, 2),
        "swap_rmse_hz_exact": swp_rmse,
        "paired_seed_lesion_rmse_hz": round(paired_les_rmse, 2),
        "paired_seed_swap_rmse_hz": round(paired_swp_rmse, 2),
        "paired_seed_rmse_recovery_pct": round(paired_rmse_recovery_pct, 1) if paired_rmse_recovery_pct is not None else None,
        "paired_seed_rmse_recovery_pct_exact": paired_rmse_recovery_pct,
        "per_seed_lesion_rmse_hz": {str(sd): round(float(np.sqrt(np.mean(per_seed_les_sq[sd]))), 2) for sd in seeds},
        "per_seed_swap_rmse_hz": {str(sd): round(float(np.sqrt(np.mean(per_seed_swp_sq[sd]))), 2) for sd in seeds},
        "rmse_recovery_pct": round(rmse_recovery_pct, 1) if rmse_recovery_pct is not None else None,
        "rmse_recovery_pct_exact": rmse_recovery_pct,
        "rate_recovery_pct": round(rate_recovery_pct, 1) if rate_recovery_pct is not None else None,
        "lesion_temporal_r": round(temp_r_les, 4) if temp_r_les is not None else None,
        "swap_temporal_r": round(temp_r_swp, 4) if temp_r_swp is not None else None,
        "swap_temporal_r_exact": temp_r_swp,
        "mean_within_waveform_temporal_r": round(within_wave_r, 4) if within_wave_r is not None else None,
        "mean_within_waveform_temporal_r_exact": within_wave_r,
        "per_waveform_rmse": [round(x, 2) for x in per_wave_rmse],
        "per_waveform_rmse_exact": per_wave_rmse,
    }


def main():
    t0 = time.time()
    print("=" * 96)
    print("  STAGE 4: Multi-Mode Live-Spiking Calibration, Adversarial Probing & Swap-In (ZERO Labels)")
    print("=" * 96, flush=True)

    s1_bytes = (RESULTS_DIR / "stage1_blind_circuits.json").read_bytes()
    s3_bytes = (RESULTS_DIR / "stage3_symbolic_gp_results.json").read_bytes()
    s1_sha256 = hashlib.sha256(s1_bytes).hexdigest()
    s3_sha256 = hashlib.sha256(s3_bytes).hexdigest()
    s1 = json.loads(s1_bytes.decode("utf-8"))
    s3 = json.loads(s3_bytes.decode("utf-8"))
    oracle = BlindConnectomeOracle()
    graph_sha256 = oracle.graph_sha256

    s1_n_nodes = _require_exact_int(s1.get("n_nodes"), "stage1.n_nodes")
    s1_n_edges = _require_exact_int(s1.get("n_edges"), "stage1.n_edges")
    if s1_n_nodes != oracle.n or s1_n_edges != oracle.nnz:
        raise ValueError(
            f"Stage 1 graph dimensions (n_nodes={s1_n_nodes}, n_edges={s1_n_edges}) "
            f"do not match active blind graph (n={oracle.n}, nnz={oracle.nnz})."
        )
    upstream_prov: Dict[str, str] = {}
    for label_u, obj_u in (("stage1_blind_circuits", s1), ("stage3_symbolic_gp_results", s3)):
        if "blind_graph_sha256" in obj_u:
            gh = obj_u["blind_graph_sha256"]
            if not isinstance(gh, str) or gh != graph_sha256:
                raise ValueError(f"{label_u} blind_graph_sha256 is malformed or does not match active blind graph.")
            upstream_prov[label_u] = "verified_graph_sha256"
        else:
            upstream_prov[label_u] = "legacy_unhashed_dimensions_checked_only"
    if "upstream_artifact_sha256" in s3:
        up3 = s3["upstream_artifact_sha256"]
        if not isinstance(up3, dict):
            raise ValueError("Stage 3 upstream_artifact_sha256 must be a dict when present.")
        if "stage1_blind_circuits" in up3:
            s3_s1_hash = up3["stage1_blind_circuits"]
            if not isinstance(s3_s1_hash, str) or s3_s1_hash != s1_sha256:
                raise ValueError("Stage 3 upstream stage1_blind_circuits SHA-256 is malformed or does not match Stage 1 file.")

    mod_ids_all = [_validate_anon_mod_id(m["id"], "stage1.sensorimotor_modules[].id") for m in s1["sensorimotor_modules"]]
    if len(set(mod_ids_all)) != len(mod_ids_all):
        raise ValueError("stage1_blind_circuits.json contains duplicate sensorimotor module IDs.")
    mod_map = {m["id"]: m for m in s1["sensorimotor_modules"]}
    seen_s3_cids = set()
    for m3 in s3["module_transfer_laws"]:
        cid = _validate_anon_mod_id(m3["circuit_id"], "stage3.circuit_id")
        if cid in seen_s3_cids:
            raise ValueError(f"Stage 3 module_transfer_laws contains duplicate circuit_id {cid!r}.")
        seen_s3_cids.add(cid)
        if cid not in mod_map:
            raise ValueError(f"Stage 3 circuit_id {cid!r} not found in Stage 1 modules.")
        if m3["modulator_id"] is not None:
            mid_mod = _validate_anon_mod_id(m3["modulator_id"], "stage3.modulator_id")
            if mid_mod not in mod_map:
                raise ValueError(f"Stage 3 modulator_id {mid_mod!r} not found in Stage 1 modules.")
        m1 = mod_map[cid]
        if _require_exact_int(m3["n_interior"], f"stage3[{cid}].n_interior") != len(m1["interior_bottleneck"]):
            raise ValueError(
                f"Stage 3/Stage 1 mismatch for {cid}: n_interior={m3['n_interior']} != {len(m1['interior_bottleneck'])}."
            )
        ld1 = float(m1["lesion_drop_pct"])
        ld3 = float(m3["lesion_drop_pct"])
        if not (math.isfinite(ld1) and math.isfinite(ld3)):
            raise ValueError(f"Non-finite lesion_drop_pct for {cid}: stage1={ld1!r}, stage3={ld3!r}.")
        if abs(ld3 - ld1) > 1e-6:
            raise ValueError(
                f"Stage 3/Stage 1 mismatch for {cid}: lesion_drop_pct={ld3} != {ld1}."
            )
    if len(seen_s3_cids) < 4:
        raise ValueError(f"Stage 4 requires at least 4 distinct Stage 3 candidate circuits, found {len(seen_s3_cids)}.")
    s3_mods = sorted(s3["module_transfer_laws"], key=lambda x: -float(mod_map[x["circuit_id"]]["lesion_drop_pct"]))[:4]

    # Round-1 sparse live-spiking calibration grid (12 points -> 8 train / 4 val, cal_seed=42)
    init_pts = [
        (0.0, 0.0), (50.0, 0.0), (120.0, 0.0), (200.0, 0.0),
        (80.0, 60.0), (160.0, 60.0), (120.0, 160.0), (200.0, 160.0),
        # Val (4)
        (30.0, 0.0), (150.0, 0.0), (100.0, 110.0), (180.0, 120.0),
    ]
    # Adversarial active-probing scan pool (6 dynamic waveforms on seed=777 ONLY)
    adv_pool = [
        ("step", 70.0, 0.0),
        ("step", 210.0, 0.0),
        ("veto_interrupt", 160.0, 180.0),
        ("ramp", 180.0, 100.0),
        ("double_pulse", 150.0, 140.0),
        ("sine_wave", 170.0, 90.0),
    ]
    # UNTOUCHED final live spiking test suite (4 unseen dynamic waveforms, 3 untouched seeds!)
    untouched_suite = [
        ("step", 140.0, 0.0),
        ("veto_interrupt", 180.0, 150.0),
        ("ramp", 160.0, 130.0),
        ("sine_wave", 150.0, 120.0),
    ]

    circuit_results = []
    multi_swap_specs = []

    for ci, m3 in enumerate(s3_mods):
        mid = m3["circuit_id"]
        pid = m3["modulator_id"]
        m1 = mod_map[mid]
        in0 = _validate_json_indices(oracle, m1["in_nodes"], f"{mid}.in_nodes")
        in1 = _validate_json_indices(oracle, mod_map[pid]["in_nodes"], f"{pid}.in_nodes") if pid is not None else np.empty(0, dtype=np.int32)
        out_nodes = _validate_json_indices(oracle, m1["out_nodes"], f"{mid}.out_nodes")
        excised = _validate_json_indices(oracle, m1["interior_bottleneck"], f"{mid}.interior_bottleneck")
        var_names = ["u0", "u1"] if len(in1) > 0 else ["u0"]

        # Record BOTH per-seed live deployed probe histories (in0 and in1, 0.5 ms, exact deployed order)
        # AND per-seed excised neuron 2 ms responses on calibration seeds=42, 43
        u_step_1ms = np.zeros(180, dtype=np.float32)
        u_step_1ms[20:120] = 160.0
        p_st, ph_st = _assemble_poi(in0, np.empty(0, dtype=np.int32), u_step_1ms, np.zeros_like(u_step_1ms))
        probe_grps_cal = [in0, in1] if len(in1) > 0 else [in0]
        exc_s42, u_tr_s42 = oracle.run_spiking_with_probe_trace(180, 2, p_st, ph_st, probe_grps_cal, excised, seed=42)
        exc_s43, u_tr_s43 = oracle.run_spiking_with_probe_trace(180, 2, p_st, ph_st, probe_grps_cal, excised, seed=43)
        step_tr_exc_seeds = [exc_s42, exc_s43]
        step_u_traces = [u_tr_s42, u_tr_s43]
        step_tr_exc_in1_seeds = None
        step_u_traces_in1 = None
        if len(in1) > 0:
            p_st1, ph_st1 = _assemble_poi(in0, in1, np.zeros_like(u_step_1ms), u_step_1ms)
            exc1_s42, u1_tr_s42 = oracle.run_spiking_with_probe_trace(180, 2, p_st1, ph_st1, probe_grps_cal, excised, seed=42)
            exc1_s43, u1_tr_s43 = oracle.run_spiking_with_probe_trace(180, 2, p_st1, ph_st1, probe_grps_cal, excised, seed=43)
            step_tr_exc_in1_seeds = [exc1_s42, exc1_s43]
            step_u_traces_in1 = [u1_tr_s42, u1_tr_s43]

        # ROUND 1: Direct live-spiking 12-point calibration -> Multi-mode NMF + GP + Delay-Cascade!
        X1, R1 = _probe_bottleneck_spiking(oracle, in0, in1, excised, init_pts, cal_seed=42)
        modes_r1, rank_info_r1 = _fit_modes_and_gp(
            oracle, in0, in1, excised, X1, R1, slice(0, 8), slice(8, 12), var_names, 500 + ci * 50,
            step_tr_exc_seeds, step_u_traces, step_tr_exc_in1_seeds, step_u_traces_in1,
        )

        # ADVERSARIAL ACTIVE PROBING on adv_pool (seed=777 ONLY — zero test contact!)
        adv_scan = _eval_spiking_modes(oracle, in0, in1, out_nodes, excised, modes_r1, adv_pool, seeds=(777,))
        worst_idx = np.argsort(-np.array(adv_scan["per_waveform_rmse_exact"]))[:2]
        adv_pts = []
        for wi in worst_idx:
            _, a0, a1 = adv_pool[int(wi)]
            adv_pts.extend([
                (a0 * 0.35, 0.0), (a0 * 0.75, 0.0), (a0, 0.0),
                (a0 * 0.6, a1 * 0.6), (a0, a1 * 0.5), (a0, a1),
            ])
        X_adv, R_adv = _probe_bottleneck_spiking(oracle, in0, in1, excised, adv_pts, cal_seed=70)

        # ROUND 2: Re-fit multi-mode NMF + GP on augmented dataset with regime-stratified split
        # (4 points from each worst regime in train, 2 points from each worst regime in val, both solo & co-drive)
        adv_tr_idx = [0, 1, 2, 4, 6, 7, 8, 10]
        adv_va_idx = [3, 5, 9, 11]
        X2 = np.vstack([X1[:8], X_adv[adv_tr_idx], X1[8:12], X_adv[adv_va_idx]])
        R2 = np.vstack([R1[:8], R_adv[adv_tr_idx], R1[8:12], R_adv[adv_va_idx]])
        modes_r2, rank_info_r2 = _fit_modes_and_gp(
            oracle, in0, in1, excised, X2, R2, slice(0, 16), slice(16, len(X2)), var_names, 600 + ci * 50,
            step_tr_exc_seeds, step_u_traces, step_tr_exc_in1_seeds, step_u_traces_in1,
        )

        # Calibrate a single scalar target-rate gain (applied before 420 Hz cap) strictly on adv_pool[:4] (seed=777)!
        best_g, best_adv_rmse = 1.0, float("inf")
        for g_cand in (0.72, 0.78, 0.85, 0.92, 1.0, 1.08, 1.18):
            ev_g = _eval_spiking_modes(oracle, in0, in1, out_nodes, excised, modes_r2, adv_pool[:4], seeds=(777,), gain_override=g_cand)
            if ev_g["swap_rmse_hz_exact"] < best_adv_rmse:
                best_adv_rmse, best_g = ev_g["swap_rmse_hz_exact"], g_cand
        for m in modes_r2:
            m["gain"] = best_g

        # Validation-gated adversarial acceptance on an INDEPENDENT seed (seed=778, ZERO test contact!):
        # Accept R2 strictly when full-precision RMSE is strictly lower than R1 (retain R1 on ties).
        r1_gate = _eval_spiking_modes(oracle, in0, in1, out_nodes, excised, modes_r1, adv_pool, seeds=(778,))
        r2_gate = _eval_spiking_modes(oracle, in0, in1, out_nodes, excised, modes_r2, adv_pool, seeds=(778,))
        if r2_gate["swap_rmse_hz_exact"] < r1_gate["swap_rmse_hz_exact"]:
            accepted_round = "R2_adversarial"
            modes_final = modes_r2
            rank_info_final = rank_info_r2
        else:
            accepted_round = "R1_kept_by_val_gate"
            modes_final = modes_r1
            rank_info_final = rank_info_r1

        # FINAL UNTOUCHED LIVE SPIKING TEST SUITE (4 held-out amplitude/seed waveforms, 3 untouched seeds!)
        # Reuse paired intact/lesion control rollouts across R1 and Selected so controls are evaluated once per circuit.
        heldout_ctrl_cache: dict = {}
        eval_r1 = _eval_spiking_modes(oracle, in0, in1, out_nodes, excised, modes_r1, untouched_suite, seeds=(101, 202, 303), control_cache=heldout_ctrl_cache)
        eval_selected = eval_r1 if accepted_round != "R2_adversarial" else _eval_spiking_modes(oracle, in0, in1, out_nodes, excised, modes_final, untouched_suite, seeds=(101, 202, 303), control_cache=heldout_ctrl_cache)
        for ev_d in (eval_r1, eval_selected):
            ev_d.pop("swap_rmse_hz_exact", None)
            ev_d.pop("per_waveform_rmse_exact", None)

        n_dst_neurons = int(len(np.unique(np.concatenate([m["inj_idx"] for m in modes_final]))))
        print(
            f"  [4A] {mid} (exc={len(excised):3d}n, K={len(modes_final)}, gate={accepted_round}, gain={modes_final[0]['gain']:.2f}, dst={n_dst_neurons:,}n) | "
            f"Lesion RMSE={eval_selected['lesion_rmse_hz']:5.1f} Hz -> "
            f"R1={eval_r1['swap_rmse_hz']:4.1f} Hz ({_fmt_opt(eval_r1['rmse_recovery_pct'], '4.1f', '%')} rec, r={_fmt_opt(eval_r1['swap_temporal_r'], '.3f')}) -> "
            f"Selected={eval_selected['swap_rmse_hz']:4.1f} Hz ({_fmt_opt(eval_selected['rmse_recovery_pct'], '4.1f', '%')} rec, r={_fmt_opt(eval_selected['swap_temporal_r'], '.3f')})",
            flush=True,
        )

        circuit_results.append({
            "circuit_id": mid,
            "modulator_id": pid,
            "n_excised_neurons": int(len(excised)),
            "excised_node_ids": [int(x) for x in excised.tolist()],
            "n_nmf_modes_final": len(modes_final),
            "rank_selection_r1": rank_info_r1,
            "rank_selection_selected": rank_info_final,
            "validation_gate_decision": accepted_round,
            "val_gate_r1_rmse_hz": float(r1_gate["swap_rmse_hz_exact"]),
            "val_gate_r2_rmse_hz": float(r2_gate["swap_rmse_hz_exact"]),
            "calibrated_rate_gain": modes_final[0]["gain"],
            "n_unique_mapped_downstream_neurons": n_dst_neurons,
            "selected_modes": [
                {
                    "mode_idx": m["mode_idx"],
                    "delay_ms": m["delay_ms"],
                    "tau_rise_ms": m["tau_rise_ms"],
                    "tau_fall_ms": m["tau_fall_ms"],
                    "timing_fallback": bool(m["timing_fallback"]),
                    "spatial_vec": [float(x) for x in m["spatial_vec"].tolist()],
                    "sympy_expr": m["sympy_expr"],
                    "python_expr": m["py_expr"],
                }
                for m in modes_final
            ],
            "worst_adversarial_waveforms": [
                {"kind": adv_pool[int(w)][0], "amp0_hz": adv_pool[int(w)][1], "amp1_hz": adv_pool[int(w)][2]}
                for w in worst_idx
            ],
            "untouched_live_spiking_r1": eval_r1,
            "untouched_live_spiking_selected": eval_selected,
        })

        multi_swap_specs.append({
            "circuit_id": mid,
            "in0": in0,
            "in1": in1,
            "out_nodes": out_nodes,
            "excised_idx": excised,
            "probe_in_groups": [in0, in1] if len(in1) > 0 else [in0],
            "modes": modes_final,
            "has_u1": len(in1) > 0,
        })

    # ==========================================================================
    # 4B: SIMULTANEOUS MULTI-CIRCUIT LIVE SPIKING SWAP-IN (All 4 excised at once!)
    # ==========================================================================
    print("  [4B] Running SIMULTANEOUS 4-Circuit Multi-Mode Live Spiking Swap-In...", flush=True)
    all_excised = np.unique(np.concatenate([c["excised_idx"] for c in multi_swap_specs]))
    all_out = np.unique(np.concatenate([c["out_nodes"] for c in multi_swap_specs]))
    out_map = {int(n): i for i, n in enumerate(all_out)}
    T_m, dt_m = 240, 10
    all_in_union = np.unique(np.concatenate([c["in0"] for c in multi_swap_specs]))
    in_map = {int(n): i for i, n in enumerate(all_in_union)}
    poi_hz_m = np.zeros((T_m, len(all_in_union)), dtype=np.float32)
    windows = [(15, 110, 160.0), (50, 150, 150.0), (90, 195, 170.0), (130, 225, 160.0)]
    for ci, c in enumerate(multi_swap_specs):
        t0_w, t1_w, amp_w = windows[ci]
        locs = np.array([in_map[int(n)] for n in c["in0"]], dtype=np.int32)
        poi_hz_m[t0_w:t1_w, locs] = np.maximum(poi_hz_m[t0_w:t1_w, locs], amp_w)

    # Partition overlapping excised neurons across circuits so each physical neuron's outgoing synapses
    # are injected at most ONCE (zero double-counting across overlapping bottlenecks!)
    owner_of: dict = {}
    disjoint_inj_maps = []
    for ci, c in enumerate(multi_swap_specs):
        exc_c = c["excised_idx"]
        keep_mask = np.array([int(n) not in owner_of for n in exc_c], dtype=bool)
        for n in exc_c[keep_mask]:
            owner_of[int(n)] = ci
        c_maps = []
        for m in c["modes"]:
            inj_i, inj_w = _compute_outgoing_synaptic_map(
                oracle, exc_c[keep_mask], m["spatial_vec"][keep_mask], exclude_nodes=all_excised
            )
            c_maps.append((inj_i, inj_w))
        disjoint_inj_maps.append(c_maps)

    # Measure probe-excision overlap, total stored adjacencies within the excised union,
    # and strictly cross-circuit cut edges between distinct circuit owners
    exc_set = set(all_excised.tolist())
    probe_union = np.unique(np.concatenate([g for c in multi_swap_specs for g in c["probe_in_groups"] if len(g) > 0]))
    n_probe_inside_exc = int(sum(1 for n in probe_union.tolist() if n in exc_set))
    inter_exc_coo = oracle.W_out[all_excised, :][:, all_excised].tocoo()
    n_induced_exc_union_edges = int(inter_exc_coo.nnz)
    n_cut_inter_exc_edges = int(sum(
        1 for r, c in zip(inter_exc_coo.row, inter_exc_coo.col)
        if owner_of[int(all_excised[r])] != owner_of[int(all_excised[c])]
    ))

    seeds_m = (101, 202, 303)
    n_bins_m = (int(round(T_m / oracle.dt_sim)) + int(round(dt_m / oracle.dt_sim)) - 1) // int(round(dt_m / oracle.dt_sim))
    m_int = np.zeros((n_bins_m, len(all_out)), dtype=np.float64)
    m_les = np.zeros((n_bins_m, len(all_out)), dtype=np.float64)
    m_swp = np.zeros((n_bins_m, len(all_out)), dtype=np.float64)
    multi_seed_les_sq, multi_seed_swp_sq = [], []
    multi_per_seed_les_sq = {sd: [] for sd in seeds_m}
    multi_per_seed_swp_sq = {sd: [] for sd in seeds_m}
    for sd in seeds_m:
        mi_s = oracle.run_spiking(T_m, dt_m, all_in_union, poi_hz_m, all_out, seed=sd, matched_swap_rng=True)
        ml_s = oracle.run_spiking(T_m, dt_m, all_in_union, poi_hz_m, all_out, seed=sd, silenced_idx=all_excised, matched_swap_rng=True)
        live_ckts = []
        for ci, c in enumerate(multi_swap_specs):
            for mi, m in enumerate(c["modes"]):
                inj_i, inj_w = disjoint_inj_maps[ci][mi]
                live_ckts.append({
                    "excised_idx": c["excised_idx"],
                    "probe_in_groups": c["probe_in_groups"],
                    "inject_out_idx": inj_i,
                    "inject_out_w": inj_w,
                    "swap_step_fn": _make_cascade_step_fn(m["py_expr"], m["delay_ms"], m["tau_rise_ms"], m["tau_fall_ms"], c["has_u1"], gain=m["gain"]),
                })
        ms_s = oracle.run_spiking_multi_swapin(T_m, dt_m, all_in_union, poi_hz_m, live_ckts, all_out, seed=sd)
        m_int += mi_s
        m_les += ml_s
        m_swp += ms_s
        for c in multi_swap_specs:
            oloc = np.array([out_map[int(n)] for n in c["out_nodes"]], dtype=np.int32)
            ti_s = mi_s[:, oloc].mean(axis=1)
            tl_s = ml_s[:, oloc].mean(axis=1)
            ts_s = ms_s[:, oloc].mean(axis=1)
            sq_lm = float(np.mean((ti_s - tl_s) ** 2))
            sq_sm = float(np.mean((ti_s - ts_s) ** 2))
            multi_seed_les_sq.append(sq_lm)
            multi_seed_swp_sq.append(sq_sm)
            multi_per_seed_les_sq[sd].append(sq_lm)
            multi_per_seed_swp_sq[sd].append(sq_sm)
    m_int /= len(seeds_m)
    m_les /= len(seeds_m)
    m_swp /= len(seeds_m)

    mod_int_v, mod_les_v, mod_swp_v = [], [], []
    per_mod_multi = {}
    within_mod_rs = []
    for c in multi_swap_specs:
        oloc = np.array([out_map[int(n)] for n in c["out_nodes"]], dtype=np.int32)
        ti, tl, ts = m_int[:, oloc].mean(axis=1), m_les[:, oloc].mean(axis=1), m_swp[:, oloc].mean(axis=1)
        mod_int_v.append(ti)
        mod_les_v.append(tl)
        mod_swp_v.append(ts)
        lr = float(np.sqrt(np.mean((ti - tl) ** 2)))
        sr = float(np.sqrt(np.mean((ti - ts) ** 2)))
        rec_m = ((1.0 - sr / lr) * 100.0) if lr > 1e-6 else None
        rm = _safe_corr(ti, ts)
        if rm is not None:
            within_mod_rs.append(rm)
        per_mod_multi[c["circuit_id"]] = {
            "lesion_rmse_hz": round(lr, 2),
            "multi_swap_rmse_hz": round(sr, 2),
            "rmse_recovery_pct": round(rec_m, 1) if rec_m is not None else None,
            "temporal_r": round(rm, 4) if rm is not None else None,
        }

    vi, vl, vs = np.concatenate(mod_int_v), np.concatenate(mod_les_v), np.concatenate(mod_swp_v)
    multi_les_rmse = float(np.sqrt(np.mean((vi - vl) ** 2)))
    multi_swp_rmse = float(np.sqrt(np.mean((vi - vs) ** 2)))
    multi_paired_les_rmse = float(np.sqrt(np.mean(multi_seed_les_sq)))
    multi_paired_swp_rmse = float(np.sqrt(np.mean(multi_seed_swp_sq)))
    multi_rec_pct = ((1.0 - multi_swp_rmse / multi_les_rmse) * 100.0) if multi_les_rmse > 1e-6 else None
    multi_paired_rec_pct = ((1.0 - multi_paired_swp_rmse / multi_paired_les_rmse) * 100.0) if multi_paired_les_rmse > 1e-6 else None
    multi_r = _safe_corr(vi, vs)
    mean_within_mod_r = float(np.mean(within_mod_rs)) if within_mod_rs else None
    print(
        f"  [4B] SIMULTANEOUS 4-Circuit Swap-In ({len(all_excised)} excised neurons): "
        f"Lesion RMSE={multi_les_rmse:.1f} Hz -> Multi-Swap RMSE={multi_swp_rmse:.1f} Hz "
        f"({_fmt_opt(multi_rec_pct, '.1f', '%')} seed-avg rec / {_fmt_opt(multi_paired_rec_pct, '.1f', '%')} paired-seed rec, pooled r={_fmt_opt(multi_r, '.4f')}, within-mod r={_fmt_opt(mean_within_mod_r, '.4f')})",
        flush=True,
    )

    r1_recs = [c["untouched_live_spiking_r1"]["rmse_recovery_pct_exact"] for c in circuit_results if c["untouched_live_spiking_r1"]["rmse_recovery_pct_exact"] is not None]
    sel_recs = [c["untouched_live_spiking_selected"]["rmse_recovery_pct_exact"] for c in circuit_results if c["untouched_live_spiking_selected"]["rmse_recovery_pct_exact"] is not None]
    sel_paired_recs = [c["untouched_live_spiking_selected"]["paired_seed_rmse_recovery_pct_exact"] for c in circuit_results if c["untouched_live_spiking_selected"]["paired_seed_rmse_recovery_pct_exact"] is not None]
    sel_trs = [c["untouched_live_spiking_selected"]["swap_temporal_r_exact"] for c in circuit_results if c["untouched_live_spiking_selected"]["swap_temporal_r_exact"] is not None]
    sel_wrs = [c["untouched_live_spiking_selected"]["mean_within_waveform_temporal_r_exact"] for c in circuit_results if c["untouched_live_spiking_selected"]["mean_within_waveform_temporal_r_exact"] is not None]
    for c in circuit_results:
        for ev_key in ("untouched_live_spiking_r1", "untouched_live_spiking_selected"):
            ev_d = c[ev_key]
            for ek in ("rmse_recovery_pct_exact", "paired_seed_rmse_recovery_pct_exact", "swap_temporal_r_exact", "mean_within_waveform_temporal_r_exact"):
                ev_d.pop(ek, None)
    mean_r1_rec = float(np.mean(r1_recs)) if r1_recs else None
    mean_sel_rec = float(np.mean(sel_recs)) if sel_recs else None
    mean_sel_paired_rec = float(np.mean(sel_paired_recs)) if sel_paired_recs else None
    mean_sel_tr = float(np.mean(sel_trs)) if sel_trs else None
    mean_sel_wr = float(np.mean(sel_wrs)) if sel_wrs else None

    payload = {
        "blind_graph_sha256": graph_sha256,
        "upstream_artifact_sha256": {
            "stage1_blind_circuits": s1_sha256,
            "stage3_symbolic_gp_results": s3_sha256,
        },
        "upstream_provenance_status": upstream_prov,
        "outgoing_delay_approximation": "instantaneous_summed_map_with_per_mode_cascade_delay",
        "single_circuit_swapin": circuit_results,
        "simultaneous_multi_circuit_swapin": {
            "n_circuits_swapped": len(multi_swap_specs),
            "n_total_excised_neurons": int(len(all_excised)),
            "n_probe_nodes_inside_excision": n_probe_inside_exc,
            "n_cut_inter_excision_edges": n_cut_inter_exc_edges,
            "n_induced_excision_union_edges": n_induced_exc_union_edges,
            "lesion_rmse_hz": round(multi_les_rmse, 2),
            "multi_swap_rmse_hz": round(multi_swp_rmse, 2),
            "paired_seed_lesion_rmse_hz": round(multi_paired_les_rmse, 2),
            "paired_seed_multi_swap_rmse_hz": round(multi_paired_swp_rmse, 2),
            "paired_seed_rmse_recovery_pct": round(multi_paired_rec_pct, 1) if multi_paired_rec_pct is not None else None,
            "per_seed_lesion_rmse_hz": {str(sd): round(float(np.sqrt(np.mean(multi_per_seed_les_sq[sd]))), 2) for sd in seeds_m},
            "per_seed_multi_swap_rmse_hz": {str(sd): round(float(np.sqrt(np.mean(multi_per_seed_swp_sq[sd]))), 2) for sd in seeds_m},
            "rmse_recovery_pct": round(multi_rec_pct, 1) if multi_rec_pct is not None else None,
            "pooled_mean_trace_r": round(multi_r, 4) if multi_r is not None else None,
            "mean_within_module_temporal_r": round(mean_within_mod_r, 4) if mean_within_mod_r is not None else None,
            "per_module": per_mod_multi,
        },
        "summary": {
            "mean_r1_rmse_recovery_pct": round(mean_r1_rec, 1) if mean_r1_rec is not None else None,
            "mean_selected_rmse_recovery_pct": round(mean_sel_rec, 1) if mean_sel_rec is not None else None,
            "mean_selected_paired_seed_rmse_recovery_pct": round(mean_sel_paired_rec, 1) if mean_sel_paired_rec is not None else None,
            "mean_selected_temporal_r": round(mean_sel_tr, 4) if mean_sel_tr is not None else None,
            "mean_selected_within_waveform_r": round(mean_sel_wr, 4) if mean_sel_wr is not None else None,
            "simultaneous_4circuit_recovery_pct": round(multi_rec_pct, 1) if multi_rec_pct is not None else None,
            "simultaneous_4circuit_paired_seed_recovery_pct": round(multi_paired_rec_pct, 1) if multi_paired_rec_pct is not None else None,
            "simultaneous_4circuit_pooled_r": round(multi_r, 4) if multi_r is not None else None,
            "simultaneous_4circuit_within_module_r": round(mean_within_mod_r, 4) if mean_within_mod_r is not None else None,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "stage4_adversarial_swapin_results.json"
    _atomic_write_text(out_path, json.dumps(payload, indent=2, allow_nan=False))
    print("-" * 96)
    print(f"  Stage 4 DONE in {payload['elapsed_s']:.2f}s | R1 rec={_fmt_opt(mean_r1_rec, '.1f', '%')} -> Selected rec={_fmt_opt(mean_sel_rec, '.1f', '%')} (r={_fmt_opt(mean_sel_tr, '.4f')}) | Multi-Swap={_fmt_opt(multi_rec_pct, '.1f', '%')} (within-mod r={_fmt_opt(mean_within_mod_r, '.4f')})")
    print("=" * 96)


if __name__ == "__main__":
    main()
