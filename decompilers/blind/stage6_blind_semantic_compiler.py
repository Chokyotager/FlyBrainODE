#!/usr/bin/env python3
"""STAGE 6B: Strictly Blind Computational-Semantic Decompiler & Typed Organ Compiler.

Reads anonymous Stages 1-3 outputs (`stage1..stage3` JSONs) and `BlindConnectomeOracle`
(ZERO biological metadata, ZERO FlyWire names, ZERO hand-coded biological organs!), and
optionally records a summary comparison against archived `stage6_blind_compiler_results.json`
when present (explicitly flagged with its SHA-256 and provenance verification status).

Unlike the NMF/OMP polynomial compiler (`stage6_blind_compiler.py`), this compiler emits a
genuinely readable, array-free program (`decompilers/blind/blind_semantic_brain.py`) built
from four typed, canonical computational organ classes (`BistableLatch` and `SensorimotorPathway`
wired into `step()` pathway outputs; `RingIntegrator` and `DivisiveNormalizer` exported as
standalone computational organ models verified independently):
  1. `BistableLatch`        : Hill/saddle-node persistent latches or graded integrators (Stage 2A)
  2. `RingIntegrator`       : Standalone S^1 angular phase integrators with cosine readouts (Stage 1D/2C/3C)
  3. `DivisiveNormalizer`   : Standalone high-dimensional gain-control normalizers with KO law (Stage 2B)
  4. `SensorimotorPathway`  : Role-classified pathways (`fast_reflex`, `veto_gated_pathway`,
                              `synergy_integrator`, `persistent_modulated_pathway`,
                              `direct_feedforward`) with explicit non-negative canonical equations:
                                  rate_tgt = drive * synergy_boost / (1 + shunting_veto)

Evaluates the ACTUAL emitted `blind_semantic_brain.py` on the `Untouched Blind-10`, `Fixed
Holdout-10`, `8-Module Paired Causal KO Delta`, direct spiking LIF spot-check, and standalone
organ verification suites.

Outputs:
  - `decompilers/blind/blind_semantic_brain.py`
  - `results/blind/stage6_blind_semantic_results.json`
"""
from __future__ import annotations

import ast
import fcntl
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

_SAFE_MATH_FUNCS = {"sin": math.sin, "cos": math.cos, "max": max, "min": min, "abs": abs}
_VALID_IDENT_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _validate_ident(val: str, field: str) -> str:
    if not isinstance(val, str) or not _VALID_IDENT_RE.match(val):
        raise ValueError(f"Invalid identifier for {field}: {val!r}")
    return val


def _validate_finite(val: float, field: str, min_val: Optional[float] = None) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite parameter for {field}: {val!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter {field}={fv} is below minimum {min_val}.")
    return fv


def _safe_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if len(a) < 2 or len(b) < 2:
        return None
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    if float(np.std(a)) <= 1e-6 or float(np.std(b)) <= 1e-6:
        return None
    r = float(np.corrcoef(a, b)[0, 1])
    return r if math.isfinite(r) else None


_LOAD_LOCK = threading.Lock()


def _require_exact_int(val, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an exact JSON integer, got {type(val).__name__} ({val!r}).")
    return val


def _fmt_opt(val: Optional[float], spec: str, suffix: str = "") -> str:
    return "N/A" if val is None else f"{format(val, spec)}{suffix}"


def _fsync_dir(dir_path: Path) -> None:
    dfd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _safe_eval_math_expr(expr: str, env: Dict[str, float]) -> float:
    """Safely evaluate a small allowlisted AST math expression (never calls Python eval())."""
    node = ast.parse(expr, mode="eval").body

    def _ev(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            val = float(n.value)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite constant in math expression: {val!r}")
            return val
        if isinstance(n, ast.Name) and n.id in env:
            val = float(env[n.id])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite variable {n.id!r} in math expression: {val!r}")
            return val
        if isinstance(n, ast.UnaryOp):
            v = _ev(n.operand)
            if isinstance(n.op, ast.UAdd):
                return +v
            if isinstance(n.op, ast.USub):
                return -v
        if isinstance(n, ast.BinOp):
            l, r = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Add):
                res = l + r
            elif isinstance(n.op, ast.Sub):
                res = l - r
            elif isinstance(n.op, ast.Mult):
                res = l * r
            elif isinstance(n.op, ast.Div):
                denom = r if abs(r) > 1e-12 else (-1e-12 if r < 0.0 else 1e-12)
                res = l / denom
            else:
                raise ValueError(f"Disallowed binary operator in math expression: {ast.dump(n)}")
            if not math.isfinite(res):
                raise ValueError(f"Non-finite result in math expression: {expr!r}")
            return res
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _SAFE_MATH_FUNCS:
            if n.keywords:
                raise ValueError(f"Keyword arguments are disallowed in math expression: {ast.dump(n)}")
            res = float(_SAFE_MATH_FUNCS[n.func.id](*(_ev(a) for a in n.args)))
            if not math.isfinite(res):
                raise ValueError(f"Non-finite function call result in math expression: {expr!r}")
            return res
        raise ValueError(f"Disallowed AST node in math expression: {ast.dump(n)}")

    out = _ev(node)
    if not math.isfinite(out):
        raise ValueError(f"Math expression produced non-finite value: {expr!r}")
    return out

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decompilers.blind.oracle import BlindConnectomeOracle
from decompilers.blind.stage6_blind_compiler import (
    _filter_env_1ms,
    _generate_random_trials,
)
from decompilers.blind.verify_blindness import audit_all, audit_source

RESULTS_DIR = REPO_ROOT / "results" / "blind"
EMITTED_PATH = REPO_ROOT / "decompilers" / "blind" / "blind_semantic_brain.py"

TAU_IN_MS = 18.0
K_HALF_SAT = 60.0  # Canonical Michaelis-Menten half-saturation (Hz)


def _sat_mm(u_hz: np.ndarray, k_half: float = K_HALF_SAT) -> np.ndarray:
    up = np.maximum(u_hz, 0.0)
    return up / (up + k_half)


def _filter_env_1ms_steps(env_1ms: np.ndarray, tau_ms: float) -> np.ndarray:
    """Exact 1 ms exponential filter matching emitted BlindSemanticBrain.step(dt_ms=1.0)."""
    a = math.exp(-1.0 / tau_ms)
    out = np.zeros_like(env_1ms, dtype=np.float64)
    u = np.zeros(env_1ms.shape[1], dtype=np.float64)
    for t in range(len(env_1ms)):
        u = a * u + (1.0 - a) * np.maximum(env_1ms[t].astype(np.float64), 0.0)
        out[t] = u
    return out


def _classify_latch_role(exc_links: List[Tuple[str, float]], tau: float, g_fb: float, thr: float, bias: float) -> str:
    """Verify BOTH analytically (exact cubic roots of `x^3 - g_fb * x^2 + thr^3 = 0` yielding
    unstable separatrix `x_sep` and stable ON equilibrium `x_on`) AND via pulse-and-release
    rollout that the state at release strictly exceeds `x_sep` (provably inside the stable ON
    basin of attraction) and settles to `x_on` with useful amplitude `x_on >= 0.25`."""
    if not exc_links or g_fb <= 0.0 or thr <= 0.0:
        return "graded_recurrent_integrator"
    thr3 = (thr ** 3) + 1e-9
    # Exact positive real fixed points of -x + g_fb * x^3 / (x^3 + thr3) = 0  <=>  x^3 - g_fb*x^2 + thr3 = 0
    comp = np.array([[g_fb, 0.0, -thr3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    eigs = np.linalg.eigvals(comp)
    pos_eqs = sorted(float(r.real) for r in eigs if abs(r.imag) < 1e-7 and r.real > 0.0)
    if len(pos_eqs) < 2 or (pos_eqs[-1] - pos_eqs[0]) <= 1e-4:
        return "graded_recurrent_integrator"
    x_sep = pos_eqs[0]
    x_on = min(4.2, pos_eqs[-1])
    # Separate minimum useful amplitude criterion for a persistent ON state
    if x_on < 0.25:
        return "graded_recurrent_integrator"

    inv_tau = 1.0 / max(tau, 1.0)
    strong_exc = sum(w * 0.85 for _, w in exc_links)
    x = 0.0
    for _ in range(100):
        d_net = max(0.0, strong_exc - bias)
        x3 = x * x * x
        fb = g_fb * x3 / (x3 + thr3)
        x = min(4.2, max(0.0, x + inv_tau * (-x + fb + d_net)))
    x_release = x
    # Must strictly clear the unstable separatrix at pulse release (inside the stable ON basin)
    if x_release <= x_sep + 0.02 * (x_on - x_sep):
        return "graded_recurrent_integrator"

    release_ms = max(1000, int(round(20.0 * max(tau, 1.0))))
    for _ in range(release_ms):
        x3 = x * x * x
        fb = g_fb * x3 / (x3 + thr3)
        x = min(4.2, max(0.0, x + inv_tau * (-x + fb)))
    x3 = x * x * x
    h_final = (g_fb * x3 / (x3 + thr3)) - x
    settled = (abs(x - x_on) <= 1e-2) and ((abs(h_final) <= 1e-3) or (x >= 4.2 - 1e-6 and h_final >= 0.0))
    return "persistent_bistable_latch" if (x > x_sep and settled) else "graded_recurrent_integrator"


def _fit_semantic_latch(
    S_tr_bin: np.ndarray,
    S_tr_1ms_list: List[np.ndarray],
    A_tr_list: List[np.ndarray],
    n_b_tr: int,
    q_idx: int,
    mod_ids: List[str],
    dt_bin: int = 10,
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]], Dict[str, object]]:
    """Fit a canonical Hill latch using the EXACT emitted 1 ms bin-averaged rollout."""
    y_all = np.concatenate([a[:, q_idx] for a in A_tr_list]) / 100.0
    if float(y_all.max()) < 0.25:
        return [], [], {"tau_ms": 25.0, "g_fb": 0.0, "theta": 0.5, "bias": 1.0, "role": "graded_recurrent_integrator"}

    yc = y_all - y_all.mean()
    corrs = np.array([
        float(np.dot(S_tr_bin[:, j] - S_tr_bin[:, j].mean(), yc) / ((np.linalg.norm(S_tr_bin[:, j] - S_tr_bin[:, j].mean()) + 1e-9) * (np.linalg.norm(yc) + 1e-9)))
        for j in range(S_tr_bin.shape[1])
    ])
    pos_ord = [int(j) for j in np.argsort(-corrs) if corrs[int(j)] > 0.03][:8]
    neg_ord = [int(j) for j in np.argsort(corrs) if corrs[int(j)] < -0.03][:3]
    if not pos_ord:
        return [], [], {"tau_ms": 25.0, "g_fb": 0.0, "theta": 0.5, "bias": 1.0, "role": "graded_recurrent_integrator"}

    n_p, n_n = len(pos_ord), len(neg_ord)
    n_tr = len(A_tr_list)
    T_ms = n_b_tr * dt_bin
    y_mat = y_all.reshape(n_tr, n_b_tr)
    # Stack exact 1 ms saturated inputs [n_tr, T_ms, n_p] for exact emitted-dynamics training!
    S_p_1ms = np.stack([s[:T_ms, pos_ord] for s in S_tr_1ms_list], axis=0)
    S_n_1ms = np.stack([s[:T_ms, neg_ord] for s in S_tr_1ms_list], axis=0) if n_n > 0 else None

    def _rollout(params: np.ndarray) -> np.ndarray:
        wp = params[:n_p]
        wn = params[n_p : n_p + n_n]
        tau, g_fb, thr, bias = params[n_p + n_n :]
        thr3 = (thr * thr * thr) + 1e-9
        drv_exc = np.tensordot(S_p_1ms, wp, axes=([2], [0]))
        drv_rst = np.tensordot(S_n_1ms, wn, axes=([2], [0])) if n_n > 0 else np.zeros_like(drv_exc)
        d_net_mat = np.maximum(0.0, drv_exc - bias)
        pred = np.zeros((n_tr, n_b_tr), dtype=np.float64)
        x = np.zeros(n_tr, dtype=np.float64)
        inv_tau = 1.0 / tau
        for b in range(n_b_tr):
            b_acc = np.zeros(n_tr, dtype=np.float64)
            base_t = b * dt_bin
            for dt_i in range(dt_bin):
                dn = d_net_mat[:, base_t + dt_i]
                rs = drv_rst[:, base_t + dt_i]
                x3 = x * x * x
                fb = (g_fb * x3 / (x3 + thr3)) / (1.0 + rs)
                x = np.clip(x + inv_tau * (-x + fb + dn - rs), 0.0, 4.2)
                b_acc += x
            pred[:, b] = b_acc / float(dt_bin)
        return pred

    def _loss(params: np.ndarray) -> float:
        pred = _rollout(params)
        diff = pred - y_mat
        return float(np.mean(diff * diff)) + 1e-3 * float(np.sum(params[: n_p + n_n] ** 2))

    bounds = (
        [(0.0, 12.0)] * n_p
        + [(0.0, 8.0)] * n_n
        + [(6.0, 90.0), (0.0, 4.5), (0.08, 1.8), (0.0, 1.5)]
    )
    best_res = None
    best_fun = math.inf
    for g0, th0 in ((2.4, 0.45), (0.4, 0.35), (3.2, 0.65)):
        x0 = np.array([2.5 / n_p] * n_p + [0.6] * n_n + [20.0, g0, th0, 0.12], dtype=np.float64)
        res = minimize(_loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 65})
        if res.x is not None and np.all(np.isfinite(res.x)) and math.isfinite(float(res.fun)):
            if float(res.fun) < best_fun:
                best_fun = float(res.fun)
                best_res = res
    if best_res is None:
        raise RuntimeError(f"Latch optimization failed for column {q}: all candidate starts produced non-finite objective/parameters.")

    p = best_res.x
    wp, wn = p[:n_p], p[n_p : n_p + n_n]
    tau, g_fb, thr, bias = (float(v) for v in p[n_p + n_n :])
    exc_links = [(mod_ids[j], round(float(w), 3)) for j, w in zip(pos_ord, wp) if w >= 0.05]
    inh_links = [(mod_ids[j], round(float(w), 3)) for j, w in zip(neg_ord, wn) if w >= 0.05]
    role = _classify_latch_role(exc_links, round(tau, 2), round(g_fb, 3), round(thr, 3), round(bias, 3))
    return exc_links, inh_links, {
        "tau_ms": round(tau, 2),
        "g_fb": round(g_fb, 3),
        "theta": round(thr, 3),
        "bias": round(bias, 3),
        "role": role,
    }


def _fit_asym_tau_1ms(y_tr_mat: np.ndarray, tgt_tr_1ms: np.ndarray, dt_bin: int = 10) -> Tuple[float, float]:
    """Fit asymmetric (tau_rise_ms, tau_fall_ms) under the exact emitted 1 ms bin-averaged rollout."""
    n_tr, n_b = y_tr_mat.shape

    def _loss(p: np.ndarray) -> float:
        tr_ms, tf_ms = float(p[0]), float(p[1])
        ar, af = math.exp(-1.0 / tr_ms), math.exp(-1.0 / tf_ms)
        s = np.zeros(n_tr, dtype=np.float64)
        se = 0.0
        for b in range(n_b):
            b_acc = np.zeros(n_tr, dtype=np.float64)
            base_t = b * dt_bin
            for dt_i in range(dt_bin):
                u = tgt_tr_1ms[:, base_t + dt_i]
                a = np.where(u >= s, ar, af)
                s = a * s + (1.0 - a) * u
                b_acc += s
            diff = (b_acc / float(dt_bin)) - y_tr_mat[:, b]
            se += float(np.dot(diff, diff))
        return se / float(n_tr * n_b)

    res = minimize(_loss, np.array([10.0, 12.0]), method="L-BFGS-B", bounds=[(2.0, 120.0), (2.0, 120.0)], options={"maxiter": 35})
    if res.x is None or not np.all(np.isfinite(res.x)) or not math.isfinite(float(res.fun)):
        raise RuntimeError(f"Asymmetric tau optimization failed with non-finite result (status={res.status}, message={res.message!r}).")
    return round(float(res.x[0]), 2), round(float(res.x[1]), 2)


def _sim_semantic_latches_1ms(
    S_1ms_list: List[np.ndarray],
    latch_specs: List[dict],
    id_to_idx: Dict[str, int],
    dt_bin: int = 10,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Advance latches at exact emitted 1 ms resolution, returning both (1ms_list, binned_avg_list)."""
    Q = len(latch_specs)
    out_1ms, out_bin = [], []
    for S_1ms in S_1ms_list:
        T_ms = len(S_1ms)
        n_b = T_ms // dt_bin
        A1 = np.zeros((T_ms, Q), dtype=np.float64)
        for q, ls in enumerate(latch_specs):
            if not ls["exc_drivers"]:
                continue
            tau = ls["tau_ms"]
            g_fb = ls["g_fb"]
            thr3 = (ls["theta"] ** 3) + 1e-9
            bias = ls["bias"]
            exc_v = np.zeros(T_ms, dtype=np.float64)
            for m, w in ls["exc_drivers"]:
                exc_v += w * S_1ms[:, id_to_idx[m]]
            rst_v = np.zeros(T_ms, dtype=np.float64)
            for m, w in ls["reset_drivers"]:
                rst_v += w * S_1ms[:, id_to_idx[m]]
            x = 0.0
            inv_tau = 1.0 / tau
            for t in range(T_ms):
                d_net = max(0.0, float(exc_v[t]) - bias)
                rs = float(rst_v[t])
                x3 = x * x * x
                fb = (g_fb * x3 / (x3 + thr3)) / (1.0 + rs)
                x = min(4.2, max(0.0, x + inv_tau * (-x + fb + d_net - rs)))
                A1[t, q] = x * 100.0
        out_1ms.append(A1)
        out_bin.append(A1[: n_b * dt_bin].reshape(n_b, dt_bin, Q).mean(axis=1) if Q > 0 else np.zeros((n_b, 0), dtype=np.float64))
    return out_1ms, out_bin


def _fit_semantic_pathway(
    mod_idx: int,
    mod_ids: List[str],
    S_tr: np.ndarray,
    A_tr: np.ndarray,
    y_tr: np.ndarray,
    s2_vetoes: List[str],
    s2_synergies: List[Tuple[str, str]],
    solo_row: np.ndarray,
    k_exc_extra: int,
    k_veto_extra: int,
) -> dict:
    """Fit canonical non-negative Dale's-law-like semantic equation for one pathway:
         drive = sum(w_e * s_e) + sum(w_a * latch_a)
         boost = 1 + sum(w_syn * s_a * s_b)
         veto  = 1 / (1 + sum(w_v * s_v))
         y_tgt = clip(drive * boost * veto, 0, r_max)
    """
    M = len(mod_ids)
    Q = A_tr.shape[1]
    id_to_idx = {mid: i for i, mid in enumerate(mod_ids)}

    # 1. Excitatory port candidates: self + top positive solo/training drivers
    exc_set = [mod_idx]
    # Rank peer ports by combined solo response and positive train correlation
    yc = y_tr - y_tr.mean()
    ynorm = float(np.linalg.norm(yc)) + 1e-9
    pos_scores = []
    for j in range(M):
        if j == mod_idx:
            continue
        sc_j = S_tr[:, j] - S_tr[:, j].mean()
        r_j = float(np.dot(sc_j, yc) / ((np.linalg.norm(sc_j) + 1e-9) * ynorm))
        solo_score = float(solo_row[j]) / 100.0
        pos_scores.append((r_j + 0.35 * solo_score, j))
    pos_scores.sort(reverse=True)
    for sc, j in pos_scores[:k_exc_extra]:
        if sc > 0.05:
            exc_set.append(j)

    # Active validated latches positively correlated with this pathway (up to 3)
    latch_set = []
    if Q > 0:
        l_scores = []
        for q in range(Q):
            if float(A_tr[:, q].max()) < 5.0:
                continue
            ac = A_tr[:, q] - A_tr[:, q].mean()
            r_q = float(np.dot(ac, yc) / ((np.linalg.norm(ac) + 1e-9) * ynorm))
            if r_q > 0.08:
                l_scores.append((r_q, q))
        l_scores.sort(reverse=True)
        latch_set = [q for _, q in l_scores[:3]]

    # 2. Shunting veto candidates: Stage-2D discovered vetoes + top inhibitory suppressors on active rows
    veto_set: List[int] = []
    for vm in s2_vetoes:
        vi = id_to_idx[vm]
        if vi != mod_idx and vi not in veto_set:
            veto_set.append(vi)

    # Fit preliminary non-negative excitatory model to expose residual suppressors
    X_exc_pre = np.column_stack(
        [S_tr[:, j] for j in exc_set] + [A_tr[:, q] / 100.0 for q in latch_set]
    )
    w_pre, _ = minimize(
        lambda w: float(np.mean((np.clip(X_exc_pre @ w, 0.0, 350.0) - y_tr) ** 2)) + 1e-3 * float(np.dot(w, w)),
        np.full(X_exc_pre.shape[1], 40.0),
        method="L-BFGS-B",
        bounds=[(0.0, 400.0)] * X_exc_pre.shape[1],
        options={"maxiter": 40},
    ).x, None
    pred_pre = np.clip(X_exc_pre @ w_pre, 0.0, 350.0)
    # Rows where preliminary drive overpredicts true rate -> look for active suppressors
    over = pred_pre - y_tr
    active_drv = pred_pre > 15.0
    if int(active_drv.sum()) >= 20:
        ov_c = over[active_drv] - over[active_drv].mean()
        ov_n = float(np.linalg.norm(ov_c)) + 1e-9
        v_scores = []
        for j in range(M):
            if j == mod_idx or j in veto_set:
                continue
            sj = S_tr[active_drv, j]
            sjc = sj - sj.mean()
            rv = float(np.dot(sjc, ov_c) / ((np.linalg.norm(sjc) + 1e-9) * ov_n))
            if rv > 0.08:
                v_scores.append((rv, j))
        v_scores.sort(reverse=True)
        for _, j in v_scores[:k_veto_extra]:
            veto_set.append(j)

    # 3. Synergy candidates: Stage-2D discovered synergies + optional self-peer synergy if underpredicted
    syn_pairs: List[Tuple[int, int]] = []
    for a_id, b_id in s2_synergies:
        ia, ib = id_to_idx[a_id], id_to_idx[b_id]
        pair = (min(ia, ib), max(ia, ib))
        if pair not in syn_pairs:
            syn_pairs.append(pair)

    # 4. Joint L-BFGS-B fit with exact analytical gradient and strictly non-negative bounds!
    n_e = len(exc_set)
    n_l = len(latch_set)
    n_s = len(syn_pairs)
    n_v = len(veto_set)
    X_e = np.column_stack([S_tr[:, j] for j in exc_set]) if n_e > 0 else np.zeros((len(y_tr), 0))
    X_l = np.column_stack([A_tr[:, q] / 100.0 for q in latch_set]) if n_l > 0 else np.zeros((len(y_tr), 0))
    X_s = np.column_stack([S_tr[:, a] * S_tr[:, b] for a, b in syn_pairs]) if n_s > 0 else np.zeros((len(y_tr), 0))
    X_v = np.column_stack([S_tr[:, j] for j in veto_set]) if n_v > 0 else np.zeros((len(y_tr), 0))

    r_max = float(max(30.0, min(350.0, np.percentile(y_tr, 99.8) * 1.15)))
    n_pts = float(len(y_tr))
    reg_e = 1e-3
    reg_v = 2e-2

    def _val_and_grad(theta: np.ndarray):
        we = theta[:n_e]
        wl = theta[n_e : n_e + n_l]
        ws = theta[n_e + n_l : n_e + n_l + n_s]
        wv = theta[n_e + n_l + n_s :]

        drv = (X_e @ we if n_e else 0.0) + (X_l @ wl if n_l else 0.0)
        bst = 1.0 + (X_s @ ws if n_s else 0.0)
        den = 1.0 + (X_v @ wv if n_v else 0.0)
        raw = drv * bst / den
        pred = np.clip(raw, 0.0, r_max)
        diff = pred - y_tr
        loss = float(np.mean(diff * diff)) + reg_e * float(np.dot(we, we) + np.dot(wl, wl)) + reg_v * float(np.dot(ws, ws) + np.dot(wv, wv))

        d_raw = (2.0 / n_pts) * diff * (((raw > 0.0) | (diff < 0.0)) & (raw < r_max))
        g_e = (X_e.T @ (d_raw * bst / den) + 2.0 * reg_e * we) if n_e else np.empty(0)
        g_l = (X_l.T @ (d_raw * bst / den) + 2.0 * reg_e * wl) if n_l else np.empty(0)
        g_s = (X_s.T @ (d_raw * drv / den) + 2.0 * reg_v * ws) if n_s else np.empty(0)
        g_v = (X_v.T @ (-d_raw * raw / den) + 2.0 * reg_v * wv) if n_v else np.empty(0)
        return loss, np.concatenate([g_e, g_l, g_s, g_v])

    x0 = np.concatenate([
        w_pre[:n_e],
        w_pre[n_e : n_e + n_l],
        np.full(n_s, 0.5),
        np.full(n_v, 0.4),
    ])
    bounds = (
        [(0.0, 500.0)] * n_e
        + [(0.0, 250.0)] * n_l
        + [(0.0, 8.0)] * n_s
        + [(0.0, 12.0)] * n_v
    )
    res = minimize(_val_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 90})
    if res.x is None or not np.all(np.isfinite(res.x)) or not math.isfinite(float(res.fun)):
        raise RuntimeError(f"Pathway optimization failed for {mod_ids[target_idx]} (status={res.status}, message={res.message!r}).")
    th = res.x
    we = th[:n_e]
    wl = th[n_e : n_e + n_l]
    ws = th[n_e + n_l : n_e + n_l + n_s]
    wv = th[n_e + n_l + n_s :]

    # Prune tiny weights so every emitted rule is meaningful and readable
    exc_rules = [(mod_ids[j], round(float(w), 2)) for j, w in zip(exc_set, we) if w >= 3.0]
    latch_rules = [(int(q), round(float(w), 2)) for q, w in zip(latch_set, wl) if w >= 2.0]
    syn_rules = [(mod_ids[a], mod_ids[b], round(float(w), 3)) for (a, b), w in zip(syn_pairs, ws) if w >= 0.08]
    veto_rules = [(mod_ids[j], round(float(w), 3)) for j, w in zip(veto_set, wv) if w >= 0.08]

    return {
        "r_max": round(r_max, 1),
        "exc_drivers": exc_rules,
        "latch_drivers": latch_rules,
        "synergies": syn_rules,
        "vetoes": veto_rules,
    }


def _eval_pathway_target_vec(spec: dict, S_mat: np.ndarray, A_mat: np.ndarray, id_to_idx: Dict[str, int]) -> np.ndarray:
    drv = np.zeros(len(S_mat), dtype=np.float64)
    for mid, w in spec["exc_drivers"]:
        drv += w * S_mat[:, id_to_idx[mid]]
    for q, w in spec["latch_drivers"]:
        drv += w * (A_mat[:, q] / 100.0)
    bst = np.ones(len(S_mat), dtype=np.float64)
    for ma, mb, w in spec["synergies"]:
        bst += w * S_mat[:, id_to_idx[ma]] * S_mat[:, id_to_idx[mb]]
    den = np.ones(len(S_mat), dtype=np.float64)
    for mv, w in spec["vetoes"]:
        den += w * S_mat[:, id_to_idx[mv]]
    return np.clip(drv * bst / den, 0.0, spec["r_max"])


def _classify_pathway_role(
    lesion_frac: float,
    n_bottleneck: int,
    tau_rise: float,
    n_vetoes: int,
    n_synergies: int,
    n_persistent_latches: int,
) -> str:
    """Assign a strictly blind computational role label consistent with emitted wiring + dynamics."""
    if lesion_frac >= 0.85 and n_bottleneck <= 20 and tau_rise <= 6.5:
        return "fast_reflex"
    if n_synergies > 0:
        return "synergy_integrator"
    if n_persistent_latches > 0:
        return "persistent_modulated_pathway" if lesion_frac >= 0.50 else "recurrent_modulated_relay"
    if n_vetoes >= 2 and lesion_frac >= 0.50:
        return "veto_gated_pathway"
    if lesion_frac < 0.30:
        return "direct_feedforward"
    return "multimodal_relay"


def _build_semantic_brain_source(
    mod_ids: List[str],
    pathway_specs: List[dict],
    latch_specs: List[dict],
    ring_specs: List[dict],
    norm_specs: List[dict],
) -> str:
    """Emit a clean, human-readable, equation-only Python module (`blind_semantic_brain.py`)."""
    for mid in mod_ids:
        _validate_ident(mid, "module_id")

    validated_latches: List[dict] = []
    for ls in latch_specs:
        oid = _validate_ident(ls["organ_id"], "latch.organ_id")
        role = _validate_ident(ls.get("role", "persistent_bistable_latch"), "latch.role")
        exc_d = [(_validate_ident(m, "latch.exc_driver"), _validate_finite(w, "latch.exc_w", 0.0)) for m, w in ls["exc_drivers"]]
        rst_d = [(_validate_ident(m, "latch.reset_driver"), _validate_finite(w, "latch.rst_w", 0.0)) for m, w in ls["reset_drivers"]]
        validated_latches.append({
            "organ_id": oid,
            "role": role,
            "hysteresis_hz": _validate_finite(ls["hysteresis_hz"], "latch.hyst"),
            "tau_ms": _validate_finite(ls["tau_ms"], "latch.tau", 1e-3),
            "g_fb": _validate_finite(ls["g_fb"], "latch.g_fb", 0.0),
            "theta": _validate_finite(ls["theta"], "latch.theta", 1e-3),
            "bias": _validate_finite(ls["bias"], "latch.bias", 0.0),
            "exc_drivers": exc_d,
            "reset_drivers": rst_d,
        })

    validated_rings: List[dict] = []
    for rs in ring_specs:
        validated_rings.append({
            "organ_id": _validate_ident(rs["organ_id"], "ring.organ_id"),
            "n_nodes": _require_exact_int(rs["n_nodes"], "ring.n_nodes"),
            "circular_tracking_r": _validate_finite(rs["circular_tracking_r"], "ring.r"),
            "bump_persist": _validate_finite(rs["bump_persist"], "ring.persist", 0.0),
            "readout_amp_hz": _validate_finite(rs["readout_amp_hz"], "ring.amp", 0.0),
            "readout_offset_hz": _validate_finite(rs["readout_offset_hz"], "ring.off"),
            "preferred_phi": _validate_finite(rs["preferred_phi"], "ring.phi"),
        })

    validated_norms: List[dict] = []
    for ns in norm_specs:
        validated_norms.append({
            "organ_id": _validate_ident(ns["organ_id"], "normalizer.organ_id"),
            "role": _validate_ident(ns["role"], "normalizer.role"),
            "n_inh": _require_exact_int(ns["n_inh"], "norm.n_inh"),
            "n_partners": _require_exact_int(ns["n_partners"], "norm.n_partners"),
            "expansion_ratio": _validate_finite(ns["expansion_ratio"], "norm.exp", 0.0),
            "ko_gain_explosion": _validate_finite(ns["ko_gain_explosion"], "norm.ko", 0.0),
            "intact_sparseness": _validate_finite(ns["intact_sparseness"], "norm.sp", 0.0),
        })

    validated_pathways: List[dict] = []
    for ps in pathway_specs:
        mid = _validate_ident(ps["module_id"], "pathway.module_id")
        role = _validate_ident(ps["role"], "pathway.role")
        exc_d = [(_validate_ident(m, "pathway.exc"), _validate_finite(w, "pathway.exc_w", 0.0)) for m, w in ps["exc_drivers"]]
        lat_d = [(_validate_ident(l, "pathway.latch"), _validate_finite(w, "pathway.lat_w", 0.0)) for l, w in ps["latch_drivers"]]
        syn_d = [(_validate_ident(a, "pathway.syn_a"), _validate_ident(b, "pathway.syn_b"), _validate_finite(w, "pathway.syn_w", 0.0)) for a, b, w in ps["synergies"]]
        vet_d = [(_validate_ident(v, "pathway.veto"), _validate_finite(w, "pathway.vet_w", 0.0)) for v, w in ps["vetoes"]]
        shb_d = [(_validate_ident(p, "pathway.shared"), _validate_finite(f, "pathway.shb_f", 0.0)) for p, f in ps["shared_bottlenecks"]]
        validated_pathways.append({
            "module_id": mid,
            "role": role,
            "lesion_drop_frac": _validate_finite(ps["lesion_drop_frac"], "pw.drop", 0.0),
            "r_max_hz": _validate_finite(ps["r_max_hz"], "pw.rmax", 0.0),
            "tau_rise_ms": _validate_finite(ps["tau_rise_ms"], "pw.tr", 1e-3),
            "tau_fall_ms": _validate_finite(ps["tau_fall_ms"], "pw.tf", 1e-3),
            "exc_drivers": exc_d,
            "latch_drivers": lat_d,
            "synergies": syn_d,
            "vetoes": vet_d,
            "shared_bottlenecks": shb_d,
        })

    def _emit_sum(var_name: str, terms: List[str], base: Optional[str] = None, per_line: int = 3) -> List[str]:
        all_terms = ([base] if base is not None else []) + terms
        if not all_terms:
            return [f"    {var_name} = 0.0"]
        if len(all_terms) <= per_line:
            return [f"    {var_name} = " + " + ".join(all_terms)]
        out_l = [f"    {var_name} = ("]
        for i in range(0, len(all_terms), per_line):
            chunk = " + ".join(all_terms[i:i + per_line])
            prefix = "        " if i == 0 else "        + "
            out_l.append(f"{prefix}{chunk}")
        out_l.append("    )")
        return out_l

    def _short_terms(terms: List[Tuple[str, float]], limit: int = 4) -> str:
        if not terms:
            return "0"
        parts = [f"{w:g}*{m}" for m, w in terms[:limit]]
        if len(terms) > limit:
            parts.append(f"+{len(terms) - limit} more")
        return " + ".join(parts)

    latch_ids_list = [ls["organ_id"] for ls in validated_latches]
    lines: List[str] = [
        '#!/usr/bin/env python3',
        '"""AUTO-GENERATED STRICTLY BLIND COMPUTATIONAL-SEMANTIC BRAIN (`BlindSemanticBrain`).',
        '',
        'Generated automatically by `decompilers/blind/stage6_blind_semantic_compiler.py` strictly',
        'blindly from anonymous graph topology (Stage 1), dynamical probing (Stage 2), symbolic laws',
        '(Stage 3), and 260 train + 40 internal-validation teacher rollouts on `BlindConnectomeOracle`',
        '— ZERO biological labels, ZERO dense matrices, ZERO weight lists, ZERO NMF/polynomial arrays.',
        '',
        'Every circuit is represented as an explicit scalar Python equation and typed organ:',
        '  - `BistableLatch`       : Hill/saddle-node persistent memory latches',
        '  - `RingIntegrator`      : S^1 angular phase integrators with cosine readouts',
        '  - `DivisiveNormalizer`  : Inhibitory gain-control normalisers with KO explosion law',
        '  - `SensorimotorPathway` : Role-classified pathways (`drive * synergy / veto`)',
        '"""',
        'from __future__ import annotations',
        '',
        'from dataclasses import dataclass',
        'import math',
        'from math import cos, exp, pi',
        'import threading',
        'from typing import Callable, Dict, List, Optional, Set, Tuple',
        '',
        f'MODULE_IDS: List[str] = {json.dumps(mod_ids)}',
        f'LATCH_IDS: List[str] = {json.dumps(latch_ids_list)}',
        f'TAU_IN_MS: float = {TAU_IN_MS}',
        f'K_HALF_SAT: float = {K_HALF_SAT}',
        '',
        '',
        '# =============================================================================',
        '# 1. Typed Computational Organ Primitives (Canonical Normal Forms)',
        '# =============================================================================',
        '',
        '@dataclass',
        'class BistableLatch:',
        '    """Canonical Hill/saddle-node persistent bistable attractor (`tau dx/dt = -x + g*x^3/(x^3+th^3) + drive`)."""',
        '    organ_id: str',
        '    role: str',
        '    hysteresis_hz: float',
        '    tau_ms: float',
        '    g_fb: float',
        '    theta: float',
        '    bias: float',
        '    drive_fn: Callable[[Dict[str, float]], Tuple[float, float]]',
        '    equation: str',
        '    state: float = 0.0',
        '',
        '    def reset(self) -> None:',
        '        self.state = 0.0',
        '',
        '    def step(self, sat_ports: Dict[str, float], dt_ms: float) -> float:',
        '        if not math.isfinite(dt_ms) or dt_ms < 0.0:',
        '            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")',
        '        if not math.isfinite(self.state):',
        '            raise ValueError(f"Non-finite latch state in {self.organ_id}: {self.state!r}")',
        '        u: Dict[str, float] = {}',
        '        for m in MODULE_IDS:',
        '            v = float(sat_ports.get(m, 0.0))',
        '            if not math.isfinite(v):',
        '                raise ValueError(f"Non-finite sat_ports[{m!r}]={v!r} in latch {self.organ_id}.")',
        '            u[m] = v',
        '        exc, rst = self.drive_fn(u)',
        '        if not (math.isfinite(exc) and math.isfinite(rst)) or rst < -1.0 + 1e-9:',
        '            raise ValueError(f"Invalid latch drive/reset ({exc!r}, {rst!r}) in {self.organ_id}.")',
        '        if dt_ms == 0.0:',
        '            return self.state',
        '        net = max(0.0, exc - self.bias)',
        '        inv_shunt = 1.0 / (1.0 + rst)',
        '        n_sub = max(1, int(math.ceil(dt_ms / 2.0)))',
        '        dt_sub = dt_ms / float(n_sub)',
        '        thr3 = (self.theta ** 3) + 1e-9',
        '        x = self.state',
        '        for _ in range(n_sub):',
        '            x3 = x * x * x',
        '            fb = (self.g_fb * x3 / (x3 + thr3)) * inv_shunt',
        '            x_next = x + (dt_sub / self.tau_ms) * (-x + fb + net - rst)',
        '            if not math.isfinite(x_next):',
        '                raise ValueError(f"Non-finite latch update in {self.organ_id}.")',
        '            x = max(0.0, min(4.2, x_next))',
        '        self.state = x',
        '        return self.state',
        '',
        '',
        '@dataclass',
        'class RingIntegrator:',
        '    """S^1 circular manifold integrator with phase state `phi` and cosine readout."""',
        '    organ_id: str',
        '    role: str',
        '    n_nodes: int',
        '    circular_tracking_r: float',
        '    bump_persist: float',
        '    readout_amp_hz: float',
        '    readout_offset_hz: float',
        '    preferred_phi: float = 0.0',
        '    phi: float = 0.0',
        '    amplitude: float = 0.0',
        '',
        '    def reset(self) -> None:',
        '        self.phi = 0.0',
        '        self.amplitude = 0.0',
        '',
        '    def step(self, omega_rad_s: float = 0.0, kick_phi: Optional[float] = None, kick_strength: float = 0.0, dt_ms: float = 1.0) -> float:',
        '        if not math.isfinite(omega_rad_s):',
        '            raise ValueError(f"Non-finite omega_rad_s: {omega_rad_s!r}")',
        '        if not math.isfinite(kick_strength):',
        '            raise ValueError(f"Non-finite kick_strength: {kick_strength!r}")',
        '        if kick_phi is not None and not math.isfinite(kick_phi):',
        '            raise ValueError(f"Non-finite kick_phi: {kick_phi!r}")',
        '        if not math.isfinite(dt_ms) or dt_ms < 0.0:',
        '            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")',
        '        if dt_ms == 0.0:',
        '            return self.readout_hz()',
        '        if kick_phi is not None and kick_strength > 0.0:',
        '            new_phi = ((kick_phi + pi) % (2.0 * pi)) - pi',
        '            if not math.isfinite(new_phi):',
        '                raise ValueError(f"Non-finite kick phase update: kick_phi={kick_phi!r}")',
        '            self.phi = new_phi',
        '            self.amplitude = min(1.0, max(self.amplitude, kick_strength))',
        '        else:',
        '            delta_phi = omega_rad_s * (dt_ms * 1e-3)',
        '            new_phi = ((self.phi + delta_phi + pi) % (2.0 * pi)) - pi',
        '            if not (math.isfinite(delta_phi) and math.isfinite(new_phi)):',
        '                raise ValueError(f"Non-finite ring phase increment: omega={omega_rad_s!r}, dt_ms={dt_ms!r}")',
        '            self.phi = new_phi',
        '            tau_decay = max(10.0, -100.0 / math.log(max(min(self.bump_persist, 0.99), 0.01)))',
        '            self.amplitude *= exp(-dt_ms / tau_decay)',
        '        return self.readout_hz()',
        '',
        '    def readout_hz(self, probe_phi: Optional[float] = None) -> float:',
        '        p = self.preferred_phi if probe_phi is None else probe_phi',
        '        if not math.isfinite(p):',
        '            raise ValueError(f"Non-finite probe_phi: {p!r}")',
        '        return max(0.0, self.amplitude * (self.readout_amp_hz * cos(self.phi - p) + self.readout_offset_hz))',
        '',
        '',
        '@dataclass',
        'class DivisiveNormalizer:',
        '    """High-dimensional inhibitory gain-control loop (`y = g0 * u / (k + u + beta * gain_inh * u)`)."""',
        '    organ_id: str',
        '    role: str',
        '    n_inh: int',
        '    n_partners: int',
        '    expansion_ratio: float',
        '    ko_gain_explosion: float',
        '    intact_sparseness: float',
        '    g0: float = 10.0',
        '    k_half: float = 0.35',
        '',
        '    def evaluate_hz(self, drive_hz: float, silenced: bool = False) -> float:',
        '        d = float(drive_hz)',
        '        if not math.isfinite(d):',
        '            raise ValueError(f"Non-finite drive_hz: {drive_hz!r}")',
        '        u = max(0.0, d) / 100.0',
        '        # Fit beta so KO / intact ratio equals ko_gain_explosion at the 100 Hz reference drive (u=1.0).',
        '        beta = 0.0 if silenced else max(0.0, (self.ko_gain_explosion - 1.0) * (1.0 + self.k_half))',
        '        return self.g0 * u / (self.k_half + (1.0 + beta) * u + 1e-9)',
        '',
        '',
        '@dataclass',
        'class SensorimotorPathway:',
        '    """Role-classified pathway driven by an explicit scalar target equation."""',
        '    module_id: str',
        '    role: str',
        '    lesion_drop_frac: float',
        '    r_max_hz: float',
        '    tau_rise_ms: float',
        '    tau_fall_ms: float',
        '    target_fn: Callable[[Dict[str, float], Dict[str, float], Set[str]], float]',
        '    equation: str',
        '    rate_hz: float = 0.0',
        '',
        '    def reset(self) -> None:',
        '        self.rate_hz = 0.0',
        '',
        '    def target_hz(self, sat_ports: Dict[str, float], latch_states: Dict[str, float], silenced: Set[str]) -> float:',
        '        u: Dict[str, float] = {}',
        '        for m in MODULE_IDS:',
        '            v = float(sat_ports.get(m, 0.0))',
        '            if not math.isfinite(v):',
        '                raise ValueError(f"Non-finite sat_ports[{m!r}]={v!r} in pathway {self.module_id}.")',
        '            u[m] = v',
        '        x: Dict[str, float] = {}',
        '        for lid in LATCH_IDS:',
        '            v = float(latch_states.get(lid, 0.0))',
        '            if not math.isfinite(v):',
        '                raise ValueError(f"Non-finite latch_states[{lid!r}]={v!r} in pathway {self.module_id}.")',
        '            x[lid] = v',
        '        tgt = self.target_fn(u, x, silenced)',
        '        if not math.isfinite(tgt):',
        '            raise ValueError(f"Non-finite pathway target in {self.module_id}.")',
        '        return tgt',
        '',
        '    def step(self, sat_ports: Dict[str, float], latch_states: Dict[str, float], silenced: Set[str], dt_ms: float) -> float:',
        '        if not math.isfinite(dt_ms) or dt_ms < 0.0:',
        '            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")',
        '        if dt_ms == 0.0:',
        '            return self.rate_hz',
        '        tgt = self.target_hz(sat_ports, latch_states, silenced)',
        '        tau = self.tau_rise_ms if tgt >= self.rate_hz else self.tau_fall_ms',
        '        a = exp(-dt_ms / tau)',
        '        self.rate_hz = a * self.rate_hz + (1.0 - a) * tgt',
        '        return self.rate_hz',
        '',
        '',
        '# =============================================================================',
        '# 2. Auto-Discovered Scalar Circuit Equations (Zero Weight Lists)',
        '# =============================================================================',
        '',
    ]

    # Emit explicit scalar drive/reset equations for every bistable latch
    for ls in validated_latches:
        oid = ls["organ_id"]
        exc_terms = [f'{w!r} * u[{m!r}]' for m, w in ls["exc_drivers"]]
        rst_terms = [f'{w!r} * u[{m!r}]' for m, w in ls["reset_drivers"]]
        lines.append(f'def _latch_{oid}_drive(u: Dict[str, float]) -> Tuple[float, float]:')
        lines.extend(_emit_sum("exc", exc_terms))
        lines.extend(_emit_sum("rst", rst_terms))
        lines.append('    return exc, rst')
        lines.append('')

    # Emit explicit scalar target equations for every sensorimotor pathway
    for ps in validated_pathways:
        mid = ps["module_id"]
        drop = ps["lesion_drop_frac"]
        rmax = ps["r_max_hz"]
        drive_terms = [f'{w!r} * u[{m!r}]' for m, w in ps["exc_drivers"]] + [f'{w!r} * x[{lid!r}]' for lid, w in ps["latch_drivers"]]
        syn_terms = [f'{w!r} * u[{a!r}] * u[{b!r}]' for a, b, w in ps["synergies"]]
        vet_terms = [f'{w!r} * u[{v!r}]' for v, w in ps["vetoes"]]
        lines.append(f'def _pathway_{mid}_target_hz(u: Dict[str, float], x: Dict[str, float], silenced: Set[str]) -> float:')
        lines.extend(_emit_sum("drive", drive_terms))
        if syn_terms:
            lines.extend(_emit_sum("synergy", syn_terms, base="1.0"))
        if vet_terms:
            lines.extend(_emit_sum("veto", vet_terms, base="1.0"))
        if syn_terms and vet_terms:
            raw_expr = "drive * synergy / veto"
        elif syn_terms:
            raw_expr = "drive * synergy"
        elif vet_terms:
            raw_expr = "drive / veto"
        else:
            raw_expr = "drive"
        lines.append(f'    tgt = max(0.0, min({rmax!r}, {raw_expr}))')
        # Single-KO attenuation: self-lesion first, then shared-bottleneck peers sorted by descending overlap
        peers_sorted = sorted(
            ((p, min(drop, f)) for p, f in ps["shared_bottlenecks"] if min(drop, f) > 0.0),
            key=lambda kv: (-kv[1], kv[0]),
        )
        ko_branches: List[Tuple[str, float]] = []
        if drop > 0.0:
            ko_branches.append((mid, drop))
        ko_branches.extend(peers_sorted)
        for bi, (ko_m, ko_drop) in enumerate(ko_branches):
            kw = "if" if bi == 0 else "elif"
            scale = max(0.0, round(1.0 - ko_drop, 6))
            lines.append(f'    {kw} {ko_m!r} in silenced:')
            lines.append(f'        tgt *= {scale!r}')
        lines.append('    return tgt')
        lines.append('')

    lines.extend([
        '# =============================================================================',
        '# 3. Auto-Discovered Blind Computational Brain (Typed Organ Assembly)',
        '# =============================================================================',
        '',
        'class BlindSemanticBrain:',
        '    """Strictly blind, equation-only computational-semantic fly brain (zero biological labels)."""',
        '',
        '    def __init__(self):',
        '        self.latches: Dict[str, BistableLatch] = {',
    ])

    for ls in validated_latches:
        oid = ls["organ_id"]
        eq_str = f"exc={_short_terms(ls['exc_drivers'])}; reset={_short_terms(ls['reset_drivers'])}"
        lines.append(
            f'            {oid!r}: BistableLatch('
            f'organ_id={oid!r}, role={ls["role"]!r}, '
            f'hysteresis_hz={ls["hysteresis_hz"]!r}, tau_ms={ls["tau_ms"]!r}, '
            f'g_fb={ls["g_fb"]!r}, theta={ls["theta"]!r}, bias={ls["bias"]!r}, '
            f'drive_fn=_latch_{oid}_drive, equation={eq_str!r}),'
        )
    lines.append('        }')
    lines.append('        self.rings: Dict[str, RingIntegrator] = {')
    for rs in validated_rings:
        oid = rs["organ_id"]
        lines.append(
            f'            {oid!r}: RingIntegrator('
            f'organ_id={oid!r}, role={"s1_ring_integrator"!r}, '
            f'n_nodes={rs["n_nodes"]!r}, circular_tracking_r={rs["circular_tracking_r"]!r}, '
            f'bump_persist={rs["bump_persist"]!r}, readout_amp_hz={rs["readout_amp_hz"]!r}, '
            f'readout_offset_hz={rs["readout_offset_hz"]!r}, preferred_phi={rs["preferred_phi"]!r}),'
        )
    lines.append('        }')
    lines.append('        self.normalizers: Dict[str, DivisiveNormalizer] = {')
    for ns in validated_norms:
        oid = ns["organ_id"]
        lines.append(
            f'            {oid!r}: DivisiveNormalizer('
            f'organ_id={oid!r}, role={ns["role"]!r}, '
            f'n_inh={ns["n_inh"]!r}, n_partners={ns["n_partners"]!r}, '
            f'expansion_ratio={ns["expansion_ratio"]!r}, ko_gain_explosion={ns["ko_gain_explosion"]!r}, '
            f'intact_sparseness={ns["intact_sparseness"]!r}),'
        )
    lines.append('        }')
    lines.append('        self.pathways: Dict[str, SensorimotorPathway] = {')
    for ps in validated_pathways:
        mid = ps["module_id"]
        all_drv = ps["exc_drivers"] + ps["latch_drivers"]
        eq_parts = [f"drive=({_short_terms(all_drv)})"]
        if ps["synergies"]:
            eq_parts.append("synergy=(" + " + ".join(f"{w:g}*{a}*{b}" for a, b, w in ps["synergies"]) + ")")
        if ps["vetoes"]:
            eq_parts.append(f"veto=(1 + {_short_terms(ps['vetoes'])})")
        eq_str = " | ".join(eq_parts)
        lines.append(
            f'            {mid!r}: SensorimotorPathway('
            f'module_id={mid!r}, role={ps["role"]!r}, '
            f'lesion_drop_frac={ps["lesion_drop_frac"]!r}, r_max_hz={ps["r_max_hz"]!r}, '
            f'tau_rise_ms={ps["tau_rise_ms"]!r}, tau_fall_ms={ps["tau_fall_ms"]!r}, '
            f'target_fn=_pathway_{mid}_target_hz, equation={eq_str!r}),'
        )
    lines.extend([
        '        }',
        '        self._run_lock = threading.Lock()',
        '        self._reset_unlocked()',
        '',
        '    def _reset_unlocked(self) -> None:',
        '        self.u_filt: Dict[str, float] = {m: 0.0 for m in MODULE_IDS}',
        '        self.rates: Dict[str, float] = {m: 0.0 for m in MODULE_IDS}',
        '        for latch in self.latches.values():',
        '            latch.reset()',
        '        for ring in self.rings.values():',
        '            ring.reset()',
        '        for pw in self.pathways.values():',
        '            pw.reset()',
        '',
        '    def reset(self) -> None:',
        '        if not self._run_lock.acquire(blocking=False):',
        '            raise RuntimeError("Cannot call reset() while BlindSemanticBrain rollout is active.")',
        '        try:',
        '            self._reset_unlocked()',
        '        finally:',
        '            self._run_lock.release()',
        '',
        '    def _validate_silenced(self, silenced_modules: Optional[Set[str]]) -> Set[str]:',
        '        sil = set(silenced_modules) if silenced_modules else set()',
        '        if len(sil) > 1:',
        '            raise ValueError("BlindSemanticBrain KO attenuation is calibrated for single-module knockouts (len(silenced_modules) <= 1).")',
        '        unknown_sil = sorted(m for m in sil if m not in self.pathways)',
        '        if unknown_sil:',
        '            raise ValueError(f"Unknown silenced module ID(s): {unknown_sil}; expected subset of {MODULE_IDS}.")',
        '        return sil',
        '',
        '    def _step_unlocked(',
        '        self,',
        '        u_hz: Dict[str, float],',
        '        dt_ms: float = 1.0,',
        '        silenced_modules: Optional[Set[str]] = None,',
        '        ring_omega: Optional[Dict[str, float]] = None,',
        '        ring_kick: Optional[Dict[str, Tuple[float, float]]] = None,',
        '    ) -> Dict[str, float]:',
        '        sil = self._validate_silenced(silenced_modules)',
        '        if not math.isfinite(dt_ms) or dt_ms < 0.0:',
        '            raise ValueError(f"dt_ms must be finite and non-negative, got {dt_ms!r}.")',
        '        unknown_u = sorted(k for k in u_hz if k not in self.pathways)',
        '        if unknown_u:',
        '            raise ValueError(f"Unknown stimulus module ID(s): {unknown_u}; expected subset of {MODULE_IDS}.")',
        '        if ring_omega is not None:',
        '            unknown_ro = sorted(k for k in ring_omega if k not in self.rings)',
        '            if unknown_ro:',
        '                raise ValueError(f"Unknown ring_omega organ ID(s): {unknown_ro}; expected subset of {sorted(self.rings)}.")',
        '        if ring_kick is not None:',
        '            unknown_rk = sorted(k for k in ring_kick if k not in self.rings)',
        '            if unknown_rk:',
        '                raise ValueError(f"Unknown ring_kick organ ID(s): {unknown_rk}; expected subset of {sorted(self.rings)}.")',
        '        raw_in: Dict[str, float] = {}',
        '        for mid in MODULE_IDS:',
        '            val = float(u_hz.get(mid, 0.0))',
        '            if not math.isfinite(val):',
        '                raise ValueError(f"Non-finite input rate for {mid}: {val!r}")',
        '            raw_in[mid] = max(0.0, val)',
        '        ring_ctrl: Dict[str, Tuple[float, Optional[float], float]] = {}',
        '        for rid, ring in self.rings.items():',
        '            om = float((ring_omega or {}).get(rid, 0.0))',
        '            kp_raw, ks_raw = (ring_kick or {}).get(rid, (None, 0.0))',
        '            kp = None if kp_raw is None else float(kp_raw)',
        '            ks = float(ks_raw)',
        '            if not math.isfinite(om) or not math.isfinite(ks) or (kp is not None and not math.isfinite(kp)):',
        '                raise ValueError(f"Non-finite ring control for {rid}: omega={om!r}, kick=({kp!r}, {ks!r})")',
        '            if dt_ms > 0.0:',
        '                if kp is not None and ks > 0.0:',
        '                    if not math.isfinite(((kp + pi) % (2.0 * pi)) - pi):',
        '                        raise ValueError(f"Non-finite kick phase update for {rid}: kick_phi={kp!r}")',
        '                else:',
        '                    delta_phi = om * (dt_ms * 1e-3)',
        '                    if not (math.isfinite(delta_phi) and math.isfinite(((ring.phi + delta_phi + pi) % (2.0 * pi)) - pi)):',
        '                        raise ValueError(f"Non-finite ring phase increment for {rid}: omega={om!r}, dt_ms={dt_ms!r}")',
        '            ring_ctrl[rid] = (om, kp, ks)',
        '        if dt_ms == 0.0:',
        '            return dict(self.rates)',
        '        a_in = exp(-dt_ms / TAU_IN_MS)',
        '        sat_ports: Dict[str, float] = {}',
        '        for mid in MODULE_IDS:',
        '            self.u_filt[mid] = a_in * self.u_filt[mid] + (1.0 - a_in) * raw_in[mid]',
        '            u = self.u_filt[mid]',
        '            # Silencing acts on the interior bottleneck inside target_hz (not on upstream sensory ports)',
        '            sat_ports[mid] = u / (u + K_HALF_SAT)',
        '',
        '        # 1. Advance persistent bistable latches',
        '        latch_states = {lid: l.step(sat_ports, dt_ms) for lid, l in self.latches.items()}',
        '',
        '        # 2. Advance S^1 ring integrators',
        '        for rid, ring in self.rings.items():',
        '            om, kp, ks = ring_ctrl[rid]',
        '            ring.step(omega_rad_s=om, kick_phi=kp, kick_strength=ks, dt_ms=dt_ms)',
        '',
        '        # 3. Advance role-classified sensorimotor pathways',
        '        for mid in MODULE_IDS:',
        '            self.rates[mid] = self.pathways[mid].step(sat_ports, latch_states, sil, dt_ms)',
        '        return dict(self.rates)',
        '',
        '    def step(',
        '        self,',
        '        u_hz: Dict[str, float],',
        '        dt_ms: float = 1.0,',
        '        silenced_modules: Optional[Set[str]] = None,',
        '        ring_omega: Optional[Dict[str, float]] = None,',
        '        ring_kick: Optional[Dict[str, Tuple[float, float]]] = None,',
        '    ) -> Dict[str, float]:',
        '        if not self._run_lock.acquire(blocking=False):',
        '            raise RuntimeError("Re-entrant or concurrent step() on active BlindSemanticBrain is not allowed.")',
        '        try:',
        '            return self._step_unlocked(u_hz, dt_ms=dt_ms, silenced_modules=silenced_modules, ring_omega=ring_omega, ring_kick=ring_kick)',
        '        finally:',
        '            self._run_lock.release()',
        '',
        '    def run(self, T_ms: int, dt_bin_ms: int, stim_fn, silenced_modules: Optional[Set[str]] = None) -> List[List[float]]:',
        '        if isinstance(T_ms, bool) or not isinstance(T_ms, int) or T_ms <= 0:',
        '            raise ValueError(f"T_ms must be a positive integer, got {T_ms!r}.")',
        '        if isinstance(dt_bin_ms, bool) or not isinstance(dt_bin_ms, int) or dt_bin_ms <= 0:',
        '            raise ValueError(f"dt_bin_ms must be a positive integer, got {dt_bin_ms!r}.")',
        '        sil = self._validate_silenced(silenced_modules)',
        '        if not self._run_lock.acquire(blocking=False):',
        '            raise RuntimeError("Re-entrant or concurrent run() on active BlindSemanticBrain is not allowed.")',
        '        try:',
        '            self._reset_unlocked()',
        '            n_bins = T_ms // dt_bin_ms',
        '            acc = [[0.0] * len(MODULE_IDS) for _ in range(n_bins)]',
        '            for t in range(T_ms):',
        '                r = self._step_unlocked(stim_fn(t) or {}, dt_ms=1.0, silenced_modules=sil)',
        '                b = t // dt_bin_ms',
        '                if b < n_bins:',
        '                    for i, mid in enumerate(MODULE_IDS):',
        '                        acc[b][i] += r[mid] / float(dt_bin_ms)',
        '            return acc',
        '        finally:',
        '            self._run_lock.release()',
        '',
        '    def describe(self) -> str:',
        '        """Return a concise human-readable schematic of every discovered blind organ."""',
        '        out = [f"BlindSemanticBrain ({len(self.pathways)} pathways, {len(self.latches)} latches, {len(self.rings)} rings, {len(self.normalizers)} normalisers)"]',
        '        for lid, l in self.latches.items():',
        '            out.append(f"  [Latch] {lid}: hyst={l.hysteresis_hz:.0f}Hz | {l.equation}")',
        '        for rid, rg in self.rings.items():',
        '            out.append(f"  [Ring ] {rid}: n={rg.n_nodes}, circ_r={rg.circular_tracking_r:.3f}, readout=max(0, amp*({rg.readout_amp_hz:.1f}*cos(phi-{rg.preferred_phi:.2f})+{rg.readout_offset_hz:.1f}))Hz")',
        '        for nid, nm in self.normalizers.items():',
        '            out.append(f"  [Norm ] {nid} ({nm.role}): {nm.n_inh}->{nm.n_partners}n, KO={nm.ko_gain_explosion:.2f}x")',
        '        for mid, pw in self.pathways.items():',
        '            out.append(f"  [Path ] {mid} ({pw.role}, drop={pw.lesion_drop_frac*100:.0f}%): {pw.equation}")',
        '        return "\\n".join(out)',
        '',
        '',
        'if __name__ == "__main__":',
        '    b = BlindSemanticBrain()',
        '    print(b.describe())',
        '    tr = b.run(200, 20, lambda t: {"MOD_06": 160.0} if t >= 20 else {})',
        '    print("Self-test MOD_06 final Hz:", round(tr[-1][MODULE_IDS.index("MOD_06")], 2))',
    ])
    source_text = "\n".join(lines) + "\n"
    hits = audit_source(source_text, package_name="decompilers.blind")
    if hits:
        raise RuntimeError(f"Emitted BlindSemanticBrain failed static blindness check: {hits}")
    return source_text


def _stage_candidate_semantic_brain(source_text: str, out_path: Path) -> Tuple[Path, object, str]:
    """Write candidate source to a `.tmp` staging file (never matched by `*.py` scans) with 0644 permissions and load it once."""
    fd, tmp_name = tempfile.mkstemp(prefix=".blind_sem_cand_", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    mod_name = f"_blind_sem_cand_{os.getpid()}_{id(tmp_path)}"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(source_text)
        os.chmod(tmp_path, 0o644)
        cand_mod = load_emitted_semantic_brain(tmp_path, module_name=mod_name)
        _probe_inst = cand_mod.BlindSemanticBrain()
        _probe_inst.step({})
        return tmp_path, cand_mod, mod_name
    except Exception:
        sys.modules.pop(mod_name, None)
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def load_emitted_semantic_brain(path: Path, module_name: str = "blind_semantic_brain", source_text: Optional[str] = None):
    """Compile and execute exact verified source bytes directly (serialized per module_name, never touches `.pyc` caches)."""
    src = source_text if source_text is not None else path.read_text(encoding="utf-8")
    mod = types.ModuleType(module_name)
    mod.__file__ = str(path)
    with _LOAD_LOCK:
        prev = sys.modules.get(module_name)
        sys.modules[module_name] = mod
        try:
            code = compile(src, str(path), "exec")
            exec(code, mod.__dict__)
        except Exception:
            if sys.modules.get(module_name) is mod:
                if prev is None:
                    sys.modules.pop(module_name, None)
                else:
                    sys.modules[module_name] = prev
            raise
    return mod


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


def main():
    t0 = time.time()
    print("=" * 96)
    print("  STAGE 6B: Strictly Blind Computational-Semantic Decompiler (Typed Organs, Zero Arrays)")
    print("=" * 96, flush=True)

    s1_bytes = (RESULTS_DIR / "stage1_blind_circuits.json").read_bytes()
    s2_bytes = (RESULTS_DIR / "stage2_blind_topology.json").read_bytes()
    s3_bytes = (RESULTS_DIR / "stage3_symbolic_gp_results.json").read_bytes()
    s1_sha256 = hashlib.sha256(s1_bytes).hexdigest()
    s2_sha256 = hashlib.sha256(s2_bytes).hexdigest()
    s3_sha256 = hashlib.sha256(s3_bytes).hexdigest()
    s1 = json.loads(s1_bytes.decode("utf-8"))
    s2 = json.loads(s2_bytes.decode("utf-8"))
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
    for label_u, obj_u in (("stage1_blind_circuits", s1), ("stage2_blind_topology", s2), ("stage3_symbolic_gp_results", s3)):
        if "blind_graph_sha256" in obj_u:
            gh = obj_u["blind_graph_sha256"]
            if not isinstance(gh, str) or gh != graph_sha256:
                raise ValueError(f"{label_u} blind_graph_sha256 is malformed or does not match active blind graph.")
            upstream_prov[label_u] = "verified_graph_sha256"
        else:
            upstream_prov[label_u] = "legacy_unhashed_dimensions_checked_only"
    for label_u, obj_u in (("stage2", s2), ("stage3", s3)):
        if "upstream_artifact_sha256" in obj_u:
            up = obj_u["upstream_artifact_sha256"]
            if not isinstance(up, dict):
                raise ValueError(f"{label_u} upstream_artifact_sha256 must be a dict when present.")
            if "stage1_blind_circuits" in up:
                if not isinstance(up["stage1_blind_circuits"], str) or up["stage1_blind_circuits"] != s1_sha256:
                    raise ValueError(f"{label_u} upstream stage1_blind_circuits SHA-256 mismatch.")
            if label_u == "stage3" and "stage2_blind_topology" in up:
                if not isinstance(up["stage2_blind_topology"], str) or up["stage2_blind_topology"] != s2_sha256:
                    raise ValueError("stage3 upstream stage2_blind_topology SHA-256 mismatch.")

    mods = s1["sensorimotor_modules"]
    M = len(mods)
    mod_ids = [m["id"] for m in mods]
    if len(set(mod_ids)) != M:
        raise ValueError("stage1_blind_circuits.json contains duplicate sensorimotor module IDs.")
    id_to_idx = {mid: i for i, mid in enumerate(mod_ids)}
    mod_in = [_validate_json_indices(oracle, m["in_nodes"], f"{m['id']}.in_nodes") for m in mods]
    mod_bot = [_validate_json_indices(oracle, m["interior_bottleneck"], f"{m['id']}.interior_bottleneck") for m in mods]
    mod_out = [_validate_json_indices(oracle, m["out_nodes"], f"{m['id']}.out_nodes") for m in mods]
    mod_bot_sets = [set(int(x) for x in b.tolist()) for b in mod_bot]
    mod_lesion_frac = {m["id"]: round(m["lesion_drop_pct"] / 100.0, 4) for m in mods}

    # Sparse physical bottleneck containment between modules (replaces 320-float NMF overlap matrix!)
    shared_bot_map: Dict[str, List[Tuple[str, float]]] = {mid: [] for mid in mod_ids}
    for i in range(M):
        bi = mod_bot_sets[i]
        if not bi:
            continue
        for j in range(M):
            if i == j or not mod_bot_sets[j]:
                continue
            ov = len(bi & mod_bot_sets[j]) / float(len(bi))
            if ov >= 0.15:
                shared_bot_map[mod_ids[i]].append((mod_ids[j], round(ov * mod_lesion_frac[mod_ids[i]], 3)))

    # Stage 2A persistent bistable attractors (reject duplicate IDs and cross-validate against Stage 1)
    rec_map: Dict[str, np.ndarray] = {}
    for r in s1["recurrent_cores"]:
        rid = r["id"]
        if rid in rec_map:
            raise ValueError(f"stage1_blind_circuits.json contains duplicate recurrent_cores ID {rid!r}.")
        rec_map[rid] = _validate_json_indices(oracle, r["nodes"], f"{rid}.nodes")
    s1_inh_map: Dict[str, dict] = {}
    for x in s1["inhibitory_loops"]:
        xid = x["id"]
        if xid in s1_inh_map:
            raise ValueError(f"stage1_blind_circuits.json contains duplicate inhibitory_loops ID {xid!r}.")
        s1_inh_map[xid] = x
    s1_ring_map: Dict[str, dict] = {}
    for rg in s1["ring_communities"]:
        rgid = rg["id"]
        if rgid in s1_ring_map:
            raise ValueError(f"stage1_blind_circuits.json contains duplicate ring_communities ID {rgid!r}.")
        s1_ring_map[rgid] = rg

    seen_s2_rec = set()
    att_meta = []
    for r in s2["recurrent_topology"]:
        rid = r["id"]
        if rid in seen_s2_rec:
            raise ValueError(f"stage2_blind_topology.json contains duplicate recurrent_topology ID {rid!r}.")
        seen_s2_rec.add(rid)
        if rid not in rec_map or _require_exact_int(r["n_nodes"], f"{rid}.n_nodes") != len(rec_map[rid]):
            raise ValueError(f"Stage 2 recurrent_topology entry {rid!r} does not match Stage 1 recurrent_cores.")
        if r["dynamical_class"] == "persistent_bistable_attractor":
            att_meta.append(r)
    att_ids = [r["id"] for r in att_meta]
    att_nodes_list = [rec_map[aid] for aid in att_ids]
    Q_att = len(att_ids)

    # Stage 2B divisive normalizers / high-dim expanders (reject duplicates + validate against Stage 1)
    seen_s2_inh = set()
    norm_specs = []
    for x in s2["inhibitory_topology"]:
        xid = x["id"]
        if xid in seen_s2_inh:
            raise ValueError(f"stage2_blind_topology.json contains duplicate inhibitory_topology ID {xid!r}.")
        seen_s2_inh.add(xid)
        x_n_inh = _require_exact_int(x["n_inh"], f"{xid}.n_inh")
        x_n_part = _require_exact_int(x["n_partners"], f"{xid}.n_partners")
        if (
            xid not in s1_inh_map
            or x_n_inh != _require_exact_int(s1_inh_map[xid]["n_inh"], f"stage1.{xid}.n_inh")
            or x_n_part != _require_exact_int(s1_inh_map[xid]["n_partners"], f"stage1.{xid}.n_partners")
        ):
            raise ValueError(f"Stage 2 inhibitory_topology entry {xid!r} does not match Stage 1 inhibitory_loops.")
        if x["dynamical_class"] in ("sparse_high_dim_expander", "divisive_gain_normaliser"):
            norm_specs.append({
                "organ_id": xid,
                "role": x["dynamical_class"],
                "n_inh": x_n_inh,
                "n_partners": x_n_part,
                "expansion_ratio": round(float(x["expansion_ratio"]), 2),
                "ko_gain_explosion": round(float(x["ko_gain_explosion_ratio"]), 2),
                "intact_sparseness": round(float(x["intact_sparseness"]), 3),
            })

    # Stage 2C + 3C S^1 ring integrators (reject duplicates + validate against Stage 1 & 2)
    ring_s3_map: Dict[str, dict] = {}
    for r in s3.get("ring_phase_laws", []):
        rcid = r["circuit_id"]
        if rcid in ring_s3_map:
            raise ValueError(f"stage3_symbolic_gp_results.json contains duplicate ring_phase_laws circuit_id {rcid!r}.")
        ring_s3_map[rcid] = r
    seen_s2_ring = set()
    ring_specs = []
    for rg in s2["ring_topology"]:
        rgid = rg["id"]
        if rgid in seen_s2_ring:
            raise ValueError(f"stage2_blind_topology.json contains duplicate ring_topology ID {rgid!r}.")
        seen_s2_ring.add(rgid)
        rg_n_nodes = _require_exact_int(rg["n_nodes"], f"{rgid}.n_nodes")
        if rgid not in s1_ring_map or rg_n_nodes != _require_exact_int(s1_ring_map[rgid]["n_nodes"], f"stage1.{rgid}.n_nodes"):
            raise ValueError(f"Stage 2 ring_topology entry {rgid!r} does not match Stage 1 ring_communities.")
        if rg["dynamical_class"] == "s1_ring_with_phase_readout":
            if rgid not in ring_s3_map:
                raise RuntimeError(f"Missing Stage 3 ring phase readout law for discovered ring {rgid!r}.")
            expr = ring_s3_map[rgid]["python_expr"]
            phis = np.linspace(-math.pi, math.pi, 36, endpoint=False)
            vals_list = []
            for p in phis:
                raw_v = 100.0 * _safe_eval_math_expr(expr, {"cx": math.cos(p), "cy": math.sin(p)})
                if not math.isfinite(raw_v):
                    raise ValueError(f"Stage 3 GP ring readout for {rgid!r} produced non-finite value at phi={p}.")
                vals_list.append(max(0.0, raw_v))
            vals = np.array(vals_list, dtype=np.float64)
            c0 = float(vals.mean())
            c1 = float(2.0 * np.mean(vals * np.cos(phis)))
            s1_h = float(2.0 * np.mean(vals * np.sin(phis)))
            phi0 = float(math.atan2(s1_h, c1))
            amp0 = max(1.0, float(math.hypot(c1, s1_h)))
            # Fit the exact emitted rectified-cosine law `max(0, amp * cos(phi - pref_phi) + offset)` directly
            # so sharply thresholded/rectified tuning curves (negative offset) are matched without Fourier bias.
            def _ring_loss(p_vec: np.ndarray) -> float:
                pred_r = np.maximum(0.0, p_vec[0] * np.cos(phis - p_vec[2]) + p_vec[1])
                return float(np.mean((pred_r - vals) ** 2))
            best_ring = None
            best_ring_fun = math.inf
            peak_v = max(float(vals.max()), 10.0)
            for a_i, o_i in ((amp0, c0), (amp0 * 4.0, -amp0 * 3.0), (peak_v * 5.0, -peak_v * 4.0)):
                res_r = minimize(_ring_loss, np.array([a_i, o_i, phi0], dtype=np.float64), method="Nelder-Mead", options={"maxiter": 2000})
                if res_r.x is not None and np.all(np.isfinite(res_r.x)) and math.isfinite(float(res_r.fun)):
                    if float(res_r.fun) < best_ring_fun:
                        best_ring_fun = float(res_r.fun)
                        best_ring = res_r
            if best_ring is None:
                raise RuntimeError(f"RingIntegrator optimization failed for {rgid!r}: all starts produced non-finite objective/parameters.")
            a_fit = float(best_ring.x[0])
            o_fit = float(best_ring.x[1])
            ph_fit = float(best_ring.x[2])
            if a_fit < 0.0:
                a_fit = -a_fit
                ph_fit += math.pi
            ph_fit = ((ph_fit + math.pi) % (2.0 * math.pi)) - math.pi
            amp_hz = round(a_fit, 2)
            off_hz = round(o_fit, 2)
            pref_phi = round(ph_fit, 3)
            ring_specs.append({
                "organ_id": rg["id"],
                "n_nodes": int(rg["n_nodes"]),
                "circular_tracking_r": round(float(rg["circular_tracking_corr"]), 4),
                "bump_persist": round(float(rg["bump_persist_ratio"]), 4),
                "readout_amp_hz": amp_hz,
                "readout_offset_hz": off_hz,
                "preferred_phi": pref_phi,
                "readout_source": "stage3_gp_fit",
            })

    # Stage 2D causal vetoes, synergies, and solo matrix (require explicit axis binding against Stage 1!)
    mi = s2["module_interactions"]
    if "module_ids" not in mi:
        raise ValueError("Stage 2 module_interactions must explicitly include 'module_ids' to bind matrix axes.")
    if list(mi["module_ids"]) != mod_ids:
        raise ValueError(f"Stage 2 module_interactions.module_ids ({mi['module_ids']}) does not match Stage 1 module order ({mod_ids}).")
    solo_mat = np.array(mi["solo_matrix_hz"], dtype=np.float64)
    if solo_mat.shape != (M, M) or not np.all(np.isfinite(solo_mat)):
        raise ValueError(f"Stage 2 solo_matrix_hz must be finite ({M}, {M}), got shape={solo_mat.shape}.")
    vetoes_by_tgt: Dict[str, List[str]] = {mid: [] for mid in mod_ids}
    for v in mi["discovered_vetoes"]:
        if v["target"] not in vetoes_by_tgt or v["suppressor"] not in vetoes_by_tgt:
            raise ValueError(f"Stage 2 veto references unknown module ID: {v!r}.")
        if v["suppressor"] not in vetoes_by_tgt[v["target"]]:
            vetoes_by_tgt[v["target"]].append(v["suppressor"])
    synergies_by_tgt: Dict[str, List[Tuple[str, str]]] = {mid: [] for mid in mod_ids}
    for syn in mi["discovered_synergies"]:
        t, e = syn["target"], syn["enhancer"]
        if t not in synergies_by_tgt or e not in synergies_by_tgt:
            raise ValueError(f"Stage 2 synergy references unknown module ID: {syn!r}.")
        synergies_by_tgt[t].append((t, e))

    all_out = np.unique(np.concatenate(mod_out))
    out_map = {int(n): i for i, n in enumerate(all_out)}
    mod_out_loc = [np.array([out_map[int(n)] for n in mo.tolist()], dtype=np.int32) for mo in mod_out]
    all_att_flat = np.concatenate(att_nodes_list) if Q_att > 0 else np.empty(0, dtype=np.int32)
    rec_all_tr = np.concatenate([all_out, all_att_flat])
    n_out_tot = len(all_out)

    def _run_oracle_env(env_1ms: np.ndarray, dt_bin: int = 10, record_att: bool = False, silenced_mod_id: Optional[str] = None):
        T_ms = len(env_1ms)
        sil_idx = mod_bot[id_to_idx[silenced_mod_id]] if silenced_mod_id is not None else None

        def _ode_stim(t: int):
            row = env_1ms[t]
            act = np.flatnonzero(row > 0.0)
            if len(act) == 0:
                return None, None
            if len(act) == 1:
                mi_idx = int(act[0])
                return mod_in[mi_idx], np.full(len(mod_in[mi_idx]), float(row[mi_idx]), dtype=np.float32)
            acc: Dict[int, float] = {}
            for mi_idx in act:
                hz = float(row[int(mi_idx)])
                for n in mod_in[int(mi_idx)]:
                    ni = int(n)
                    if hz > acc.get(ni, 0.0):
                        acc[ni] = hz
            return np.array(list(acc.keys()), dtype=np.int32), np.array(list(acc.values()), dtype=np.float32)

        rec_arr = rec_all_tr if record_att else all_out
        raw = oracle.run_ode(T_ms, dt_bin, _ode_stim, rec_arr, silenced_idx=sil_idx)
        Y = np.zeros((raw.shape[0], M), dtype=np.float64)
        for i in range(M):
            Y[:, i] = raw[:, mod_out_loc[i]].mean(axis=1)
        if record_att:
            A_arr = np.zeros((raw.shape[0], Q_att), dtype=np.float64)
            off = n_out_tot
            for q in range(Q_att):
                sz = len(att_nodes_list[q])
                A_arr[:, q] = raw[:, off : off + sz].mean(axis=1)
                off += sz
            return Y, A_arr
        return Y

    # 1. Probe EXACT same 260 Train + 40 Internal Val blind trials (ZERO test contact!)
    print(f"  [1] Probing 260 Train + 40 Val blind trials (no NMF interior recording needed!)...", flush=True)
    dt_bin, T_cal = 10, 200
    n_b_tr = T_cal // dt_bin
    tr_envs = _generate_random_trials(260, M, seed=6001, T_ms=T_cal)
    val_envs = _generate_random_trials(40, M, seed=6002, T_ms=T_cal)

    S_tr_list, S_tr_1ms_list, Y_tr_list, A_tr_list = [], [], [], []
    for env in tr_envs:
        Y_t, A_t = _run_oracle_env(env, dt_bin=dt_bin, record_att=True)
        S_tr_list.append(_sat_mm(_filter_env_1ms(env, TAU_IN_MS, dt_bin)))
        S_tr_1ms_list.append(_sat_mm(_filter_env_1ms_steps(env, TAU_IN_MS)))
        Y_tr_list.append(Y_t)
        A_tr_list.append(A_t)

    S_val_list, S_val_1ms_list, Y_val_list, A_val_list = [], [], [], []
    for env in val_envs:
        Y_v, A_v = _run_oracle_env(env, dt_bin=dt_bin, record_att=True)
        S_val_list.append(_sat_mm(_filter_env_1ms(env, TAU_IN_MS, dt_bin)))
        S_val_1ms_list.append(_sat_mm(_filter_env_1ms_steps(env, TAU_IN_MS)))
        Y_val_list.append(Y_v)
        A_val_list.append(A_v)

    S_tr_cat = np.vstack(S_tr_list)
    Y_tr_cat = np.vstack(Y_tr_list)
    S_val_cat = np.vstack(S_val_list)
    Y_val_cat = np.vstack(Y_val_list)
    A_val_cat = np.vstack(A_val_list)

    # 2. Fit & validation-gate typed BistableLatch organs using exact emitted 1 ms bin-averaged dynamics
    raw_latches = []
    for q in range(Q_att):
        exc_l, inh_l, prm = _fit_semantic_latch(S_tr_cat, S_tr_1ms_list, A_tr_list, n_b_tr, q, mod_ids, dt_bin=dt_bin)
        raw_latches.append({
            "organ_id": att_ids[q],
            "hysteresis_hz": round(float(att_meta[q]["hysteresis_gap_hz"]), 1),
            "exc_drivers": exc_l,
            "reset_drivers": inh_l,
            **prm,
        })

    _, A_sim_val_bin_raw = _sim_semantic_latches_1ms(S_val_1ms_list, raw_latches, id_to_idx, dt_bin=dt_bin)
    A_sim_val_raw = np.vstack(A_sim_val_bin_raw)
    kept_latches: List[dict] = []
    latch_r2s = []
    for q in range(Q_att):
        yt, yp = A_val_cat[:, q], A_sim_val_raw[:, q]
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        r2 = 1.0 - float(np.sum((yt - yp) ** 2)) / (ss_tot + 1e-9) if ss_tot > 10.0 else -1.0
        latch_r2s.append((att_ids[q], round(r2, 3), raw_latches[q]["role"]))
        if r2 >= 0.55 and raw_latches[q]["exc_drivers"]:
            kept_latches.append(raw_latches[q])
    print(f"  [2] Validation-gated BistableLatch organs: {[l['organ_id'] for l in kept_latches]} ({len(kept_latches)}/{Q_att}) | val R^2={latch_r2s}", flush=True)

    if kept_latches:
        A_sim_tr_1ms, A_sim_tr_bin = _sim_semantic_latches_1ms(S_tr_1ms_list, kept_latches, id_to_idx, dt_bin=dt_bin)
        A_sim_val_1ms, _ = _sim_semantic_latches_1ms(S_val_1ms_list, kept_latches, id_to_idx, dt_bin=dt_bin)
        A_sim_tr = np.vstack(A_sim_tr_bin)
    else:
        A_sim_tr = np.zeros((len(S_tr_cat), 0))
        A_sim_tr_1ms = [np.zeros((T_cal, 0), dtype=np.float64) for _ in tr_envs]
        A_sim_val_1ms = [np.zeros((T_cal, 0), dtype=np.float64) for _ in val_envs]

    # 3. Fit typed SensorimotorPathway organs (select compact sparsity budget on Internal Val penalized score
    #    evaluated with the EXACT emitted 1 ms bin-averaged dynamics!)
    print("  [3] Fitting typed SensorimotorPathway organs (`drive * synergy / (1 + veto)`) on Train + Val score...", flush=True)
    best_score = float("inf")
    best_bundle = None
    val_sweep = []
    n_b_val = T_cal // dt_bin
    S_tr_1ms_cat = np.vstack(S_tr_1ms_list)
    A_tr_1ms_cat = np.vstack(A_sim_tr_1ms)
    S_val_1ms_cat = np.vstack(S_val_1ms_list)
    A_val_1ms_cat = np.vstack(A_sim_val_1ms)
    for k_exc_ex, k_vet_ex in ((3, 3), (5, 4), (7, 5), (9, 6)):
        specs_i, taus_i, vp_cols = [], [], []
        for i in range(M):
            mid = mod_ids[i]
            sp_i = _fit_semantic_pathway(
                i, mod_ids, S_tr_cat, A_sim_tr, Y_tr_cat[:, i],
                vetoes_by_tgt[mid], synergies_by_tgt[mid], solo_mat[:, i],
                k_exc_extra=k_exc_ex, k_veto_extra=k_vet_ex,
            )
            tgt_tr_1ms = _eval_pathway_target_vec(sp_i, S_tr_1ms_cat, A_tr_1ms_cat, id_to_idx).reshape(len(tr_envs), T_cal)
            y_tr_i = Y_tr_cat[:, i].reshape(len(tr_envs), n_b_tr)
            tr_ms, tf_ms = _fit_asym_tau_1ms(y_tr_i, tgt_tr_1ms, dt_bin=dt_bin)
            specs_i.append(sp_i)
            taus_i.append((tr_ms, tf_ms))

            # Exact emitted 1 ms bin-averaged validation rollout
            tgt_val_1ms = _eval_pathway_target_vec(sp_i, S_val_1ms_cat, A_val_1ms_cat, id_to_idx)
            ar, af = math.exp(-1.0 / tr_ms), math.exp(-1.0 / tf_ms)
            pred_v = np.zeros(len(Y_val_cat), dtype=np.float64)
            for tv in range(len(val_envs)):
                s = 0.0
                off_t = tv * T_cal
                off_b = tv * n_b_val
                for b in range(n_b_val):
                    b_sum = 0.0
                    base_t = off_t + b * dt_bin
                    for dt_i in range(dt_bin):
                        u = float(tgt_val_1ms[base_t + dt_i])
                        a = ar if u >= s else af
                        s = a * s + (1.0 - a) * u
                        b_sum += s
                    pred_v[off_b + b] = b_sum / float(dt_bin)
            vp_cols.append(pred_v)

        vp_cat = np.column_stack(vp_cols)
        val_mse = float(np.mean((Y_val_cat - vp_cat) ** 2))
        val_r = _safe_corr(Y_val_cat.ravel(), vp_cat.ravel())
        val_l2 = float(np.linalg.norm(Y_val_cat - vp_cat) / (np.linalg.norm(Y_val_cat) + 1e-9) * 100.0)
        used_q = {q for s in specs_i for q, _ in s["latch_drivers"]}
        tot_links = (
            sum(len(s["exc_drivers"]) + len(s["latch_drivers"]) + len(s["synergies"]) + len(s["vetoes"]) for s in specs_i)
            + sum(len(kept_latches[q]["exc_drivers"]) + len(kept_latches[q]["reset_drivers"]) for q in used_q)
        )
        n_pts_v = Y_val_cat.size
        val_score = n_pts_v * math.log(max(val_mse, 1e-6)) + tot_links * math.log(max(n_pts_v, 2))
        val_sweep.append({
            "k_exc_extra": k_exc_ex,
            "k_veto_extra": k_vet_ex,
            "total_links": tot_links,
            "val_r": round(val_r, 4) if val_r is not None else None,
            "val_l2_pct": round(val_l2, 2),
            "val_penalized_score": round(val_score, 1),
        })
        print(f"      Val sweep (exc+{k_exc_ex}, veto+{k_vet_ex}) -> {tot_links:3d} causal links: val_r={_fmt_opt(val_r, '.4f')}, val_L2={val_l2:.1f}%, score={val_score:.1f}", flush=True)
        if val_score < best_score:
            best_score = val_score
            best_bundle = (specs_i, taus_i, tot_links, val_r, val_l2)

    win_specs, win_taus, win_links, win_vr, win_vl2 = best_bundle
    # Explicit internal-validation acceptance gate BEFORE opening held-out evaluation suites
    MIN_INTERNAL_VAL_R = 0.85
    if win_vr is None or win_vr < MIN_INTERNAL_VAL_R:
        raise RuntimeError(
            f"Internal validation acceptance gate FAILED: achieved val_r={win_vr!r} < {MIN_INTERNAL_VAL_R}."
        )
    pathway_emit = []
    for i, m in enumerate(mods):
        mid = mod_ids[i]
        sp_i = win_specs[i]
        tr_ms, tf_ms = win_taus[i]
        latch_named = [(kept_latches[q]["organ_id"], w) for q, w in sp_i["latch_drivers"]]
        n_persistent_latches = sum(
            1 for q, _ in sp_i["latch_drivers"]
            if kept_latches[q]["role"] == "persistent_bistable_latch"
        )
        role = _classify_pathway_role(
            mod_lesion_frac[mid], len(m["interior_bottleneck"]), tr_ms,
            len(sp_i["vetoes"]), len(sp_i["synergies"]), n_persistent_latches,
        )
        pathway_emit.append({
            "module_id": mid,
            "role": role,
            "lesion_drop_frac": mod_lesion_frac[mid],
            "r_max_hz": sp_i["r_max"],
            "tau_rise_ms": tr_ms,
            "tau_fall_ms": tf_ms,
            "exc_drivers": sp_i["exc_drivers"],
            "latch_drivers": latch_named,
            "synergies": sp_i["synergies"],
            "vetoes": sp_i["vetoes"],
            "shared_bottlenecks": shared_bot_map[mid],
        })

    # Drop any validated latch that ended up with zero downstream pathway consumers
    used_latch_ids = {lid for p in pathway_emit for lid, _ in p["latch_drivers"]}
    active_latches = [l for l in kept_latches if l["organ_id"] in used_latch_ids]
    win_links = sum(len(p["exc_drivers"]) + len(p["latch_drivers"]) + len(p["synergies"]) + len(p["vetoes"]) for p in pathway_emit) + sum(len(l["exc_drivers"]) + len(l["reset_drivers"]) for l in active_latches)

    # 4. Stage candidate array-free `blind_semantic_brain.py`, pre-audit full candidate generation
    #    (using `overrides` so missing or broken on-disk target files never block regeneration!),
    #    evaluate THAT exact loaded object on held-out measurement suites + standalone organ checks,
    #    and publish source + results under an exclusive lock with back-to-back atomic renames!
    source_text = _build_semantic_brain_source(mod_ids, pathway_emit, active_latches, ring_specs, norm_specs)
    emitted_source_sha256 = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    pre_audit = audit_all(overrides={EMITTED_PATH.name: source_text})
    if not pre_audit["strictly_blind"]:
        raise RuntimeError(f"Pre-publish candidate blindness check failed: {pre_audit['violations']}")
    n_lines = len(source_text.splitlines())
    tmp_cand_path, sem_mod, cand_mod_name = _stage_candidate_semantic_brain(source_text, EMITTED_PATH)
    published = False
    tmp_json_path: Optional[Path] = None
    try:
        brain = sem_mod.BlindSemanticBrain()
        print(f"  [4] Staged {EMITTED_PATH.name} ({n_lines} lines, sha256={emitted_source_sha256[:12]}, {len(active_latches)} active latches, {win_links} typed predictive links, 0 arrays/NMF) | Internal val gate PASSED (val_r={win_vr:.4f})...", flush=True)

        def _eval_and_publish() -> Tuple[dict, dict, dict, Optional[float], Optional[float], Optional[float], np.ndarray, Optional[float], Optional[float]]:
            def _run_suite(suite_name: str, suite_specs: list) -> dict:
                all_t, all_p, per_t = [], [], []
                long_r = 0.0
                for name, T_ms, db, sfn in suite_specs:
                    env = np.zeros((T_ms, M), dtype=np.float32)
                    for t in range(T_ms):
                        du = sfn(t) or {}
                        for mid, hz in du.items():
                            env[t, id_to_idx[mid]] = float(hz)
                    y_true = _run_oracle_env(env, dt_bin=db, record_att=False)
                    y_pred = np.array(brain.run(T_ms, db, sfn), dtype=np.float64)
                    all_t.append(y_true.ravel())
                    all_p.append(y_pred.ravel())
                    rt = _safe_corr(y_true.ravel(), y_pred.ravel())
                    l2t = float(np.linalg.norm(y_true - y_pred) / (np.linalg.norm(y_true) + 1e-9) * 100.0)
                    if T_ms >= 1000:
                        long_r = rt
                    per_t.append({"test": name, "T_ms": T_ms, "pearson_r": round(rt, 4) if rt is not None else None, "rel_l2_pct": round(l2t, 2)})
                    print(f"    [{suite_name}] {name:26s} (T={T_ms:4d} ms): r={_fmt_opt(rt, '.4f')}, rel_L2={l2t:.1f}%", flush=True)
                vt, vp = np.concatenate(all_t), np.concatenate(all_p)
                gr = _safe_corr(vt, vp)
                gl2 = float(np.linalg.norm(vt - vp) / (np.linalg.norm(vt) + 1e-9) * 100.0)
                act_m = vt > 5.0
                ar = _safe_corr(vt[act_m], vp[act_m]) if int(act_m.sum()) > 1 else None
                return {
                    "per_test": per_t,
                    "summary": {
                        "global_pearson_r": round(gr, 4) if gr is not None else None,
                        "active_only_pearson_r": round(ar, 4) if ar is not None else None,
                        "active_sample_count": int(act_m.sum()),
                        "global_rel_l2_pct": round(gl2, 2),
                        "long_1000ms_rollout_r": round(long_r, 4) if long_r is not None else None,
                    },
                }

            blind10 = [
                ("T01_veto_pair_06_13", 250, 10, lambda t: {"MOD_06": 150.0, "MOD_13": 140.0 if 110 <= t < 200 else 0.0} if t >= 20 else {}),
                ("T02_synergy_05_01", 250, 10, lambda t: {"MOD_01": 130.0, "MOD_05": 150.0 if 100 <= t < 210 else 0.0} if t >= 20 else {}),
                ("T03_ramp_02_14", 250, 10, lambda t: {"MOD_02": min(190.0, max(0.0, (t - 20) * 1.1)), "MOD_14": 135.0 if 90 <= t < 200 else 0.0}),
                ("T04_veto_05_11", 250, 10, lambda t: {"MOD_05": 170.0, "MOD_11": 165.0 if 100 <= t < 190 else 0.0} if t >= 15 else {}),
                ("T05_triple_wave", 250, 10, lambda t: {"MOD_03": 145.0 if 20 <= t < 140 else 0.0, "MOD_07": 130.0 if 70 <= t < 200 else 0.0, "MOD_08": 155.0 if 120 <= t < 230 else 0.0}),
                ("T06_pulse_train_14", 250, 10, lambda t: {"MOD_14": 160.0 if (20 <= t < 75 or 125 <= t < 185) else 0.0, "MOD_09": 120.0 if 60 <= t < 160 else 0.0}),
                ("T07_sine_04_10", 250, 10, lambda t: {"MOD_04": 100.0 + 70.0 * math.sin(2.0 * math.pi * t / 110.0), "MOD_10": 115.0} if t >= 15 else {}),
                ("T08_quad_multimodal", 250, 10, lambda t: {"MOD_00": 120.0, "MOD_06": 140.0, "MOD_12": 130.0 if t >= 90 else 0.0, "MOD_15": 150.0 if t < 150 else 0.0} if t >= 20 else {}),
                ("T09_low_drive_01_03", 250, 10, lambda t: {"MOD_01": 85.0, "MOD_03": 95.0, "MOD_13": 110.0 if 120 <= t < 210 else 0.0} if t >= 20 else {}),
                ("T10_long_1000ms_rollout", 1000, 20, lambda t: {
                    "MOD_06": 155.0 if (30 <= t < 420 or 620 <= t < 920) else 0.0,
                    "MOD_13": 150.0 if 220 <= t < 380 else 0.0,
                    "MOD_14": 140.0 if 350 <= t < 750 else 0.0,
                    "MOD_01": 130.0 if 500 <= t < 950 else 0.0,
                    "MOD_05": 145.0 if 680 <= t < 880 else 0.0,
                }),
            ]
            sealed10 = [
                ("S01_dual_veto_06_12", 250, 10, lambda t: {"MOD_06": 165.0, "MOD_12": 155.0 if 90 <= t < 185 else 0.0} if t >= 15 else {}),
                ("S02_synergy_05_00", 250, 10, lambda t: {"MOD_00": 145.0, "MOD_05": 160.0 if 80 <= t < 195 else 0.0} if t >= 20 else {}),
                ("S03_ramp_03_07", 250, 10, lambda t: {"MOD_03": min(180.0, max(0.0, (t - 15) * 1.2)), "MOD_07": 140.0 if 100 <= t < 210 else 0.0}),
                ("S04_burst_08_11", 250, 10, lambda t: {"MOD_08": 175.0 if (20 <= t < 90 or 140 <= t < 220) else 0.0, "MOD_11": 130.0 if 60 <= t < 160 else 0.0}),
                ("S05_quad_conflict", 250, 10, lambda t: {"MOD_02": 135.0, "MOD_04": 125.0 if t >= 70 else 0.0, "MOD_09": 145.0 if 110 <= t < 200 else 0.0, "MOD_13": 150.0 if t >= 130 else 0.0} if t >= 20 else {}),
                ("S06_sine_01_14", 250, 10, lambda t: {"MOD_01": 95.0 + 65.0 * math.cos(2.0 * math.pi * t / 100.0), "MOD_14": 110.0 + 50.0 * math.sin(2.0 * math.pi * t / 85.0)} if t >= 15 else {}),
                ("S07_pair_10_15", 250, 10, lambda t: {"MOD_10": 150.0 if t >= 20 else 0.0, "MOD_15": 140.0 if 80 <= t < 200 else 0.0, "MOD_06": 120.0 if 120 <= t < 220 else 0.0}),
                ("S08_low_amp_trio", 250, 10, lambda t: {"MOD_05": 75.0, "MOD_09": 80.0, "MOD_12": 85.0 if 95 <= t < 195 else 0.0} if t >= 20 else {}),
                ("S09_staggered_four", 250, 10, lambda t: {"MOD_00": 130.0 if 15 <= t < 110 else 0.0, "MOD_03": 140.0 if 55 <= t < 155 else 0.0, "MOD_07": 125.0 if 95 <= t < 195 else 0.0, "MOD_11": 150.0 if 135 <= t < 235 else 0.0}),
                ("S10_sealed_1000ms", 1000, 20, lambda t: {
                    "MOD_02": 145.0 if (40 <= t < 450 or 650 <= t < 940) else 0.0,
                    "MOD_08": 150.0 if 180 <= t < 560 else 0.0,
                    "MOD_11": 140.0 if 320 <= t < 700 else 0.0,
                    "MOD_05": 155.0 if 480 <= t < 860 else 0.0,
                    "MOD_13": 135.0 if 600 <= t < 960 else 0.0,
                }),
            ]

            print("  [5] Evaluating BlindSemanticBrain on Untouched Blind-10...", flush=True)
            res_orig = _run_suite("Blind10", blind10)
            print("  [6] Evaluating BlindSemanticBrain on Fixed Holdout-10...", flush=True)
            res_sealed = _run_suite("Holdout10", sealed10)

            print("  [7] 8-Module Single-Knockout Delta Audit (pooled, off-diagonal, and per-stratum RMSE vs zero baseline):", flush=True)
            ko_targets = [m["id"] for m in sorted(mods, key=lambda x: -x["lesion_drop_pct"])[:8]]
            ko_results, dt_o_list, dt_c_list, dt_o4, dt_c4 = [], [], [], [], []
            off_o_list, off_c_list = [], []
            modov_o_list, modov_c_list = [], []
            disjoint_o_list, disjoint_c_list = [], []
            lowov_o_list, lowov_c_list = [], []
            for ki, kmod in enumerate(ko_targets):
                sfn = lambda t, km=kmod: {km: 160.0} if t >= 20 else {}
                env = np.zeros((160, M), dtype=np.float32)
                env[20:, id_to_idx[kmod]] = 160.0
                o_int = _run_oracle_env(env, dt_bin=20, record_att=False)[-3:].mean(axis=0)
                o_ko = _run_oracle_env(env, dt_bin=20, record_att=False, silenced_mod_id=kmod)[-3:].mean(axis=0)
                c_int = np.array(brain.run(160, 20, sfn), dtype=np.float64)[-3:].mean(axis=0)
                c_ko = np.array(brain.run(160, 20, sfn, silenced_modules={kmod}), dtype=np.float64)[-3:].mean(axis=0)
                dr_o, dr_c = o_ko - o_int, c_ko - c_int
                dt_o_list.append(dr_o); dt_c_list.append(dr_c)
                kidx = id_to_idx[kmod]
                off_mask = np.arange(M) != kidx
                off_o_list.append(dr_o[off_mask]); off_c_list.append(dr_c[off_mask])
                mod_ov_mask = np.array([
                    (j != kidx) and (len(mod_bot_sets[j] & mod_bot_sets[kidx]) / max(float(len(mod_bot_sets[j])), 1.0) >= 0.15)
                    for j in range(M)
                ], dtype=bool)
                strict_disj_mask = np.array([(j != kidx) and (len(mod_bot_sets[j] & mod_bot_sets[kidx]) == 0) for j in range(M)], dtype=bool)
                low_ov_mask = np.array([
                    (j != kidx) and (len(mod_bot_sets[j] & mod_bot_sets[kidx]) > 0)
                    and (len(mod_bot_sets[j] & mod_bot_sets[kidx]) / max(float(len(mod_bot_sets[j])), 1.0) < 0.15)
                    for j in range(M)
                ], dtype=bool)
                if np.any(mod_ov_mask):
                    modov_o_list.append(dr_o[mod_ov_mask]); modov_c_list.append(dr_c[mod_ov_mask])
                if np.any(strict_disj_mask):
                    disjoint_o_list.append(dr_o[strict_disj_mask]); disjoint_c_list.append(dr_c[strict_disj_mask])
                if np.any(low_ov_mask):
                    lowov_o_list.append(dr_o[low_ov_mask]); lowov_c_list.append(dr_c[low_ov_mask])
                if ki < 4:
                    dt_o4.append(dr_o); dt_c4.append(dr_c)
                r_dr = _safe_corr(dr_o, dr_c)
                r_off = _safe_corr(dr_o[off_mask], dr_c[off_mask])
                ko_results.append({
                    "silenced_module": kmod,
                    "oracle_self_delta_hz": round(float(dr_o[kidx]), 2),
                    "semantic_self_delta_hz": round(float(dr_c[kidx]), 2),
                    "delta_r_across_16_modules_pearson_r": round(r_dr, 4) if r_dr is not None else None,
                    "off_diagonal_15_modules_pearson_r": round(r_off, 4) if r_off is not None else None,
                })
                r_off_str = f"{r_off:.4f}" if r_off is not None else "N/A"
                r_dr_str = f"{r_dr:.4f}" if r_dr is not None else "N/A"
                print(f"    [KO] {kmod}: oracle={dr_o[kidx]:+6.1f} Hz vs semantic={dr_c[kidx]:+6.1f} Hz | 16-mod r={r_dr_str} | off-diag r={r_off_str}", flush=True)

            pooled_ko4_r = _safe_corr(np.concatenate(dt_o4), np.concatenate(dt_c4))
            pooled_ko8_r = _safe_corr(np.concatenate(dt_o_list), np.concatenate(dt_c_list))
            pooled_ko8_offdiag_r = _safe_corr(np.concatenate(off_o_list), np.concatenate(off_c_list))
            modov_o_cat = np.concatenate(modov_o_list) if modov_o_list else np.empty(0)
            modov_c_cat = np.concatenate(modov_c_list) if modov_c_list else np.empty(0)
            disj_o_cat = np.concatenate(disjoint_o_list) if disjoint_o_list else np.empty(0)
            disj_c_cat = np.concatenate(disjoint_c_list) if disjoint_c_list else np.empty(0)
            lowov_o_cat = np.concatenate(lowov_o_list) if lowov_o_list else np.empty(0)
            lowov_c_cat = np.concatenate(lowov_c_list) if lowov_c_list else np.empty(0)
            modov_rmse = float(np.sqrt(np.mean((modov_o_cat - modov_c_cat) ** 2))) if len(modov_o_cat) > 0 else None
            modov_zero_rmse = float(np.sqrt(np.mean(modov_o_cat ** 2))) if len(modov_o_cat) > 0 else None
            modov_r = _safe_corr(modov_o_cat, modov_c_cat) if len(modov_o_cat) > 1 else None
            disj_rmse = float(np.sqrt(np.mean((disj_o_cat - disj_c_cat) ** 2))) if len(disj_o_cat) > 0 else None
            disj_zero_rmse = float(np.sqrt(np.mean(disj_o_cat ** 2))) if len(disj_o_cat) > 0 else None
            lowov_rmse = float(np.sqrt(np.mean((lowov_o_cat - lowov_c_cat) ** 2))) if len(lowov_o_cat) > 0 else None
            lowov_zero_rmse = float(np.sqrt(np.mean(lowov_o_cat ** 2))) if len(lowov_o_cat) > 0 else None

            print("  [8] Direct Live-Spiking LIF Spot-Check (4 Blind-10 trials in shiu_sim.so, 3 seeds)...", flush=True)
            sp_t_all, sp_p_all, sp_per = [], [], []
            all_in_union = np.unique(np.concatenate(mod_in))
            in_u_map = {int(n): i for i, n in enumerate(all_in_union)}
            for name, T_ms, db, sfn in blind10[:4]:
                poi_hz = np.zeros((T_ms, len(all_in_union)), dtype=np.float32)
                for t in range(T_ms):
                    du = sfn(t) or {}
                    for mid, hz in du.items():
                        if hz > 0.0:
                            locs = np.array([in_u_map[int(n)] for n in mod_in[id_to_idx[mid]]], dtype=np.int32)
                            poi_hz[t, locs] = np.maximum(poi_hz[t, locs], float(hz))
                acc_sp = np.zeros((T_ms // db, M), dtype=np.float64)
                for sd in (101, 202, 303):
                    raw_sp = oracle.run_spiking(T_ms, db, all_in_union, poi_hz, all_out, seed=sd)
                    for mi_i in range(M):
                        acc_sp[:, mi_i] += raw_sp[: T_ms // db, mod_out_loc[mi_i]].mean(axis=1)
                acc_sp /= 3.0
                y_pred = np.array(brain.run(T_ms, db, sfn), dtype=np.float64)
                rt_sp = _safe_corr(acc_sp.ravel(), y_pred.ravel())
                sp_t_all.append(acc_sp.ravel()); sp_p_all.append(y_pred.ravel())
                sp_per.append({"test": name, "spiking_3seed_pearson_r": round(rt_sp, 4) if rt_sp is not None else None})
                print(f"    [Spiking-LIF] {name:24s}: r={rt_sp if rt_sp is not None else 'N/A'}", flush=True)
            sp_global_r = _safe_corr(np.concatenate(sp_t_all), np.concatenate(sp_p_all))

            ring_checks = {}
            ring_src_map = {rs["organ_id"]: rs["readout_source"] for rs in ring_specs}
            phis_72 = np.linspace(-math.pi, math.pi, 72, endpoint=False)
            for rid, rg in brain.rings.items():
                rg.reset()
                rg.step(kick_phi=rg.preferred_phi, kick_strength=1.0, dt_ms=1.0)
                peak_hz = rg.readout_hz()
                anti_hz = rg.readout_hz(probe_phi=rg.preferred_phi + math.pi)
                exp_peak = max(0.0, rg.readout_amp_hz + rg.readout_offset_hz)
                exp_anti = max(0.0, -rg.readout_amp_hz + rg.readout_offset_hz)
                # Direct fidelity check against the Stage-3 GP readout law across 72 phases (36 intermediate phases unseen in Fourier projection)
                src_expr = ring_s3_map[rid]["python_expr"]
                gp_list_72 = []
                for p in phis_72:
                    raw_v = 100.0 * _safe_eval_math_expr(src_expr, {"cx": math.cos(p), "cy": math.sin(p)})
                    if not math.isfinite(raw_v):
                        raise ValueError(f"Stage 3 GP ring readout for {rid!r} produced non-finite value at verification phi={p}.")
                    gp_list_72.append(max(0.0, raw_v))
                gp_vals_72 = np.array(gp_list_72, dtype=np.float64)
                # Kick to each phase p and read out at preferred_phi so cos(p - preferred_phi) matches Stage-3 GP!
                em_vals_72 = []
                for p in phis_72:
                    rg.reset()
                    rg.step(kick_phi=float(p), kick_strength=1.0, dt_ms=1.0)
                    em_vals_72.append(rg.readout_hz())
                em_vals_72 = np.array(em_vals_72, dtype=np.float64)
                gp_fit_r = _safe_corr(gp_vals_72, em_vals_72)
                gp_fit_rmse = float(np.sqrt(np.mean((gp_vals_72 - em_vals_72) ** 2)))
                # Algebraic phase-integration & amplitude-decay consistency check
                rg.reset()
                rg.step(kick_phi=rg.preferred_phi, kick_strength=1.0, dt_ms=1.0)
                omega_test = 2.0 * math.pi
                for _ in range(100):
                    rg.step(omega_rad_s=omega_test, dt_ms=1.0)
                phi_expected = ((rg.preferred_phi + omega_test * 0.1 + math.pi) % (2.0 * math.pi)) - math.pi
                phi_err = abs(((rg.phi - phi_expected + math.pi) % (2.0 * math.pi)) - math.pi)
                tau_decay = max(10.0, -100.0 / math.log(max(min(rg.bump_persist, 0.99), 0.01)))
                amp_expected = math.exp(-100.0 / tau_decay)
                amp_err = abs(rg.amplitude - amp_expected)
                alg_ok = (abs(peak_hz - exp_peak) < 1e-3) and (abs(anti_hz - exp_anti) < 1e-3) and (phi_err < 1e-6) and (amp_err < 1e-6)
                rmse_tol_hz = max(5.0, 0.10 * max(float(gp_vals_72.max()), 1.0))
                gp_ok = (gp_fit_r is not None and gp_fit_r >= 0.90) and (gp_fit_rmse <= rmse_tol_hz)
                ok_ring = alg_ok and gp_ok
                ring_checks[rid] = {
                    "check_type": "stage3_gp_phase_curve_fidelity_and_algebraic_consistency",
                    "readout_source": ring_src_map[rid],
                    "stage3_gp_72phase_pearson_r": round(gp_fit_r, 4) if gp_fit_r is not None else None,
                    "stage3_gp_72phase_rmse_hz": round(gp_fit_rmse, 2),
                    "stage3_gp_72phase_rmse_tol_hz": round(rmse_tol_hz, 2),
                    "peak_readout_hz": round(peak_hz, 2),
                    "anti_readout_hz": round(anti_hz, 2),
                    "phase_integration_err_rad": round(phi_err, 9),
                    "amplitude_decay_err": round(amp_err, 9),
                    "algebraic_consistency_passed": alg_ok,
                    "passed": ok_ring,
                }
                if not ok_ring:
                    raise RuntimeError(f"Standalone RingIntegrator verification failed for {rid}: {ring_checks[rid]}")

            norm_checks = {}
            for nid, nm in brain.normalizers.items():
                y50_i, y50_k = nm.evaluate_hz(50.0, silenced=False), nm.evaluate_hz(50.0, silenced=True)
                y100_i, y100_k = nm.evaluate_hz(100.0, silenced=False), nm.evaluate_hz(100.0, silenced=True)
                y200_i, y200_k = nm.evaluate_hz(200.0, silenced=False), nm.evaluate_hz(200.0, silenced=True)
                ratio100 = (y100_k / y100_i) if y100_i > 1e-12 else None
                monotonic = (0.0 < y50_i < y100_i < y200_i) and (0.0 < y50_k < y100_k < y200_k)
                ko_strict = (y50_k > y50_i) and (y200_k > y200_i) if nm.ko_gain_explosion > 1.0 else True
                ok_norm = (ratio100 is not None and abs(ratio100 - nm.ko_gain_explosion) < 1e-3 and monotonic and ko_strict)
                norm_checks[nid] = {
                    "check_type": "algebraic_ko_ratio_consistency_at_100hz_reference",
                    "target_ko_gain_explosion": nm.ko_gain_explosion,
                    "emitted_ko_ratio_at_50hz": round(y50_k / max(y50_i, 1e-12), 4),
                    "emitted_ko_ratio_at_100hz": round(ratio100, 4) if ratio100 is not None else None,
                    "emitted_ko_ratio_at_200hz": round(y200_k / max(y200_i, 1e-12), 4),
                    "monotonic_saturation": monotonic,
                    "passed": ok_norm,
                }
                if not ok_norm:
                    raise RuntimeError(f"Standalone DivisiveNormalizer verification failed for {nid}: {norm_checks[nid]}")

            cmp_omp = None
            omp_res_p = RESULTS_DIR / "stage6_blind_compiler_results.json"
            if omp_res_p.exists():
                omp_bytes = omp_res_p.read_bytes()
                omp_sha256 = hashlib.sha256(omp_bytes).hexdigest()
                ompd = json.loads(omp_bytes.decode("utf-8"))
                omp_g = ompd.get("blind_graph_sha256")
                omp_up = ompd.get("upstream_artifact_sha256")
                omp_s1 = omp_up.get("stage1_blind_circuits") if isinstance(omp_up, dict) else None
                if omp_g is None and omp_s1 is None:
                    omp_prov_status = "legacy_unhashed"
                    omp_note = "Unverified archived OMP snapshot from stage6_blind_compiler_results.json (legacy artifact without graph/stage1 provenance hashes)."
                elif omp_g == graph_sha256 and omp_s1 == s1_sha256:
                    omp_prov_status = "verified"
                    omp_note = "Archived OMP baseline from stage6_blind_compiler_results.json (graph & Stage-1 SHA-256 verified)."
                else:
                    omp_prov_status = "mismatched"
                    omp_note = "Archived OMP snapshot from stage6_blind_compiler_results.json has mismatched or incomplete graph/Stage-1 provenance hashes."
                cmp_omp = {
                    "note": omp_note,
                    "archived_file_sha256": omp_sha256,
                    "provenance_status": omp_prov_status,
                    "provenance_verified": (omp_prov_status == "verified"),
                    "omp_total_rules": ompd["total_sparse_rules"],
                    "omp_blind10_r": ompd["untouched_blind10_summary"]["global_pearson_r"],
                    "omp_holdout10_r": ompd["sealed_holdout10_summary"]["global_pearson_r"],
                    "omp_ko8_delta_r": ompd["paired_causal_ko_delta"]["pooled_8deep_delta_r_pearson_r"],
                }

            payload_draft = {
                "emitted_file": str(EMITTED_PATH),
                "emitted_source_sha256": emitted_source_sha256,
                "blind_graph_sha256": graph_sha256,
                "upstream_artifact_sha256": {
                    "stage1_blind_circuits": s1_sha256,
                    "stage2_blind_topology": s2_sha256,
                    "stage3_symbolic_gp_results": s3_sha256,
                },
                "upstream_provenance_status": upstream_prov,
                "emitted_lines": n_lines,
                "teacher_note": "Fitted with 2-stage decomposition (binned pathway weights + exact 1 ms bin-averaged asymmetric tau) on the deterministic blind ODE (oracle.run_ode), gated on internal validation (val_r >= 0.85), then evaluated on held-out Blind-10, Fixed Holdout-10, 3-seed live-spiking LIF spot-check, and 8-module KO audit (pooled KO includes Stage-1 calibrated self-lesions; off-diagonal strata isolate cross-pathway predictions). standalone_organ_validation verifies RingIntegrator against Stage-3 GP curves (correlation + scale-sensitive Hz RMSE) + algebraic consistency, and DivisiveNormalizer for algebraic 100 Hz KO-ratio consistency.",
                "internal_val_gate": {
                    "min_val_r": MIN_INTERNAL_VAL_R,
                    "achieved_val_r": round(win_vr, 4),
                    "achieved_val_l2_pct": round(win_vl2, 2),
                    "passed": True,
                },
                "organ_counts": {
                    "pathways": len(pathway_emit),
                    "bistable_latches": len(active_latches),
                    "latch_roles": {l["organ_id"]: l["role"] for l in active_latches},
                    "ring_integrators": len(ring_specs),
                    "divisive_normalizers": len(norm_specs),
                    "total_predictive_links": win_links,
                    "shared_bottleneck_entries": sum(len(p["shared_bottlenecks"]) for p in pathway_emit),
                    "nmf_hubs": 0,
                    "dense_or_overlap_arrays": 0,
                },
                "pathway_roles": {p["module_id"]: p["role"] for p in pathway_emit},
                "internal_val_sweep": val_sweep,
                "static_blindness_audit": None,
                "untouched_blind10_per_test": res_orig["per_test"],
                "untouched_blind10_summary": res_orig["summary"],
                "fixed_holdout10_per_test": res_sealed["per_test"],
                "fixed_holdout10_summary": res_sealed["summary"],
                "paired_causal_ko_delta": {
                    "note": "Single-KO calibrated attenuation model. Diagonal self-lesion uses Stage-1 lesion_drop_frac; off-diagonal pairs are stratified into modeled overlap (>=15%), unmodeled low overlap (0 < ov < 15%, zero prediction), and strictly disjoint (0% overlap, zero prediction), each reported with both model RMSE and zero-predictor baseline RMSE.",
                    "per_knockout": ko_results,
                    "pooled_4ko_delta_r_pearson_r": round(pooled_ko4_r, 4) if pooled_ko4_r is not None else None,
                    "pooled_8ko_delta_r_pearson_r": round(pooled_ko8_r, 4) if pooled_ko8_r is not None else None,
                    "pooled_8ko_off_diagonal_delta_r_pearson_r": round(pooled_ko8_offdiag_r, 4) if pooled_ko8_offdiag_r is not None else None,
                    "modeled_overlap_ge_15pct_off_diagonal": {
                        "n_pairs": int(len(modov_o_cat)),
                        "model_rmse_hz": round(modov_rmse, 2) if modov_rmse is not None else None,
                        "zero_predictor_rmse_hz": round(modov_zero_rmse, 2) if modov_zero_rmse is not None else None,
                        "pearson_r": round(modov_r, 4) if modov_r is not None else None,
                    },
                    "strictly_disjoint_off_diagonal": {
                        "n_pairs": int(len(disj_o_cat)),
                        "model_rmse_hz": round(disj_rmse, 2) if disj_rmse is not None else None,
                        "zero_predictor_rmse_hz": round(disj_zero_rmse, 2) if disj_zero_rmse is not None else None,
                        "pearson_r": None,
                    },
                    "low_overlap_unmodeled_off_diagonal": {
                        "n_pairs": int(len(lowov_o_cat)),
                        "model_rmse_hz": round(lowov_rmse, 2) if lowov_rmse is not None else None,
                        "zero_predictor_rmse_hz": round(lowov_zero_rmse, 2) if lowov_zero_rmse is not None else None,
                        "pearson_r": None,
                    },
                },
                "direct_spiking_lif_spotcheck": {
                    "per_test": sp_per,
                    "global_pearson_r": round(sp_global_r, 4) if sp_global_r is not None else None,
                },
                "standalone_organ_validation": {
                    "ring_integrators": ring_checks,
                    "divisive_normalizers": norm_checks,
                },
                "head_to_head_vs_array_compiler": cmp_omp,
                "elapsed_s": round(time.time() - t0, 2),
            }
            return payload_draft, res_orig, res_sealed, pooled_ko4_r, pooled_ko8_r, pooled_ko8_offdiag_r, disj_o_cat, disj_rmse, sp_global_r

        payload, res_orig, res_sealed, pooled_ko4_r, pooled_ko8_r, pooled_ko8_offdiag_r, disj_o_cat, disj_rmse, sp_global_r = _eval_and_publish()

        # All internal-val, organ, and candidate blindness checks PASSED!
        # Serialize results JSON and stage BOTH files BEFORE replacing either target, under an exclusive
        # lock so concurrent compiler runs cannot interleave and no serialization/audit error can split the pair.
        out_path = RESULTS_DIR / "stage6_blind_semantic_results.json"
        lock_path = RESULTS_DIR / ".stage6b_publish.lock"
        with open(lock_path, "w", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                blind_audit = audit_all(overrides={EMITTED_PATH.name: source_text})
                if not blind_audit["strictly_blind"]:
                    raise RuntimeError(f"Pre-publish locked blindness audit failed: {blind_audit['violations']}")
                payload["static_blindness_audit"] = blind_audit
                payload["elapsed_s"] = round(time.time() - t0, 2)
                json_text = json.dumps(payload, indent=2, allow_nan=False)
                jfd, tmp_jname = tempfile.mkstemp(prefix=".tmp_", suffix=out_path.suffix, dir=str(out_path.parent))
                tmp_json_path = Path(tmp_jname)
                with os.fdopen(jfd, "w", encoding="utf-8") as jfh:
                    jfh.write(json_text)
                    jfh.flush()
                    os.fsync(jfh.fileno())
                os.chmod(tmp_json_path, 0o644)
                with open(tmp_cand_path, "rb") as cfh:
                    os.fsync(cfh.fileno())
                # Back-to-back atomic replaces under exclusive lock + directory durability barriers
                os.replace(tmp_cand_path, EMITTED_PATH)
                os.replace(tmp_json_path, out_path)
                _fsync_dir(EMITTED_PATH.parent)
                if out_path.parent != EMITTED_PATH.parent:
                    _fsync_dir(out_path.parent)
                published = True
                pycache_dir = EMITTED_PATH.parent / "__pycache__"
                if pycache_dir.exists():
                    for pyc in pycache_dir.glob(f"{EMITTED_PATH.stem}.*.pyc"):
                        try:
                            pyc.unlink()
                        except FileNotFoundError:
                            pass
                importlib.invalidate_caches()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    finally:
        sys.modules.pop(cand_mod_name, None)
        if not published and tmp_cand_path.exists():
            tmp_cand_path.unlink()
        if not published and tmp_json_path is not None and tmp_json_path.exists():
            tmp_json_path.unlink()

    s_o, s_s = res_orig["summary"], res_sealed["summary"]
    print("-" * 96)
    print(f"  Stage 6B DONE in {payload['elapsed_s']:.2f}s | {win_links} typed predictive links (0 NMF hubs, 0 arrays) | Blindness audit: PASSED ({len(blind_audit['checked_files'])} files)")
    print(f"    Untouched Blind-10  : r={_fmt_opt(s_o['global_pearson_r'], '.4f')} (active r={_fmt_opt(s_o['active_only_pearson_r'], '.4f')}, L2={s_o['global_rel_l2_pct']:.1f}%, 1000ms r={_fmt_opt(s_o['long_1000ms_rollout_r'], '.4f')})")
    print(f"    Fixed Holdout-10    : r={_fmt_opt(s_s['global_pearson_r'], '.4f')} (active r={_fmt_opt(s_s['active_only_pearson_r'], '.4f')}, L2={s_s['global_rel_l2_pct']:.1f}%, 1000ms r={_fmt_opt(s_s['long_1000ms_rollout_r'], '.4f')})")
    print(f"    Single-KO delta_r   : 4-KO r={_fmt_opt(pooled_ko4_r, '.4f')} | 8-KO pooled r={_fmt_opt(pooled_ko8_r, '.4f')} | off-diag r={_fmt_opt(pooled_ko8_offdiag_r, '.4f')} | strictly-disjoint ({len(disj_o_cat)} pairs) RMSE={_fmt_opt(disj_rmse, '.1f', ' Hz')} (r=N/A)")
    print(f"    Direct Spiking LIF  : 4-trial 3-seed r={_fmt_opt(sp_global_r, '.4f')}")
    print("=" * 96)


if __name__ == "__main__":
    main()
