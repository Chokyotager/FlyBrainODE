#!/usr/bin/env python3
"""STAGE 6: Strictly Blind Clipped-ReLU Multi-Timescale Latent-Hub Symbolic Compiler.

Reads ONLY anonymous Stages 1-3 outputs (`stage1..stage3` JSONs — NEVER reads `stage5_unblind_audit.json`
and NEVER accesses any FlyWire biological metadata!).

Principled strictly-blind architecture (ZERO labels, ZERO dense matrices, ZERO test leakage):
  1. Blind Multi-Modal Probing (Train=260 / Internal Val=40): probes randomized 1-to-4-port
     dynamic waveforms in `BlindConnectomeOracle`, recording all 16 anonymous module outputs
     and all anonymous Stage-1 interior bottleneck neurons.
  2. Zero-Exposure-Bias 3-Timescale State Representation (100% BIBO-stable):
     - Fast (`10 ms`), mid (`40 ms`), and slow-memory (`140 ms`) filtered drive envelopes per port.
     - Unsupervised NMF over TRAINING interior bottleneck activity uncovers 20 anonymous latent
       interior hubs (`H_00..H_19`), fitted with sparse OMP + Clipped-ReLU L-BFGS-B refit and
       simulated forward in closed loop (`H_sim_tr`) BEFORE fitting module readouts!
  3. Exact Clipped-ReLU Sparse Symbolic Module Laws:
     - OMP selects sparse support over saturating `pf/pm/ps`, all 120 pairwise bilinear
       interactions, and simulated blind hubs `H_00..H_19`.
     - L-BFGS-B refits ONLY the selected sparse weights on the exact clipped training objective
       `mean((clip(Phi_sel @ w, 0, 350) - y)^2) + ridge * ||w||^2`, eliminating silent-bin OLS bias!
     - Sparsity budget `k_mod` is selected STRICTLY on the 40 Internal Validation rollouts via BIC!
  4. Direct Evaluation of the ACTUAL Exported `blind_compiled_brain.py`:
     - Static Blindness Audit (`verify_blindness.py` across ALL files including `blind_compiled_brain.py`),
     - Original `Untouched Blind-10` Suite (incl. 1,000 ms rollout),
     - Brand-New `Sealed Holdout-10` Suite (incl. 1,000 ms rollout),
     - 8-Module Paired Causal Knockout Delta Audit (`delta_r = r_KO - r_intact`).

Outputs:
  - `blind_decompiler/blind_compiled_brain.py`
  - `results/blind/stage6_blind_compiler_results.json`
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decompilers.blind.oracle import BlindConnectomeOracle
from decompilers.blind.verify_blindness import audit_all

RESULTS_DIR = REPO_ROOT / "results" / "blind"
EMITTED_PATH = REPO_ROOT / "decompilers" / "blind" / "blind_compiled_brain.py"

TAU_FAST_MS = 10.0
TAU_MID_MS = 40.0
TAU_SLOW_MS = 140.0


def _nmf(V: np.ndarray, k: int, n_iter: int = 100, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    V64 = np.maximum(V.astype(np.float64), 0.0)
    m, n = V64.shape
    W = rng.uniform(0.05, 1.0, size=(m, k))
    H = rng.uniform(0.05, 1.0, size=(k, n))
    eps = 1e-9
    for _ in range(n_iter):
        H *= (W.T @ V64) / (W.T @ W @ H + eps)
        W *= (V64 @ H.T) / (W @ (H @ H.T) + eps)
    for j in range(k):
        nrm = float(np.linalg.norm(H[j]))
        if nrm > 1e-9:
            H[j] /= nrm
            W[:, j] *= nrm
    scales = np.maximum(np.percentile(W, 99, axis=0), 1.0)
    W = W / scales[None, :] * 100.0
    H = H * (scales[:, None] / 100.0)
    return W, H


def _omp_clipped_sparse_fit(
    Phi_tr: np.ndarray,
    y_tr: np.ndarray,
    k_max: int,
    ridge: float = 0.08,
    refit_clipped: bool = True,
) -> Tuple[List[int], np.ndarray]:
    """OMP sparse support selection followed by exact Clipped-ReLU L-BFGS-B weight refit (strictly on train)."""
    n_feat = Phi_tr.shape[1]
    norms = np.linalg.norm(Phi_tr, axis=0) + 1e-9
    Pn = Phi_tr / norms[None, :]
    selected: List[int] = []
    resid = y_tr.copy()

    def _solve(idxs: List[int]) -> np.ndarray:
        A = Phi_tr[:, idxs]
        G = A.T @ A + ridge * np.eye(len(idxs))
        return np.linalg.solve(G, A.T @ y_tr)

    while len(selected) < min(k_max, n_feat):
        corrs = np.abs(Pn.T @ resid)
        for s in selected:
            corrs[s] = -1.0
        best = int(np.argmax(corrs))
        if corrs[best] < 1e-4:
            break
        selected.append(best)
        coef = _solve(selected)
        resid = y_tr - np.clip(Phi_tr[:, selected] @ coef, 0.0, 350.0)

    if not selected:
        return [], np.empty(0, dtype=np.float64)
    coef = _solve(selected)

    if refit_clipped:
        A = Phi_tr[:, selected]
        n_s = float(len(y_tr))
        reg = ridge / max(n_s, 1.0)

        def _val_and_grad(w: np.ndarray):
            raw = A @ w
            pred = np.clip(raw, 0.0, 350.0)
            diff = pred - y_tr
            loss = float(np.mean(diff * diff)) + reg * float(np.dot(w, w))
            mask = (raw > 0.0) & (raw < 350.0)
            grad = (2.0 / n_s) * (A.T @ (diff * mask)) + 2.0 * reg * w
            return loss, grad

        res = minimize(_val_and_grad, coef, jac=True, method="L-BFGS-B", options={"maxiter": 45, "ftol": 1e-7})
        if np.all(np.isfinite(res.x)):
            coef = res.x
    return selected, coef


def _filter_env_1ms(env_1ms: np.ndarray, tau_ms: float, dt_bin: int = 10) -> np.ndarray:
    T_ms, M = env_1ms.shape
    a = math.exp(-1.0 / tau_ms)
    s = np.zeros(M, dtype=np.float64)
    n_bins = T_ms // dt_bin
    out = np.zeros((n_bins, M), dtype=np.float64)
    for t in range(T_ms):
        s = a * s + (1.0 - a) * env_1ms[t]
        b = t // dt_bin
        if b < n_bins:
            out[b] += s / float(dt_bin)
    return out


def _build_features(
    Uf: np.ndarray,
    Um: np.ndarray,
    Us: np.ndarray,
    H_sim: Optional[np.ndarray],
    A_sim: Optional[np.ndarray],
    pair_list: List[Tuple[int, int]],
) -> Tuple[np.ndarray, List[Tuple[str, Tuple]]]:
    """Universal 3-timescale nonlinear symbolic feature bank (zero biological priors)."""
    T, M = Uf.shape
    uf = np.maximum(Uf, 0.0) / 100.0
    um = np.maximum(Um, 0.0) / 100.0
    us = np.maximum(Us, 0.0) / 100.0

    pf1 = uf / (uf + 0.50)
    pf2 = (uf * uf) / (uf * uf + 1.0)
    pm1 = um / (um + 0.50)
    pm2 = (um * um) / (um * um + 1.0)
    ps1 = us / (us + 0.50)

    cols = []
    specs = []
    for j in range(M):
        cols.append(pf1[:, j]); specs.append(("pf1", (j,)))
        cols.append(pf2[:, j]); specs.append(("pf2", (j,)))
        cols.append(pm1[:, j]); specs.append(("pm1", (j,)))
        cols.append(pm2[:, j]); specs.append(("pm2", (j,)))
        cols.append(ps1[:, j]); specs.append(("ps1", (j,)))

    for a, b in pair_list:
        cols.append(pf1[:, a] * pf1[:, b]); specs.append(("bif", (a, b)))
        cols.append(pm1[:, a] * pm1[:, b]); specs.append(("bim", (a, b)))

    if H_sim is not None:
        K = H_sim.shape[1]
        hn = np.maximum(H_sim, 0.0) / 100.0
        for k in range(K):
            cols.append(hn[:, k]); specs.append(("hub", (k,)))
            cols.append(hn[:, k] / (hn[:, k] + 0.45)); specs.append(("hub_sat", (k,)))

    if A_sim is not None:
        Q = A_sim.shape[1]
        an = np.maximum(A_sim, 0.0) / 100.0
        for q in range(Q):
            cols.append(an[:, q]); specs.append(("att", (q,)))
            cols.append(an[:, q] / (an[:, q] + 0.45)); specs.append(("att_sat", (q,)))

    return np.column_stack(cols), specs


def _generate_random_trials(n_trials: int, M: int, seed: int, T_ms: int = 200) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    trials = []
    for ti in range(n_trials):
        env = np.zeros((T_ms, M), dtype=np.float32)
        if ti < 3 * M:
            # Solo coverage across low, high, and early-offset persistence probes for EVERY module
            m = ti % M
            if ti < M:
                amp = float(rng.uniform(55.0, 115.0))
                t0, t1 = int(rng.integers(15, 30)), int(rng.integers(135, 185))
            elif ti < 2 * M:
                amp = float(rng.uniform(145.0, 215.0))
                t0, t1 = int(rng.integers(15, 30)), int(rng.integers(135, 185))
            else:
                # Early-offset pulse (off by t=95..125 ms) so post-stimulus bistable latching is cleanly observed!
                amp = float(rng.uniform(140.0, 210.0))
                t0, t1 = int(rng.integers(15, 25)), int(rng.integers(90, 120))
            env[t0:t1, m] = amp
        else:
            k_act = int(rng.choice([2, 2, 2, 3, 3, 4]))
            chosen = rng.choice(M, size=k_act, replace=False)
            for m in chosen:
                shape = int(rng.integers(0, 4))
                amp = float(rng.uniform(45.0, 215.0))
                t0 = int(rng.integers(10, 90))
                t1 = int(rng.integers(min(t0 + 45, T_ms - 10), T_ms - 5))
                if shape == 0:
                    env[t0:t1, m] = amp
                elif shape == 1:
                    env[t0:t1, m] = np.linspace(0.0, amp, t1 - t0, dtype=np.float32)
                elif shape == 2:
                    mid = (t0 + t1) // 2
                    env[t0 : max(t0 + 15, mid - 10), m] = amp
                    env[min(t1 - 15, mid + 10) : t1, m] = amp * float(rng.uniform(0.6, 1.1))
                else:
                    ts = np.arange(t1 - t0, dtype=np.float32)
                    per = float(rng.uniform(55.0, 120.0))
                    env[t0:t1, m] = amp * (0.55 + 0.45 * np.sin(2.0 * np.pi * ts / per))
        trials.append(env)
    return trials


def _fit_asym_tau(Y_true_list: List[np.ndarray], Y_tgt_list: List[np.ndarray], dt_bin: float = 10.0) -> Tuple[float, float]:
    def _loss(params):
        tr, tf = params
        if tr < 1.0 or tr > 90.0 or tf < 1.0 or tf > 90.0:
            return 1e9
        ar = math.exp(-dt_bin / tr)
        af = math.exp(-dt_bin / tf)
        err, cnt = 0.0, 0
        for yt, yg in zip(Y_true_list, Y_tgt_list):
            s = 0.0
            for b in range(len(yt)):
                u = float(yg[b])
                a = ar if u >= s else af
                s = a * s + (1.0 - a) * u
                d = s - float(yt[b])
                err += d * d
                cnt += 1
        return err / max(cnt, 1)

    best_p, best_e = (5.0, 5.0), 1e12
    for t0 in (1.5, 5.0, 14.0, 35.0):
        for t1 in (1.5, 5.0, 14.0, 35.0):
            e = _loss((t0, t1))
            if e < best_e:
                best_e, best_p = e, (t0, t1)
    res = minimize(_loss, best_p, method="Nelder-Mead", options={"maxiter": 60})
    tr, tf = res.x if res.fun < best_e else best_p
    return round(float(max(1.2, tr)), 1), round(float(max(1.2, tf)), 1)


def _sim_hubs_trials(
    Uf_l: List[np.ndarray],
    Um_l: List[np.ndarray],
    Us_l: List[np.ndarray],
    hub_rules: List[List[Tuple[int, float]]],
    hub_taus: List[Tuple[float, float]],
    pair_list: List[Tuple[int, int]],
    dt_bin: float = 10.0,
) -> List[np.ndarray]:
    K = len(hub_rules)
    out_list = []
    for uf, um, us in zip(Uf_l, Um_l, Us_l):
        Phi_h, _ = _build_features(uf, um, us, None, None, pair_list)
        T_b = len(uf)
        h_sim = np.zeros((T_b, K), dtype=np.float64)
        for k in range(K):
            if not hub_rules[k]:
                continue
            idxs = [f for f, _ in hub_rules[k]]
            ws = np.array([w for _, w in hub_rules[k]], dtype=np.float64)
            tgt = np.clip(Phi_h[:, idxs] @ ws, 0.0, 350.0)
            tr, tf = hub_taus[k]
            ar, af = math.exp(-dt_bin / tr), math.exp(-dt_bin / tf)
            s = 0.0
            for b in range(T_b):
                u = float(tgt[b])
                a = ar if u >= s else af
                s = a * s + (1.0 - a) * u
                h_sim[b, k] = s
        out_list.append(h_sim)
    return out_list


def _fit_bistable_attractor_ode(
    Phi_tr: np.ndarray,
    A_tr_list: List[np.ndarray],
    n_b_tr: int,
    q_idx: int,
) -> Tuple[List[Tuple[int, float]], dict]:
    """Fit a sparse 1-D bistable Hill-feedback ODE with strict rest stability (`bias >= 0.05`)
    and inhibitory reset (`min(0, drive)`):
        tau * dx/dt = -x + g * x^3 / (x^3 + thr^3) + max(0, drive(u) - bias) + min(0, drive(u))
    Fitted strictly on TRAINING trajectories!
    """
    y_cat = np.concatenate([a[:, q_idx] for a in A_tr_list]) / 100.0
    if float(y_cat.max()) < 0.20:
        return [], {"tau": 25.0, "g": 0.0, "thr": 0.5, "bias": 0.2, "scale": 1.0}

    sel, coef = _omp_clipped_sparse_fit(Phi_tr, y_cat, k_max=8, ridge=0.08, refit_clipped=True)
    if not sel:
        return [], {"tau": 25.0, "g": 0.0, "thr": 0.5, "bias": 0.2, "scale": 1.0}
    raw_drive = Phi_tr[:, sel] @ coef
    n_tr = len(A_tr_list)
    D_mat = raw_drive.reshape(n_tr, n_b_tr)
    Y_mat = np.vstack([a[:, q_idx] / 100.0 for a in A_tr_list])
    act_mask = (Y_mat.max(axis=1) > 0.08) | (D_mat.max(axis=1) > 0.15)
    if int(act_mask.sum()) < 8:
        act_mask[: min(24, n_tr)] = True
    D_sub = D_mat[act_mask]
    Y_sub = Y_mat[act_mask]

    def _roll_loss(params):
        tau, g, thr, bias, scale = params
        # STRICT physical rest stability: bias >= 0.05 guarantees dx/dt == 0 at rest (x=0, u=0) forever!
        if tau < 5.0 or tau > 120.0 or g < 0.0 or g > 4.0 or thr < 0.08 or thr > 2.5 or bias < 0.05 or bias > 3.0 or scale < 0.05 or scale > 6.0:
            return 1e6
        x = np.zeros(D_sub.shape[0], dtype=np.float64)
        thr3 = thr ** 3
        dt_sub = 2.0
        err = 0.0
        for b in range(n_b_tr):
            d_raw = scale * D_sub[:, b]
            drv = np.maximum(0.0, d_raw - bias) + np.minimum(0.0, d_raw)
            for _ in range(5):
                x3 = x * x * x
                fb = g * x3 / (x3 + thr3 + 1e-9)
                x = np.clip(x + (dt_sub / tau) * (-x + fb + drv), 0.0, 4.2)
            d = x - Y_sub[:, b]
            err += float(np.mean(d * d))
        return err / n_b_tr

    y_hi = float(np.percentile(y_cat[y_cat > 0.2], 90)) if np.any(y_cat > 0.2) else float(y_cat.max())
    best_p, best_e = (22.0, y_hi, 0.35, 0.20, 1.0), 1e9
    for g0 in (0.0, y_hi * 0.85, y_hi * 1.05):
        for th0 in (0.20, 0.45, 0.85):
            for b0 in (0.08, 0.25, 0.60):
                e = _roll_loss((22.0, g0, th0, b0, 1.2))
                if e < best_e:
                    best_e, best_p = e, (22.0, g0, th0, b0, 1.2)
    res = minimize(_roll_loss, best_p, method="Nelder-Mead", options={"maxiter": 160})
    tau, g, thr, bias, scale = res.x if res.fun < best_e else best_p
    rules = [(int(f), float(c * scale)) for f, c in zip(sel, coef)]
    pdict = {"tau": round(float(tau), 2), "g": round(float(g), 4), "thr": round(float(thr), 4), "bias": round(float(bias), 4)}
    return rules, pdict


def _sim_attractors_trials(
    Uf_l: List[np.ndarray],
    Um_l: List[np.ndarray],
    Us_l: List[np.ndarray],
    att_rules: List[List[Tuple[int, float]]],
    att_params: List[dict],
    pair_list: List[Tuple[int, int]],
    dt_bin: float = 10.0,
) -> List[np.ndarray]:
    Q = len(att_rules)
    out_list = []
    for uf, um, us in zip(Uf_l, Um_l, Us_l):
        Phi_a, _ = _build_features(uf, um, us, None, None, pair_list)
        T_b = len(uf)
        a_sim = np.zeros((T_b, Q), dtype=np.float64)
        for q in range(Q):
            if not att_rules[q]:
                continue
            idxs = [f for f, _ in att_rules[q]]
            ws = np.array([w for _, w in att_rules[q]], dtype=np.float64)
            drv_all = Phi_a[:, idxs] @ ws
            p = att_params[q]
            tau, g, thr3, bias = p["tau"], p["g"], p["thr"] ** 3, p["bias"]
            x = 0.0
            n_sub = max(1, int(round(dt_bin / 2.0)))
            dt_s = dt_bin / n_sub
            for b in range(T_b):
                dr = float(drv_all[b])
                d_b = max(0.0, dr - bias) + min(0.0, dr)
                for _ in range(n_sub):
                    x3 = x * x * x
                    fb = g * x3 / (x3 + thr3 + 1e-9)
                    x = max(0.0, min(4.2, x + (dt_s / tau) * (-x + fb + d_b)))
                a_sim[b, q] = x * 100.0
        out_list.append(a_sim)
    return out_list


def _eval_feat_spec_py(spec: Tuple[str, Tuple]) -> str:
    kind, args = spec
    if kind == "pf1":
        return f'pf1[{args[0]}]'
    if kind == "pf2":
        return f'pf2[{args[0]}]'
    if kind == "pm1":
        return f'pm1[{args[0]}]'
    if kind == "pm2":
        return f'pm2[{args[0]}]'
    if kind == "ps1":
        return f'ps1[{args[0]}]'
    if kind == "bif":
        return f'(pf1[{args[0]}] * pf1[{args[1]}])'
    if kind == "bim":
        return f'(pm1[{args[0]}] * pm1[{args[1]}])'
    if kind == "hub":
        return f'hn[{args[0]}]'
    if kind == "hub_sat":
        return f'(hn[{args[0]}] / (hn[{args[0]}] + 0.45))'
    if kind == "att":
        return f'an[{args[0]}]'
    if kind == "att_sat":
        return f'(an[{args[0]}] / (an[{args[0]}] + 0.45))'
    raise ValueError(kind)


def emit_compiled_brain(
    mod_ids: List[str],
    K_hubs: int,
    att_ids: List[str],
    hub_rules: List[List[Tuple[int, float]]],
    hub_taus: List[Tuple[float, float]],
    hub_specs: List[Tuple[str, Tuple]],
    att_rules: List[List[Tuple[int, float]]],
    att_params: List[dict],
    mod_rules: List[List[Tuple[int, float]]],
    mod_taus: List[Tuple[float, float]],
    mod_specs: List[Tuple[str, Tuple]],
    mod_lesion_frac: Dict[str, float],
    mod_hub_overlap: Dict[str, List[float]],
    s3: dict,
    out_path: Path,
) -> None:
    Q_att = len(att_ids)
    lines = [
        '#!/usr/bin/env python3',
        '"""AUTO-GENERATED STRICTLY BLIND MULTI-TIMESCALE + BISTABLE-ATTRACTOR COMPILED EXECUTABLE.',
        '',
        'Generated automatically by `blind_decompiler/stage6_blind_compiler.py` purely from',
        'anonymous graph partitioning (Stage 1), dynamical probing (Stage 2), open-ended symbolic',
        'GP (Stage 3), and clipped-ReLU zero-exposure-bias latent-hub + bistable-attractor identification (Stage 6).',
        '',
        'Contains ZERO dense parameter matrices, ZERO biological labels, and ZERO hand-coded organs.',
        '"""',
        'from __future__ import annotations',
        '',
        'import math',
        'from math import cos, exp, sin, tanh',
        'from typing import Dict, List, Optional, Set',
        '',
        f'MODULE_IDS: List[str] = {json.dumps(mod_ids)}',
        f'ATTRACTOR_IDS: List[str] = {json.dumps(att_ids)}',
        f'N_MODULES: int = {len(mod_ids)}',
        f'N_LATENT_HUBS: int = {K_hubs}',
        f'N_ATTRACTORS: int = {Q_att}',
        f'TAU_FAST_MS: float = {TAU_FAST_MS}',
        f'TAU_MID_MS: float = {TAU_MID_MS}',
        f'TAU_SLOW_MS: float = {TAU_SLOW_MS}',
        '',
        'MODULE_LESION_FRAC: Dict[str, float] = {',
    ]
    for mid in mod_ids:
        lines.append(f'    "{mid}": {round(mod_lesion_frac[mid], 4)},')
    lines.append('}')
    lines.append('')
    lines.append('# Structural overlap of each module bottleneck with blind latent interior hubs')
    lines.append('MODULE_HUB_OVERLAP: Dict[str, List[float]] = {')
    for mid in mod_ids:
        ov = [round(float(x), 4) for x in mod_hub_overlap[mid]]
        lines.append(f'    "{mid}": {ov},')
    lines.append('}')
    lines.append('')
    lines.append('HUB_TAUS_MS: List[tuple] = [')
    for tr, tf in hub_taus:
        lines.append(f'    ({tr}, {tf}),')
    lines.append(']')
    lines.append('')
    lines.append('ATTRACTOR_PARAMS: List[tuple] = [')
    for p in att_params:
        lines.append(f'    ({p["tau"]}, {p["g"]}, {round(p["thr"]**3, 5)}, {p["bias"]}),')
    lines.append(']')
    lines.append('')
    lines.append('MODULE_TAUS_MS: List[tuple] = [')
    for tr, tf in mod_taus:
        lines.append(f'    ({tr}, {tf}),')
    lines.append(']')
    lines.append('')

    lines.append('def _eval_latent_hub_targets(pf1: List[float], pf2: List[float], pm1: List[float], pm2: List[float], ps1: List[float]) -> List[float]:')
    lines.append('    """Sparse symbolic equations for blind interior latent hubs (zero dense matrices)."""')
    lines.append('    out = [0.0] * N_LATENT_HUBS')
    for k in range(K_hubs):
        terms = [f'({w:.3f} * {_eval_feat_spec_py(hub_specs[fi])})' for fi, w in hub_rules[k] if abs(w) >= 0.05]
        rhs = " + ".join(terms) if terms else "0.0"
        lines.append(f'    out[{k}] = max(0.0, min(350.0, {rhs}))')
    lines.append('    return out')
    lines.append('')

    lines.append('def _eval_attractor_drives(pf1: List[float], pf2: List[float], pm1: List[float], pm2: List[float], ps1: List[float]) -> List[float]:')
    lines.append('    """Sparse symbolic input drives for Stage-2A blind persistent bistable attractors."""')
    lines.append('    out = [0.0] * N_ATTRACTORS')
    for q in range(Q_att):
        terms = [f'({w:.3f} * {_eval_feat_spec_py(hub_specs[fi])})' for fi, w in att_rules[q] if abs(w) >= 0.01]
        rhs = " + ".join(terms) if terms else "0.0"
        lines.append(f'    out[{q}] = {rhs}')
    lines.append('    return out')
    lines.append('')

    lines.append('def _eval_module_targets(pf1: List[float], pf2: List[float], pm1: List[float], pm2: List[float], ps1: List[float], hn: List[float], an: List[float]) -> List[float]:')
    lines.append('    """Sparse symbolic equations for anonymous modules MOD_00..MOD_15 (zero dense matrices)."""')
    lines.append('    out = [0.0] * N_MODULES')
    for i in range(len(mod_ids)):
        terms = [f'({w:.3f} * {_eval_feat_spec_py(mod_specs[fi])})' for fi, w in mod_rules[i] if abs(w) >= 0.05]
        rhs = " + ".join(terms) if terms else "0.0"
        lines.append(f'    out[{i}] = max(0.0, min(350.0, {rhs}))')
    lines.append('    return out')
    lines.append('')

    lines.append('# Stage-3 Open-Ended GP Persistent Bistable Attractor ODEs (dx/dt per 10 ms)')
    lines.append('def step_persistent_attractor(cid: str, x: float, u_hz: float, dt_ms: float) -> float:')
    lines.append('    u = max(0.0, u_hz) / 100.0')
    for rec in s3["recurrent_odes"]:
        lines.append(f'    if cid == "{rec["circuit_id"]}":')
        lines.append(f'        dxdt = {rec["python_expr"]}')
        lines.append('        return max(0.0, min(5.0, x + dxdt * (dt_ms / 10.0)))')
    lines.append('    return x')
    lines.append('')

    lines.append('# Stage-3 Open-Ended GP High-Dim Gain Normaliser Transfer Laws')
    lines.append('def eval_gain_normaliser_hz(cid: str, u0_hz: float, u1_hz: float = 0.0) -> float:')
    lines.append('    u0 = max(0.0, u0_hz) / 100.0')
    lines.append('    u1 = max(0.0, u1_hz) / 100.0')
    for inh in s3["inhibitory_laws"]:
        lines.append(f'    if cid == "{inh["circuit_id"]}":')
        lines.append(f'        return max(0.0, 10.0 * ({inh["python_expr"]}))')
    lines.append('    return 0.0')
    lines.append('')

    lines.append('# Stage-3 Open-Ended GP S^1 Ring Manifold Phase Readout Laws ((cx, cy) = (cos phi, sin phi))')
    lines.append('def eval_ring_phase_readout_hz(cid: str, phi: float) -> float:')
    lines.append('    cx, cy = cos(phi), sin(phi)')
    for rg in s3["ring_phase_laws"]:
        lines.append(f'    if cid == "{rg["circuit_id"]}":')
        lines.append(f'        return max(0.0, 100.0 * ({rg["python_expr"]}))')
    lines.append('    return 0.0')
    lines.append('')

    lines.extend([
        'class BlindCompiledBrain:',
        '    """Strictly blind, zero-dense-matrix, BIBO-stable dynamical executable with blind persistent attractors."""',
        '',
        '    def __init__(self):',
        '        self.reset()',
        '',
        '    def reset(self) -> None:',
        '        self.uf: List[float] = [0.0] * N_MODULES',
        '        self.um: List[float] = [0.0] * N_MODULES',
        '        self.us: List[float] = [0.0] * N_MODULES',
        '        self.hubs: List[float] = [0.0] * N_LATENT_HUBS',
        '        self.attractors: List[float] = [0.0] * N_ATTRACTORS',
        '        self.rates_vec: List[float] = [0.0] * N_MODULES',
        '        self.rates: Dict[str, float] = {m: 0.0 for m in MODULE_IDS}',
        '',
        '    def step(self, u_hz: Dict[str, float], dt_ms: float = 1.0, silenced_modules: Optional[Set[str]] = None) -> Dict[str, float]:',
        '        sil = silenced_modules or set()',
        '        af = exp(-dt_ms / TAU_FAST_MS)',
        '        am = exp(-dt_ms / TAU_MID_MS)',
        '        asw = exp(-dt_ms / TAU_SLOW_MS)',
        '        pf1 = [0.0] * N_MODULES',
        '        pf2 = [0.0] * N_MODULES',
        '        pm1 = [0.0] * N_MODULES',
        '        pm2 = [0.0] * N_MODULES',
        '        ps1 = [0.0] * N_MODULES',
        '        for i, mid in enumerate(MODULE_IDS):',
        '            raw_u = max(0.0, float(u_hz.get(mid, 0.0)))',
        '            self.uf[i] = af * self.uf[i] + (1.0 - af) * raw_u',
        '            self.um[i] = am * self.um[i] + (1.0 - am) * raw_u',
        '            self.us[i] = asw * self.us[i] + (1.0 - asw) * raw_u',
        '            uf = self.uf[i] / 100.0',
        '            um = self.um[i] / 100.0',
        '            us = self.us[i] / 100.0',
        '            keep = max(0.0, 1.0 - MODULE_LESION_FRAC.get(mid, 0.0)) if mid in sil else 1.0',
        '            pf1[i] = keep * (uf / (uf + 0.50))',
        '            pf2[i] = keep * ((uf * uf) / (uf * uf + 1.0))',
        '            pm1[i] = keep * (um / (um + 0.50))',
        '            pm2[i] = keep * ((um * um) / (um * um + 1.0))',
        '            ps1[i] = keep * (us / (us + 0.50))',
        '',
        '        # 1) Advance blind latent interior hubs',
        '        h_tgts = _eval_latent_hub_targets(pf1, pf2, pm1, pm2, ps1)',
        '        if sil:',
        '            for k in range(N_LATENT_HUBS):',
        '                keep_h = 1.0',
        '                for sm in sil:',
        '                    ov = MODULE_HUB_OVERLAP.get(sm)',
        '                    if ov is not None:',
        '                        keep_h *= max(0.0, 1.0 - ov[k])',
        '                h_tgts[k] *= keep_h',
        '        for k in range(N_LATENT_HUBS):',
        '            tr, tf = HUB_TAUS_MS[k]',
        '            a = exp(-dt_ms / (tr if h_tgts[k] >= self.hubs[k] else tf))',
        '            self.hubs[k] = a * self.hubs[k] + (1.0 - a) * h_tgts[k]',
        '',
        '        # 2) Advance Stage-2A blind persistent bistable attractors (strict zero-drift rest + inhibitory reset)',
        '        a_drvs = _eval_attractor_drives(pf1, pf2, pm1, pm2, ps1)',
        '        for q in range(N_ATTRACTORS):',
        '            tau, g, thr3, bias = ATTRACTOR_PARAMS[q]',
        '            x = self.attractors[q]',
        '            dr = a_drvs[q]',
        '            d_q = max(0.0, dr - bias) + min(0.0, dr)',
        '            x3 = x * x * x',
        '            fb = g * x3 / (x3 + thr3 + 1e-9)',
        '            self.attractors[q] = max(0.0, min(4.2, x + (dt_ms / tau) * (-x + fb + d_q)))',
        '',
        '        # 3) Advance 16 anonymous sensorimotor modules',
        '        hn = [h / 100.0 for h in self.hubs]',
        '        an = list(self.attractors)',
        '        m_tgts = _eval_module_targets(pf1, pf2, pm1, pm2, ps1, hn, an)',
        '        for i, mid in enumerate(MODULE_IDS):',
        '            tr, tf = MODULE_TAUS_MS[i]',
        '            a = exp(-dt_ms / (tr if m_tgts[i] >= self.rates_vec[i] else tf))',
        '            self.rates_vec[i] = a * self.rates_vec[i] + (1.0 - a) * m_tgts[i]',
        '            self.rates[mid] = self.rates_vec[i]',
        '        return dict(self.rates)',
        '',
        '    def run(self, T_ms: int, dt_bin_ms: int, stim_fn, silenced_modules: Optional[Set[str]] = None) -> List[List[float]]:',
        '        self.reset()',
        '        n_bins = T_ms // dt_bin_ms',
        '        acc = [[0.0] * N_MODULES for _ in range(n_bins)]',
        '        for t in range(T_ms):',
        '            u_hz = stim_fn(t) or {}',
        '            r = self.step(u_hz, dt_ms=1.0, silenced_modules=silenced_modules)',
        '            b = t // dt_bin_ms',
        '            if b < n_bins:',
        '                for i, mid in enumerate(MODULE_IDS):',
        '                    acc[b][i] += r[mid] / float(dt_bin_ms)',
        '        return acc',
        '',
        '',
        'if __name__ == "__main__":',
        '    b = BlindCompiledBrain()',
        '    tr = b.run(200, 20, lambda t: {"MOD_06": 160.0} if t >= 20 else {})',
        '    print("BlindCompiledBrain self-test MOD_06 final Hz:", round(tr[-1][MODULE_IDS.index("MOD_06")], 2))',
    ])
    out_path.write_text("\n".join(lines) + "\n")


def load_emitted_brain(path: Path):
    spec = importlib.util.spec_from_file_location("blind_compiled_brain", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    t0 = time.time()
    print("=" * 96)
    print("  STAGE 6: Clipped-ReLU Multi-Timescale Strictly Blind Symbolic Compiler & Dual-Suite Audit")
    print("=" * 96, flush=True)

    s1 = json.loads((RESULTS_DIR / "stage1_blind_circuits.json").read_text())
    s2 = json.loads((RESULTS_DIR / "stage2_blind_topology.json").read_text())
    s3 = json.loads((RESULTS_DIR / "stage3_symbolic_gp_results.json").read_text())
    oracle = BlindConnectomeOracle()

    mods = s1["sensorimotor_modules"]
    M = len(mods)
    mod_ids = [m["id"] for m in mods]
    id_to_idx = {mid: i for i, mid in enumerate(mod_ids)}
    mod_in = [np.array(m["in_nodes"], dtype=np.int32) for m in mods]
    mod_bot = [np.array(m["interior_bottleneck"], dtype=np.int32) for m in mods]
    mod_lesion_frac = {m["id"]: m["lesion_drop_pct"] / 100.0 for m in mods}

    # Stage-2A blind persistent bistable attractors (purely anonymous REC_* IDs!)
    rec_map = {r["id"]: np.array(r["nodes"], dtype=np.int32) for r in s1["recurrent_cores"]}
    att_ids = [r["id"] for r in s2["recurrent_topology"] if r["dynamical_class"] == "persistent_bistable_attractor"]
    att_nodes_list = [rec_map[aid] for aid in att_ids]
    Q_att = len(att_ids)

    all_out = np.unique(np.concatenate([np.array(m["out_nodes"], dtype=np.int32) for m in mods]))
    out_map = {int(n): i for i, n in enumerate(all_out)}
    mod_out_loc = [np.array([out_map[int(n)] for n in m["out_nodes"]], dtype=np.int32) for m in mods]

    all_int = np.unique(np.concatenate(mod_bot))
    int_map = {int(n): i for i, n in enumerate(all_int)}
    all_att_flat = np.concatenate(att_nodes_list) if Q_att > 0 else np.empty(0, dtype=np.int32)
    rec_all_tr = np.concatenate([all_out, all_int, all_att_flat])
    n_out_tot = len(all_out)
    n_int_tot = len(all_int)

    pair_list = [(a, b) for a in range(M) for b in range(a + 1, M)]

    def _run_oracle_env(env_1ms: np.ndarray, dt_bin: int = 10, record_int: bool = False, silenced_mod_id: Optional[str] = None):
        T_ms = len(env_1ms)
        sil_idx = mod_bot[id_to_idx[silenced_mod_id]] if silenced_mod_id is not None else None

        def _ode_stim(t: int):
            row = env_1ms[t]
            act = np.flatnonzero(row > 0.5)
            if len(act) == 0:
                return None, None
            if len(act) == 1:
                mi = int(act[0])
                return mod_in[mi], np.full(len(mod_in[mi]), float(row[mi]), dtype=np.float32)
            acc: Dict[int, float] = {}
            for mi in act:
                hz = float(row[int(mi)])
                for n in mod_in[int(mi)]:
                    ni = int(n)
                    if hz > acc.get(ni, 0.0):
                        acc[ni] = hz
            return np.array(list(acc.keys()), dtype=np.int32), np.array(list(acc.values()), dtype=np.float32)

        rec_arr = rec_all_tr if record_int else all_out
        raw = oracle.run_ode(T_ms, dt_bin, _ode_stim, rec_arr, silenced_idx=sil_idx)
        Y = np.zeros((raw.shape[0], M), dtype=np.float64)
        for i in range(M):
            Y[:, i] = raw[:, mod_out_loc[i]].mean(axis=1)
        if record_int:
            I_arr = raw[:, n_out_tot : n_out_tot + n_int_tot].astype(np.float64)
            A_arr = np.zeros((raw.shape[0], Q_att), dtype=np.float64)
            off = n_out_tot + n_int_tot
            for q in range(Q_att):
                sz = len(att_nodes_list[q])
                A_arr[:, q] = raw[:, off : off + sz].mean(axis=1)
                off += sz
            return Y, I_arr, A_arr
        return Y

    # 6A: Probe 260 Train + 40 Internal Val randomized multi-modal trials (ZERO test contact!)
    print(f"  [6A] Probing 260 Train + 40 Internal Val blind trials ({len(all_int)} interior nodes + {Q_att} Stage-2A persistent attractors)...", flush=True)
    dt_bin, T_cal = 10, 200
    tr_envs = _generate_random_trials(260, M, seed=6001, T_ms=T_cal)
    val_envs = _generate_random_trials(40, M, seed=6002, T_ms=T_cal)

    Uf_tr, Um_tr, Us_tr, Y_tr_list, I_tr_list, A_tr_list = [], [], [], [], [], []
    for env in tr_envs:
        Y_t, I_t, A_t = _run_oracle_env(env, dt_bin=dt_bin, record_int=True)
        Uf_tr.append(_filter_env_1ms(env, TAU_FAST_MS, dt_bin))
        Um_tr.append(_filter_env_1ms(env, TAU_MID_MS, dt_bin))
        Us_tr.append(_filter_env_1ms(env, TAU_SLOW_MS, dt_bin))
        Y_tr_list.append(Y_t)
        I_tr_list.append(I_t)
        A_tr_list.append(A_t)

    Uf_val, Um_val, Us_val, Y_val_list, A_val_list = [], [], [], [], []
    for env in val_envs:
        Y_v, _, A_v = _run_oracle_env(env, dt_bin=dt_bin, record_int=True)
        Uf_val.append(_filter_env_1ms(env, TAU_FAST_MS, dt_bin))
        Um_val.append(_filter_env_1ms(env, TAU_MID_MS, dt_bin))
        Us_val.append(_filter_env_1ms(env, TAU_SLOW_MS, dt_bin))
        Y_val_list.append(Y_v)
        A_val_list.append(A_v)

    # 6B: Unsupervised NMF over TRAINING interior bottleneck activity -> K=20 blind latent hubs!
    K_hubs = 20
    I_tr_cat = np.vstack(I_tr_list)
    H_tr_cat, V_hubs = _nmf(I_tr_cat, k=K_hubs, n_iter=100, seed=42)
    n_b_tr = T_cal // dt_bin
    H_tr_list = [H_tr_cat[i * n_b_tr : (i + 1) * n_b_tr] for i in range(len(tr_envs))]

    mod_hub_overlap: Dict[str, List[float]] = {}
    for mi, m in enumerate(mods):
        b_locs = np.array([int_map[int(n)] for n in m["interior_bottleneck"]], dtype=np.int32)
        ov = []
        for k in range(K_hubs):
            tot_w = float(np.sum(V_hubs[k] ** 2)) + 1e-9
            bot_w = float(np.sum(V_hubs[k, b_locs] ** 2))
            ov.append(min(1.0, bot_w / tot_w))
        mod_hub_overlap[m["id"]] = ov

    # 6C: Fit 20 sparse latent hubs + 7 Stage-2A persistent bistable attractors on TRAIN -> simulate forward!
    Uf_tr_cat, Um_tr_cat, Us_tr_cat = np.vstack(Uf_tr), np.vstack(Um_tr), np.vstack(Us_tr)
    Y_tr_cat = np.vstack(Y_tr_list)
    Phi_h_tr, hub_specs = _build_features(Uf_tr_cat, Um_tr_cat, Us_tr_cat, None, None, pair_list)

    hub_rules, hub_taus = [], []
    for k in range(K_hubs):
        sel, coef = _omp_clipped_sparse_fit(Phi_h_tr, H_tr_cat[:, k], k_max=10, ridge=0.10, refit_clipped=True)
        hub_rules.append([(int(f), float(c)) for f, c in zip(sel, coef)])
        h_tgt_l = [np.clip(Phi_h_tr[i * n_b_tr : (i + 1) * n_b_tr, sel] @ coef, 0.0, 350.0) for i in range(len(tr_envs))]
        hub_taus.append(_fit_asym_tau([h[:, k] for h in H_tr_list], h_tgt_l, dt_bin=float(dt_bin)))

    att_rules, att_params = [], []
    for q in range(Q_att):
        ar_q, ap_q = _fit_bistable_attractor_ode(Phi_h_tr, A_tr_list, n_b_tr, q)
        att_rules.append(ar_q)
        att_params.append(ap_q)

    # Validation-gate each blind persistent attractor STRICTLY on the 40 Internal Validation trials!
    # Any attractor whose closed-loop val R^2 < 0.70 (e.g. rarely excited or noisy latch) is cleanly pruned.
    A_sim_val_raw = _sim_attractors_trials(Uf_val, Um_val, Us_val, att_rules, att_params, pair_list, dt_bin=float(dt_bin))
    A_val_cat = np.vstack(A_val_list)
    A_sim_val_cat = np.vstack(A_sim_val_raw)
    kept_att = []
    for q in range(Q_att):
        yt_q = A_val_cat[:, q]
        yp_q = A_sim_val_cat[:, q]
        ss_tot = float(np.sum((yt_q - yt_q.mean()) ** 2))
        r2_q = 1.0 - float(np.sum((yt_q - yp_q) ** 2)) / (ss_tot + 1e-9) if ss_tot > 10.0 else -1.0
        if r2_q < 0.70 or not att_rules[q]:
            att_rules[q] = []
            att_params[q] = {"tau": 25.0, "g": 0.0, "thr": 0.5, "bias": 1.0}
        else:
            kept_att.append((att_ids[q], round(r2_q, 3)))
    print(f"  [6C] Validation-gated persistent attractors (val R^2 >= 0.70): {kept_att}", flush=True)

    H_sim_tr_list = _sim_hubs_trials(Uf_tr, Um_tr, Us_tr, hub_rules, hub_taus, pair_list, dt_bin=float(dt_bin))
    H_sim_val_list = _sim_hubs_trials(Uf_val, Um_val, Us_val, hub_rules, hub_taus, pair_list, dt_bin=float(dt_bin))
    A_sim_tr_list = _sim_attractors_trials(Uf_tr, Um_tr, Us_tr, att_rules, att_params, pair_list, dt_bin=float(dt_bin))
    A_sim_val_list = _sim_attractors_trials(Uf_val, Um_val, Us_val, att_rules, att_params, pair_list, dt_bin=float(dt_bin))

    Phi_m_tr, mod_specs = _build_features(Uf_tr_cat, Um_tr_cat, Us_tr_cat, np.vstack(H_sim_tr_list), np.vstack(A_sim_tr_list), pair_list)
    Phi_m_val, _ = _build_features(np.vstack(Uf_val), np.vstack(Um_val), np.vstack(Us_val), np.vstack(H_sim_val_list), np.vstack(A_sim_val_list), pair_list)
    Y_val_cat = np.vstack(Y_val_list)

    # Select optimal sparse rule budget `k_mod` strictly on the 40 INTERNAL VALIDATION rollouts!
    print("  [6C] Selecting optimal Clipped-ReLU + Bistable-Attractor sparse rule budget strictly on 40 Internal Val rollouts...", flush=True)
    best_val_bic = 1e18
    best_cfg = None
    val_sweep_log = []
    n_b_val = T_cal // dt_bin

    for k_mod in (10, 14, 18, 24, 30):
        m_rules, m_taus = [], []
        vp_cols = []
        for i in range(M):
            sel, coef = _omp_clipped_sparse_fit(Phi_m_tr, Y_tr_cat[:, i], k_max=k_mod, ridge=0.12, refit_clipped=True)
            m_rules.append([(int(f), float(c)) for f, c in zip(sel, coef)])
            y_tgt_tr = [np.clip(Phi_m_tr[t * n_b_tr : (t + 1) * n_b_tr, sel] @ coef, 0.0, 350.0) for t in range(len(tr_envs))]
            tr_i, tf_i = _fit_asym_tau([y[:, i] for y in Y_tr_list], y_tgt_tr, dt_bin=float(dt_bin))
            m_taus.append((tr_i, tf_i))

            ar, af = math.exp(-dt_bin / tr_i), math.exp(-dt_bin / tf_i)
            y_tgt_val_all = np.clip(Phi_m_val[:, sel] @ coef, 0.0, 350.0)
            preds_i = np.zeros(len(Y_val_cat), dtype=np.float64)
            for tv in range(len(val_envs)):
                s = 0.0
                off = tv * n_b_val
                for b in range(n_b_val):
                    u = float(y_tgt_val_all[off + b])
                    a = ar if u >= s else af
                    s = a * s + (1.0 - a) * u
                    preds_i[off + b] = s
            vp_cols.append(preds_i)

        vp_cat = np.column_stack(vp_cols)
        val_mse = float(np.mean((Y_val_cat - vp_cat) ** 2))
        val_r = float(np.corrcoef(Y_val_cat.ravel(), vp_cat.ravel())[0, 1])
        val_l2 = float(np.linalg.norm(Y_val_cat - vp_cat) / (np.linalg.norm(Y_val_cat) + 1e-9) * 100.0)
        tot_rules = sum(len(r) for r in hub_rules) + sum(len(r) for r in att_rules) + sum(len(r) for r in m_rules)
        n_val_pts = Y_val_cat.size
        bic = n_val_pts * math.log(max(val_mse, 1e-6)) + 1.0 * tot_rules * math.log(max(n_val_pts, 2))
        val_sweep_log.append({"k_mod": k_mod, "total_rules": tot_rules, "val_r": round(val_r, 4), "val_l2_pct": round(val_l2, 2), "val_bic": round(bic, 1)})
        print(f"       Internal Val sweep k_mod={k_mod:2d} ({tot_rules:3d} sparse rules): val_r={val_r:.4f}, val_L2={val_l2:.1f}%, BIC={bic:.1f}", flush=True)
        if bic < best_val_bic:
            best_val_bic = bic
            best_cfg = (k_mod, tot_rules, m_rules, m_taus, val_r, val_l2)

    win_k, win_rules, win_m_rules, win_m_taus, win_vr, win_vl2 = best_cfg
    print(f"  [6C] Validation-BIC winner: k_mod={win_k} ({win_rules} sparse rules; val_r={win_vr:.4f}, val_L2={win_vl2:.1f}%)", flush=True)

    # 6D: Emit standalone zero-dense-matrix Python executable & verify static blindness!
    emit_compiled_brain(
        mod_ids, K_hubs, att_ids, hub_rules, hub_taus, hub_specs, att_rules, att_params,
        win_m_rules, win_m_taus, mod_specs, mod_lesion_frac, mod_hub_overlap, s3, EMITTED_PATH,
    )
    n_lines = len(EMITTED_PATH.read_text().splitlines())
    blind_audit = audit_all()
    assert blind_audit["strictly_blind"], f"Blindness violation: {blind_audit['violations']}"
    print(f"  [6D] Emitted {EMITTED_PATH.name} ({n_lines} lines, {win_rules} sparse rules) | Static blindness audit: PASSED ({len(blind_audit['checked_files'])} files)!", flush=True)

    compiled_mod = load_emitted_brain(EMITTED_PATH)
    brain = compiled_mod.BlindCompiledBrain()

    def _run_suite(suite_name: str, suite_specs: list) -> dict:
        all_t, all_p, per_t = [], [], []
        long_r = 0.0
        for name, T_ms, db, sfn in suite_specs:
            env = np.zeros((T_ms, M), dtype=np.float32)
            for t in range(T_ms):
                du = sfn(t) or {}
                for mid, hz in du.items():
                    env[t, id_to_idx[mid]] = float(hz)
            y_true = _run_oracle_env(env, dt_bin=db, record_int=False)
            y_pred = np.array(brain.run(T_ms, db, sfn), dtype=np.float64)
            all_t.append(y_true.ravel())
            all_p.append(y_pred.ravel())
            rt = float(np.corrcoef(y_true.ravel(), y_pred.ravel())[0, 1]) if (np.std(y_true) > 1e-6 and np.std(y_pred) > 1e-6) else 0.0
            l2t = float(np.linalg.norm(y_true - y_pred) / (np.linalg.norm(y_true) + 1e-9) * 100.0)
            if T_ms >= 1000:
                long_r = rt
            per_t.append({"test": name, "T_ms": T_ms, "pearson_r": round(rt, 4), "rel_l2_pct": round(l2t, 2)})
            print(f"    [{suite_name}] {name:26s} (T={T_ms:4d} ms): r={rt:.4f}, rel_L2={l2t:.1f}%", flush=True)
        vt, vp = np.concatenate(all_t), np.concatenate(all_p)
        gr = float(np.corrcoef(vt, vp)[0, 1])
        gl2 = float(np.linalg.norm(vt - vp) / (np.linalg.norm(vt) + 1e-9) * 100.0)
        act_m = (vt > 5.0) | (vp > 5.0)
        ar = float(np.corrcoef(vt[act_m], vp[act_m])[0, 1])
        return {
            "per_test": per_t,
            "summary": {
                "global_pearson_r": round(gr, 4),
                "active_only_pearson_r": round(ar, 4),
                "global_rel_l2_pct": round(gl2, 2),
                "long_1000ms_rollout_r": round(long_r, 4),
            },
        }

    blind10_orig = [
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
        ("S07_visual_10_15", 250, 10, lambda t: {"MOD_10": 150.0 if t >= 20 else 0.0, "MOD_15": 140.0 if 80 <= t < 200 else 0.0, "MOD_06": 120.0 if 120 <= t < 220 else 0.0}),
        ("S08_low_amp_trio", 250, 10, lambda t: {"MOD_05": 75.0, "MOD_09": 80.0, "MOD_12": 85.0 if 95 <= t < 195 else 0.0} if t >= 20 else {}),
        ("S09_staggered_five", 250, 10, lambda t: {"MOD_00": 130.0 if 15 <= t < 110 else 0.0, "MOD_03": 140.0 if 55 <= t < 155 else 0.0, "MOD_07": 125.0 if 95 <= t < 195 else 0.0, "MOD_11": 150.0 if 135 <= t < 235 else 0.0}),
        ("S10_sealed_1000ms", 1000, 20, lambda t: {
            "MOD_02": 145.0 if (40 <= t < 450 or 650 <= t < 940) else 0.0,
            "MOD_08": 150.0 if 180 <= t < 560 else 0.0,
            "MOD_11": 140.0 if 320 <= t < 700 else 0.0,
            "MOD_05": 155.0 if 480 <= t < 860 else 0.0,
            "MOD_13": 135.0 if 600 <= t < 960 else 0.0,
        }),
    ]

    print("  [6E] Evaluating ACTUAL exported blind_compiled_brain.py on Original Untouched Blind-10...", flush=True)
    res_orig = _run_suite("Blind10", blind10_orig)

    print("  [6F] Evaluating ACTUAL exported blind_compiled_brain.py on Brand-New Sealed Holdout-10...", flush=True)
    res_sealed = _run_suite("Sealed10", sealed10)

    print("  [6G] 8-Module Paired Causal Knockout Delta Audit (top-8 deepest blind modules, delta_r = r_KO - r_intact):", flush=True)
    ko_targets = [m["id"] for m in sorted(mods, key=lambda x: -x["lesion_drop_pct"])[:8]]
    ko_results = []
    dt_o_list, dt_c_list, dt_o4, dt_c4 = [], [], [], []
    for ki, kmod in enumerate(ko_targets):
        sfn = lambda t, km=kmod: {km: 160.0} if t >= 20 else {}
        env = np.zeros((160, M), dtype=np.float32)
        env[20:, id_to_idx[kmod]] = 160.0
        o_int = _run_oracle_env(env, dt_bin=20, record_int=False)[-3:].mean(axis=0)
        o_ko = _run_oracle_env(env, dt_bin=20, record_int=False, silenced_mod_id=kmod)[-3:].mean(axis=0)
        c_int = np.array(brain.run(160, 20, sfn), dtype=np.float64)[-3:].mean(axis=0)
        c_ko = np.array(brain.run(160, 20, sfn, silenced_modules={kmod}), dtype=np.float64)[-3:].mean(axis=0)
        dr_o, dr_c = o_ko - o_int, c_ko - c_int
        dt_o_list.append(dr_o); dt_c_list.append(dr_c)
        if ki < 4:
            dt_o4.append(dr_o); dt_c4.append(dr_c)
        r_dr = float(np.corrcoef(dr_o, dr_c)[0, 1]) if (np.std(dr_o) > 1e-6 and np.std(dr_c) > 1e-6) else 0.0
        kidx = id_to_idx[kmod]
        ko_results.append({
            "silenced_module": kmod,
            "oracle_self_delta_hz": round(float(dr_o[kidx]), 2),
            "compiled_self_delta_hz": round(float(dr_c[kidx]), 2),
            "delta_r_across_16_modules_pearson_r": round(r_dr, 4),
        })
        print(f"    [6G] KO {kmod}: oracle delta={dr_o[kidx]:+6.1f} Hz vs compiled delta={dr_c[kidx]:+6.1f} Hz | 16-mod delta_r r={r_dr:.4f}", flush=True)

    pooled_ko4_r = float(np.corrcoef(np.concatenate(dt_o4), np.concatenate(dt_c4))[0, 1])
    pooled_ko8_r = float(np.corrcoef(np.concatenate(dt_o_list), np.concatenate(dt_c_list))[0, 1])

    payload = {
        "emitted_file": str(EMITTED_PATH),
        "emitted_lines": n_lines,
        "internal_val_sweep": val_sweep_log,
        "selected_k_mod": win_k,
        "total_sparse_rules": win_rules,
        "n_latent_hubs": K_hubs,
        "static_blindness_audit": blind_audit,
        "untouched_blind10_per_test": res_orig["per_test"],
        "untouched_blind10_summary": res_orig["summary"],
        "sealed_holdout10_per_test": res_sealed["per_test"],
        "sealed_holdout10_summary": res_sealed["summary"],
        "paired_causal_ko_delta": {
            "per_knockout": ko_results,
            "pooled_4deep_delta_r_pearson_r": round(pooled_ko4_r, 4),
            "pooled_8deep_delta_r_pearson_r": round(pooled_ko8_r, 4),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "stage6_blind_compiler_results.json"
    out_path.write_text(json.dumps(payload, indent=2))

    s_o, s_s = res_orig["summary"], res_sealed["summary"]
    print("-" * 96)
    print(f"  Stage 6 DONE in {payload['elapsed_s']:.2f}s | {win_rules} sparse rules (20 blind hubs + 16 mods)")
    print(f"    Original Untouched Blind-10 : r={s_o['global_pearson_r']:.4f} (active r={s_o['active_only_pearson_r']:.4f}, L2={s_o['global_rel_l2_pct']:.1f}%, 1000ms r={s_o['long_1000ms_rollout_r']:.4f})")
    print(f"    Brand-New Sealed Holdout-10 : r={s_s['global_pearson_r']:.4f} (active r={s_s['active_only_pearson_r']:.4f}, L2={s_s['global_rel_l2_pct']:.1f}%, 1000ms r={s_s['long_1000ms_rollout_r']:.4f})")
    print(f"    Paired Causal KO delta_r    : 4-deep r={pooled_ko4_r:.4f} | 8-deep r={pooled_ko8_r:.4f}")
    print("=" * 96)


if __name__ == "__main__":
    main()
