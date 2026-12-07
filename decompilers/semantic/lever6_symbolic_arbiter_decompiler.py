#!/usr/bin/env python3
"""LEVER 6: Sparse Symbolic Circuit Decompiler for the 2-Stage Whole-Brain Arbiter.

Replaces the 8,600 dense ridge-regressed entries (`W_IN_HUB` 1,200 + `W_FEAT` 3,700 + `V_SHUNT` 3,700)
in `CompiledWholeBrain2Stage` with **explicit, named, sparse anatomical circuit rules**:
  1. Bilateral Dale's-law hub equations: `HUB_h = sat_h * tanh(sum_{m in top-k} w * d_m / sat_h)`
  2. Sparse bilateral motor-drive rules: self-drive + top-k named cross-modal / hub relays (zero collinear soup!)
  3. Sparse named shunting veto rules:   `exp(-sum v * veto_source)` (e.g. Looming -| Feeding)

Benchmarks a full sparsity Pareto sweep head-to-head against the 8,600-entry dense baseline on the
EXACT SAME 10 unseen 250 ms multi-modal stress tests in the 139,255-neuron FlyBrainODE!

Outputs:
  - `results/semantic/lever6_symbolic_arbiter_results.json`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize, nnls

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decompilers.functional.common import PHYSIOLOGY_FAMILY, ShiuNetwork, load_full_ode
from decompilers.semantic.lever2_2stage_hub_compiler import build_24_named_central_hubs, rollout_139k_with_hubs
from decompilers.semantic.stage4_v2_wholebrain_compiler import build_25mod_io

OUT_DIR = REPO_ROOT / "results" / "semantic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FUNC_DIR = REPO_ROOT / "results" / "functional"


def short_mod(mid: str) -> str:
    """Compact human-readable tag, e.g. 'M02_visu_LC12_to_DNp70' -> 'M02_LC12'."""
    parts = mid.split("_")
    if len(parts) >= 3:
        return f"{parts[0]}_{parts[2]}"
    return mid[:14]


def omp_nnls(X: np.ndarray, y: np.ndarray, k_max: int, min_gain: float = 0.015) -> List[Tuple[int, float]]:
    """Greedy non-negative orthogonal matching pursuit (Dale's-law excitatory feature selection)."""
    if float(np.linalg.norm(y)) < 1e-6:
        return []
    selected: List[int] = []
    res = y.copy()
    tot_var = float(np.dot(y, y)) + 1e-12
    prev_err = tot_var
    for _ in range(k_max):
        corr = X.T @ res
        for s in selected:
            corr[s] = -1e9
        best = int(np.argmax(corr))
        if corr[best] <= 0.0:
            break
        cand = selected + [best]
        w, _ = nnls(X[:, cand], y)
        res_new = y - X[:, cand] @ w
        err_new = float(np.dot(res_new, res_new))
        if (prev_err - err_new) / tot_var < min_gain and len(selected) >= 1:
            break
        selected = cand
        res = res_new
        prev_err = err_new
    if not selected:
        return []
    w, _ = nnls(X[:, selected], y)
    return [(int(idx), float(val)) for idx, val in zip(selected, w) if val > 0.25]


def omp_signed(
    X: np.ndarray,
    y: np.ndarray,
    force_idx: List[int],
    k_extra: int,
    ridge: float = 0.25,
    min_gain: float = 0.008,
) -> List[Tuple[int, float]]:
    """Greedy signed OMP starting from `force_idx` (e.g. self-pathway) with small ridge."""
    if float(np.linalg.norm(y)) < 1e-6:
        return []
    selected = list(dict.fromkeys(force_idx))
    tot_var = float(np.dot(y, y)) + 1e-12

    def solve_sub(cols):
        Xs = X[:, cols]
        w = np.linalg.solve(Xs.T @ Xs + ridge * np.eye(len(cols)), Xs.T @ y)
        r = y - Xs @ w
        return w, r, float(np.dot(r, r))

    w, res, prev_err = solve_sub(selected)
    for _ in range(k_extra):
        scores = np.abs(X.T @ res) / (np.linalg.norm(X, axis=0) + 1e-6)
        for s in selected:
            scores[s] = -1.0
        best = int(np.argmax(scores))
        if scores[best] <= 0.0:
            break
        cand = selected + [best]
        w_new, res_new, err_new = solve_sub(cand)
        if (prev_err - err_new) / tot_var < min_gain:
            break
        selected, w, res, prev_err = cand, w_new, res_new, err_new
    return [(int(idx), float(val)) for idx, val in zip(selected, w) if abs(val) > 0.5]


def fit_sparse_symbolic_2stage(
    D_in: np.ndarray,
    Y_hub: np.ndarray,
    Y_cmd: np.ndarray,
    k_hub: int,
    k_exc_extra: int,
    k_shunt: int,
    bilateral_hubs: bool = True,
) -> dict:
    """Fit a 100% sparse symbolic 2-stage model and return explicit sparse rules + dense equivalents."""
    N, D = D_in.shape
    K = D // 2
    H = Y_hub.shape[1]

    # --- Stage A: Sparse non-negative Dale's-law equations for the 24 named central hubs ---
    sat_hub = np.maximum(Y_hub.max(axis=0) * 1.15, 15.0).astype(np.float32)
    Z_hub = sat_hub[None, :] * np.arctanh(np.clip(Y_hub / sat_hub[None, :], 0.0, 0.95))

    # Bilateral pooled input features D_bilat [N, 25] = d_L + d_R (symmetric drive)
    D_bilat = (D_in[:, :K] + D_in[:, K:]).astype(np.float64)
    W_in_hub = np.zeros((H, D), dtype=np.float32)
    hub_rules: List[List[Tuple[str, int, float]]] = []  # (mode='bilat'|'L'|'R', idx, w)

    for hi in range(H):
        if bilateral_hubs:
            # First select sparse bilateral module drivers
            picked = omp_nnls(D_bilat, Z_hub[:, hi].astype(np.float64), k_max=k_hub, min_gain=0.012)
            # Refine with L-BFGS-B in true post-tanh firing-rate space!
            if picked:
                cols = [c for c, _ in picked]
                w0 = np.array([w for _, w in picked], dtype=np.float64)
                Xb = D_bilat[:, cols]
                yh = Y_hub[:, hi].astype(np.float64)
                sh = float(sat_hub[hi])

                def lhub(wv):
                    pr = sh * np.tanh(np.maximum(0.0, Xb @ wv) / sh)
                    return float(np.mean((pr - yh) ** 2))

                res = minimize(lhub, w0, method="L-BFGS-B", bounds=[(0.0, sh * 4.0)] * len(cols), options={"maxiter": 60})
                rules_h = []
                for m_idx, wv in zip(cols, res.x):
                    if float(wv) > 0.5:
                        W_in_hub[hi, m_idx] = float(wv)
                        W_in_hub[hi, K + m_idx] = float(wv)
                        rules_h.append(("bilat", int(m_idx), round(float(wv), 2)))
                hub_rules.append(rules_h)
            else:
                hub_rules.append([])
        else:
            picked = omp_nnls(D_in.astype(np.float64), Z_hub[:, hi].astype(np.float64), k_max=k_hub * 2, min_gain=0.010)
            rules_h = []
            for ch_idx, wv in picked:
                W_in_hub[hi, ch_idx] = float(wv)
                side = "L" if ch_idx < K else "R"
                rules_h.append((side, int(ch_idx % K), round(float(wv), 2)))
            hub_rules.append(rules_h)

    H_pred = sat_hub[None, :] * np.tanh(np.maximum(0.0, D_in @ W_in_hub.T) / sat_hub[None, :])
    H_norm = H_pred / np.maximum(sat_hub[None, :], 1.0)
    F_stage2 = np.hstack([D_in, H_norm]).astype(np.float64)
    NF = F_stage2.shape[1]

    # --- Stage B: Sparse motor-drive + named shunting veto rules ---
    sat_cmd = np.maximum(Y_cmd.max(axis=0) * 1.15, 25.0).astype(np.float32)
    Z_cmd = sat_cmd[None, :] * np.arctanh(np.clip(Y_cmd / sat_cmd[None, :], 0.0, 0.95))

    W_feat = np.zeros((D, NF), dtype=np.float32)
    V_shunt = np.zeros((D, NF), dtype=np.float32)
    cmd_lin_rules: List[List[Tuple[int, float]]] = []
    cmd_shunt_rules: List[List[Tuple[int, float]]] = []

    for i in range(D):
        y_i = Y_cmd[:, i].astype(np.float64)
        if float(y_i.max()) < 4.0:
            cmd_lin_rules.append([])
            cmd_shunt_rules.append([])
            continue

        # Always include ipsilateral self-drive `i` (+ contralateral mirror twin `i^K` if strong)
        twin = (i + K) % D
        force = [i, twin] if float(np.dot(F_stage2[:, twin], y_i)) > 0.12 * float(np.dot(F_stage2[:, i], y_i)) else [i]
        picked_lin = omp_signed(F_stage2, Z_cmd[:, i].astype(np.float64), force_idx=force, k_extra=k_exc_extra, min_gain=0.008)
        top_lin = [c for c, _ in picked_lin]
        w_lin0 = np.array([w for _, w in picked_lin], dtype=np.float64)

        sat_i0 = float(sat_cmd[i])
        lin0 = np.maximum(0.0, F_stage2[:, top_lin] @ w_lin0)
        pr0 = sat_i0 * np.tanh(lin0 / sat_i0)

        # Pick top k_shunt multiplicative veto sources where pr0 over-predicts y_i
        res_over = np.maximum(0.0, pr0 - y_i)
        sh_sc = F_stage2.T @ res_over
        sh_sc[i] = 0.0
        top_sh = [int(c) for c in np.argsort(-sh_sc)[:k_shunt] if sh_sc[c] > 1.5]

        F_lin = F_stage2[:, top_lin]
        F_sh = F_stage2[:, top_sh] if top_sh else np.zeros((N, 0), np.float64)
        n_l, n_s = len(top_lin), len(top_sh)

        x0 = np.concatenate([[sat_i0], w_lin0, np.zeros(n_s)])
        bnds = (
            [(max(float(y_i.max()) * 0.75, 15.0), sat_i0 * 2.5)]
            + [(-sat_i0 * 4.0, sat_i0 * 4.0)] * n_l
            + [(0.0, 5.0)] * n_s
        )

        def loss_c(xv):
            sc_v = float(xv[0])
            wl = xv[1:1 + n_l]
            vs = xv[1 + n_l:]
            lin = np.maximum(0.0, F_lin @ wl)
            gate = np.exp(-(F_sh @ vs)) if n_s else 1.0
            pr = sc_v * np.tanh((lin * gate) / sc_v)
            return float(np.mean((pr - y_i) ** 2)) + 0.015 * float(np.sum(vs ** 2))

        res_c = minimize(loss_c, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 80})
        sat_cmd[i] = float(res_c.x[0])
        l_rules, s_rules = [], []
        for idx_l, c in enumerate(top_lin):
            wv = float(res_c.x[1 + idx_l])
            if abs(wv) > 1.0:
                W_feat[i, c] = wv
                l_rules.append((int(c), round(wv, 2)))
        for idx_s, c in enumerate(top_sh):
            vv = float(res_c.x[1 + n_l + idx_s])
            if vv > 0.05:
                V_shunt[i, c] = vv
                s_rules.append((int(c), round(vv, 3)))
        cmd_lin_rules.append(l_rules)
        cmd_shunt_rules.append(s_rules)

    n_hub_rules = sum(len(r) for r in hub_rules)
    n_lin_rules = sum(len(r) for r in cmd_lin_rules)
    n_sh_rules = sum(len(r) for r in cmd_shunt_rules)
    return {
        "sat_hub": sat_hub,
        "sat_cmd": sat_cmd,
        "W_in_hub": W_in_hub,
        "W_feat": W_feat,
        "V_shunt": V_shunt,
        "hub_rules": hub_rules,
        "cmd_lin_rules": cmd_lin_rules,
        "cmd_shunt_rules": cmd_shunt_rules,
        "counts": {
            "hub_rules": n_hub_rules,
            "cmd_lin_rules": n_lin_rules,
            "cmd_shunt_rules": n_sh_rules,
            "total_rules": n_hub_rules + n_lin_rules + n_sh_rules,
        },
    }


def eval_2stage_params(
    params: dict,
    k_half: np.ndarray,
    n_hill: np.ndarray,
    tau_ms: np.ndarray,
    unseen_gt: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
) -> dict:
    """Evaluate a 2-stage parameter set zero-shot on all 10 unseen 250 ms multi-modal tests."""
    W_in_hub = params["W_in_hub"]
    SAT_HUB = params["sat_hub"]
    W_feat = params["W_feat"]
    V_shunt = params["V_shunt"]
    SAT_CMD = params["sat_cmd"]
    K = len(k_half) // 2
    H = len(SAT_HUB)

    all_gt_c, all_pr_c, all_gt_h, all_pr_h = [], [], [], []
    per_test = {}
    for tname, stim, gt_c, gt_h in unseen_gt:
        s = np.zeros(2 * K, np.float32)
        h = np.zeros(H, np.float32)
        r = np.zeros(2 * K, np.float32)
        pr_c = np.zeros_like(gt_c)
        pr_h = np.zeros_like(gt_h)
        dt_ms = 10.0
        for tb in range(stim.shape[0]):
            x = np.maximum(0.0, stim[tb])
            s += (1.0 - np.exp(-dt_ms / 8.0)) * (x - s)
            d = np.power(np.maximum(s, 0.0), n_hill) / (np.power(k_half, n_hill) + np.power(np.maximum(s, 0.0), n_hill) + 1e-9)
            h_tgt = SAT_HUB * np.tanh(np.maximum(0.0, W_in_hub @ d) / np.maximum(SAT_HUB, 1.0))
            h += (1.0 - np.exp(-dt_ms / 10.0)) * (h_tgt - h)
            h_norm = h / np.maximum(SAT_HUB, 1.0)
            feat = np.concatenate([d, h_norm])
            lin = np.maximum(0.0, W_feat @ feat)
            gate = np.exp(-np.maximum(0.0, V_shunt @ feat))
            tgt = SAT_CMD * np.tanh((lin * gate) / np.maximum(SAT_CMD, 10.0))
            r += (1.0 - np.exp(-dt_ms / np.maximum(tau_ms, 2.0))) * (tgt - r)
            pr_c[tb] = r
            pr_h[tb] = h
        a_c, b_c = gt_c[2:].ravel(), pr_c[2:].ravel()
        a_h, b_h = gt_h[2:].ravel(), pr_h[2:].ravel()
        rc = float(np.corrcoef(a_c, b_c)[0, 1]) if a_c.std() > 1e-5 and b_c.std() > 1e-5 else 0.0
        l2c = float(np.linalg.norm(a_c - b_c) / max(np.linalg.norm(a_c), 1e-6))
        rh = float(np.corrcoef(a_h, b_h)[0, 1]) if a_h.std() > 1e-5 and b_h.std() > 1e-5 else 0.0
        per_test[tname] = {"r": round(rc, 4), "l2_pct": round(l2c * 100.0, 2), "hub_r": round(rh, 4)}
        all_gt_c.append(gt_c[2:]); all_pr_c.append(pr_c[2:])
        all_gt_h.append(gt_h[2:]); all_pr_h.append(pr_h[2:])

    G_c, P_c = np.concatenate(all_gt_c, axis=0), np.concatenate(all_pr_c, axis=0)
    G_h, P_h = np.concatenate(all_gt_h, axis=0), np.concatenate(all_pr_h, axis=0)
    glob_r = float(np.corrcoef(G_c.ravel(), P_c.ravel())[0, 1])
    glob_l2 = float(np.linalg.norm(G_c - P_c) / max(np.linalg.norm(G_c), 1e-6))
    hub_r = float(np.corrcoef(G_h.ravel(), P_h.ravel())[0, 1])
    mod_rs = [
        float(np.corrcoef(G_c[:, c], P_c[:, c])[0, 1])
        for c in range(2 * K)
        if G_c[:, c].std() > 1.0 and P_c[:, c].std() > 1e-5
    ]
    return {
        "global_r": round(glob_r, 4),
        "global_l2_pct": round(glob_l2 * 100.0, 2),
        "mean_mod_r": round(float(np.mean(mod_rs)), 4),
        "hub_zeroshot_r": round(hub_r, 4),
        "per_test": per_test,
    }


def main():
    t0 = time.time()
    print("=" * 96)
    print("  LEVER 6: Sparse Symbolic Circuit Decompiler (8,600 Dense Weights -> Named Sparse Rules)")
    print("=" * 96, flush=True)

    atlas = json.loads((FUNC_DIR / "wholebrain_atlas.json").read_text())
    motifs = json.loads((FUNC_DIR / "wholebrain_backbones_motifs.json").read_text())
    org5 = json.loads((OUT_DIR / "organ5_dark_matter_results.json").read_text())

    brain = load_full_ode(backend="cpp")
    _, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    mod_ids, in_L, in_R, rec_cmd, pos_L_c, pos_R_c = build_25mod_io(atlas, meta)
    hub_names, hub_arrs = build_24_named_central_hubs(org5, meta)
    K, D, H = len(mod_ids), 2 * len(mod_ids), len(hub_names)

    rec_all = np.ascontiguousarray(np.unique(np.concatenate([rec_cmd] + hub_arrs)), dtype=np.int32)
    rmap = {int(g): i for i, g in enumerate(rec_all)}
    pos_L = [np.array([rmap[int(g)] for g in rec_cmd[p]], dtype=np.int32) for p in pos_L_c]
    pos_R = [np.array([rmap[int(g)] for g in rec_cmd[p]], dtype=np.int32) for p in pos_R_c]
    pos_H = [np.array([rmap[int(g)] for g in arr], dtype=np.int32) for arr in hub_arrs]

    # 1. Exact same 470 calibration snapshots as Lever 2
    t_gen = time.time()
    rng = np.random.default_rng(1337)
    X_hz, Y_cmd, Y_hub = [], [], []
    R100, R200, R300 = np.zeros((D, D), np.float32), np.zeros((D, D), np.float32), np.zeros((D, D), np.float32)
    for ch in range(D):
        for hv, Rm in [(100.0, R100), (200.0, R200), (300.0, R300)]:
            st = np.zeros((15, D), np.float32); st[2:, ch] = hv
            yc, yh = rollout_139k_with_hubs(brain, in_L, in_R, rec_all, pos_L, pos_R, pos_H, st)
            c_ss, h_ss = yc[-4:].mean(0), yh[-4:].mean(0)
            Rm[:, ch] = c_ss
            x_v = np.zeros(D, np.float32); x_v[ch] = hv
            X_hz.append(x_v); Y_cmd.append(c_ss); Y_hub.append(h_ss)
    for k_i in range(320):
        n_co = 2 if k_i < 160 else (3 if k_i < 250 else 4)
        cols = rng.choice(D, size=n_co, replace=False)
        st = np.zeros((15, D), np.float32); x_v = np.zeros(D, np.float32)
        for c in cols:
            hv = float(rng.uniform(120.0, 250.0))
            st[2:, c] = hv; x_v[c] = hv
        yc, yh = rollout_139k_with_hubs(brain, in_L, in_R, rec_all, pos_L, pos_R, pos_H, st)
        X_hz.append(x_v); Y_cmd.append(yc[-4:].mean(0)); Y_hub.append(yh[-4:].mean(0))
    X_hz = np.stack(X_hz, axis=0)
    Y_cmd = np.stack(Y_cmd, axis=0)
    Y_hub = np.stack(Y_hub, axis=0)

    # Fit Hill constants identically to Lever 2
    k_half = np.full(D, 75.0, np.float32)
    n_hill = np.full(D, 1.5, np.float32)
    tau_ms = np.full(D, 12.0, np.float32)
    for m, mt in enumerate(motifs["modules"]):
        tau_ms[m] = tau_ms[K + m] = max(4.0, float(mt["dynamics"]["tau_ms"]) + 4.0)
    for ch in range(D):
        p1, p2, p3 = float(np.linalg.norm(R100[:, ch])), float(np.linalg.norm(R200[:, ch])), float(np.linalg.norm(R300[:, ch]))
        if p3 > 1.0 and p2 > 1.0:
            r12, r23 = np.clip(p1 / max(p2, 1e-5), 0.05, 0.98), np.clip(p2 / max(p3, 1e-5), 0.40, 0.995)
            be, bkn = 1e9, (75.0, 1.5)
            for nv in (1.0, 1.3, 1.7, 2.2, 2.8):
                for kv in (25.0, 45.0, 65.0, 90.0, 120.0, 160.0):
                    h1, h2, h3 = (100.0**nv)/(kv**nv+100.0**nv), (200.0**nv)/(kv**nv+200.0**nv), (300.0**nv)/(kv**nv+300.0**nv)
                    e = (h1 / h2 - r12) ** 2 + (h2 / h3 - r23) ** 2
                    if e < be:
                        be, bkn = e, (kv, nv)
            k_half[ch], n_hill[ch] = bkn
    D_in = (X_hz ** n_hill[None, :]) / (k_half[None, :] ** n_hill[None, :] + X_hz ** n_hill[None, :] + 1e-9)

    # 2. Exact same 10 unseen 250 ms multi-modal verification protocols as Lever 2!
    def mk_test(spec: dict) -> np.ndarray:
        s = np.zeros((25, D), np.float32)
        for ch, (t1, t2, hz) in spec.items():
            s[t1:t2, ch] = hz
        return s

    tests = [
        ("unseen_olf_vs_loom_pulse",        mk_test({0: (2, 22, 180.0), 25: (2, 22, 180.0), 1: (10, 18, 220.0), 26: (10, 18, 220.0)})),
        ("unseen_feed_vs_groom_vs_loom",    mk_test({3: (2, 22, 190.0), 28: (2, 22, 190.0), 4: (8, 16, 200.0), 29: (8, 16, 200.0), 1: (15, 22, 210.0)})),
        ("unseen_visual_pursuit_LR_swap",   mk_test({2: (2, 12, 200.0), 27: (12, 22, 200.0), 7: (5, 19, 170.0)})),
        ("unseen_vnc_ips_broadcast_storm",  mk_test({23: (2, 22, 200.0), 48: (2, 22, 200.0), 3: (6, 20, 170.0), 28: (6, 20, 170.0)})),
        ("unseen_vnc_gng_avlp_vs_feeding",  mk_test({20: (2, 22, 180.0), 45: (2, 22, 180.0), 21: (8, 20, 200.0), 3: (4, 22, 180.0)})),
        ("unseen_deep_vis_M18_M19_M13",     mk_test({17: (2, 18, 200.0), 42: (2, 18, 200.0), 18: (6, 22, 190.0), 12: (10, 22, 200.0)})),
        ("unseen_random_6mod_head_and_vnc", mk_test({0: (3, 18, 160.0), 6: (5, 21, 180.0), 24: (2, 20, 190.0), 49: (2, 20, 190.0), 34: (8, 22, 170.0), 11: (4, 15, 190.0)})),
        ("unseen_oscillating_conflict",     np.array([np.where(np.arange(D) == 1, 150.0*(1+np.sin(tb*0.6)), np.where(np.arange(D) == 28, 180.0*(1-np.sin(tb*0.6)), 0.0)) for tb in range(25)], dtype=np.float32)),
        ("unseen_vnc_multi_plus_auditory",  mk_test({22: (2, 22, 190.0), 47: (2, 22, 190.0), 8: (5, 19, 180.0), 33: (5, 19, 180.0), 19: (10, 22, 190.0)})),
        ("unseen_wholebrain_8mod_storm",    mk_test({0: (2, 22, 150.0), 2: (4, 20, 160.0), 4: (6, 22, 160.0), 13: (3, 19, 170.0), 23: (5, 22, 180.0), 26: (8, 18, 180.0), 31: (2, 16, 170.0), 46: (7, 22, 180.0)})),
    ]
    unseen_gt = []
    for tname, stim in tests:
        gt_c, gt_h = rollout_139k_with_hubs(brain, in_L, in_R, rec_all, pos_L, pos_R, pos_H, stim)
        unseen_gt.append((tname, stim, gt_c, gt_h))
    print(f"  Generated 470 calibration + 10 unseen 139k GT suites in {time.time() - t_gen:.2f}s", flush=True)

    # 3. ZERO-LEAKAGE MODEL SELECTION via internal 390-train / 80-val split of the 470 calibration snapshots!
    #    ZERO contact with ANY temporal test suite during hyperparameter selection!
    tr_idx = np.arange(0, 390)   # 150 singles + 240 multi-modal combos
    va_idx = np.arange(390, 470) # 80 held-out internal validation combos

    def eval_static_val(p: dict, D_va: np.ndarray, Yh_va: np.ndarray, Yc_va: np.ndarray) -> dict:
        h_pr = p["sat_hub"][None, :] * np.tanh(np.maximum(0.0, D_va @ p["W_in_hub"].T) / np.maximum(p["sat_hub"][None, :], 1.0))
        h_nm = h_pr / np.maximum(p["sat_hub"][None, :], 1.0)
        feat = np.hstack([D_va, h_nm]).astype(np.float32)
        lin = np.maximum(0.0, feat @ p["W_feat"].T)
        gate = np.exp(-np.maximum(0.0, feat @ p["V_shunt"].T))
        c_pr = p["sat_cmd"][None, :] * np.tanh((lin * gate) / np.maximum(p["sat_cmd"][None, :], 10.0))
        rc = float(np.corrcoef(Yc_va.ravel(), c_pr.ravel())[0, 1])
        l2c = float(np.linalg.norm(Yc_va - c_pr) / max(np.linalg.norm(Yc_va), 1e-6))
        rh = float(np.corrcoef(Yh_va.ravel(), h_pr.ravel())[0, 1])
        return {"val_cmd_r": round(rc, 4), "val_cmd_l2_pct": round(l2c * 100.0, 2), "val_hub_r": round(rh, 4)}

    configs = [
        ("ultra_sparse_k3_3_2", dict(k_hub=3, k_exc_extra=3, k_shunt=2, bilateral_hubs=True)),
        ("symbolic_k4_5_3",     dict(k_hub=4, k_exc_extra=5, k_shunt=3, bilateral_hubs=True)),
        ("rich_sparse_k5_8_4",  dict(k_hub=5, k_exc_extra=8, k_shunt=4, bilateral_hubs=True)),
        ("rich_sparse_k6_10_5", dict(k_hub=6, k_exc_extra=10, k_shunt=5, bilateral_hubs=True)),
    ]

    print(f"\n  [STEP 1: Internal Validation Model Selection (390 train / 80 val snapshots, ZERO test contact)]")
    print(f"  {'Candidate':24s} | {'Rules':>6s} | {'Val Cmd r':>9s} | {'Val L2':>8s} | {'Val Hub r':>9s}")
    print("  " + "-" * 68)
    val_sweep = {}
    for cname, cfg in configs:
        p_tr = fit_sparse_symbolic_2stage(D_in[tr_idx], Y_hub[tr_idx], Y_cmd[tr_idx], **cfg)
        vm = eval_static_val(p_tr, D_in[va_idx], Y_hub[va_idx], Y_cmd[va_idx])
        n_tot = p_tr["counts"]["total_rules"]
        print(f"  {cname:24s} | {n_tot:6d} | {vm['val_cmd_r']:9.4f} | {vm['val_cmd_l2_pct']:7.2f}% | {vm['val_hub_r']:9.4f}", flush=True)
        val_sweep[cname] = {"config": cfg, "val_counts": p_tr["counts"], "val_metrics": vm}

    # Select winner STRICTLY on internal validation split (never touching any temporal test suite!)
    winner_name = max(
        val_sweep.keys(),
        key=lambda k: val_sweep[k]["val_metrics"]["val_cmd_r"] - 0.00001 * val_sweep[k]["val_counts"]["total_rules"],
    )
    print(f"  -> Selected strictly via internal validation: {winner_name}")

    # Refit ONLY the already-selected winner on all 470 calibration snapshots
    win_params = fit_sparse_symbolic_2stage(D_in, Y_hub, Y_cmd, **val_sweep[winner_name]["config"])

    # 4. Build BRAND-NEW UNTOUCHED BLIND 10-TEST SUITE (fresh seed 20261206, never seen in fitting OR selection!)
    #    Includes random multi-modal waves, chirps, bilateral switches, VNC+head conflicts, and a 1,000 ms rollout!
    rng_blind = np.random.default_rng(20261206)

    def mk_blind_rand(n_bins: int, n_active: int, kind: str) -> np.ndarray:
        s = np.zeros((n_bins, D), dtype=np.float32)
        chs = rng_blind.choice(D, size=n_active, replace=False)
        for ch in chs:
            if kind == "pulse":
                t1 = int(rng_blind.integers(2, max(3, n_bins // 2)))
                t2 = int(rng_blind.integers(min(n_bins - 2, t1 + 4), n_bins))
                s[t1:t2, ch] = float(rng_blind.uniform(110.0, 240.0))
            elif kind == "ramp":
                t1 = int(rng_blind.integers(2, 6))
                peak = float(rng_blind.uniform(130.0, 250.0))
                s[t1:, ch] = np.linspace(0.0, peak, n_bins - t1, dtype=np.float32)
            elif kind == "wave":
                freq = float(rng_blind.uniform(0.25, 0.75))
                phase = float(rng_blind.uniform(0.0, 2.0 * np.pi))
                amp = float(rng_blind.uniform(90.0, 140.0))
                tb = np.arange(n_bins, dtype=np.float32)
                s[2:, ch] = np.maximum(0.0, amp * (1.0 + np.sin(freq * tb[2:] + phase)))
        return s

    blind_tests = [
        ("blind_01_3mod_pulses",           mk_blind_rand(25, 3, "pulse")),
        ("blind_02_5mod_pulses",           mk_blind_rand(25, 5, "pulse")),
        ("blind_03_4mod_ramps",            mk_blind_rand(25, 4, "ramp")),
        ("blind_04_4mod_oscillations",     mk_blind_rand(25, 4, "wave")),
        ("blind_05_6mod_mixed_storm",      np.maximum(mk_blind_rand(25, 3, "pulse"), mk_blind_rand(25, 3, "wave"))),
        ("blind_06_bilateral_antiphase",   np.array([np.where(np.arange(D) == 2, 200.0*(tb%10<5), np.where(np.arange(D) == 27, 200.0*(tb%10>=5), np.where(np.arange(D) == 23, 160.0, 0.0))) for tb in range(25)], dtype=np.float32)),
        ("blind_07_vnc_plus_visual_ramps", mk_blind_rand(25, 6, "ramp")),
        ("blind_08_sparse_2mod_step",      mk_blind_rand(25, 2, "pulse")),
        ("blind_09_dense_7mod_waves",      mk_blind_rand(25, 7, "wave")),
        ("blind_10_long_1000ms_rollout",   np.maximum(mk_blind_rand(100, 4, "wave"), mk_blind_rand(100, 4, "pulse"))),
    ]
    blind_gt = []
    for tname, stim in blind_tests:
        gt_c, gt_h = rollout_139k_with_hubs(brain, in_L, in_R, rec_all, pos_L, pos_R, pos_H, stim)
        blind_gt.append((tname, stim, gt_c, gt_h))

    # 5. Evaluate BOTH dense baseline and the frozen winner ONCE on Original-10 AND Untouched-Blind-10!
    from decompilers.semantic import compiled_wholebrain_2stage as m2
    dense_params = {
        "W_in_hub": m2.W_IN_HUB,
        "sat_hub": m2.SAT_HUB,
        "W_feat": m2.W_FEAT,
        "V_shunt": m2.V_SHUNT,
        "sat_cmd": m2.SAT_CMD,
    }
    dense_orig = eval_2stage_params(dense_params, m2.K_HALF, m2.N_HILL, m2.TAU_MS, unseen_gt)
    dense_blind = eval_2stage_params(dense_params, m2.K_HALF, m2.N_HILL, m2.TAU_MS, blind_gt)
    win_orig = eval_2stage_params(win_params, k_half, n_hill, tau_ms, unseen_gt)
    win_blind = eval_2stage_params(win_params, k_half, n_hill, tau_ms, blind_gt)

    n_win = win_params["counts"]["total_rules"]
    comp_win = 8600.0 / max(n_win, 1)
    print(f"\n  [STEP 2: Frozen Model Evaluation — Original-10 & Untouched Blind-10 (incl. 1,000 ms rollout)]")
    print(f"  {'Model / Suite':38s} | {'Rules':>5s} | {'Global r':>8s} | {'Global L2':>9s} | {'Mean Mod r':>10s} | {'Hub r':>8s}")
    print("  " + "-" * 92)
    print(f"  {'dense_lever2   @ Original-10':38s} | {'8600':>5s} | {dense_orig['global_r']:8.4f} | {dense_orig['global_l2_pct']:8.2f}% | {dense_orig['mean_mod_r']:10.4f} | {dense_orig['hub_zeroshot_r']:8.4f}")
    print(f"  {winner_name + ' @ Original-10':38s} | {n_win:5d} | {win_orig['global_r']:8.4f} | {win_orig['global_l2_pct']:8.2f}% | {win_orig['mean_mod_r']:10.4f} | {win_orig['hub_zeroshot_r']:8.4f}")
    print(f"  {'dense_lever2   @ UNTOUCHED BLIND-10':38s} | {'8600':>5s} | {dense_blind['global_r']:8.4f} | {dense_blind['global_l2_pct']:8.2f}% | {dense_blind['mean_mod_r']:10.4f} | {dense_blind['hub_zeroshot_r']:8.4f}")
    print(f"  {winner_name + ' @ UNTOUCHED BLIND-10':38s} | {n_win:5d} | {win_blind['global_r']:8.4f} | {win_blind['global_l2_pct']:8.2f}% | {win_blind['mean_mod_r']:10.4f} | {win_blind['hub_zeroshot_r']:8.4f}", flush=True)

    # Build human-readable symbolic rule tables!
    feat_names = (
        [f"{short_mod(m)}_L" for m in mod_ids]
        + [f"{short_mod(m)}_R" for m in mod_ids]
        + [f"HUB:{h}" for h in hub_names]
    )
    named_hub_eqs = {}
    for hi, hname in enumerate(hub_names):
        terms = [f"{w:.1f}*{short_mod(mod_ids[mi])}" for (_, mi, w) in win_params["hub_rules"][hi]]
        named_hub_eqs[hname] = {
            "sat_hz": round(float(win_params["sat_hub"][hi]), 2),
            "drivers": [[short_mod(mod_ids[mi]), mi, w] for (_, mi, w) in win_params["hub_rules"][hi]],
            "equation": f"{win_params['sat_hub'][hi]:.1f} * tanh((" + " + ".join(terms) + f") / {win_params['sat_hub'][hi]:.1f})" if terms else "0.0",
        }

    named_cmd_rules = {}
    for ci in range(D):
        side = "L" if ci < K else "R"
        cname = f"{short_mod(mod_ids[ci % K])}_{side}"
        named_cmd_rules[cname] = {
            "channel": ci,
            "sat_hz": round(float(win_params["sat_cmd"][ci]), 2),
            "tau_ms": round(float(tau_ms[ci]), 2),
            "k_half": round(float(k_half[ci]), 2),
            "n_hill": round(float(n_hill[ci]), 3),
            "linear_rules": [[feat_names[f_i], f_i, w] for (f_i, w) in win_params["cmd_lin_rules"][ci]],
            "shunting_vetoes": [[feat_names[f_i], f_i, v] for (f_i, v) in win_params["cmd_shunt_rules"][ci]],
        }

    out_payload = {
        "selection_protocol": "Strict internal validation split (390 train / 80 val snapshots); zero contact with Original-10 or Untouched-Blind-10 during selection.",
        "dense_baseline": {
            "total_matrix_entries": 8600,
            **dense_blind,
            "original_10": dense_orig,
            "untouched_blind_10": dense_blind,
        },
        "internal_validation_sweep": val_sweep,
        "selected_symbolic_model": winner_name,
        "selected_counts": win_params["counts"],
        "compression_vs_dense": round(comp_win, 1),
        "selected_metrics": win_blind,
        "selected_metrics_original_10": win_orig,
        "selected_metrics_untouched_blind_10": win_blind,
        "module_ids": mod_ids,
        "hub_names": hub_names,
        "named_hub_equations": named_hub_eqs,
        "named_command_rules": named_cmd_rules,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = OUT_DIR / "lever6_symbolic_arbiter_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n  Selected symbolic model: {winner_name} ({win_params['counts']['total_rules']} named rules = {8600/win_params['counts']['total_rules']:.1f}x sparser!)")

    if "--no-emit" not in sys.argv:
        emitted_py = emit_decoded_fly_brain(out_payload)
        # DIRECTLY BENCHMARK THE ACTUAL EXPORTED `decoded_fly_brain.py` EXECUTABLE (not just in-memory arrays!)
        import importlib.util
        spec = importlib.util.spec_from_file_location("decoded_fly_brain_exported", emitted_py)
        mod_exp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod_exp)
        arb_exp = mod_exp.WholeBrainSymbolicArbiter()
        exp_params = {
            "W_in_hub": arb_exp.W_in_hub,
            "sat_hub": arb_exp.sat_hub,
            "W_feat": arb_exp.W_feat,
            "V_shunt": arb_exp.V_shunt,
            "sat_cmd": arb_exp.sat_cmd,
        }
        exp_orig = eval_2stage_params(exp_params, arb_exp.k_half, arb_exp.n_hill, arb_exp.tau_ms, unseen_gt)
        exp_blind = eval_2stage_params(exp_params, arb_exp.k_half, arb_exp.n_hill, arb_exp.tau_ms, blind_gt)

        # Measure exact numerical parity between in-memory fitted matrices and exported rounded rules!
        max_dy_blind, max_dh_blind = 0.0, 0.0
        for _, stim, _, _ in blind_gt:
            arb_exp.reset()
            s = np.zeros(D, np.float32); h = np.zeros(H, np.float32); r = np.zeros(D, np.float32)
            for tb in range(stim.shape[0]):
                ye, he = arb_exp.step(stim[tb], dt_ms=10.0)
                x = np.maximum(0.0, stim[tb])
                s += (1.0 - np.exp(-10.0 / 8.0)) * (x - s)
                d_v = np.power(np.maximum(s, 0.0), n_hill) / (np.power(k_half, n_hill) + np.power(np.maximum(s, 0.0), n_hill) + 1e-9)
                ht = win_params["sat_hub"] * np.tanh(np.maximum(0.0, win_params["W_in_hub"] @ d_v) / np.maximum(win_params["sat_hub"], 1.0))
                h += (1.0 - np.exp(-10.0 / 10.0)) * (ht - h)
                ft = np.concatenate([d_v, h / np.maximum(win_params["sat_hub"], 1.0)])
                ln = np.maximum(0.0, win_params["W_feat"] @ ft)
                gt_sh = np.exp(-np.maximum(0.0, win_params["V_shunt"] @ ft))
                tg = win_params["sat_cmd"] * np.tanh((ln * gt_sh) / np.maximum(win_params["sat_cmd"], 10.0))
                r += (1.0 - np.exp(-10.0 / np.maximum(tau_ms, 2.0))) * (tg - r)
                max_dy_blind = max(max_dy_blind, float(np.max(np.abs(ye - r))))
                max_dh_blind = max(max_dh_blind, float(np.max(np.abs(he - h))))

        out_payload["exported_executable_verification"] = {
            "file": "decoded_fly_brain.py",
            "original_10": exp_orig,
            "untouched_blind_10": exp_blind,
            "parity_vs_in_memory_max_dy_hz": round(max_dy_blind, 6),
            "parity_vs_in_memory_max_dh_hz": round(max_dh_blind, 6),
        }
        # Set headline selected metrics to the ACTUAL exported executable metrics!
        out_payload["selected_metrics"] = exp_blind
        out_payload["selected_metrics_original_10"] = exp_orig
        out_payload["selected_metrics_untouched_blind_10"] = exp_blind
        out_path.write_text(json.dumps(out_payload, indent=2))
        print(
            f"  [EXPORTED `decoded_fly_brain.py` DIRECT AUDIT] "
            f"Untouched Blind-10 r={exp_blind['global_r']:.4f} (L2={exp_blind['global_l2_pct']:.2f}%, Hub r={exp_blind['hub_zeroshot_r']:.4f}) | "
            f"Original-10 r={exp_orig['global_r']:.4f} (L2={exp_orig['global_l2_pct']:.2f}%) | "
            f"Export rounding parity: max|dy|={max_dy_blind:.4f} Hz, max|dh|={max_dh_blind:.4f} Hz"
        )
    print(f"  Saved {out_path} in {time.time() - t0:.2f}s")
    print("=" * 96)


def emit_decoded_fly_brain(d: dict) -> Path:
    """Regenerate the standalone single-file `decoded_fly_brain.py` directly from symbolic decompiler output."""
    mod_ids = d["module_ids"]
    hub_names = d["hub_names"]
    hub_eqs = d["named_hub_equations"]
    cmd_rules = d["named_command_rules"]
    mod_short = [short_mod(m) for m in mod_ids]
    n_hub_r = d["selected_counts"]["hub_rules"]
    n_drv_r = d["selected_counts"]["cmd_lin_rules"]
    n_vet_r = d["selected_counts"]["cmd_shunt_rules"]
    n_tot = d["selected_counts"]["total_rules"]
    comp = round(8600.0 / max(n_tot, 1), 1)
    sm = d["selected_metrics"]
    db = d["dense_baseline"]

    hub_lines = []
    for h in hub_names:
        info = hub_eqs[h]
        drv = ", ".join(f"({short_name!r}, {w})" for short_name, _, w in info["drivers"])
        hub_lines.append(f"    {h!r:22s}: ({info['sat_hz']:6.2f}, [{drv}]),")

    cmd_lines = []
    for cname, r in cmd_rules.items():
        lin = ", ".join(f"({fname!r}, {w})" for fname, _, w in r["linear_rules"])
        sh = ", ".join(f"({fname!r}, {v})" for fname, _, v in r["shunting_vetoes"])
        cmd_lines.append(
            f"    {cname!r:20s}: {{'sat': {r['sat_hz']:6.2f}, 'tau': {r['tau_ms']:5.1f}, "
            f"'kh': {r['k_half']:5.1f}, 'nh': {r['n_hill']:4.2f}, "
            f"'drive': [{lin}], 'veto': [{sh}]}},"
        )

    # Keep the existing runtime classes in `decoded_fly_brain.py` intact and update only the rule tables & header
    target_py = REPO_ROOT / "decoded_fly_brain.py"
    if target_py.exists():
        txt = target_py.read_text()
        marker = "# ---------------------------------------------------------------------------\n# Organ 1: Optic Lobe Visual Computer"
        if marker in txt:
            tail = txt[txt.index(marker):]
            nl = "\n"
            header = f'''#!/usr/bin/env python3
"""Standalone Single-File Rung-4 Decoded Drosophila Brain (`DecodedFlyBrain`).

Auto-regenerated by `semantic/lever6_symbolic_arbiter_decompiler.py` ({n_tot} explicit named sparse
rules = {comp}x sparser than the 8,600-entry dense baseline; Global r = {sm['global_r']:.4f} vs {db['global_r']:.4f},
Global L2 = {sm['global_l2_pct']:.2f}% vs {db['global_l2_pct']:.2f}%, 24-Hub zero-shot r = {sm['hub_zeroshot_r']:.4f}).
Zero external files required (NumPy only) and ZERO dense black-box matrices.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple
import numpy as np

MODULE_IDS: List[str] = {json.dumps(mod_ids, indent=4)}

MODULE_SHORT: List[str] = {json.dumps(mod_short, indent=4)}

HUB_NAMES: List[str] = {json.dumps(hub_names, indent=4)}

K_MODULES: int = {len(mod_ids)}

# Stage A: {n_hub_r} Pure Dale's-Law Bilateral Sensory -> 24 Named Central-Hub Rules
CENTRAL_HUB_RULES: Dict[str, Tuple[float, List[Tuple[str, float]]]] = {{
{nl.join(hub_lines)}
}}

# Stage B: {n_drv_r} Sparse Drive Rules + {n_vet_r} Shunting Veto Rules -> 50 Commands
MOTOR_COMMAND_RULES: Dict[str, Dict[str, object]] = {{
{nl.join(cmd_lines)}
}}


'''
            target_py.write_text(header + tail)
            print(f"  Regenerated {target_py} ({target_py.stat().st_size:,} bytes)")
    return target_py


if __name__ == "__main__":
    main()
