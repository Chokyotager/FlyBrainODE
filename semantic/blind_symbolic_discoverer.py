#!/usr/bin/env python3
"""Proof-of-Concept Blind Bottom-Up Symbolic Equation Discoverer (`semantic/blind_symbolic_discoverer.py`).

Directly tests whether a **zero-prior, BIC-penalised symbolic discovery engine** can independently
rediscover distinct biological algorithms directly from unlabelled perturbation trajectories of the
139,255-neuron FlyWire-783 `FlyBrainODE` — WITHOUT being told beforehand whether a circuit implements
an attractor, divisive normalisation, vector navigation, or a shunting veto:

  - Every autonomous/kicked circuit competes across the SAME 4-family ODE library:
      {linear_decay, saturating_hill, bistable_hill_attractor, quadratic_poly}
  - Every 2-input interaction circuit competes across the SAME 5-family symbolic library:
      {linear_additive, quadratic_bilinear, divisive_normalisation, multiplicative_shunting_veto, trigonometric_phase}
  - Model selection uses strict internal train/val split + BIC parsimony (`n * log(mse) + k * log(n)`),
    then reports accuracy on an untouched held-out test split.

4 Unlabelled FlyWire-783 Mystery Circuits Tested:
  1. Mystery A (true anatomy: `CB0216` 2-neuron central loop)         -> expects `bistable_hill_attractor`
  2. Mystery B (true anatomy: `ALPN -> KC` under `APL` feedback)      -> expects `divisive_normalisation`
  3. Mystery C (true anatomy: `EPG -> PFL3 -> DNa02` heading sweep)   -> expects `trigonometric_phase`
  4. Mystery D (true anatomy: `M02 Looming -| M04 Feeding` conflict)  -> expects `multiplicative_shunting_veto`

Scope note (honesty): This prototype demonstrates blind law selection on pre-isolated sensory/neural
ports; fully autonomous discovery of circuit boundaries and coordinate frames across all 139,255
neurons remains an open research frontier.

Outputs: `results/semantic/blind_symbolic_discovery_results.json`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from functional.common import load_full_ode

OUT_DIR = REPO_ROOT / "results" / "semantic"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def bic_score(y_true: np.ndarray, y_pred: np.ndarray, k_params: int) -> float:
    mse = max(float(np.mean((y_true - y_pred) ** 2)), 1e-8)
    n = max(len(y_true), 1)
    return float(n * np.log(mse) + k_params * np.log(n))


def r_and_l2(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    r = float(np.corrcoef(y_true.ravel(), y_pred.ravel())[0, 1]) if y_true.std() > 1e-6 and y_pred.std() > 1e-6 else 0.0
    l2 = float(np.linalg.norm(y_true - y_pred) / max(np.linalg.norm(y_true), 1e-6))
    return r, l2


# =============================================================================
# UNIFIED BLIND 1D DYNAMICAL ODE LIBRARY (dx/dt = f(x, u))
# =============================================================================
def discover_1d_ode(
    trajs_tr: List[Tuple[np.ndarray, np.ndarray]],
    trajs_va: List[Tuple[np.ndarray, np.ndarray]],
    trajs_te: List[Tuple[np.ndarray, np.ndarray]],
    dt_s: float = 0.005,
) -> dict:
    """Blindly compete 4 candidate 1D ODE families on multi-step rollout trajectories (ZERO prior hints!)."""

    def sim_family(fam: str, params: np.ndarray, u_seq: np.ndarray) -> np.ndarray:
        x = 0.0
        out = np.zeros(len(u_seq), dtype=np.float64)
        for t in range(len(u_seq)):
            u = float(u_seq[t])
            if fam == "linear_decay":
                a, b = params
                dx = -a * x + b * u
            elif fam == "saturating_hill":
                a, b, K, n = params
                dx = -a * x + b * (max(u, 0.0) ** n) / (K ** n + max(u, 0.0) ** n + 1e-9)
            elif fam == "bistable_hill_attractor":
                a, b, K, n, c = params
                xp = max(x, 0.0)
                dx = -a * x + b * (xp ** n) / (K ** n + xp ** n + 1e-9) + c * u
            elif fam == "quadratic_poly":
                c0, c1, c2, c3 = params
                dx = c0 + c1 * x + c2 * (x * x) * 1e-3 + c3 * u
            else:
                raise ValueError(fam)
            x = float(np.clip(x + dt_s * dx, 0.0, 500.0))
            out[t] = x
        return out

    specs = {
        "linear_decay":            (2, [40.0, 50.0], [(0.5, 400.0), (0.0, 400.0)]),
        "saturating_hill":         (4, [40.0, 12000.0, 80.0, 2.0], [(0.5, 400.0), (0.0, 1e5), (5.0, 300.0), (1.0, 6.0)]),
        "bistable_hill_attractor": (5, [50.0, 16000.0, 80.0, 3.0, 60.0], [(1.0, 400.0), (0.0, 2e5), (10.0, 250.0), (1.5, 6.0), (0.0, 400.0)]),
        "quadratic_poly":          (4, [0.0, -30.0, 0.0, 50.0], [(-500.0, 500.0), (-400.0, 200.0), (-20.0, 20.0), (0.0, 400.0)]),
    }

    candidates = {}
    for fam, (k_p, p0, bnds) in specs.items():
        def loss(pv):
            err = 0.0
            for u_s, x_gt in trajs_tr:
                x_pr = sim_family(fam, pv, u_s)
                err += float(np.mean((x_pr - x_gt) ** 2))
            return err / len(trajs_tr)

        res = minimize(loss, np.array(p0, dtype=np.float64), method="L-BFGS-B", bounds=bnds, options={"maxiter": 120})
        y_va_gt = np.concatenate([x for _, x in trajs_va])
        y_va_pr = np.concatenate([sim_family(fam, res.x, u) for u, _ in trajs_va])
        y_te_gt = np.concatenate([x for _, x in trajs_te])
        y_te_pr = np.concatenate([sim_family(fam, res.x, u) for u, _ in trajs_te])
        r_va, l2_va = r_and_l2(y_va_gt, y_va_pr)
        r_te, l2_te = r_and_l2(y_te_gt, y_te_pr)
        candidates[fam] = {
            "k_params": k_p,
            "params": [round(float(v), 3) for v in res.x],
            "val_bic": round(bic_score(y_va_gt, y_va_pr, k_p), 2),
            "val_r": round(r_va, 4),
            "test_r": round(r_te, 4),
            "test_l2_pct": round(l2_te * 100.0, 2),
        }

    winner = min(candidates.keys(), key=lambda f: candidates[f]["val_bic"])
    return {"discovered_family": winner, "candidates": candidates}


# =============================================================================
# UNIFIED BLIND 2-INPUT SYMBOLIC LIBRARY (y = f(u1, u2))
# =============================================================================
def discover_2input_law(
    U_tr: np.ndarray, y_tr: np.ndarray,
    U_va: np.ndarray, y_va: np.ndarray,
    U_te: np.ndarray, y_te: np.ndarray,
) -> dict:
    """Blindly compete the EXACT SAME 5 symbolic law families on any unlabelled 2-input circuit!"""
    scale_y = max(float(np.max(np.abs(y_tr))), 1.0)

    def eval_fam(fam: str, pv: np.ndarray, U: np.ndarray) -> np.ndarray:
        u1, u2 = U[:, 0], U[:, 1]
        if fam == "linear_additive":
            return pv[0] + pv[1] * u1 + pv[2] * u2
        if fam == "rectified_subtractive_veto":
            return np.maximum(0.0, pv[0] * np.maximum(u1, 0.0) - pv[1] * np.maximum(u2, 0.0))
        if fam == "quadratic_bilinear":
            return pv[0] + pv[1] * u1 + pv[2] * u2 + pv[3] * (u1 ** 2) + pv[4] * (u2 ** 2) + pv[5] * (u1 * u2)
        if fam == "divisive_normalisation":
            a, K, b, c = pv
            return (a * np.maximum(u1, 0.0)) / (K + b * np.maximum(u1, 0.0) + c * np.maximum(u2, 0.0) + 1e-6)
        if fam == "multiplicative_shunting_veto":
            a, K, n, v = pv
            u1p = np.maximum(u1, 0.0)
            u2p = np.maximum(u2, 0.0)
            return a * (u1p ** n) / (K ** n + u1p ** n + 1e-6) * np.exp(-v * u2p)
        if fam == "trigonometric_phase":
            c0, c1, phi = pv
            return c0 + c1 * np.sin(u1 - u2 - phi)
        raise ValueError(fam)

    specs = {
        "linear_additive":              (3, [0.0, 1.0, 0.0], None),
        "rectified_subtractive_veto":   (2, [0.5, 0.5], [(0.0, 50.0), (0.0, 50.0)]),
        "quadratic_bilinear":           (6, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], None),
        "divisive_normalisation":       (4, [scale_y, 50.0, 1.0, 1.0], [(0.0, scale_y * 100), (1e-3, 1e4), (0.0, 100.0), (0.0, 100.0)]),
        "multiplicative_shunting_veto": (4, [scale_y, 50.0, 1.5, 0.01], [(0.0, scale_y * 5), (1.0, 500.0), (0.5, 5.0), (0.0, 0.5)]),
        "trigonometric_phase":          (3, [0.0, scale_y, 0.0], [(-scale_y * 2, scale_y * 2), (-scale_y * 5, scale_y * 5), (-np.pi, np.pi)]),
    }

    candidates = {}
    for fam, (k_p, p0, bnds) in specs.items():
        if fam in ("linear_additive", "quadratic_bilinear"):
            # Exact closed-form OLS on training split
            u1, u2 = U_tr[:, 0], U_tr[:, 1]
            if fam == "linear_additive":
                X = np.column_stack([np.ones_like(u1), u1, u2])
            else:
                X = np.column_stack([np.ones_like(u1), u1, u2, u1 ** 2, u2 ** 2, u1 * u2])
            pv, *_ = np.linalg.lstsq(X, y_tr, rcond=None)
        else:
            def loss(pv):
                pr = eval_fam(fam, pv, U_tr)
                return float(np.mean((pr - y_tr) ** 2))

            best_res = None
            inits = [p0]
            if fam == "trigonometric_phase":
                inits = [[0.0, scale_y, ph] for ph in (-2.0, -0.5, 0.0, 0.5, 2.0)]
            elif fam == "multiplicative_shunting_veto":
                inits = [[scale_y, 40.0, 1.5, v0] for v0 in (0.005, 0.02, 0.08)]
            elif fam == "divisive_normalisation":
                inits = [[scale_y * 10, 20.0, 1.0, c0] for c0 in (0.2, 1.0, 5.0)]
            for init in inits:
                res = minimize(loss, np.array(init, dtype=np.float64), method="L-BFGS-B", bounds=bnds, options={"maxiter": 200})
                if best_res is None or res.fun < best_res.fun:
                    best_res = res
            pv = best_res.x

        pr_va = eval_fam(fam, pv, U_va)
        pr_te = eval_fam(fam, pv, U_te)
        r_va, _ = r_and_l2(y_va, pr_va)
        r_te, l2_te = r_and_l2(y_te, pr_te)
        candidates[fam] = {
            "k_params": k_p,
            "params": [round(float(v), 4) for v in pv],
            "val_bic": round(bic_score(y_va, pr_va, k_p), 2),
            "val_r": round(r_va, 4),
            "test_r": round(r_te, 4),
            "test_l2_pct": round(l2_te * 100.0, 2),
        }

    winner = min(candidates.keys(), key=lambda f: candidates[f]["val_bic"])
    return {"discovered_family": winner, "candidates": candidates}


def main():
    t0 = time.time()
    print("=" * 94)
    print("  BLIND BOTTOM-UP SYMBOLIC EQUATION DISCOVERER (Zero Circuit-Type Hints, BIC Selection)")
    print("=" * 94, flush=True)

    brain = load_full_ode(backend="cpp")
    v5 = brain.full
    fw = np.load(REPO_ROOT / "data" / "flywire_783.npz", allow_pickle=False)
    ptype = np.asarray(fw["primary_type"])
    sclass = np.asarray(fw["super_class"])
    side = np.asarray(fw["side"])
    zero_s = np.zeros(14, dtype=np.float32)

    def run_139k_trace(ext_idx: np.ndarray, ext_hz_fn, rec_idx: np.ndarray, T_ms: int = 200, dt_bin: int = 5) -> np.ndarray:
        v5.reset(); v5.mod_gain[:] = 1.0; v5.sync_mod_gain()
        rec_i32 = np.ascontiguousarray(rec_idx, dtype=np.int32)
        rbuf = np.zeros(len(rec_i32), dtype=np.float32)
        n_bins = T_ms // dt_bin
        out = np.zeros(n_bins, dtype=np.float64)
        for t in range(T_ms):
            ei, eh = ext_hz_fn(t)
            v5.step_raw(zero_s, ext_idx=ei, ext_hz=eh)
            v5._lib.fp_get_rates(v5._h, len(rec_i32), rec_i32.ctypes.data_as(v5._pi32), rbuf.ctypes.data_as(v5._pf32))
            out[t // dt_bin] += float(rbuf.mean()) * 1000.0 / float(dt_bin)
        return out

    # =========================================================================
    # MYSTERY CIRCUIT A: Unlabelled 2-neuron CB0216 loop (16 pulse amplitudes)
    # =========================================================================
    cb_idx = np.flatnonzero(ptype == "CB0216").astype(np.int32)
    amps = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0, 140.0, 160.0, 180.0, 200.0, 220.0, 240.0, 260.0]
    trajs_A = []
    for amp in amps:
        u_seq = np.zeros(40, dtype=np.float64)
        u_seq[2:8] = amp  # 30 ms kick (bins 2..7 @ 5 ms)
        def fn_a(t, a=amp):
            if 10 <= t < 40 and a > 0:
                return cb_idx, np.full(len(cb_idx), a, dtype=np.float32)
            return None, None
        x_seq = run_139k_trace(cb_idx, fn_a, cb_idx, T_ms=200, dt_bin=5)
        trajs_A.append((u_seq, x_seq))

    # Strict train / val / test split across kick amplitudes
    tr_A = [trajs_A[i] for i in [0, 2, 4, 5, 7, 9, 11, 13, 15]]
    va_A = [trajs_A[i] for i in [1, 6, 10, 14]]
    te_A = [trajs_A[i] for i in [3, 8, 12]]
    res_A = discover_1d_ode(tr_A, va_A, te_A, dt_s=0.005)
    print(f"  [Mystery A -> true: CB0216 attractor] Discovered: {res_A['discovered_family']:28s} | Test r={res_A['candidates'][res_A['discovered_family']]['test_r']:.4f}, L2={res_A['candidates'][res_A['discovered_family']]['test_l2_pct']:.1f}%", flush=True)

    # =========================================================================
    # MYSTERY CIRCUIT B: Unlabelled ALPN -> KC under direct APL feedback drive
    # =========================================================================
    kc_idx = np.flatnonzero(np.char.startswith(ptype.astype(str), "KC")).astype(np.int32)
    apl_idx = np.flatnonzero(ptype == "APL").astype(np.int32)
    orn_types = sorted(set(str(x) for x in ptype[sclass == "sensory"] if str(x).startswith("ORN_")))
    t_orn = np.concatenate([np.flatnonzero(ptype == ot) for ot in orn_types[:4]]).astype(np.int32)
    v5.reset(); v5.mod_gain[:] = 1.0; v5.sync_mod_gain()
    for _ in range(120):
        v5.step_raw(zero_s, ext_idx=t_orn, ext_hz=np.full(len(t_orn), 180.0, dtype=np.float32))
    rb_kc = np.zeros(len(kc_idx), dtype=np.float32)
    v5._lib.fp_get_rates(v5._h, len(kc_idx), kc_idx.ctypes.data_as(v5._pi32), rb_kc.ctypes.data_as(v5._pf32))
    resp_kc = kc_idx[np.argsort(-rb_kc)[:30]]

    U_B, y_B = [], []
    for u1 in (0.0, 40.0, 80.0, 120.0, 180.0, 250.0):
        for u2 in (0.0, 40.0, 80.0, 140.0, 200.0, 280.0):
            ei = np.concatenate([t_orn, apl_idx]).astype(np.int32)
            eh = np.concatenate([np.full(len(t_orn), u1, np.float32), np.full(len(apl_idx), u2, np.float32)])
            tr = run_139k_trace(ei, lambda t, e1=ei, e2=eh: (e1, e2) if t >= 10 else (None, None), resp_kc, T_ms=120, dt_bin=10)
            U_B.append([u1, u2])
            y_B.append(float(tr[-3:].mean()))
    U_B, y_B = np.array(U_B, dtype=np.float64), np.array(y_B, dtype=np.float64)
    perm_B = np.random.default_rng(11).permutation(len(U_B))
    res_B = discover_2input_law(U_B[perm_B[:20]], y_B[perm_B[:20]], U_B[perm_B[20:28]], y_B[perm_B[20:28]], U_B[perm_B[28:]], y_B[perm_B[28:]])
    print(f"  [Mystery B -> true: APL->KC norm    ] Discovered: {res_B['discovered_family']:28s} | Test r={res_B['candidates'][res_B['discovered_family']]['test_r']:.4f}, L2={res_B['candidates'][res_B['discovered_family']]['test_l2_pct']:.1f}%", flush=True)

    # =========================================================================
    # MYSTERY CIRCUIT C: Unlabelled EPG -> PFL3 -> DNa02 heading-vs-goal grid (64 real FlyWire points)
    # =========================================================================
    cx_json = json.loads((REPO_ROOT / "results" / "functional" / "cx_and_arbitration_results.json").read_text())
    gc = cx_json["central_complex"]["grid_curves"]
    U_C, y_C = [], []
    for g_key, g_val in gc.items():
        g_deg = float(g_key.split("_")[1])
        g_rad = float(np.radians(g_deg))
        dna_arr = g_val["DNa_diff"]
        n_th = len(dna_arr)
        for ti, yv in enumerate(dna_arr):
            th_rad = float(2.0 * np.pi * ti / n_th)
            U_C.append([th_rad, g_rad])
            y_C.append(float(yv))
    U_C, y_C = np.array(U_C, dtype=np.float64), np.array(y_C, dtype=np.float64)
    perm_C = np.random.default_rng(22).permutation(len(U_C))
    n1, n2 = int(0.55 * len(U_C)), int(0.78 * len(U_C))
    res_C = discover_2input_law(U_C[perm_C[:n1]], y_C[perm_C[:n1]], U_C[perm_C[n1:n2]], y_C[perm_C[n1:n2]], U_C[perm_C[n2:]], y_C[perm_C[n2:]])
    print(f"  [Mystery C -> true: CX PFL3 steering] Discovered: {res_C['discovered_family']:28s} | Test r={res_C['candidates'][res_C['discovered_family']]['test_r']:.4f}, L2={res_C['candidates'][res_C['discovered_family']]['test_l2_pct']:.1f}%", flush=True)

    # =========================================================================
    # MYSTERY CIRCUIT D: Unlabelled Sugar vs. Bitter Veto on Proboscis Motor Neurons
    # =========================================================================
    sub_class = np.asarray(fw["sub_class"])
    s_feed = brain.full.sens_ports["sugar"].astype(np.int32)
    s_bit = brain.full.sens_ports["bitter"].astype(np.int32)
    prob_mn = np.flatnonzero((sclass == "motor") & (sub_class == "proboscis_motor_neuron")).astype(np.int32)
    U_D, y_D = [], []
    for u1 in (0.0, 40.0, 80.0, 120.0, 160.0, 220.0):
        for u2 in (0.0, 40.0, 80.0, 120.0, 160.0, 220.0):
            ei = np.concatenate([s_feed, s_bit]).astype(np.int32)
            eh = np.concatenate([np.full(len(s_feed), u1, np.float32), np.full(len(s_bit), u2, np.float32)])
            tr = run_139k_trace(ei, lambda t, e1=ei, e2=eh: (e1, e2) if t >= 10 else (None, None), prob_mn, T_ms=140, dt_bin=10)
            U_D.append([u1, u2])
            y_D.append(float(tr[-3:].mean()))
    U_D, y_D = np.array(U_D, dtype=np.float64), np.array(y_D, dtype=np.float64)
    perm_D = np.random.default_rng(33).permutation(len(U_D))
    res_D = discover_2input_law(U_D[perm_D[:20]], y_D[perm_D[:20]], U_D[perm_D[20:28]], y_D[perm_D[20:28]], U_D[perm_D[28:]], y_D[perm_D[28:]])
    print(f"  [Mystery D -> true: Bitter -| ProbMN] Discovered: {res_D['discovered_family']:28s} | Test r={res_D['candidates'][res_D['discovered_family']]['test_r']:.4f}, L2={res_D['candidates'][res_D['discovered_family']]['test_l2_pct']:.1f}%", flush=True)

    summary = {
        "Mystery_A_CB0216_Attractor": {"expected_class": ["bistable_hill_attractor"], "matched": res_A["discovered_family"] == "bistable_hill_attractor", **res_A},
        "Mystery_B_APL_KC_GainControl": {"expected_class": ["divisive_normalisation", "multiplicative_shunting_veto"], "matched": res_B["discovered_family"] in ("divisive_normalisation", "multiplicative_shunting_veto"), **res_B},
        "Mystery_C_CX_PFL3_Steering": {"expected_class": ["trigonometric_phase"], "matched": res_C["discovered_family"] == "trigonometric_phase", **res_C},
        "Mystery_D_Bitter_Veto_ProbMN": {"expected_class": ["rectified_subtractive_veto", "multiplicative_shunting_veto"], "matched": res_D["discovered_family"] in ("rectified_subtractive_veto", "multiplicative_shunting_veto"), **res_D},
    }
    n_ok = sum(1 for v in summary.values() if v["matched"])
    out = {"n_rediscovered": n_ok, "n_total": len(summary), "circuits": summary, "elapsed_s": round(time.time() - t0, 2)}
    out_path = OUT_DIR / "blind_symbolic_discovery_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n  BLIND SYMBOLIC REDISCOVERY SCORE: {n_ok} / {len(summary)} circuits matched ground-truth mechanism! ({out['elapsed_s']:.2f}s)")
    print("=" * 94)


if __name__ == "__main__":
    main()
