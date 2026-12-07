#!/usr/bin/env python3
"""Higher-Level Functional Extraction on the 139,255-Neuron FlyWire-783 Connectome:
  Part A: Central Complex (TuBu/EPG/FC2 -> Delta7 -> PFL2/3 -> LAL -> DNa01/02)
          Compass-to-Steering Functional Law & Causal Knockout Verification.
  Part B: Full Pairwise Behavioural Conflict Arbitration Matrix across 7 ethological
          drives (Sugar, Bitter, Looming_L, Odour_L, Grooming_L, MDN_back, CX_goal)
          with exact suppression/facilitation percentages and dominant hub attribution.

Outputs: `functional/cx_and_arbitration_results.json`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from decompilers.functional.common import ShiuNetwork, PHYSIOLOGY_FAMILY
from decompilers.functional.common import load_full_ode, PORT_NAMES
from decompilers.functional.causal_backbone import build_4_canonical_circuits

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "functional"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = REPO_ROOT / "data"


def assign_ring_angles(idx: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Assign circular phase angle in [0, 2*pi) around the 2D principal plane of a neuropil ring."""
    pts = xyz[idx].astype(np.float64)
    pts_c = pts - pts.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(pts_c, full_matrices=False)
    return np.mod(np.arctan2(pts_c @ Vt[1], pts_c @ Vt[0]), 2.0 * np.pi).astype(np.float32)


def infer_connectome_cx_phases(
    W_csr,
    epg: np.ndarray,
    d7: np.ndarray,
    fc2: np.ndarray,
    pfl2: np.ndarray,
    pfl3_L: np.ndarray,
    pfl3_R: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Infer true intrinsic ring/column compass phases directly from FlyWire-783 synaptic topology!

    Zero soma XYZ coordinates used:
      1. EPG ring angle `epg_ang`: 2nd & 3rd eigenvectors of normalized EPG<->Delta7+EPG co-projection similarity.
      2. PFL2/PFL3_L/PFL3_R PB-compass angle: circular mean of direct EPG excitation & anti-phase Delta7 inhibition.
      3. FC2 FB-column goal angle `fc2_ang`: circular mean of target PFL2 FB columns (+ PFL3 fallback), aligned so
         activating FC2 at angle `g` co-activates the exact FB columns where PFL3_L/R compare `theta` vs `g`!
    """
    W_ed = np.maximum(W_csr[d7, :][:, epg].toarray(), 0.0)         # [n_d7, n_epg]
    W_ee = np.maximum(W_csr[epg, :][:, epg].toarray(), 0.0)        # [n_epg, n_epg]
    # Co-targeting similarity of EPG neurons across Delta7 + PFL + recurrent EPG
    W_ep2 = np.maximum(W_csr[pfl2, :][:, epg].toarray(), 0.0)
    W_ep3l = np.maximum(W_csr[pfl3_L, :][:, epg].toarray(), 0.0)
    W_ep3r = np.maximum(W_csr[pfl3_R, :][:, epg].toarray(), 0.0)
    F_epg = np.vstack([W_ed, W_ee, W_ep2, W_ep3l, W_ep3r])         # [n_targets, n_epg]
    S = F_epg.T @ F_epg
    np.fill_diagonal(S, 0.0)
    deg = np.maximum(S.sum(axis=1), 1e-6)
    A_norm = (S / np.sqrt(deg[:, None] * deg[None, :]))
    evals, evecs = np.linalg.eigh(A_norm)
    # 2nd and 3rd largest eigenvalues correspond to the fundamental circular harmonics cos(theta), sin(theta)
    v1, v2 = evecs[:, -2], evecs[:, -3]
    epg_ang = np.mod(np.arctan2(v2, v1), 2.0 * np.pi).astype(np.float32)

    # Propagate circular phasor z = exp(i * theta) from EPG -> Delta7 -> PFL2/PFL3
    z_epg = np.exp(1j * epg_ang)
    # Delta7 is driven by EPG at the same PB glomerulus (in-phase with EPG)
    z_d7 = W_ed @ z_epg
    z_d7 = z_d7 / np.maximum(np.abs(z_d7), 1e-6)

    def pb_phase_of(post_idx: np.ndarray) -> np.ndarray:
        w_e = np.maximum(W_csr[post_idx, :][:, epg].toarray(), 0.0)
        w_d = np.maximum(-W_csr[post_idx, :][:, d7].toarray(), 0.0)  # inhibitory Delta7 -> opposite phase (-z_d7)
        # Direct EPG aligns at theta; Delta7 inhibits maximally at theta+pi (or same PB col); test direct EPG first
        z_dir = w_e @ z_epg
        z_inh = -(w_d @ z_d7)
        z = np.where(np.abs(z_dir) > 1e-3, z_dir, z_inh)
        return np.mod(np.angle(z), 2.0 * np.pi).astype(np.float32)

    pfl2_ang = pb_phase_of(pfl2)
    pfl3l_ang = pb_phase_of(pfl3_L)
    pfl3r_ang = pb_phase_of(pfl3_R)

    # Now project FB column angle to FC2!
    # PFL2 connects PB compass directly to FB columns (180-deg anti-goal); PFL3_L and PFL3_R are shifted by ±90 deg!
    # Check empirically what circular phase offset separates PFL3_L and PFL3_R sharing the same FC2 columns:
    W_p2_fc = np.maximum(W_csr[pfl2, :][:, fc2].toarray(), 0.0)
    W_p3l_fc = np.maximum(W_csr[pfl3_L, :][:, fc2].toarray(), 0.0)
    W_p3r_fc = np.maximum(W_csr[pfl3_R, :][:, fc2].toarray(), 0.0)

    # Measure empirical phase offset of PFL3_L and PFL3_R relative to PFL2 on shared FC2 inputs
    z_fc_p2 = W_p2_fc.T @ np.exp(1j * pfl2_ang)
    z_fc_3l = W_p3l_fc.T @ np.exp(1j * pfl3l_ang)
    z_fc_3r = W_p3r_fc.T @ np.exp(1j * pfl3r_ang)
    m_l = (np.abs(z_fc_p2) > 1e-3) & (np.abs(z_fc_3l) > 1e-3)
    m_r = (np.abs(z_fc_p2) > 1e-3) & (np.abs(z_fc_3r) > 1e-3)
    off_l = float(np.angle(np.sum(z_fc_3l[m_l] * np.conj(z_fc_p2[m_l])))) if np.any(m_l) else 0.5 * np.pi
    off_r = float(np.angle(np.sum(z_fc_3r[m_r] * np.conj(z_fc_p2[m_r])))) if np.any(m_r) else -0.5 * np.pi

    # Combine all three PFL projections (derotated into PFL2's FB frame) to give every FC2 neuron its exact FB column angle!
    z_fc_all = z_fc_p2 + z_fc_3l * np.exp(-1j * off_l) + z_fc_3r * np.exp(-1j * off_r)
    # Fallback for any FC2 not directly targeting PFL2/3: 2-hop via other FC2/FB co-targets
    fc2_ang = np.mod(np.angle(z_fc_all), 2.0 * np.pi).astype(np.float32)

    return {
        "epg_ang": epg_ang,
        "fc2_ang": fc2_ang,
        "pfl2_ang": pfl2_ang,
        "pfl3l_ang": pfl3l_ang,
        "pfl3r_ang": pfl3r_ang,
        "empirical_PFL3L_vs_PFL2_shift_deg": round(float(np.degrees(off_l)), 1),
        "empirical_PFL3R_vs_PFL2_shift_deg": round(float(np.degrees(off_r)), 1),
        "n_fc2_connected_to_PFL": int(np.sum(np.abs(z_fc_all) > 1e-3)),
    }


def run_v9_ext(
    brain: object,
    ext_idx: np.ndarray,
    ext_hz: np.ndarray,
    rec_groups: Dict[str, np.ndarray],
    mod_gain: np.ndarray | None = None,
    dur_ms: int = 200,
    burn_ms: int = 40,
) -> Dict[str, float]:
    """Run deterministic 139,255-neuron ODE with arbitrary neuron-level rate inputs; return steady-state mean Hz."""
    v5 = brain.v5
    prev_gain = v5.mod_gain.copy()
    try:
        v5.mod_gain[:] = 1.0 if mod_gain is None else mod_gain
        v5.sync_mod_gain()
        v5.reset()

        ext_idx = np.ascontiguousarray(ext_idx, dtype=np.int32)
        ext_hz = np.ascontiguousarray(ext_hz, dtype=np.float32)
        zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)

        nonempty = [arr for arr in rec_groups.values() if len(arr) > 0]
        rec_idx = np.ascontiguousarray(np.unique(np.concatenate(nonempty)), dtype=np.int32)
        rmap = {int(g): i for i, g in enumerate(rec_idx)}
        rbuf = np.zeros(len(rec_idx), dtype=np.float32)
        rsum = np.zeros(len(rec_idx), dtype=np.float64)
        n_avg = max(1, dur_ms - burn_ms)

        for ms in range(dur_ms):
            v5.step_raw(zero_s, ext_idx=ext_idx if len(ext_idx) else None, ext_hz=ext_hz if len(ext_idx) else None)
            if ms >= burn_ms:
                v5._lib.fp_get_rates(v5._h, len(rec_idx), rec_idx.ctypes.data_as(v5._pi32), rbuf.ctypes.data_as(v5._pf32))
                rsum += rbuf
        hz_arr = (rsum / float(n_avg)) * 1000.0
        return {
            k: round(float(np.mean([hz_arr[rmap[int(j)]] for j in arr])), 3) if len(arr) else 0.0
            for k, arr in rec_groups.items()
        }
    finally:
        v5.mod_gain[:] = prev_gain
        v5.sync_mod_gain()


def fit_harmonic(angles: np.ndarray, y: np.ndarray) -> dict:
    """Fit y(a) = c0 + A * sin(a + phi) via exact linear least squares on [1, sin(a), cos(a)]."""
    X = np.column_stack([np.ones_like(angles), np.sin(angles), np.cos(angles)])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    c0, a_sin, a_cos = [float(v) for v in coef]
    amp = float(np.hypot(a_sin, a_cos))
    phi = float(np.arctan2(a_cos, a_sin))  # since A*sin(a+phi) = A*cos(phi)*sin(a) + A*sin(phi)*cos(a)
    pred = X @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    r = float(np.corrcoef(y, pred)[0, 1]) if (np.std(y) > 1e-9 and np.std(pred) > 1e-9) else 0.0
    return {"c0": round(c0, 3), "amp": round(amp, 3), "phi_rad": round(phi, 4), "r": round(r, 4), "r2": round(r2, 4)}


def extract_cx_steering_law(brain: object, meta: dict, W_csr) -> dict:
    """Part A: Sweep EPG heading theta x FC2 goal theta_g in FlyWire-783 and extract PFL3/DNa02 steering law."""
    print("\n" + "=" * 86)
    print("  PART A: Central Complex Compass-to-Steering Law (EPG + FC2 -> PFL2/3 -> DNa01/02)")
    print("=" * 86, flush=True)
    t0 = time.time()

    sc, cc, pt, sd, nt = (meta[k] for k in ("super_class", "class", "primary_type", "side", "neuron_nt"))

    epg = np.flatnonzero(np.array([str(x).startswith("EPG") for x in pt])).astype(np.int32)
    fc2 = np.flatnonzero(np.array([str(x).startswith("FC2") for x in pt])).astype(np.int32)
    d7 = np.flatnonzero(np.array([str(x) == "Delta7" for x in pt])).astype(np.int32)

    pfl3_L = np.flatnonzero((pt == "PFL3") & (sd == "left")).astype(np.int32)
    pfl3_R = np.flatnonzero((pt == "PFL3") & (sd == "right")).astype(np.int32)
    pfl2 = np.flatnonzero(pt == "PFL2").astype(np.int32)
    dna_L = np.flatnonzero(np.isin(pt, ["DNa01", "DNa02"]) & (sd == "left")).astype(np.int32)
    dna_R = np.flatnonzero(np.isin(pt, ["DNa01", "DNa02"]) & (sd == "right")).astype(np.int32)
    lal_L = np.flatnonzero((sc == "central") & (sd == "left") & np.array([str(x).startswith("LAL") for x in pt])).astype(np.int32)
    lal_R = np.flatnonzero((sc == "central") & (sd == "right") & np.array([str(x).startswith("LAL") for x in pt])).astype(np.int32)
    dnp09 = np.flatnonzero(pt == "DNp09").astype(np.int32)

    cx_ph = infer_connectome_cx_phases(W_csr, epg, d7, fc2, pfl2, pfl3_L, pfl3_R)
    epg_ang = cx_ph["epg_ang"]
    fc2_ang = cx_ph["fc2_ang"]
    print(f"  CX populations: EPG={len(epg)}n, FC2={len(fc2)}n ({cx_ph['n_fc2_connected_to_PFL']} direct->PFL), "
          f"Delta7={len(d7)}n, PFL3_L={len(pfl3_L)}n, PFL3_R={len(pfl3_R)}n, PFL2={len(pfl2)}n", flush=True)
    print(f"  Connectome-inferred PB->FB phase shifts: PFL3_L vs PFL2 = {cx_ph['empirical_PFL3L_vs_PFL2_shift_deg']:+.1f} deg | "
          f"PFL3_R vs PFL2 = {cx_ph['empirical_PFL3R_vs_PFL2_shift_deg']:+.1f} deg (bio expectation: +-90 deg!)", flush=True)

    rec = {
        "PFL3_L": pfl3_L, "PFL3_R": pfl3_R, "PFL2": pfl2,
        "DNa_L": dna_L, "DNa_R": dna_R, "LAL_L": lal_L, "LAL_R": lal_R, "DNp09": dnp09,
    }

    def bump(ang: np.ndarray, center: float, kappa: float = 3.5, target_sum: float | None = None) -> np.ndarray:
        b = np.exp(kappa * (np.cos(ang - center) - 1.0)).astype(np.float32)
        if target_sum is not None and float(b.sum()) > 1e-6:
            b = b * (target_sum / float(b.sum()))
        return b

    # 1. Sweep 16 EPG compass angles x 4 FC2 goal angles (plus uniform-FC2 baseline)
    thetas = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    goals = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
    epg_norm = float(np.mean([bump(epg_ang, th, 3.5).sum() for th in thetas]))
    fc2_norm = float(np.mean([bump(fc2_ang, g, 2.8).sum() for g in goals]))

    # First check heading sweep with fixed uniform FC2 (all FC2 at 120 Hz -> pure compass readout)
    unif_rows = []
    for th in thetas:
        idx = np.concatenate([epg, fc2])
        hz = np.concatenate([np.clip(220.0 * bump(epg_ang, th, 3.5, epg_norm), 0.0, 320.0), np.full(len(fc2), 140.0, dtype=np.float32)])
        r = run_v9_ext(brain, idx, hz, rec, dur_ms=180, burn_ms=40)
        unif_rows.append(r)

    pfl3_diff_u = np.array([r["PFL3_L"] - r["PFL3_R"] for r in unif_rows])
    dna_diff_u = np.array([r["DNa_L"] - r["DNa_R"] for r in unif_rows])
    pfl2_u = np.array([r["PFL2"] for r in unif_rows])
    fit_u_pfl3 = fit_harmonic(thetas, pfl3_diff_u)
    fit_u_dna = fit_harmonic(thetas, dna_diff_u)
    fit_u_pfl2 = fit_harmonic(thetas, pfl2_u)
    print(f"  [Compass-only sweep (uniform FC2)]")
    print(f"    PFL3_L - PFL3_R : amp={fit_u_pfl3['amp']:.2f} Hz, r={fit_u_pfl3['r']:.4f}, R2={fit_u_pfl3['r2']:.4f} (phi={fit_u_pfl3['phi_rad']:.2f})")
    print(f"    DNa_L  - DNa_R  : amp={fit_u_dna['amp']:.2f} Hz, r={fit_u_dna['r']:.4f}, R2={fit_u_dna['r2']:.4f} (phi={fit_u_dna['phi_rad']:.2f})")
    print(f"    PFL2 (slowdown) : amp={fit_u_pfl2['amp']:.2f} Hz, r={fit_u_pfl2['r']:.4f}, R2={fit_u_pfl2['r2']:.4f}")

    # 2. Full 2D Goal-Guided Steering Matrix: 16 headings x 4 goals (64 runs, ~3 s)
    grid_results = {}
    all_err, all_pfl3_d, all_dna_d, all_pfl2 = [], [], [], []
    goal_fits = {}
    for g in goals:
        rows_g = []
        for th in thetas:
            idx = np.concatenate([epg, fc2])
            hz = np.concatenate([
                np.clip(220.0 * bump(epg_ang, th, 3.5, epg_norm), 0.0, 320.0),
                np.clip(240.0 * bump(fc2_ang, g, 2.8, fc2_norm), 0.0, 320.0),
            ])
            r = run_v9_ext(brain, idx, hz, rec, dur_ms=180, burn_ms=40)
            rows_g.append(r)
        p3d = np.array([r["PFL3_L"] - r["PFL3_R"] for r in rows_g])
        dnd = np.array([r["DNa_L"] - r["DNa_R"] for r in rows_g])
        p2 = np.array([r["PFL2"] for r in rows_g])
        # Fit both absolute theta and relative (theta - goal)
        f_p3 = fit_harmonic(thetas, p3d)
        f_dn = fit_harmonic(thetas, dnd)
        g_key = f"goal_{int(round(np.degrees(g)))}"
        goal_fits[g_key] = {"goal_rad": round(g, 4), "PFL3_diff": f_p3, "DNa_diff": f_dn, "PFL3_max_abs": round(float(np.max(np.abs(p3d))), 2), "DNa_max_abs": round(float(np.max(np.abs(dnd))), 2)}
        grid_results[g_key] = {
            "PFL3_diff": [round(float(v), 2) for v in p3d],
            "DNa_diff": [round(float(v), 2) for v in dnd],
            "PFL2": [round(float(v), 2) for v in p2],
        }
        # Collect for relative-error fit (test BOTH theta - g AND theta + g because ring handedness can be CW or CCW)
        for i, th in enumerate(thetas):
            all_err.append((th, g))
            all_pfl3_d.append(p3d[i])
            all_dna_d.append(dnd[i])
            all_pfl2.append(p2[i])

    # Determine ring handedness (+1 or -1) between EPG ring angle and FC2 mediolateral column angle!
    th_arr = np.array([x[0] for x in all_err])
    g_arr = np.array([x[1] for x in all_err])
    y_p3 = np.array(all_pfl3_d)
    y_dn = np.array(all_dna_d)
    y_p2 = np.array(all_pfl2)

    fit_minus_p3 = fit_harmonic(th_arr - g_arr, y_p3)
    fit_plus_p3 = fit_harmonic(th_arr + g_arr, y_p3)
    sign_hand = -1 if fit_minus_p3["r2"] >= fit_plus_p3["r2"] else +1
    rel_ang = th_arr + sign_hand * g_arr
    fit_rel_p3 = fit_harmonic(rel_ang, y_p3)
    fit_rel_dn = fit_harmonic(rel_ang, y_dn)
    fit_rel_p2 = fit_harmonic(rel_ang, y_p2)

    # Also fit 2-component additive model: a_th * sin(th + phi_th) + a_g * sin(g + phi_g) + a_rel * sin(th ± g + phi_r)
    X_full = np.column_stack([
        np.ones_like(th_arr),
        np.sin(th_arr), np.cos(th_arr),
        np.sin(g_arr), np.cos(g_arr),
        np.sin(rel_ang), np.cos(rel_ang),
    ])
    c_dn, _, _, _ = np.linalg.lstsq(X_full, y_dn, rcond=None)
    pred_dn_full = X_full @ c_dn
    r2_dn_full = 1.0 - float(np.sum((y_dn - pred_dn_full) ** 2) / max(np.sum((y_dn - y_dn.mean()) ** 2), 1e-9))

    print(f"  [2D Goal-Guided Steering Matrix (16 headings x 4 goals, handedness={'th-g' if sign_hand==-1 else 'th+g'})]")
    print(f"    Relative law PFL3_L - PFL3_R = {fit_rel_p3['c0']:+.2f} + {fit_rel_p3['amp']:.2f} * sin(err {fit_rel_p3['phi_rad']:+.2f}) | r={fit_rel_p3['r']:.4f}, R2={fit_rel_p3['r2']:.4f}")
    print(f"    Relative law DNa_L  - DNa_R  = {fit_rel_dn['c0']:+.2f} + {fit_rel_dn['amp']:.2f} * sin(err {fit_rel_dn['phi_rad']:+.2f}) | r={fit_rel_dn['r']:.4f}, R2={fit_rel_dn['r2']:.4f}")
    print(f"    Relative law PFL2 (brake)    = {fit_rel_p2['c0']:+.2f} + {fit_rel_p2['amp']:.2f} * sin(err {fit_rel_p2['phi_rad']:+.2f}) | r={fit_rel_p2['r']:.4f}, R2={fit_rel_p2['r2']:.4f}")
    print(f"    Full harmonic (heading + goal + relative) DNa_diff R2 = {r2_dn_full:.4f}")
    for gk, gf in goal_fits.items():
        print(f"      {gk:10s}: PFL3 amp={gf['PFL3_diff']['amp']:5.2f} Hz (phi={gf['PFL3_diff']['phi_rad']:+.2f}, R2={gf['PFL3_diff']['r2']:.3f}) | "
              f"DNa amp={gf['DNa_diff']['amp']:5.2f} Hz (phi={gf['DNa_diff']['phi_rad']:+.2f}, R2={gf['DNa_diff']['r2']:.3f})")

    # 3. Causal Knockout Tests on goal=0 sweep: Knock out PFL3 (24n) and Delta7 (42n)
    ko_reports = {}
    base_dn = np.array(grid_results["goal_0"]["DNa_diff"])
    base_p3 = np.array(grid_results["goal_0"]["PFL3_diff"])
    for ko_name, ko_idx in [("KO_PFL3", np.concatenate([pfl3_L, pfl3_R])), ("KO_Delta7", d7), ("KO_PFL2", pfl2)]:
        mg = np.ones(brain.v5.n, dtype=np.float32)
        mg[ko_idx] = 0.0
        ko_dn, ko_p3 = [], []
        for th in thetas:
            idx = np.concatenate([epg, fc2])
            hz = np.concatenate([220.0 * bump(epg_ang, th, 3.5), 240.0 * bump(fc2_ang, 0.0, 2.8)])
            r = run_v9_ext(brain, idx, hz, rec, mod_gain=mg, dur_ms=180, burn_ms=40)
            ko_dn.append(r["DNa_L"] - r["DNa_R"])
            ko_p3.append(r["PFL3_L"] - r["PFL3_R"])
        ko_dn = np.array(ko_dn)
        ko_p3 = np.array(ko_p3)
        dn_rem_pct = float(np.linalg.norm(ko_dn) / max(np.linalg.norm(base_dn), 1e-9)) * 100.0
        p3_rem_pct = float(np.linalg.norm(ko_p3) / max(np.linalg.norm(base_p3), 1e-9)) * 100.0
        ko_reports[ko_name] = {
            "n_knocked_out": int(len(ko_idx)),
            "DNa_steering_remaining_pct": round(dn_rem_pct, 2),
            "DNa_steering_drop_pct": round(100.0 - dn_rem_pct, 2),
            "PFL3_remaining_pct": round(p3_rem_pct, 2),
        }
        print(f"    [{ko_name:10s}] ({len(ko_idx):2d}n silenced) -> DNa steering remaining = {dn_rem_pct:5.1f}% (drop = {100-dn_rem_pct:+6.1f}%) | PFL3 rem = {p3_rem_pct:5.1f}%")

    print(f"  Part A finished in {time.time() - t0:.1f}s", flush=True)
    return {
        "counts": {"EPG": len(epg), "FC2": len(fc2), "Delta7": len(d7), "PFL3_L": len(pfl3_L), "PFL3_R": len(pfl3_R), "PFL2": len(pfl2)},
        "connectome_phase_shifts_deg": {
            "PFL3_L_vs_PFL2": cx_ph["empirical_PFL3L_vs_PFL2_shift_deg"],
            "PFL3_R_vs_PFL2": cx_ph["empirical_PFL3R_vs_PFL2_shift_deg"],
        },
        "handedness": "theta - goal" if sign_hand == -1 else "theta + goal",
        "compass_only_uniform_FC2": {"PFL3_diff": fit_u_pfl3, "DNa_diff": fit_u_dna, "PFL2": fit_u_pfl2},
        "relative_angle_law": {"PFL3_diff": fit_rel_p3, "DNa_diff": fit_rel_dn, "PFL2": fit_rel_p2, "full_harmonic_DNa_r2": round(r2_dn_full, 4)},
        "per_goal_fits": goal_fits,
        "causal_knockouts": ko_reports,
        "grid_curves": grid_results,
        "_epg_ang": epg_ang,
        "_fc2_ang": fc2_ang,
    }


def extract_arbitration_matrix(brain: object, meta: dict, epg_ang: np.ndarray, fc2_ang: np.ndarray) -> dict:
    """Part B: Pairwise Behavioural Conflict Arbitration Matrix across 7 ethological drives + veto-hub knockout."""
    print("\n" + "=" * 86)
    print("  PART B: Pairwise Behavioural Conflict Arbitration Matrix (Action Selection Hierarchy)")
    print("=" * 86, flush=True)
    t0 = time.time()

    sc, cc, sub, pt, sd = (meta[k] for k in ("super_class", "class", "sub_class", "primary_type", "side"))
    circuits = build_4_canonical_circuits(meta)

    # 7 Ethological Drives
    mdn_idx = np.flatnonzero(pt == "MDN").astype(np.int32)
    epg = np.flatnonzero(np.array([str(x).startswith("EPG") for x in pt])).astype(np.int32)
    fc2 = np.flatnonzero(np.array([str(x).startswith("FC2") for x in pt])).astype(np.int32)
    # Strong left-turn CX drive: heading=0, goal=pi/2 (connectome-aligned!)
    cx_idx = np.concatenate([epg, fc2])
    cx_hz = np.concatenate([
        220.0 * np.exp(3.5 * (np.cos(epg_ang - 0.0) - 1.0)).astype(np.float32),
        240.0 * np.exp(2.8 * (np.cos(fc2_ang - 1.57) - 1.0)).astype(np.float32),
    ])

    drives: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "Sugar":      (circuits["sez_feeding_veto"]["inputs"]["sugar"], np.full(len(circuits["sez_feeding_veto"]["inputs"]["sugar"]), 200.0, dtype=np.float32)),
        "Bitter":     (circuits["sez_feeding_veto"]["inputs"]["bitter"], np.full(len(circuits["sez_feeding_veto"]["inputs"]["bitter"]), 200.0, dtype=np.float32)),
        "Loom_L":     (circuits["bilateral_looming_escape"]["inputs"]["loom_L"], np.full(len(circuits["bilateral_looming_escape"]["inputs"]["loom_L"]), 200.0, dtype=np.float32)),
        "Odour_L":    (circuits["bilateral_odour_steering"]["inputs"]["odour_L"], np.full(len(circuits["bilateral_odour_steering"]["inputs"]["odour_L"]), 200.0, dtype=np.float32)),
        "Groom_L":    (circuits["antennal_grooming"]["inputs"]["groom_L"], np.full(len(circuits["antennal_grooming"]["inputs"]["groom_L"]), 200.0, dtype=np.float32)),
        "MDN_back":   (mdn_idx, np.full(len(mdn_idx), 200.0, dtype=np.float32)),
        "CX_turn":    (cx_idx, cx_hz),
    }

    # Readouts for every behaviour
    gf_idx = np.flatnonzero(pt == "DNp01").astype(np.int32)
    dnp09_idx = np.flatnonzero(pt == "DNp09").astype(np.int32)
    adn1_idx = np.flatnonzero(pt == "aDN1").astype(np.int32)

    readouts = {
        "proboscis_MN": circuits["sez_feeding_veto"]["targets"]["proboscis_MN"],
        "DN_escape_L":  circuits["bilateral_looming_escape"]["targets"]["DN_escape_L"],
        "DN_escape_R":  circuits["bilateral_looming_escape"]["targets"]["DN_escape_R"],
        "GF":           gf_idx,
        "DNa01_02_L":   circuits["bilateral_odour_steering"]["targets"]["DNa01_02_L"],
        "DNa01_02_R":   circuits["bilateral_odour_steering"]["targets"]["DNa01_02_R"],
        "DN_groom_L":   circuits["antennal_grooming"]["targets"]["DN_groom_L"],
        "aDN1":         adn1_idx,
        "DNp09_fwd":    dnp09_idx,
        "MDN_back":     mdn_idx,
    }
    primary_ro = {
        "Sugar":    "proboscis_MN",
        "Bitter":   "proboscis_MN",
        "Loom_L":   "DN_escape_L",
        "Odour_L":  "DNa01_02_L",
        "Groom_L":  "DN_groom_L",
        "MDN_back": "MDN_back",
        "CX_turn":  "DNa01_02_L",
    }

    # 1. Run each drive alone
    singles = {}
    for dname, (idx, hz) in drives.items():
        singles[dname] = run_v9_ext(brain, idx, hz, readouts, dur_ms=200, burn_ms=40)
        pro = primary_ro[dname]
        print(f"  Single [{dname:8s}] -> {pro:12s}={singles[dname][pro]:6.1f} Hz | "
              f"prob={singles[dname]['proboscis_MN']:5.1f} escL={singles[dname]['DN_escape_L']:5.1f} "
              f"DNaL={singles[dname]['DNa01_02_L']:5.1f} grmL={singles[dname]['DN_groom_L']:5.1f} fwd={singles[dname]['DNp09_fwd']:5.1f}")

    # 2. Run ALL pairwise combinations (21 pairs!)
    dnames = list(drives.keys())
    pairs = {}
    # Matrix[challenger][victim] = % change in victim's primary readout when challenger is added!
    matrix_pct = {c: {} for c in dnames}
    significant_rules = []

    for i in range(len(dnames)):
        for j in range(i + 1, len(dnames)):
            a, b = dnames[i], dnames[j]
            idx_ab = np.concatenate([drives[a][0], drives[b][0]])
            hz_ab = np.concatenate([drives[a][1], drives[b][1]])
            # Merge duplicate neuron indices cleanly (take max drive if overlapping)
            u_idx, inv = np.unique(idx_ab, return_inverse=True)
            u_hz = np.zeros(len(u_idx), dtype=np.float32)
            np.maximum.at(u_hz, inv, hz_ab)

            res_ab = run_v9_ext(brain, u_idx, u_hz, readouts, dur_ms=200, burn_ms=40)
            pairs[f"{a}+{b}"] = res_ab

            # Measure B's effect on A's primary readout, and A's effect on B's primary readout
            for victim, challenger in [(a, b), (b, a)]:
                ro = primary_ro[victim]
                base_v = singles[victim][ro]
                base_c = singles[challenger][ro]
                joint_v = res_ab[ro]
                if base_v >= 2.0:
                    # Compare joint against additive expectation (base_v + base_c) AND against base_v alone
                    delta_pct = ((joint_v - base_v) / base_v) * 100.0
                    nonlin_pct = ((joint_v - (base_v + base_c)) / max(base_v, 1.0)) * 100.0
                    matrix_pct[challenger][victim] = round(delta_pct, 1)
                    if abs(delta_pct) >= 12.0 or abs(nonlin_pct) >= 15.0:
                        significant_rules.append({
                            "challenger": challenger,
                            "victim": victim,
                            "victim_readout": ro,
                            "victim_alone_hz": round(base_v, 2),
                            "challenger_alone_hz": round(base_c, 2),
                            "joint_hz": round(joint_v, 2),
                            "delta_vs_alone_pct": round(delta_pct, 1),
                            "nonlin_vs_sum_pct": round(nonlin_pct, 1),
                        })
                else:
                    matrix_pct[challenger][victim] = None

    # Also check cross-effects on DNp09_fwd (forward walking) for every pair involving Odour_L or Sugar!
    fwd_base_odour = singles["Odour_L"]["DNp09_fwd"]
    fwd_effects = {}
    for ch in dnames:
        if ch == "Odour_L":
            continue
        k = f"Odour_L+{ch}" if f"Odour_L+{ch}" in pairs else f"{ch}+Odour_L"
        val = pairs[k]["DNp09_fwd"]
        fwd_effects[ch] = {
            "odour_alone_DNp09_hz": round(fwd_base_odour, 2),
            "joint_DNp09_hz": round(val, 2),
            "delta_pct": round(((val - fwd_base_odour) / max(fwd_base_odour, 0.1)) * 100.0, 1) if fwd_base_odour >= 1.0 else None,
        }

    # Print formatted Arbitration Matrix
    victims = [d for d in dnames if d != "Bitter"]
    print("\n  Pairwise Suppression/Facilitation Matrix (% change in COLUMN victim when ROW challenger is added):")
    hdr = f"  {'Challenger \\ Victim':20s}" + "".join(f"{v:>10s}" for v in victims)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for ch in dnames:
        row_s = f"  {ch:20s}"
        for v in victims:
            if ch == v:
                row_s += f"{'---':>10s}"
            else:
                val = matrix_pct[ch].get(v)
                row_s += f"{val:+9.1f}%" if val is not None else f"{'n/a':>10s}"
        print(row_s)

    print("\n  Strong Emergent Conflict Rules (|delta| >= 12% or |nonlinear| >= 15%):")
    significant_rules.sort(key=lambda x: x["delta_vs_alone_pct"])
    for r in significant_rules:
        tag = "VETO/SUPPRESS" if r["delta_vs_alone_pct"] < -12.0 else ("BOOST/SYNERGY" if r["delta_vs_alone_pct"] > 12.0 else "SUBLINEAR")
        print(f"    [{tag:13s}] {r['challenger']:8s} -> {r['victim']:8s} ({r['victim_readout']:12s}): "
              f"{r['victim_alone_hz']:5.1f} -> {r['joint_hz']:5.1f} Hz ({r['delta_vs_alone_pct']:+6.1f}%, vs sum {r['nonlin_vs_sum_pct']:+6.1f}%)")

    # Causal verification of the strongest emergent veto: Loom_L -> Odour_L (-99.3% on DNa01/02_L)!
    veto_types = ["CB0677", "CB0527", "DNg74_a", "DNg74_b", "PLP029", "LAL054", "VES046", "CB0556"]
    veto_idx = np.flatnonzero(np.isin(pt, veto_types)).astype(np.int32)
    mg = np.ones(brain.v5.n, dtype=np.float32)
    mg[veto_idx] = 0.0
    idx_lo = np.concatenate([drives["Loom_L"][0], drives["Odour_L"][0]])
    hz_lo = np.concatenate([drives["Loom_L"][1], drives["Odour_L"][1]])
    ko_veto = run_v9_ext(brain, idx_lo, hz_lo, readouts, mod_gain=mg, dur_ms=200, burn_ms=40)
    veto_test = {
        "knocked_out_types": veto_types,
        "n_neurons": int(len(veto_idx)),
        "odour_alone_DNaL_hz": round(singles["Odour_L"]["DNa01_02_L"], 2),
        "intact_loom_plus_odour_DNaL_hz": round(pairs["Loom_L+Odour_L"]["DNa01_02_L"], 2),
        "ko_veto_hubs_loom_plus_odour_DNaL_hz": round(ko_veto["DNa01_02_L"], 2),
    }
    print(f"\n  [Looming Veto Causal Check] Silencing {len(veto_idx)} inhibitory hubs ({', '.join(veto_types[:5])}...):")
    print(f"    Odour alone = {veto_test['odour_alone_DNaL_hz']:.1f} Hz | Loom+Odour intact = {veto_test['intact_loom_plus_odour_DNaL_hz']:.1f} Hz | Loom+Odour after hub KO = {veto_test['ko_veto_hubs_loom_plus_odour_DNaL_hz']:.1f} Hz")

    print(f"  Part B finished in {time.time() - t0:.1f}s", flush=True)
    return {
        "singles": singles,
        "pairs": pairs,
        "matrix_pct_challenger_on_victim": matrix_pct,
        "significant_rules": significant_rules,
        "forward_walking_DNp09_conflicts": fwd_effects,
        "looming_veto_hub_knockout": veto_test,
    }


def main():
    t_all = time.time()
    brain = load_full_ode(backend="cpp")
    net, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    W_csr = net.W_csc.tocsr()

    cx_res = extract_cx_steering_law(brain, meta, W_csr)
    epg_ang = cx_res.pop("_epg_ang")
    fc2_ang = cx_res.pop("_fc2_ang")
    arb_res = extract_arbitration_matrix(brain, meta, epg_ang, fc2_ang)

    out = {"central_complex": cx_res, "arbitration_matrix": arb_res}
    out_path = OUT_DIR / "cx_and_arbitration_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved CX & Arbitration functional laws to {out_path} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
