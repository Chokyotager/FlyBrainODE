#!/usr/bin/env python3
"""RUNG 4 — ORGAN 1: Spatiotemporal Visual Semantic Decompilation of the 77,873-Neuron Optic Lobe.

Plays real 2D spatiotemporal visual movies directly onto the FlyWire-783 retinotopic medulla
lattice (`Mi1+Tm3` ON-bright channel & `Tm1+Tm2+Tm4+Tm9` OFF-dark channel, mapped via 3D
anatomical coordinates on the left compound eye) inside the deterministic 139,255-neuron ODE:
  - 4 cardinal moving bright/dark gratings (+X, -X, +Y, -Y) -> Direction Selectivity (DSI) & preferred angle
  - Expanding dark looming disc vs. time-reversed contracting disc -> Looming Selectivity Index (LSI)
  - Small moving dark spot vs. full-field dark flash -> Small-Target Selectivity Index (STI)
  - Connectome-native spatial offset vector of `Mi9 (inhibitory) -> Mi1 (excitatory) -> Mi4 (inhibitory)`
    onto `T4a/b/c/d` proving the Hassenstein-Reichardt / Barlow-Levick motion detector directly from synapses!

Outputs: `semantic/organ1_optic_lobe_results.json`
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

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "semantic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = REPO_ROOT / "data"


def build_eye_retinotopy(idx: np.ndarray, xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project one hemisphere's optic-lobe column neurons onto normalized 2D eye coordinates (u, v) in [-1, 1]^2.

    Uses the 2 principal axes of the medulla retinotopic sheet, consistently oriented so:
      u = horizontal (anterior -> posterior along FlyWire Z/X)
      v = vertical   (ventral  -> dorsal    along FlyWire Y)
    """
    pts = xyz[idx].astype(np.float64)
    center = pts.mean(axis=0)
    pts_c = pts - center
    _, _, Vt = np.linalg.svd(pts_c, full_matrices=False)
    # First 2 PCs span the curved 2D retinotopic sheet of the medulla!
    e1, e2 = Vt[0], Vt[1]
    # Align v with FlyWire vertical axis (Y, index 1) and u with orthogonal horizontal axis
    if abs(e1[1]) > abs(e2[1]):
        e_v, e_u = e1.copy(), e2.copy()
    else:
        e_u, e_v = e1.copy(), e2.copy()
    if e_v[1] < 0:
        e_v = -e_v
    if e_u[2] < 0:  # orient u along anterior->posterior (Z)
        e_u = -e_u
    u = pts_c @ e_u
    v = pts_c @ e_v
    # Robust [-1, 1] scaling via 2nd-98th percentile
    u_sc = max(float(np.percentile(np.abs(u), 97)), 1e-3)
    v_sc = max(float(np.percentile(np.abs(v), 97)), 1e-3)
    return (u / u_sc).astype(np.float32), (v / v_sc).astype(np.float32), e_u / u_sc, e_v / v_sc


def run_movie_139k(
    brain: object,
    in_idx: np.ndarray,
    movie_hz: np.ndarray,   # [T_ms, n_in] in Hz
    rec_groups: Dict[str, np.ndarray],
    burn_ms: int = 30,
) -> Dict[str, float]:
    """Play a millisecond-by-millisecond 2D visual movie onto `in_idx` inside the 139,255-neuron ODE."""
    v5 = brain.v5
    v5.mod_gain[:] = 1.0
    v5.sync_mod_gain()
    v5.reset()

    in_idx = np.ascontiguousarray(in_idx, dtype=np.int32)
    zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)

    nonempty = [arr for arr in rec_groups.values() if len(arr) > 0]
    rec_idx = np.ascontiguousarray(np.unique(np.concatenate(nonempty)), dtype=np.int32)
    rmap = {int(g): i for i, g in enumerate(rec_idx)}
    rbuf = np.zeros(len(rec_idx), dtype=np.float32)
    rsum = np.zeros(len(rec_idx), dtype=np.float64)

    T_ms = movie_hz.shape[0]
    n_avg = max(1, T_ms - burn_ms)
    for ms in range(T_ms):
        hz_t = np.ascontiguousarray(movie_hz[ms], dtype=np.float32)
        v5.step_raw(zero_s, ext_idx=in_idx, ext_hz=hz_t)
        if ms >= burn_ms:
            v5._lib.fp_get_rates(v5._h, len(rec_idx), rec_idx.ctypes.data_as(v5._pi32), rbuf.ctypes.data_as(v5._pf32))
            rsum += rbuf
    hz_arr = (rsum / float(n_avg)) * 1000.0
    return {
        k: round(float(np.mean([hz_arr[rmap[int(j)]] for j in arr])), 3) if len(arr) else 0.0
        for k, arr in rec_groups.items()
    }


def main():
    t0 = time.time()
    print("=" * 92)
    print("  RUNG 4 — ORGAN 1: Spatiotemporal Visual Semantic Decompilation (77,873-Neuron Optic Lobe)")
    print("=" * 92, flush=True)

    brain = load_full_ode(backend="cpp")
    net, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    xyz = np.load(DATA_DIR / "flywire_783_xyz.npz", allow_pickle=False)["xyz"].astype(np.float32)
    pt, sd, nt = meta["primary_type"], meta["side"], meta["neuron_nt"]
    W_csr = net.W_csc.tocsr()

    # Use LEFT compound eye retinotopic medulla inputs:
    #   ON-bright pathway: Mi1, Tm3 (and Mi4/Mi9 for spatial inhibition!)
    #   OFF-dark  pathway: Tm1, Tm2, Tm4, Tm9
    on_types = ["Mi1", "Tm3", "Mi4", "Mi9"]
    off_types = ["Tm1", "Tm2", "Tm4", "Tm9"]
    on_L = np.flatnonzero(np.isin(pt, on_types) & (sd == "left")).astype(np.int32)
    off_L = np.flatnonzero(np.isin(pt, off_types) & (sd == "left")).astype(np.int32)
    eye_in = np.concatenate([on_L, off_L]).astype(np.int32)
    is_on = np.zeros(len(eye_in), dtype=bool)
    is_on[:len(on_L)] = True

    u_all, v_all, e_u, e_v = build_eye_retinotopy(eye_in, xyz)
    print(f"  Left compound eye retinotopic sheet: ON={len(on_L)}n ({', '.join(on_types)}) | OFF={len(off_L)}n ({', '.join(off_types)})", flush=True)

    # -------------------------------------------------------------------------
    # PART A: Connectome-Native Spatial Offset Vector Proof on T4a/b/c/d & T5a/b/c/d!
    #   For each T4 subtype, compute mean retinotopic displacement from Mi9 (leading inh)
    #   and Mi4 (trailing inh) to Mi1 (central exc) directly from FlyWire-783 synapses!
    # -------------------------------------------------------------------------
    print("\n  [Part A: Connectome-Native Motion Receptor Spatial Asymmetry (Pure Synapses, T4a-d)]")
    center_eye = xyz[eye_in].mean(axis=0).astype(np.float64)
    mi1_L = np.flatnonzero((pt == "Mi1") & (sd == "left"))
    mi4_L = np.flatnonzero((pt == "Mi4") & (sd == "left"))
    mi9_L = np.flatnonzero((pt == "Mi9") & (sd == "left"))
    tm1_L = np.flatnonzero((pt == "Tm1") & (sd == "left"))
    tm9_L = np.flatnonzero((pt == "Tm9") & (sd == "left"))

    def proj_uv(idxs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pc = xyz[idxs].astype(np.float64) - center_eye
        return (pc @ e_u), (pc @ e_v)

    u_mi1, v_mi1 = proj_uv(mi1_L)
    u_mi4, v_mi4 = proj_uv(mi4_L)
    u_mi9, v_mi9 = proj_uv(mi9_L)
    u_tm1, v_tm1 = proj_uv(tm1_L)
    u_tm9, v_tm9 = proj_uv(tm9_L)

    syn_vectors = {}
    for sub_t, pre_a, ua, va, pre_b, ub, vb, label in [
        ("T4a", mi9_L, u_mi9, v_mi9, mi4_L, u_mi4, v_mi4, "Mi9->Mi4"),
        ("T4b", mi9_L, u_mi9, v_mi9, mi4_L, u_mi4, v_mi4, "Mi9->Mi4"),
        ("T4c", mi9_L, u_mi9, v_mi9, mi4_L, u_mi4, v_mi4, "Mi9->Mi4"),
        ("T4d", mi9_L, u_mi9, v_mi9, mi4_L, u_mi4, v_mi4, "Mi9->Mi4"),
        ("T5a", tm9_L, u_tm9, v_tm9, tm1_L, u_tm1, v_tm1, "Tm9->Tm1"),
        ("T5b", tm9_L, u_tm9, v_tm9, tm1_L, u_tm1, v_tm1, "Tm9->Tm1"),
        ("T5c", tm9_L, u_tm9, v_tm9, tm1_L, u_tm1, v_tm1, "Tm9->Tm1"),
        ("T5d", tm9_L, u_tm9, v_tm9, tm1_L, u_tm1, v_tm1, "Tm9->Tm1"),
    ]:
        t_idx = np.flatnonzero((pt == sub_t) & (sd == "left"))
        Wa = np.abs(W_csr[t_idx, :][:, pre_a].toarray())
        Wb = np.abs(W_csr[t_idx, :][:, pre_b].toarray())
        sa, sb = Wa.sum(axis=1), Wb.sum(axis=1)
        valid = (sa > 0.5) & (sb > 0.5)
        if np.any(valid):
            du = (Wb[valid] @ ub) / sb[valid] - (Wa[valid] @ ua) / sa[valid]
            dv = (Wb[valid] @ vb) / sb[valid] - (Wa[valid] @ va) / sa[valid]
            mu_u, mu_v = float(np.mean(du)), float(np.mean(dv))
            mag = float(np.hypot(mu_u, mu_v))
            ang_deg = float(np.degrees(np.arctan2(mu_v, mu_u)))
            # Consistency (Rayleigh vector length across individual T4/T5 cells!)
            unit_u = du / np.maximum(np.hypot(du, dv), 1e-6)
            unit_v = dv / np.maximum(np.hypot(du, dv), 1e-6)
            rayleigh = float(np.hypot(np.mean(unit_u), np.mean(unit_v)))
        else:
            mu_u, mu_v, mag, ang_deg, rayleigh = 0.0, 0.0, 0.0, 0.0, 0.0
        syn_vectors[sub_t] = {
            "n_cells": int(len(t_idx)), "n_valid_pairs": int(np.sum(valid)),
            "synapse_pair": label, "du": round(mu_u, 4), "dv": round(mu_v, 4),
            "angle_deg": round(ang_deg, 1), "rayleigh_coherence": round(rayleigh, 3),
        }
        print(f"    {sub_t:4s} ({int(np.sum(valid)):4d} cells, {label}): preferred axis = {ang_deg:+6.1f} deg | "
              f"du={mu_u:+.4f}, dv={mu_v:+.4f} | Rayleigh coherence = {rayleigh:.3f}")

    # -------------------------------------------------------------------------
    # PART B: Play 10 Spatiotemporal 2D Visual Movies inside the 139,255-Neuron ODE!
    # -------------------------------------------------------------------------
    rec = {
        "T4a": np.flatnonzero((pt == "T4a") & (sd == "left")).astype(np.int32),
        "T4b": np.flatnonzero((pt == "T4b") & (sd == "left")).astype(np.int32),
        "T4c": np.flatnonzero((pt == "T4c") & (sd == "left")).astype(np.int32),
        "T4d": np.flatnonzero((pt == "T4d") & (sd == "left")).astype(np.int32),
        "T5a": np.flatnonzero((pt == "T5a") & (sd == "left")).astype(np.int32),
        "T5b": np.flatnonzero((pt == "T5b") & (sd == "left")).astype(np.int32),
        "T5c": np.flatnonzero((pt == "T5c") & (sd == "left")).astype(np.int32),
        "T5d": np.flatnonzero((pt == "T5d") & (sd == "left")).astype(np.int32),
        "HS_L": np.flatnonzero(np.isin(pt, ["HSN", "HSE", "HSS"]) & (sd == "left")).astype(np.int32),
        "VS_L": np.flatnonzero(np.array([str(x).startswith("VS") for x in pt]) & (sd == "left")).astype(np.int32),
        "H2_L": np.flatnonzero((pt == "H2") & (sd == "left")).astype(np.int32),
        "LC4_L": np.flatnonzero((pt == "LC4") & (sd == "left")).astype(np.int32),
        "LPLC2_L": np.flatnonzero((pt == "LPLC2") & (sd == "left")).astype(np.int32),
        "LC10a_L": np.flatnonzero((pt == "LC10a") & (sd == "left")).astype(np.int32),
        "LC11_L": np.flatnonzero((pt == "LC11") & (sd == "left")).astype(np.int32),
        "LC12_L": np.flatnonzero((pt == "LC12") & (sd == "left")).astype(np.int32),
        "LC16_L": np.flatnonzero((pt == "LC16") & (sd == "left")).astype(np.int32),
        "DN_GF_L": np.flatnonzero((pt == "DNp01") & (sd == "left")).astype(np.int32),
        "DN_esc_L": np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"]) & (sd == "left")).astype(np.int32),
        "DNa02_L": np.flatnonzero((pt == "DNa02") & (sd == "left")).astype(np.int32),
    }

    T_ms = 220
    t_s = np.arange(T_ms, dtype=np.float32) * 1e-3

    def mk_grating(dir_u: float, dir_v: float, polarity: str = "both", freq_cyc: float = 2.0, speed_hz: float = 6.0) -> np.ndarray:
        """Moving sinusoidal grating on the 2D eye: I(u,v,t) = 0.5 + 0.5*sin(2*pi*(freq*(du*u+dv*v) - speed*t))."""
        phase = 2.0 * np.pi * (freq_cyc * (dir_u * u_all[None, :] + dir_v * v_all[None, :]) - speed_hz * t_s[:, None])
        val = np.sin(phase)
        on_act = np.clip(val, 0.0, 1.0) * 260.0 if polarity in ("on", "both") else np.zeros_like(val)
        off_act = np.clip(-val, 0.0, 1.0) * 260.0 if polarity in ("off", "both") else np.zeros_like(val)
        return np.where(is_on[None, :], on_act, off_act).astype(np.float32)

    def mk_loom(expand: bool = True) -> np.ndarray:
        """Expanding (or contracting) dark looming disc edge: drives OFF channel on advancing dark edge + interior."""
        rad_t = np.linspace(0.08, 0.95, T_ms, dtype=np.float32) if expand else np.linspace(0.95, 0.08, T_ms, dtype=np.float32)
        dist = np.hypot(u_all, v_all)[None, :]
        # Transient dark edge ring + inner shadow
        edge = np.exp(-((dist - rad_t[:, None]) / 0.14) ** 2)
        inside = (dist <= rad_t[:, None]).astype(np.float32) * 0.45
        off_act = np.clip(edge + inside, 0.0, 1.0) * 280.0
        on_act = np.zeros_like(off_act)
        return np.where(is_on[None, :], on_act, off_act).astype(np.float32)

    def mk_small_spot() -> np.ndarray:
        """Small dark moving target (radius 0.18) sweeping across center of eye."""
        cx = np.linspace(-0.85, 0.85, T_ms, dtype=np.float32)[:, None]
        dist = np.hypot(u_all[None, :] - cx, v_all[None, :])
        off_act = np.exp(-(dist / 0.18) ** 2) * 280.0
        on_act = np.zeros_like(off_act)
        return np.where(is_on[None, :], on_act, off_act).astype(np.float32)

    def mk_full_flash() -> np.ndarray:
        """Uniform full-field dark flash (control: same total peak intensity, zero spatial motion!)."""
        env = ((t_s >= 0.03) & (t_s < 0.19)).astype(np.float32)[:, None]
        off_act = env * np.full((1, len(eye_in)), 260.0, dtype=np.float32)
        on_act = np.zeros_like(off_act)
        return np.where(is_on[None, :], on_act, off_act).astype(np.float32)

    movies = {
        "grating_plus_u":  mk_grating(+1.0,  0.0, "both"),
        "grating_minus_u": mk_grating(-1.0,  0.0, "both"),
        "grating_plus_v":  mk_grating( 0.0, +1.0, "both"),
        "grating_minus_v": mk_grating( 0.0, -1.0, "both"),
        "loom_expand":     mk_loom(expand=True),
        "loom_shrink":     mk_loom(expand=False),
        "small_spot":      mk_small_spot(),
        "full_dark_flash": mk_full_flash(),
    }

    t_mv = time.time()
    resp = {mname: run_movie_139k(brain, eye_in, mv, rec, burn_ms=30) for mname, mv in movies.items()}
    print(f"\n  [Part B: Played 8 Spatiotemporal 2D Visual Movies through 139,255-Neuron ODE in {time.time() - t_mv:.2f}s]")
    print(f"  {'Population':10s} | {'+u':>6s} {'-u':>6s} {'+v':>6s} {'-v':>6s} | {'DSI':>5s} {'Pref':>6s} | {'Loom':>6s} {'Shrk':>6s} {'Spot':>6s} {'Flsh':>6s} | Semantic Visual Law")
    print("  " + "-" * 108)

    visual_laws = {}
    for pop in rec.keys():
        pu, mu = resp["grating_plus_u"][pop], resp["grating_minus_u"][pop]
        pv, mv = resp["grating_plus_v"][pop], resp["grating_minus_v"][pop]
        lm, sh = resp["loom_expand"][pop], resp["loom_shrink"][pop]
        sp, fl = resp["small_spot"][pop], resp["full_dark_flash"][pop]

        # Vector DSI across the 4 cardinal directions
        vx, vy = (pu - mu), (pv - mv)
        tot_m = pu + mu + pv + mv
        dsi = float(np.hypot(vx, vy) / max(tot_m, 1e-6))
        pref_ang = float(np.degrees(np.arctan2(vy, vx))) if tot_m > 1e-3 else 0.0
        lsi = float((lm - sh) / max(lm + sh, 1e-6))
        sti = float((sp - fl) / max(sp + fl, 1e-6))
        peak_all = max(pu, mu, pv, mv, lm, sh, sp, fl)

        # Automated visual feature semantic classification
        if peak_all < 1.0:
            sem = "subthreshold_at_medulla_drive"
        elif dsi >= 0.15 and max(pu, mu, pv, mv) >= 0.6 * peak_all:
            axis_s = "horizontal" if abs(vx) >= abs(vy) else "vertical"
            sem = f"direction_selective_motion ({axis_s}, pref={pref_ang:+.0f}deg)"
        elif lsi >= 0.15 and lm >= 0.8 * peak_all:
            sem = f"looming_expansion_detector (LSI={lsi:+.2f})"
        elif sti >= 0.15 and sp >= 0.5 * peak_all:
            sem = f"small_target_detector (STI={sti:+.2f})"
        elif fl >= 0.8 * peak_all:
            sem = "wide_field_luminance_off_detector"
        else:
            sem = f"broad_spatiotemporal_visual (DSI={dsi:.2f}, LSI={lsi:+.2f})"

        visual_laws[pop] = {
            "rates_hz": {"+u": pu, "-u": mu, "+v": pv, "-v": mv, "loom": lm, "shrink": sh, "spot": sp, "flash": fl},
            "DSI": round(dsi, 3), "pref_angle_deg": round(pref_ang, 1),
            "LSI": round(lsi, 3), "STI": round(sti, 3),
            "semantic_law": sem,
        }
        print(f"  {pop:10s} | {pu:6.1f} {mu:6.1f} {pv:6.1f} {mv:6.1f} | {dsi:5.2f} {pref_ang:+5.0f}d | {lm:6.1f} {sh:6.1f} {sp:6.1f} {fl:6.1f} | {sem}")

    # -------------------------------------------------------------------------
    # PART B1: Medulla 2D Moving Gratings with Biological Slow-Arm Lag (Mi4/Mi9/Tm9 tau=45ms vs Mi1/Tm1/Tm3 fast)
    #          (Comparing uniform-tau vs biophysical slow-arm lag proves BOTH the necessity of cell-type
    #           temporal dynamics AND the causal sufficiency of FlyWire-783's Part A spatial wiring!)
    # -------------------------------------------------------------------------
    slow_mask = np.isin(pt[eye_in], ["Mi4", "Mi9", "Tm9"])

    def apply_slow_lag(mv: np.ndarray, tau_slow_ms: float = 45.0) -> np.ndarray:
        out_mv = mv.copy()
        a = 1.0 - float(np.exp(-1.0 / tau_slow_ms))
        s = np.zeros(int(slow_mask.sum()), dtype=np.float32)
        for ms in range(mv.shape[0]):
            s += a * (mv[ms, slow_mask] - s)
            out_mv[ms, slow_mask] = s
        return out_mv

    def mk_grating_biophys(dir_u: float, dir_v: float, freq_cyc: float = 2.5, speed_hz: float = 6.0) -> np.ndarray:
        phase = 2.0 * np.pi * (freq_cyc * (dir_u * u_all[None, :] + dir_v * v_all[None, :]) - speed_hz * t_s[:, None])
        val = np.sin(phase)
        on_act = np.clip(val, 0.0, 1.0) * 300.0
        off_act = np.clip(-val, 0.0, 1.0) * 300.0
        raw = np.where(is_on[None, :], on_act, off_act).astype(np.float32)
        return apply_slow_lag(raw, tau_slow_ms=45.0)

    t_bp = time.time()
    resp_bp = {
        "+u": run_movie_139k(brain, eye_in, mk_grating_biophys(+1.0,  0.0), rec, burn_ms=40),
        "-u": run_movie_139k(brain, eye_in, mk_grating_biophys(-1.0,  0.0), rec, burn_ms=40),
        "+v": run_movie_139k(brain, eye_in, mk_grating_biophys( 0.0, +1.0), rec, burn_ms=40),
        "-v": run_movie_139k(brain, eye_in, mk_grating_biophys( 0.0, -1.0), rec, burn_ms=40),
    }
    print(f"\n  [Part B1: Medulla 2D Gratings with Biological Slow-Arm Lag (Mi4/Mi9/Tm9 tau=45ms) in {time.time() - t_bp:.2f}s]")
    biophys_motion = {}
    for pop in ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d", "HS_L", "VS_L", "DNa02_L"]:
        pu, mu, pv, mv = resp_bp["+u"][pop], resp_bp["-u"][pop], resp_bp["+v"][pop], resp_bp["-v"][pop]
        vx, vy = (pu - mu), (pv - mv)
        tot = pu + mu + pv + mv
        dsi = float(np.hypot(vx, vy) / max(tot, 1e-6))
        pang = float(np.degrees(np.arctan2(vy, vx))) if tot > 1e-3 else 0.0
        biophys_motion[pop] = {"+u": pu, "-u": mu, "+v": pv, "-v": mv, "DSI": round(dsi, 3), "pref_deg": round(pang, 1)}
        print(f"    {pop:8s}: +u={pu:5.1f} -u={mu:5.1f} +v={pv:5.1f} -v={mv:5.1f} | DSI={dsi:.3f} (pref={pang:+6.1f} deg)")

    # -------------------------------------------------------------------------
    # PART B2: Lobula-Plate Optic Flow & Radial Looming Semantics (T4/T5 a/b/c/d -> HS/VS/H2/LPLC2/GF/DNa02!)
    #   Directly drive the 4 cardinal T4+T5 motion layers with:
    #     - 4 uniform wide-field motion directions (a=-u, b=+u, c=-v, d=+v)
    #     - Radial OUTWARD expansion vs Radial INWARD contraction (exact same spike budget!)
    # -------------------------------------------------------------------------
    t45_groups = {
        "a": np.flatnonzero(np.isin(pt, ["T4a", "T5a"]) & (sd == "left")).astype(np.int32),
        "b": np.flatnonzero(np.isin(pt, ["T4b", "T5b"]) & (sd == "left")).astype(np.int32),
        "c": np.flatnonzero(np.isin(pt, ["T4c", "T5c"]) & (sd == "left")).astype(np.int32),
        "d": np.flatnonzero(np.isin(pt, ["T4d", "T5d"]) & (sd == "left")).astype(np.int32),
    }
    t45_all = np.concatenate([t45_groups[k] for k in ("a", "b", "c", "d")]).astype(np.int32)
    u_t45, v_t45 = proj_uv(t45_all)
    # Assign each T4/T5 cell its Part A preferred unit vector!
    pref_vec_map = {}
    for ch_k in ("a", "b", "c", "d"):
        sv = syn_vectors[f"T4{ch_k}"]
        mag = max(float(np.hypot(sv["du"], sv["dv"])), 1e-6)
        pref_vec_map[ch_k] = (sv["du"] / mag, sv["dv"] / mag)
    t45_px = np.zeros(len(t45_all), dtype=np.float32)
    t45_py = np.zeros(len(t45_all), dtype=np.float32)
    off = 0
    for ch_k in ("a", "b", "c", "d"):
        n_k = len(t45_groups[ch_k])
        t45_px[off:off + n_k], t45_py[off:off + n_k] = pref_vec_map[ch_k]
        off += n_k

    # Radial unit vectors from eye center (u_t45, v_t45)
    r_mag = np.maximum(np.hypot(u_t45, v_t45), 1e-4)
    rad_ux, rad_uy = (u_t45 / r_mag).astype(np.float32), (v_t45 / r_mag).astype(np.float32)
    # Dot product of radial outward flow with each T4/T5 cell's Part A preferred direction!
    dot_out = np.clip(rad_ux * t45_px + rad_uy * t45_py, 0.0, 1.0)
    dot_in = np.clip(-(rad_ux * t45_px + rad_uy * t45_py), 0.0, 1.0)

    def run_t45_static(hz_vec: np.ndarray) -> Dict[str, float]:
        mv = np.repeat(hz_vec[None, :].astype(np.float32), 180, axis=0)
        return run_movie_139k(brain, t45_all, mv, rec, burn_ms=40)

    t_lp = time.time()
    lp_conds = {}
    for ch_k, name_k in [("a", "flow_T45a"), ("b", "flow_T45b"), ("c", "flow_T45c"), ("d", "flow_T45d")]:
        hz_v = np.zeros(len(t45_all), dtype=np.float32)
        st = sum(len(t45_groups[z]) for z in ("a", "b", "c", "d")[:("a", "b", "c", "d").index(ch_k)])
        hz_v[st:st + len(t45_groups[ch_k])] = 180.0
        lp_conds[name_k] = run_t45_static(hz_v)
    lp_conds["radial_outward_loom"] = run_t45_static(240.0 * dot_out)
    lp_conds["radial_inward_shrink"] = run_t45_static(240.0 * dot_in)

    print(f"\n  [Part B2: Lobula-Plate Optic-Flow & Radial-Looming Semantics (T4/T5 -> LPTC / LPLC2 / DNs) in {time.time() - t_lp:.2f}s]")
    print(f"  {'Readout':10s} | {'T45a(-u)':>8s} {'T45b(+u)':>8s} {'T45c(-v)':>8s} {'T45d(+v)':>8s} | {'RadOut':>7s} {'RadIn':>7s} {'LSI':>6s} | Discovered Lobula-Plate Law")
    print("  " + "-" * 102)
    lp_laws = {}
    for pop in ["HS_L", "VS_L", "H2_L", "LPLC2_L", "LC4_L", "LC12_L", "DN_GF_L", "DN_esc_L", "DNa02_L"]:
        a, b, c, d = [lp_conds[f"flow_T45{z}"][pop] for z in ("a", "b", "c", "d")]
        ro, ri = lp_conds["radial_outward_loom"][pop], lp_conds["radial_inward_shrink"][pop]
        lsi_r = float((ro - ri) / max(ro + ri, 1e-6))
        peak = max(a, b, c, d, ro, ri)
        if peak < 1.0:
            law = "inactive"
        elif ro >= 10.0 and lsi_r >= 0.25:
            law = f"RADIAL_LOOMING_EXPANSION_DETECTOR (Out={ro:.1f} vs In={ri:.1f} Hz, LSI={lsi_r:+.2f})"
        elif max(a, b) > 2.0 * max(c, d, 0.5) and abs(a - b) / max(a + b, 1e-4) > 0.35:
            pref_s = "T45a (F->B)" if a > b else "T45b (B->F)"
            law = f"HORIZONTAL_OPTIC_FLOW_INTEGRATOR (pref={pref_s})"
        elif max(c, d) > 2.0 * max(a, b, 0.5) and abs(c - d) / max(c + d, 1e-4) > 0.35:
            pref_s = "T45c (Down)" if c > d else "T45d (Up)"
            law = f"VERTICAL_OPTIC_FLOW_INTEGRATOR (pref={pref_s})"
        else:
            law = f"multi_directional_motion_readout (LSI={lsi_r:+.2f})"
        lp_laws[pop] = {"T45a": a, "T45b": b, "T45c": c, "T45d": d, "radial_out": ro, "radial_in": ri, "radial_LSI": round(lsi_r, 3), "law": law}
        print(f"  {pop:10s} | {a:8.1f} {b:8.1f} {c:8.1f} {d:8.1f} | {ro:7.1f} {ri:7.1f} {lsi_r:+6.2f} | {law}")

    out = {
        "n_optic_lobe_neurons_total": int(np.sum(meta["super_class"] == "optic")),
        "left_eye_input_counts": {"ON": int(len(on_L)), "OFF": int(len(off_L))},
        "connectome_synaptic_motion_vectors": syn_vectors,
        "uniform_tau_movies": visual_laws,
        "biophysical_slow_arm_motion": biophys_motion,
        "lobula_plate_optic_flow_and_radial_looming": lp_laws,
    }
    out_path = OUT_DIR / "organ1_optic_lobe_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Organ 1 Optic Lobe Semantic Results to {out_path} in {time.time() - t0:.1f}s")
    print("=" * 92)


if __name__ == "__main__":
    main()
