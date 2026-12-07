#!/usr/bin/env python3
"""LEVER 2: 2-Stage Anatomical Whole-Brain Compiler (`50 Sensory/VNC -> 24 Named Central Hubs -> 50 Bilateral DNs`).

Fixes the exact 1-stage bottleneck of `stage4_v2_wholebrain_compiler.py` (`r = 0.8384`, `L2 = 52.4%`):
  - Explicitly extracts the top 24 highest-impact central-brain convergence hubs discovered in Organ 5
    (`PP:CB`, `PP:AVLP`, `HL:LB0_anterior`, `PP:PVLP`, `PP:AOTU`, `PP:PS`, `PP:WED`, `PP:VES`,
     `HL:AOTUv1_ventral`, `HL:VLPl2_medial`, `PP:CRE`, `HL:VLPl1_or_VLPl5`, etc.) as an EXPLICIT,
    biologically grounded hidden layer whose firing rates are matched directly to the 139,255-neuron ODE!
  - Stage 1 (Sensory/VNC -> Named Central Hubs): predicts the live firing rates of all 24 central hubs.
  - Stage 2 ([Direct Sensory/VNC + 24 Named Central Hubs] -> 50 Bilateral DNs): combines monosynaptic
    direct drive with polysynaptic central-hub excitation, subtractive inhibition, and shunting veto!
  - Calibrated STRICTLY on static steps (single + 300 2-4-way combos), then tested ZERO-SHOT on the
    EXACT SAME 10 unseen 500-ms 50-channel dynamic whole-brain stress tests as Stage 4 v2!

Outputs:
  - `semantic/compiled_wholebrain_2stage.py`
  - `semantic/lever2_2stage_results.json`
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from decompilers.functional.common import ShiuNetwork, PHYSIOLOGY_FAMILY
from decompilers.functional.common import load_full_ode, PORT_NAMES
from decompilers.semantic.stage4_v2_wholebrain_compiler import build_25mod_io

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "semantic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FUNC_DIR = REPO_ROOT / "results" / "functional"


def build_24_named_central_hubs(org5: dict, meta: dict) -> Tuple[List[str], List[np.ndarray]]:
    """Select the top 24 highest-impact central-brain convergence hubs automatically from Organ 5."""
    sc, cc, pt, hl = (meta[k] for k in ("super_class", "class", "primary_type", "hemilineage"))
    cen_mask = (sc == "central") & (~np.isin(cc, ["CX", "Kenyon_Cell", "MBON", "DAN", "ALPN", "ALLN", "TuBu", "LHLN"]))
    unit_map = defaultdict(list)
    for u in np.flatnonzero(cen_mask):
        h = str(hl[u])
        if h and h != "putative_primary":
            key = f"HL:{h}"
        else:
            p = str(pt[u])
            pref = "".join(ch for ch in p[:5] if ch.isalpha())[:4] if p else "misc"
            key = f"PP:{pref or 'misc'}"
        unit_map[key].append(int(u))

    units = org5["central_brain_tomography"]["units"]
    ranked = sorted(units, key=lambda r: -(abs(r["ko_max_dn_drop_hz"]) + abs(r["ko_max_dn_surge_hz"]) + 0.5 * r["stim_top_organ_hz"]))
    top24 = [r["unit_id"] for r in ranked[:24] if r["unit_id"] in unit_map]
    hub_arrs = [np.array(unit_map[k], dtype=np.int32) for k in top24]
    return top24, hub_arrs


def rollout_139k_with_hubs(
    brain: object,
    in_L: List[np.ndarray],
    in_R: List[np.ndarray],
    rec_all: np.ndarray,
    pos_L: List[np.ndarray],
    pos_R: List[np.ndarray],
    pos_H: List[np.ndarray],
    stim_50: np.ndarray,
    dt_bin_ms: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Roll out 139,255-neuron ODE returning BOTH [T, 50] commands AND [T, 24] central hub rates (Hz)."""
    T_bins = stim_50.shape[0]
    K = len(in_L)
    H = len(pos_H)
    v5 = brain.v5
    v5.mod_gain[:] = 1.0
    v5.sync_mod_gain()
    v5.reset()

    zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)
    rbuf = np.zeros(len(rec_all), dtype=np.float32)
    out_cmd = np.zeros((T_bins, 2 * K), dtype=np.float32)
    out_hub = np.zeros((T_bins, H), dtype=np.float32)

    for tb in range(T_bins):
        idx_l, hz_l = [], []
        for m in range(K):
            vl, vr = float(stim_50[tb, m]), float(stim_50[tb, K + m])
            if vl > 1e-3:
                idx_l.append(in_L[m]); hz_l.append(np.full(len(in_L[m]), vl, dtype=np.float32))
            if vr > 1e-3:
                idx_l.append(in_R[m]); hz_l.append(np.full(len(in_R[m]), vr, dtype=np.float32))
        if idx_l:
            all_i, all_h = np.concatenate(idx_l), np.concatenate(hz_l)
            u_idx, inv = np.unique(all_i, return_inverse=True)
            u_hz = np.zeros(len(u_idx), dtype=np.float32)
            np.maximum.at(u_hz, inv, all_h)
            ext_idx, ext_hz = np.ascontiguousarray(u_idx, dtype=np.int32), np.ascontiguousarray(u_hz, dtype=np.float32)
        else:
            ext_idx, ext_hz = None, None

        rsum = np.zeros(len(rec_all), dtype=np.float64)
        for _ in range(dt_bin_ms):
            v5.step_raw(zero_s, ext_idx=ext_idx, ext_hz=ext_hz)
            v5._lib.fp_get_rates(v5._h, len(rec_all), rec_all.ctypes.data_as(v5._pi32), rbuf.ctypes.data_as(v5._pf32))
            rsum += rbuf
        hz_vec = (rsum / float(dt_bin_ms)) * 1000.0
        for m in range(K):
            out_cmd[tb, m] = float(hz_vec[pos_L[m]].mean())
            out_cmd[tb, K + m] = float(hz_vec[pos_R[m]].mean())
        for h_i in range(H):
            out_hub[tb, h_i] = float(hz_vec[pos_H[h_i]].mean())
    return out_cmd, out_hub


def main():
    t0 = time.time()
    print("=" * 92)
    print("  LEVER 2: 2-Stage Anatomical Whole-Brain Compiler (50 Inputs -> 24 Central Hubs -> 50 DNs)")
    print("=" * 92, flush=True)

    atlas = json.loads((FUNC_DIR / "wholebrain_atlas.json").read_text())
    motifs = json.loads((FUNC_DIR / "wholebrain_backbones_motifs.json").read_text())
    org5 = json.loads((OUT_DIR / "organ5_dark_matter_results.json").read_text())
    v1_ver = json.loads((OUT_DIR / "compiled_wholebrain_25mod_verification.json").read_text())

    brain = load_full_ode(backend="cpp")
    _, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])

    mod_ids, in_L, in_R, rec_cmd, pos_L_c, pos_R_c = build_25mod_io(atlas, meta)
    hub_names, hub_arrs = build_24_named_central_hubs(org5, meta)
    K, D, H = len(mod_ids), 2 * len(mod_ids), len(hub_names)

    # Combined recording indices for BOTH 50 commands AND 24 named central hubs
    rec_all = np.ascontiguousarray(np.unique(np.concatenate([rec_cmd] + hub_arrs)), dtype=np.int32)
    rmap = {int(g): i for i, g in enumerate(rec_all)}
    # Remap pos_L, pos_R, pos_H into rec_all
    orig_tgt_L = [rec_cmd[p] for p in pos_L_c]
    orig_tgt_R = [rec_cmd[p] for p in pos_R_c]
    pos_L = [np.array([rmap[int(g)] for g in arr], dtype=np.int32) for arr in orig_tgt_L]
    pos_R = [np.array([rmap[int(g)] for g in arr], dtype=np.int32) for arr in orig_tgt_R]
    pos_H = [np.array([rmap[int(g)] for g in arr], dtype=np.int32) for arr in hub_arrs]

    print(f"  Architecture: {D} bilateral inputs -> {H} named FlyWire central hubs -> {D} bilateral DNs/MNs")
    print(f"  Central hubs: {', '.join(hub_names[:8])} (+{H-8} more)", flush=True)

    # 1. Generate static calibration dataset: 50 singles (100/200/300 Hz) + 320 random 2-to-4-way static combos (~18s!)
    t_gen = time.time()
    rng = np.random.default_rng(1337)
    X_hz, Y_cmd, Y_hub = [], [], []

    # Singles at 100, 200, 300 Hz
    R100, R200, R300 = np.zeros((D, D), np.float32), np.zeros((D, D), np.float32), np.zeros((D, D), np.float32)
    for ch in range(D):
        for hv, Rm in [(100.0, R100), (200.0, R200), (300.0, R300)]:
            st = np.zeros((15, D), np.float32); st[2:, ch] = hv
            yc, yh = rollout_139k_with_hubs(brain, in_L, in_R, rec_all, pos_L, pos_R, pos_H, st)
            c_ss, h_ss = yc[-4:].mean(0), yh[-4:].mean(0)
            Rm[:, ch] = c_ss
            x_v = np.zeros(D, np.float32); x_v[ch] = hv
            X_hz.append(x_v); Y_cmd.append(c_ss); Y_hub.append(h_ss)

    # 320 static multi-modal combinations (2, 3, 4 simultaneous channels at varied Hz 120-260!)
    for k_i in range(320):
        n_co = 2 if k_i < 160 else (3 if k_i < 250 else 4)
        cols = rng.choice(D, size=n_co, replace=False)
        st = np.zeros((15, D), np.float32)
        x_v = np.zeros(D, np.float32)
        for c in cols:
            hv = float(rng.uniform(120.0, 250.0))
            st[2:, c] = hv; x_v[c] = hv
        yc, yh = rollout_139k_with_hubs(brain, in_L, in_R, rec_all, pos_L, pos_R, pos_H, st)
        X_hz.append(x_v); Y_cmd.append(yc[-4:].mean(0)); Y_hub.append(yh[-4:].mean(0))

    X_hz = np.stack(X_hz, axis=0)    # [470, 50]
    Y_cmd = np.stack(Y_cmd, axis=0)  # [470, 50]
    Y_hub = np.stack(Y_hub, axis=0)  # [470, 24]
    print(f"  Generated {len(X_hz)} static whole-brain + central-hub calibration snapshots in {time.time() - t_gen:.2f}s", flush=True)

    # 2. Fit per-input Hill (K_HALF, N_HILL) -> normalized sensory feature matrix D_in [470, 50]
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

    # 3. STAGE A: Fit 24 Named Central Hubs (50 inputs -> 24 hubs via signed ridge + ReLU + tanh saturation!)
    #    Each hub has exact 0.0 Hz at rest (no bias term -> zero resting hallucination!).
    t_fit = time.time()
    sat_hub = np.maximum(Y_hub.max(axis=0) * 1.15, 15.0).astype(np.float32)
    # Target in pre-tanh space: atanh(clip(Y_hub / sat_hub, 0, 0.96)) * sat_hub
    Z_hub = sat_hub[None, :] * np.arctanh(np.clip(Y_hub / sat_hub[None, :], 0.0, 0.95))
    # Exact ridge regression (zero intercept -> exact 0 at rest!)
    lam_h = 0.08
    W_in_hub = np.linalg.solve(D_in.T @ D_in + lam_h * np.eye(D), D_in.T @ Z_hub).T.astype(np.float32)  # [24, 50]
    H_pred = sat_hub[None, :] * np.tanh(np.maximum(0.0, D_in @ W_in_hub.T) / sat_hub[None, :])
    r_hub_cal = float(np.corrcoef(Y_hub.ravel(), H_pred.ravel())[0, 1])

    # Normalized hub activity in [0, 1] + nonlinear pairwise interaction features -> [470, 50 + 24 = 74]
    H_norm = H_pred / np.maximum(sat_hub[None, :], 1.0)
    F_stage2 = np.hstack([D_in, H_norm]).astype(np.float32)  # [470, 74]: direct sensory/VNC + 24 named central hubs!
    NF = F_stage2.shape[1]

    # 4. STAGE B: Fit 50 Bilateral DNs from [50 Direct Inputs + 24 Named Central Hubs] via Signed Excitation/Inhibition + Shunting Veto!
    sat_cmd = np.maximum(Y_cmd.max(axis=0) * 1.15, 25.0).astype(np.float32)
    Z_cmd = sat_cmd[None, :] * np.arctanh(np.clip(Y_cmd / sat_cmd[None, :], 0.0, 0.95))
    # Fast ridge initialization for signed linear weights W_feat [50, 74] (captures BOTH excitation AND subtractive inhibition from hubs & inputs!)
    lam_c = 0.12
    W_feat = np.linalg.solve(F_stage2.T @ F_stage2 + lam_c * np.eye(NF), F_stage2.T @ Z_cmd).T.astype(np.float32)
    V_shunt = np.zeros((D, NF), dtype=np.float32)

    # Jointly refine [sat_i, W_feat_i (on active features), V_shunt_i (non-negative shunting on top inhibitory features)] per channel!
    for i in range(D):
        y_i = Y_cmd[:, i]
        if float(y_i.max()) < 4.0:
            continue
        sat_i0 = float(sat_cmd[i])
        # Initial prediction from signed W_feat
        lin0 = np.maximum(0.0, F_stage2 @ W_feat[i])
        pr0 = sat_i0 * np.tanh(lin0 / sat_i0)
        # Pick top 12 inhibitory/shunting features (from BOTH inputs & 24 central hubs!) where pr0 over-predicts y_i
        res_over = np.maximum(0.0, pr0 - y_i)
        sh_sc = F_stage2.T @ res_over
        sh_sc[i] = 0.0
        top_sh = [int(c) for c in np.argsort(-sh_sc)[:12] if sh_sc[c] > 0.5]
        # Also refine top 20 linear weights W_feat[i] jointly with sat_i and shunting!
        top_lin = [int(c) for c in np.argsort(-np.abs(W_feat[i]))[:22]]
        F_lin = F_stage2[:, top_lin]
        F_sh = F_stage2[:, top_sh] if top_sh else np.zeros((len(y_i), 0), np.float32)
        base_rem = (F_stage2 @ W_feat[i]) - (F_lin @ W_feat[i, top_lin])
        n_l, n_s = len(top_lin), len(top_sh)

        x0 = np.concatenate([[sat_i0], W_feat[i, top_lin], np.zeros(n_s)])
        bnds = ([(max(float(y_i.max()) * 0.75, 15.0), sat_i0 * 2.5)]
                + [(-sat_i0 * 4.0, sat_i0 * 4.0)] * n_l
                + [(0.0, 5.0)] * n_s)

        def loss_c(xv):
            sc_v = float(xv[0])
            wl = xv[1:1 + n_l]
            vs = xv[1 + n_l:]
            lin = np.maximum(0.0, base_rem + F_lin @ wl)
            gate = np.exp(-(F_sh @ vs)) if n_s else 1.0
            pr = sc_v * np.tanh((lin * gate) / sc_v)
            return float(np.mean((pr - y_i) ** 2)) + 0.02 * float(np.sum(vs ** 2)) + 1e-4 * float(np.sum((wl - W_feat[i, top_lin]) ** 2))

        res_c = minimize(loss_c, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 70})
        sat_cmd[i] = float(res_c.x[0])
        for k_l, c in enumerate(top_lin):
            W_feat[i, c] = float(res_c.x[1 + k_l])
        for k_s, c in enumerate(top_sh):
            V_shunt[i, c] = float(res_c.x[1 + n_l + k_s])

    print(f"  Calibrated 2-stage anatomical model in {time.time() - t_fit:.2f}s (24-hub internal fit r = {r_hub_cal:.4f})", flush=True)

    # 5. Emit standalone 2-stage compiled Python brain!
    out_py = CODE_DIR / "compiled_wholebrain_2stage.py"
    code = f'''#!/usr/bin/env python3
"""LEVER 2 AUTO-COMPILED 2-STAGE ANATOMICAL WHOLE-BRAIN MODEL:
   50 Bilateral Inputs (20 Head Sensory + 5 VNC Ascending)
   -> 24 Named FlyWire-783 Central Convergence Hubs
   -> 50 Bilateral Descending/Motor Commands.
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np

MODULE_IDS: List[str] = {json.dumps(mod_ids, indent=4)}
HUB_NAMES: List[str] = {json.dumps(hub_names, indent=4)}
K_MODULES: int = {K}

K_HALF   = np.array({np.round(k_half, 3).tolist()}, dtype=np.float32)
N_HILL   = np.array({np.round(n_hill, 3).tolist()}, dtype=np.float32)
TAU_MS   = np.array({np.round(tau_ms, 2).tolist()}, dtype=np.float32)
W_IN_HUB = np.array({np.round(W_in_hub, 4).tolist()}, dtype=np.float32)
SAT_HUB  = np.array({np.round(sat_hub, 2).tolist()}, dtype=np.float32)
W_FEAT   = np.array({np.round(W_feat, 4).tolist()}, dtype=np.float32)
V_SHUNT  = np.array({np.round(V_shunt, 4).tolist()}, dtype=np.float32)
SAT_CMD  = np.array({np.round(sat_cmd, 2).tolist()}, dtype=np.float32)


class CompiledWholeBrain2Stage:
    def __init__(self):
        self.K = K_MODULES
        self.reset()

    def reset(self) -> None:
        self.s = np.zeros(2 * self.K, dtype=np.float32)
        self.h = np.zeros(len(HUB_NAMES), dtype=np.float32)
        self.r = np.zeros(2 * self.K, dtype=np.float32)

    def step(self, inp_50: np.ndarray, dt_ms: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
        x = np.maximum(0.0, np.asarray(inp_50, dtype=np.float32))
        self.s += (1.0 - np.exp(-dt_ms / 8.0)) * (x - self.s)
        d = np.power(np.maximum(self.s, 0.0), N_HILL) / (np.power(K_HALF, N_HILL) + np.power(np.maximum(self.s, 0.0), N_HILL) + 1e-9)

        # Stage A: Named Central-Brain Convergence Hubs (24 anatomical units, exact 0 at rest!)
        h_tgt = SAT_HUB * np.tanh(np.maximum(0.0, W_IN_HUB @ d) / np.maximum(SAT_HUB, 1.0))
        self.h += (1.0 - np.exp(-dt_ms / 10.0)) * (h_tgt - self.h)
        h_norm = self.h / np.maximum(SAT_HUB, 1.0)

        # Stage B: Direct Sensory/VNC + 24 Named Central Hubs -> 50 Bilateral Commands
        feat = np.concatenate([d, h_norm])
        lin = np.maximum(0.0, W_FEAT @ feat)
        gate = np.exp(-np.maximum(0.0, V_SHUNT @ feat))
        tgt = SAT_CMD * np.tanh((lin * gate) / np.maximum(SAT_CMD, 10.0))

        self.r += (1.0 - np.exp(-dt_ms / np.maximum(TAU_MS, 2.0))) * (tgt - self.r)
        return self.r.copy(), self.h.copy()

    def rollout(self, stim_50: np.ndarray, dt_ms: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
        self.reset()
        oc = np.zeros_like(stim_50, dtype=np.float32)
        oh = np.zeros((stim_50.shape[0], len(HUB_NAMES)), dtype=np.float32)
        for tb in range(stim_50.shape[0]):
            oc[tb], oh[tb] = self.step(stim_50[tb], dt_ms=dt_ms)
        return oc, oh
'''
    out_py.write_text(code)

    spec = importlib.util.spec_from_file_location("compiled_wholebrain_2stage", out_py)
    mpy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mpy)
    c2 = mpy.CompiledWholeBrain2Stage()

    # 6. ZERO-SHOT on the EXACT SAME 10 unseen 500-ms 50-channel tests as Stage 4 v2!
    rng_t = np.random.default_rng(4242)
    T = 50
    t = np.linspace(0.0, 1.0, T, dtype=np.float32)

    def mk(specs_l):
        arr = np.zeros((T, D), dtype=np.float32)
        for m_i, sd_s, amp, t0_f, t1_f, sh in specs_l:
            col = m_i if sd_s == "L" else (K + m_i)
            mask = (t >= t0_f) & (t < t1_f)
            u = np.clip((t - t0_f) / max(t1_f - t0_f, 1e-4), 0.0, 1.0)
            w = amp if sh == "pulse" else (amp * u if sh == "ramp" else amp * np.sin(np.pi * u))
            arr[:, col] = np.maximum(arr[:, col], np.where(mask, w, 0.0))
        return arr

    tests = {
        "unseen_olf_vs_loom_ambush": mk([(0,"L",180,0.06,0.90,"sin"),(0,"R",140,0.06,0.90,"pulse"),(1,"R",230,0.36,0.68,"pulse"),(10,"R",200,0.42,0.68,"ramp")]),
        "unseen_feed_vs_pursuit_vs_groom": mk([(3,"L",220,0.08,0.86,"ramp"),(3,"R",220,0.08,0.86,"ramp"),(2,"L",190,0.30,0.72,"sin"),(4,"L",210,0.50,0.88,"pulse")]),
        "unseen_vnc_walking_vs_visual_loom": mk([(23,"L",210,0.08,0.90,"pulse"),(23,"R",210,0.08,0.90,"pulse"),(1,"L",230,0.40,0.70,"ramp"),(7,"R",180,0.18,0.60,"sin")]),
        "unseen_vnc_gng_avlp_vs_feeding": mk([(20,"L",195,0.12,0.62,"sin"),(21,"R",215,0.34,0.82,"ramp"),(3,"L",200,0.10,0.88,"pulse"),(3,"R",200,0.10,0.88,"pulse")]),
        "unseen_bilateral_visual_LR_switch": mk([(7,"L",220,0.08,0.48,"pulse"),(7,"R",220,0.48,0.88,"pulse"),(12,"L",180,0.22,0.62,"sin"),(6,"R",195,0.35,0.82,"ramp")]),
        "unseen_deep_visual_cascade": mk([(15,"L",230,0.08,0.52,"pulse"),(17,"R",210,0.28,0.72,"sin"),(18,"L",245,0.46,0.90,"ramp"),(24,"L",185,0.16,0.80,"pulse")]),
    }
    for r_i in range(4):
        n_act = int(rng_t.integers(4, 7))
        cols = rng_t.choice(D, size=n_act, replace=False)
        arr = np.zeros((T, D), dtype=np.float32)
        for c in cols:
            ts = float(rng_t.uniform(0.05, 0.45)); te = float(rng_t.uniform(ts + 0.22, 0.94)); amp = float(rng_t.uniform(110.0, 260.0)); sh = int(rng_t.integers(0, 3))
            mask = (t >= ts) & (t < te); u = np.clip((t - ts) / max(te - ts, 1e-4), 0.0, 1.0)
            arr[:, c] = np.where(mask, amp if sh == 0 else (amp * u if sh == 1 else amp * np.sin(np.pi * u)), 0.0)
        tests[f"unseen_random_50ch_chaos_{r_i + 1}"] = arr

    t_f0 = time.time()
    gt_c, gt_h = {}, {}
    for k, st in tests.items():
        gt_c[k], gt_h[k] = rollout_139k_with_hubs(brain, in_L, in_R, rec_all, pos_L, pos_R, pos_H, st)
    t_full = time.time() - t_f0

    t_c0 = time.time()
    pr_c, pr_h = {}, {}
    for k, st in tests.items():
        pr_c[k], pr_h[k] = c2.rollout(st, dt_ms=10.0)
    t_comp = time.time() - t_c0
    speedup = t_full / max(t_comp, 1e-6)

    print(f"\n  ZERO-SHOT Head-to-Head (1-Stage vs. NEW 2-Stage Anatomical on EXACT SAME 10 Unseen 50-ch Tests):")
    print(f"    Wall time : 139k ODE = {t_full*1000:.1f} ms | 2-Stage Brain = {t_comp*1000:.2f} ms ({speedup:.0f}x faster!)\n")
    per_t = {}
    Gs, Ps, Gh, Ph = [], [], [], []
    for k in tests:
        g, p = gt_c[k][2:], pr_c[k][2:]
        gh, ph = gt_h[k][2:], pr_h[k][2:]
        Gs.append(g); Ps.append(p); Gh.append(gh); Ph.append(ph)
        r = float(np.corrcoef(g.ravel(), p.ravel())[0, 1])
        rel = float(np.linalg.norm(g - p) / max(np.linalg.norm(g), 1e-9))
        rh = float(np.corrcoef(gh.ravel(), ph.ravel())[0, 1])
        v1_r = v1_ver["zero_shot_per_test"][k]["r"]
        v1_l2 = v1_ver["zero_shot_per_test"][k]["rel_l2"]
        per_t[k] = {"r": round(r, 4), "rel_l2": round(rel, 4), "hub_24_r": round(rh, 4), "v1_r": v1_r, "v1_l2": v1_l2}
        print(f"    {k:36s} | 1-Stg: r={v1_r:.3f} L2={v1_l2*100:4.1f}% -> 2-Stg: r={r:.4f} L2={rel*100:4.1f}% (24-hub r={rh:.3f})")

    Ga, Pa = np.concatenate(Gs, axis=0), np.concatenate(Ps, axis=0)
    Gha, Pha = np.concatenate(Gh, axis=0), np.concatenate(Ph, axis=0)
    r_g = float(np.corrcoef(Ga.ravel(), Pa.ravel())[0, 1])
    rel_g = float(np.linalg.norm(Ga - Pa) / max(np.linalg.norm(Ga), 1e-9))
    r_hg = float(np.corrcoef(Gha.ravel(), Pha.ravel())[0, 1])
    rel_hg = float(np.linalg.norm(Gha - Pha) / max(np.linalg.norm(Gha), 1e-9))
    mod_rs = [float(np.corrcoef(np.concatenate([Ga[:, m], Ga[:, K + m]]), np.concatenate([Pa[:, m], Pa[:, K + m]]))[0, 1])
              for m in range(K) if np.concatenate([Ga[:, m], Ga[:, K + m]]).std() > 0.5]

    print(f"\n  OVERALL ZERO-SHOT 2-STAGE ANATOMICAL WHOLE BRAIN:")
    print(f"    50-ch Commands : 1-Stage r={v1_ver['zero_shot_global']['r']:.4f} L2={v1_ver['zero_shot_global']['rel_l2']*100:.1f}%  -->  2-Stage r={r_g:.4f} L2={rel_g*100:.1f}% (mean mod r={float(np.mean(mod_rs)):.4f})!")
    print(f"    24 Central Hubs: ZERO-SHOT internal hub prediction r = {r_hg:.4f}, rel L2 = {rel_hg*100:.1f}%! ({speedup:.0f}x faster)")
    print("=" * 92)

    out = {
        "n_modules": K, "n_channels": D, "n_central_hubs": H, "hub_names": hub_names,
        "speedup": round(speedup, 1),
        "comparison_vs_1stage": {
            "v1_1stage_r": v1_ver["zero_shot_global"]["r"], "v1_1stage_l2": v1_ver["zero_shot_global"]["rel_l2"],
            "v2_2stage_r": round(r_g, 4), "v2_2stage_l2": round(rel_g, 4),
            "v2_mean_module_r": round(float(np.mean(mod_rs)), 4),
            "zero_shot_24_central_hubs_r": round(r_hg, 4), "zero_shot_24_central_hubs_l2": round(rel_hg, 4),
        },
        "per_test": per_t,
    }
    (OUT_DIR / "lever2_2stage_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
