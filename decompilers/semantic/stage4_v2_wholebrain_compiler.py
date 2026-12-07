#!/usr/bin/env python3
"""RUNG 4 — STAGE 4 v2: Full-Brain 25-Module (50-Bilateral-Channel) Functional Compiler.

Upgrades Rung 3's 20-module sensory->command compiler in TWO decisive ways:
  1. Integrates the 5 major VNC Ascending proprioceptive/efference pathways discovered in Organ 5
     (`AN_GNG`, `AN_AVLP`, `AN_multi`, `AN_IPS`, `AN_VES`) alongside ALL 20 sensory/visual modules
     -> 25 modules / 50 bilateral L/R channels covering BOTH head sensors AND VNC body feedback!
  2. Upgrades the auto-compiled dynamical equation to include BOTH subtractive inhibition (`W_SUB`)
     AND multiplicative shunting veto (`V_VETO`) + biophysical saturation (`SAT_HZ`), calibrated
     STRICTLY on static step responses (single + 2-3-way combinations) of the 139,255-neuron ODE.
  3. Verifies ZERO-SHOT on 10 UNSEEN 500-ms dynamic multi-modal whole-brain tests (including
     simultaneous head-sensory + VNC-ascending conflicts across all 50 bilateral channels!).

Outputs:
  - `semantic/compiled_wholebrain_25mod.py`
  - `semantic/compiled_wholebrain_25mod_verification.json`
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from decompilers.functional.common import ShiuNetwork, PHYSIOLOGY_FAMILY
from decompilers.functional.common import load_full_ode, PORT_NAMES
from decompilers.functional.stage1_wholebrain_atlas import (
    enumerate_all_brain_input_ports,
    enumerate_all_command_outputs,
)
from decompilers.functional.stage4_auto_compiler import rollout_139k_40ch

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "semantic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FUNC_DIR = REPO_ROOT / "results" / "functional"


def build_25mod_io(atlas: dict, meta: dict):
    """Build exact L/R input & target index maps for ALL 20 sensory modules + 5 VNC Ascending modules."""
    ports = enumerate_all_brain_input_ports(meta)
    _, _, cmd_groups = enumerate_all_command_outputs(meta)
    sc, pt, sd = meta["super_class"], meta["primary_type"], meta["side"]

    mod_ids: List[str] = []
    in_L, in_R, tgt_L, tgt_R = [], [], [], []

    # 1. All 20 Rung-3 sensory/visual modules
    for m in atlas["modules"]:
        mod_ids.append(m["module_id"])
        l_arrs = [ports[p]["idx_L"] for p in m["ports"] if len(ports[p]["idx_L"]) > 0]
        r_arrs = [ports[p]["idx_R"] for p in m["ports"] if len(ports[p]["idx_R"]) > 0]
        all_a = np.unique(np.concatenate([ports[p]["idx"] for p in m["ports"]])).astype(np.int32)
        in_L.append(np.unique(np.concatenate(l_arrs)).astype(np.int32) if l_arrs else all_a)
        in_R.append(np.unique(np.concatenate(r_arrs)).astype(np.int32) if r_arrs else all_a)

        tl = [cmd_groups[bt + "_L"] for bt in m["primary_command_types"] if bt + "_L" in cmd_groups]
        tr = [cmd_groups[bt + "_R"] for bt in m["primary_command_types"] if bt + "_R" in cmd_groups]
        tc = [cmd_groups[bt + "_C"] for bt in m["primary_command_types"] if bt + "_C" in cmd_groups]
        tu = np.unique(np.concatenate(tl + tr + tc)).astype(np.int32)
        tgt_L.append(np.unique(np.concatenate(tl)).astype(np.int32) if tl else tu)
        tgt_R.append(np.unique(np.concatenate(tr)).astype(np.int32) if tr else tu)

    # 2. Top 5 VNC Ascending proprioceptive/efference channels discovered in Organ 5!
    asc_specs = [
        ("M21_vasc_AN_GNG_to_DNg74",   "AN_GNG_",   ["DNg74_b", "DNge036", "DNge096"]),
        ("M22_vasc_AN_AVLP_to_DNge053","AN_AVLP_",  ["DNge053", "DNp13"]),
        ("M23_vasc_AN_multi_to_DNge049","AN_multi_",["DNge049", "DNg102"]),
        ("M24_vasc_AN_IPS_to_DNa02",   "AN_IPS_",   ["DNa02", "DNge141"]),
        ("M25_vasc_AN_VES_to_DNg13",   "AN_VES_",   ["DNg13", "DNbe007"]),
    ]
    asc_mask = (sc == "ascending")
    for mid, pref, base_cmds in asc_specs:
        mod_ids.append(mid)
        idx = np.flatnonzero(asc_mask & np.array([str(x).startswith(pref) for x in pt])).astype(np.int32)
        il = idx[sd[idx] == "left"]
        ir = idx[sd[idx] == "right"]
        in_L.append(il if len(il) > 0 else idx)
        in_R.append(ir if len(ir) > 0 else idx)
        tl = [cmd_groups[bt + "_L"] for bt in base_cmds if bt + "_L" in cmd_groups]
        tr = [cmd_groups[bt + "_R"] for bt in base_cmds if bt + "_R" in cmd_groups]
        tu = np.unique(np.concatenate(tl + tr)).astype(np.int32)
        tgt_L.append(np.unique(np.concatenate(tl)).astype(np.int32) if tl else tu)
        tgt_R.append(np.unique(np.concatenate(tr)).astype(np.int32) if tr else tu)

    rec_all = np.ascontiguousarray(np.unique(np.concatenate(tgt_L + tgt_R)), dtype=np.int32)
    rmap = {int(g): i for i, g in enumerate(rec_all)}
    pos_L = [np.array([rmap[int(g)] for g in arr], dtype=np.int32) for arr in tgt_L]
    pos_R = [np.array([rmap[int(g)] for g in arr], dtype=np.int32) for arr in tgt_R]
    return mod_ids, in_L, in_R, rec_all, pos_L, pos_R


def emit_25mod_python(out_py: Path, mod_ids: List[str], W_exc: np.ndarray, W_sub: np.ndarray, V_veto: np.ndarray, k_half: np.ndarray, n_hill: np.ndarray, tau_ms: np.ndarray, sat_hz: np.ndarray) -> None:
    K = len(mod_ids)
    code = f'''#!/usr/bin/env python3
"""AUTO-COMPILED 25-MODULE (50-BILATERAL-CHANNEL) WHOLE-BRAIN FUNCTIONAL FLY BRAIN (v2).

Covers ALL 20 auto-discovered head sensory/visual modules (M01..M20) PLUS ALL 5 major VNC
Ascending proprioceptive/efference channels (M21..M25) with subtractive + shunting arbitration!
"""
from __future__ import annotations
from typing import List
import numpy as np

MODULE_IDS: List[str] = {json.dumps(mod_ids, indent=4)}
K_MODULES: int = {K}

W_EXC  = np.array({np.round(W_exc, 4).tolist()}, dtype=np.float32)
W_SUB  = np.array({np.round(W_sub, 4).tolist()}, dtype=np.float32)
V_VETO = np.array({np.round(V_veto, 4).tolist()}, dtype=np.float32)
K_HALF = np.array({np.round(k_half, 3).tolist()}, dtype=np.float32)
N_HILL = np.array({np.round(n_hill, 3).tolist()}, dtype=np.float32)
TAU_MS = np.array({np.round(tau_ms, 2).tolist()}, dtype=np.float32)
SAT_HZ = np.array({np.round(sat_hz, 2).tolist()}, dtype=np.float32)


class CompiledWholeBrain25Mod:
    def __init__(self):
        self.K = K_MODULES
        self.reset()

    def reset(self) -> None:
        self.s = np.zeros(2 * self.K, dtype=np.float32)
        self.r = np.zeros(2 * self.K, dtype=np.float32)

    def step(self, inp_50: np.ndarray, dt_ms: float = 10.0) -> np.ndarray:
        x = np.maximum(0.0, np.asarray(inp_50, dtype=np.float32))
        a_in = 1.0 - np.exp(-dt_ms / 8.0)
        self.s = self.s + a_in * (x - self.s)

        sn = np.power(np.maximum(self.s, 0.0), N_HILL)
        kn = np.power(np.maximum(K_HALF, 1.0), N_HILL)
        d = sn / (kn + sn + 1e-9)

        # Subtractive inhibition + multiplicative shunting veto + biophysical tanh ceiling
        net_drive = np.maximum(0.0, (W_EXC @ d) - (W_SUB @ d))
        veto_gate = np.exp(-np.maximum(0.0, V_VETO @ d))
        raw = net_drive * veto_gate
        tgt = np.where(raw > 1e-6, SAT_HZ * np.tanh(raw / np.maximum(SAT_HZ, 10.0)), 0.0)

        a_out = 1.0 - np.exp(-dt_ms / np.maximum(TAU_MS, 2.0))
        self.r = self.r + a_out * (tgt - self.r)
        return self.r.copy()

    def rollout(self, stim_50: np.ndarray, dt_ms: float = 10.0) -> np.ndarray:
        self.reset()
        out = np.zeros_like(stim_50, dtype=np.float32)
        for t in range(stim_50.shape[0]):
            out[t] = self.step(stim_50[t], dt_ms=dt_ms)
        return out
'''
    out_py.write_text(code)


def main():
    t0 = time.time()
    print("=" * 92)
    print("  RUNG 4 — STAGE 4 v2: 25-Module (50-Channel) Sensory + VNC Ascending Whole-Brain Compiler")
    print("=" * 92, flush=True)

    atlas = json.loads((FUNC_DIR / "wholebrain_atlas.json").read_text())
    motifs = json.loads((FUNC_DIR / "wholebrain_backbones_motifs.json").read_text())
    brain = load_full_ode(backend="cpp")
    _, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])

    mod_ids, in_L, in_R, rec_all, pos_L, pos_R = build_25mod_io(atlas, meta)
    K = len(mod_ids)
    D = 2 * K  # 50 bilateral channels!

    # 1. Exact 50x50 single-channel dose-response at 100, 200, 300 Hz (~4 s)
    t_c = time.time()
    R_100 = np.zeros((D, D), dtype=np.float32)
    R_200 = np.zeros((D, D), dtype=np.float32)
    R_300 = np.zeros((D, D), dtype=np.float32)
    for ch in range(D):
        for hz_val, mat in [(100.0, R_100), (200.0, R_200), (300.0, R_300)]:
            stim = np.zeros((15, D), dtype=np.float32)
            stim[2:, ch] = hz_val
            y = rollout_139k_40ch(brain, in_L, in_R, rec_all, pos_L, pos_R, stim, dt_bin_ms=10)
            mat[:, ch] = y[-4:].mean(axis=0)
    print(f"  Measured exact 50x50 bilateral dose-response tensors (100/200/300 Hz) in {time.time() - t_c:.2f}s", flush=True)

    k_half = np.full(D, 75.0, dtype=np.float32)
    n_hill = np.full(D, 1.5, dtype=np.float32)
    tau_ms = np.full(D, 12.0, dtype=np.float32)
    sat_hz = np.zeros(D, dtype=np.float32)

    for m, mt in enumerate(motifs["modules"]):
        tv = max(4.0, float(mt["dynamics"]["tau_ms"]) + 4.0)
        tau_ms[m] = tau_ms[K + m] = tv

    d_at_200 = np.zeros(D, dtype=np.float32)
    for ch in range(D):
        p1, p2, p3 = float(np.linalg.norm(R_100[:, ch])), float(np.linalg.norm(R_200[:, ch])), float(np.linalg.norm(R_300[:, ch]))
        if p3 > 1.0 and p2 > 1.0:
            r12 = np.clip(p1 / max(p2, 1e-5), 0.05, 0.98)
            r23 = np.clip(p2 / max(p3, 1e-5), 0.40, 0.995)
            best_e, best_kn = 1e9, (75.0, 1.5)
            for nv in (1.0, 1.3, 1.7, 2.2, 2.8):
                for kv in (25.0, 45.0, 65.0, 90.0, 120.0, 160.0):
                    h1, h2, h3 = (100.0**nv)/(kv**nv+100.0**nv), (200.0**nv)/(kv**nv+200.0**nv), (300.0**nv)/(kv**nv+300.0**nv)
                    e = (h1 / h2 - r12) ** 2 + (h2 / h3 - r23) ** 2
                    if e < best_e:
                        best_e, best_kn = e, (kv, nv)
            k_half[ch], n_hill[ch] = best_kn
        d_at_200[ch] = (200.0 ** n_hill[ch]) / (k_half[ch] ** n_hill[ch] + 200.0 ** n_hill[ch])

    for i in range(D):
        sat_hz[i] = max(max(float(R_300[i, :].max()), float(R_200[i, :].max()), 20.0) * 1.12, 35.0)

    W_exc = np.zeros((D, D), dtype=np.float32)
    for ch in range(D):
        ratio = np.clip(R_200[:, ch] / np.maximum(sat_hz, 10.0), 0.0, 0.94)
        W_exc[:, ch] = (sat_hz * np.arctanh(ratio)) / max(float(d_at_200[ch]), 0.1)

    # 2. Sample 300 static 2-to-4-way whole-brain combinations (head sensory + VNC ascending!) to fit W_SUB + V_VETO + SAT_HZ!
    t_pw = time.time()
    rng_cal = np.random.default_rng(999)
    pw_d, pw_y = [], []
    for ch in range(D):
        for hz_v, R_m in [(100.0, R_100), (200.0, R_200), (300.0, R_300)]:
            dv = np.zeros(D, dtype=np.float32)
            dv[ch] = (hz_v ** n_hill[ch]) / (k_half[ch] ** n_hill[ch] + hz_v ** n_hill[ch])
            pw_d.append(dv); pw_y.append(R_m[:, ch])

    for k_pw in range(300):
        n_co = 2 if k_pw < 180 else (3 if k_pw < 260 else 4)
        cols = rng_cal.choice(D, size=n_co, replace=False)
        stim = np.zeros((15, D), dtype=np.float32)
        dv = np.zeros(D, dtype=np.float32)
        for c in cols:
            stim[2:, c] = 200.0
            dv[c] = d_at_200[c]
        y_pw = rollout_139k_40ch(brain, in_L, in_R, rec_all, pos_L, pos_R, stim, dt_bin_ms=10)[-4:].mean(axis=0)
        pw_d.append(dv); pw_y.append(y_pw)

    D_mat = np.stack(pw_d, axis=0)   # [450, 50]
    Y_mat = np.stack(pw_y, axis=0)   # [450, 50]
    W_sub = np.zeros((D, D), dtype=np.float32)
    V_veto = np.zeros((D, D), dtype=np.float32)

    for i in range(D):
        exc_i = D_mat @ W_exc[i]
        y_i = Y_mat[:, i]
        if float(y_i.max()) < 5.0:
            continue
        sat_i0 = float(sat_hz[i])
        act_r = (exc_i > 3.0) | (y_i > 3.0)
        if int(act_r.sum()) < 5:
            continue
        D_s, e_s, y_s = D_mat[act_r], exc_i[act_r], y_i[act_r]
        pred0 = sat_i0 * np.tanh(e_s / sat_i0)
        res_neg = np.maximum(0.0, pred0 - y_s)
        c_sc = D_s.T @ res_neg
        c_sc[i] = 0.0
        top_c = [int(c) for c in np.argsort(-c_sc)[:16] if c_sc[c] > 0.5]
        nc = len(top_c)
        if nc == 0:
            continue
        D_tc = D_s[:, top_c]
        # Jointly optimize [sat_i, W_sub[top_c] (subtractive), V_veto[top_c] (shunting)]!
        x0 = np.concatenate([[sat_i0], np.zeros(nc), np.full(nc, 0.2)])
        bnds = [(max(float(y_i.max()) * 0.70, 15.0), sat_i0 * 2.0)] + [(0.0, sat_i0 * 2.5)] * nc + [(0.0, 5.0)] * nc

        def loss_i(xv):
            sc_v = float(xv[0])
            ws = xv[1:1 + nc]
            vv = xv[1 + nc:]
            net_d = np.maximum(0.0, e_s - (D_tc @ ws))
            raw_v = net_d * np.exp(-(D_tc @ vv))
            pr_v = sc_v * np.tanh(raw_v / sc_v)
            return float(np.mean((pr_v - y_s) ** 2)) + 0.02 * float(np.sum(vv ** 2)) + 1e-4 * float(np.sum(ws ** 2))

        res_i = minimize(loss_i, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 65})
        sat_hz[i] = float(res_i.x[0])
        for idx_c, c in enumerate(top_c):
            W_sub[i, c] = float(res_i.x[1 + idx_c])
            V_veto[i, c] = float(res_i.x[1 + nc + idx_c])
    print(f"  Calibrated 50x50 subtractive + shunting inhibition on 300 static 2-4-way combos in {time.time() - t_pw:.2f}s", flush=True)

    # 3. Emit standalone compiled 25-module Python brain!
    out_py = CODE_DIR / "compiled_wholebrain_25mod.py"
    emit_25mod_python(out_py, mod_ids, W_exc, W_sub, V_veto, k_half, n_hill, tau_ms, sat_hz)

    spec = importlib.util.spec_from_file_location("compiled_wholebrain_25mod", out_py)
    mpy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mpy)
    cfb = mpy.CompiledWholeBrain25Mod()

    # 4. ZERO-SHOT Verification on 10 UNSEEN 500-ms Dynamic Multi-Modal Tests (Head Sensors + VNC Ascending!)
    rng = np.random.default_rng(4242)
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
        n_act = int(rng.integers(4, 7))
        cols = rng.choice(D, size=n_act, replace=False)
        arr = np.zeros((T, D), dtype=np.float32)
        for c in cols:
            ts = float(rng.uniform(0.05, 0.45)); te = float(rng.uniform(ts + 0.22, 0.94)); amp = float(rng.uniform(110.0, 260.0)); sh = int(rng.integers(0, 3))
            mask = (t >= ts) & (t < te); u = np.clip((t - ts) / max(te - ts, 1e-4), 0.0, 1.0)
            arr[:, c] = np.where(mask, amp if sh == 0 else (amp * u if sh == 1 else amp * np.sin(np.pi * u)), 0.0)
        tests[f"unseen_random_50ch_chaos_{r_i + 1}"] = arr

    t_f0 = time.time()
    gt_m = {k: rollout_139k_40ch(brain, in_L, in_R, rec_all, pos_L, pos_R, st, dt_bin_ms=10) for k, st in tests.items()}
    t_full = time.time() - t_f0
    t_c0 = time.time()
    pr_m = {k: cfb.rollout(st, dt_ms=10.0) for k, st in tests.items()}
    t_comp = time.time() - t_c0
    speedup = t_full / max(t_comp, 1e-6)

    print(f"\n  ZERO-SHOT Verification (ALL 25 Modules = 50 Bilateral Channels x 10 Unseen 500-ms Tests):")
    print(f"    Wall time : 139,255-n C++ ODE = {t_full*1000:.1f} ms | Auto-Compiled 25-Mod Brain = {t_comp*1000:.2f} ms ({speedup:.0f}x faster!)\n")
    per_t = {}
    Gs, Ps = [], []
    for k in tests:
        g, p = gt_m[k][2:], pr_m[k][2:]
        Gs.append(g); Ps.append(p)
        r = float(np.corrcoef(g.ravel(), p.ravel())[0, 1])
        rel = float(np.linalg.norm(g - p) / max(np.linalg.norm(g), 1e-9))
        per_t[k] = {"r": round(r, 4), "rel_l2": round(rel, 4)}
        print(f"    {k:38s} | 50-ch r = {r:.4f} | rel L2 = {rel*100:5.1f}%")

    Ga, Pa = np.concatenate(Gs, axis=0), np.concatenate(Ps, axis=0)
    r_g = float(np.corrcoef(Ga.ravel(), Pa.ravel())[0, 1])
    rel_g = float(np.linalg.norm(Ga - Pa) / max(np.linalg.norm(Ga), 1e-9))
    mod_rs = []
    for m in range(K):
        gm = np.concatenate([Ga[:, m], Ga[:, K + m]])
        pm = np.concatenate([Pa[:, m], Pa[:, K + m]])
        if gm.std() > 0.5 and pm.std() > 0.5:
            mod_rs.append(float(np.corrcoef(gm, pm)[0, 1]))
    print(f"\n  OVERALL ZERO-SHOT 25-MODULE WHOLE BRAIN (50 bilateral channels x 10 unseen tests):")
    print(f"    Global 50-ch r = {r_g:.4f} | Global rel L2 = {rel_g*100:.1f}% | Mean per-module r = {float(np.mean(mod_rs)):.4f} | Speedup = {speedup:.0f}x")
    print("=" * 92)

    ver = {
        "n_modules": K, "n_bilateral_channels": D, "speedup": round(speedup, 1),
        "zero_shot_global": {"r": round(r_g, 4), "rel_l2": round(rel_g, 4), "mean_per_module_r": round(float(np.mean(mod_rs)), 4)},
        "zero_shot_per_test": per_t,
    }
    (OUT_DIR / "compiled_wholebrain_25mod_verification.json").write_text(json.dumps(ver, indent=2))


if __name__ == "__main__":
    main()
