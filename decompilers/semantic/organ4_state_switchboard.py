#!/usr/bin/env python3
"""RUNG 4 — ORGAN 4: Unsupervised Central-Brain Recurrent Attractor & State-Gating Switchboard.

Scans ALL 32,381 central-brain neurons (focusing on the ~22,000 non-CX/non-MB central brain!) to:
  1. Zero-prior discovery of the strongest recurrent self-exciting / broadcast central hubs
     directly from FlyWire-783's signed synaptic matrix `W_central`.
  2. Persistence / attractor-memory probe (100 ms pulse -> 200 ms post-stimulus decay) in the
     139,255-neuron C++ ODE.
  3. Complete State-Dependent Gain Modulation Matrix: measures how activating internal state
     switches (`pC1` female social/aggression state, `mAL`, `NPF` hunger/reward, `endocrine`,
     and the top 4 auto-discovered recurrent central attractors) modulates the gain of ALL 20
     Rung-3 whole-brain functional modules!

Outputs: `semantic/organ4_state_switchboard_results.json`
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from decompilers.functional.common import ShiuNetwork, PHYSIOLOGY_FAMILY
from decompilers.functional.common import load_full_ode, PORT_NAMES
from decompilers.functional.stage1_wholebrain_atlas import (
    enumerate_all_brain_input_ports,
    enumerate_all_command_outputs,
)

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "semantic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FUNC_DIR = REPO_ROOT / "results" / "functional"
NT_LABELS = ("ACh(+)", "GABA(-)", "Glut(-)", "DA", "OCT", "SER", "UNK")


def run_state_probe(
    brain: object,
    ext_idx: np.ndarray,
    ext_hz: np.ndarray,
    rec_idx: np.ndarray,
    dur_ms: int = 160,
    burn_ms: int = 40,
) -> np.ndarray:
    v5 = brain.v5
    v5.mod_gain[:] = 1.0
    v5.sync_mod_gain()
    v5.reset()
    ext_idx = np.ascontiguousarray(ext_idx, dtype=np.int32)
    ext_hz = np.ascontiguousarray(ext_hz, dtype=np.float32)
    zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)
    rbuf = np.zeros(len(rec_idx), dtype=np.float32)
    rsum = np.zeros(len(rec_idx), dtype=np.float64)
    n_avg = max(1, dur_ms - burn_ms)
    for ms in range(dur_ms):
        v5.step_raw(zero_s, ext_idx=ext_idx if len(ext_idx) else None, ext_hz=ext_hz if len(ext_idx) else None)
        if ms >= burn_ms:
            v5._lib.fp_get_rates(v5._h, len(rec_idx), rec_idx.ctypes.data_as(v5._pi32), rbuf.ctypes.data_as(v5._pf32))
            rsum += rbuf
    return ((rsum / float(n_avg)) * 1000.0).astype(np.float32)


def measure_persistence(brain: object, hub_idx: np.ndarray, hz: float = 200.0) -> Tuple[float, float, int]:
    """Pulse hub_idx for 100 ms, silence input for 200 ms -> return (peak_hz, post_50ms_hz, sustain_ms)."""
    v5 = brain.v5
    v5.mod_gain[:] = 1.0
    v5.sync_mod_gain()
    v5.reset()
    hub_idx = np.ascontiguousarray(hub_idx, dtype=np.int32)
    hub_hz = np.full(len(hub_idx), float(hz), dtype=np.float32)
    zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)
    rbuf = np.zeros(len(hub_idx), dtype=np.float32)
    tr = np.zeros(300, dtype=np.float32)
    for ms in range(300):
        if ms < 100:
            v5.step_raw(zero_s, ext_idx=hub_idx, ext_hz=hub_hz)
        else:
            v5.step_raw(zero_s, ext_idx=None, ext_hz=None)
        v5._lib.fp_get_rates(v5._h, len(hub_idx), hub_idx.ctypes.data_as(v5._pi32), rbuf.ctypes.data_as(v5._pf32))
        tr[ms] = float(rbuf.mean()) * 1000.0
    peak = float(tr[60:100].mean())
    post50 = float(tr[105:155].mean())
    above = np.flatnonzero(tr[100:] >= 0.10 * max(peak, 1.0))
    sust_ms = int(above[-1] + 1) if len(above) else 0
    return round(peak, 1), round(post50, 1), sust_ms


def main():
    t0 = time.time()
    print("=" * 92)
    print("  RUNG 4 — ORGAN 4: Central-Brain Recurrent Attractor & State-Gating Switchboard")
    print("=" * 92, flush=True)

    brain = load_full_ode(backend="cpp")
    net, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    W_csr = net.W_csc.tocsr()
    sc, cc, pt, nt = (meta[k] for k in ("super_class", "class", "primary_type", "neuron_nt"))

    # 1. Zero-Prior Discovery of Top Self-Recurrent & High-Broadcast Central-Brain Cell Types (non-CX, non-MB!)
    central_other = (sc == "central") & (~np.isin(cc, ["CX", "Kenyon_Cell", "MBON", "DAN", "ALPN", "ALLN", "TuBu"]))
    c_idx = np.flatnonzero(central_other)
    by_type = defaultdict(list)
    for u in c_idx:
        lbl = str(pt[u])
        if lbl:
            by_type[lbl].append(int(u))

    # Score every central-brain cell type by internal positive recurrence rho(W_tt) & total downstream broadcast!
    rec_hubs = []
    out_deg = np.asarray(np.abs(net.W_csc).sum(axis=0)).ravel()
    for lbl, idxs in by_type.items():
        if not (2 <= len(idxs) <= 40):
            continue
        arr = np.array(idxs, dtype=np.int32)
        W_tt = W_csr[arr, :][:, arr].toarray()
        pos_rec = float(np.maximum(W_tt, 0.0).sum() / len(arr))
        bcast = float(out_deg[arr].mean())
        if pos_rec >= 5.0:
            nt_dom = NT_LABELS[int(Counter(nt[arr]).most_common(1)[0][0])]
            rec_hubs.append({
                "cell_type": lbl, "n": len(arr), "nt": nt_dom,
                "mean_self_rec_w": round(pos_rec, 2),
                "mean_broadcast_w": round(bcast, 1),
                "score": round(pos_rec * np.log1p(bcast), 2),
            })
    rec_hubs.sort(key=lambda r: -r["score"])
    print(f"  Scanned {len(c_idx):,d} non-CX/MB central-brain neurons ({len(by_type):,d} named types); found {len(rec_hubs)} recurrent central hubs!")
    print("  Top 10 Auto-Discovered Self-Recurrent Central-Brain Hubs (zero priors):")
    for r in rec_hubs[:10]:
        print(f"    {r['cell_type']:14s} ({r['n']:2d}n, {r['nt']:7s}): self_rec_W={r['mean_self_rec_w']:6.1f} | broadcast={r['mean_broadcast_w']:7.1f}")

    # 2. Assemble 8 Internal State Switches: 4 biological state/modulatory switches + top 4 auto-discovered central attractors!
    switches: Dict[str, np.ndarray] = {
        "pC1_female_state": np.flatnonzero(np.array([str(x).startswith("pC1") for x in pt])).astype(np.int32),
        "mAL_social_gate":  np.flatnonzero(cc == "mAL").astype(np.int32),
        "NPF_hunger_rew":   np.flatnonzero(np.array([str(x).startswith("NPF") for x in pt])).astype(np.int32),
        "endocrine_hub":    np.flatnonzero(sc == "endocrine").astype(np.int32),
    }
    added = 0
    for rh in rec_hubs:
        if added >= 4:
            break
        if any(rh["cell_type"].startswith(p) for p in ("pC1", "mAL", "NPF")):
            continue
        switches[f"auto_rec_{rh['cell_type']}"] = np.array(by_type[rh["cell_type"]], dtype=np.int32)
        added += 1

    # 3. Persistence / Attractor Dynamics Test for all 8 state switches!
    print("\n  [Part A: Post-Stimulus Persistence / Attractor Dynamics (100 ms pulse -> 200 ms off)]")
    persist_res = {}
    for sname, s_idx in switches.items():
        if len(s_idx) == 0:
            continue
        pk, p50, sust = measure_persistence(brain, s_idx, hz=200.0)
        persist_res[sname] = {"n": int(len(s_idx)), "peak_hz": pk, "post50ms_hz": p50, "sustain_ms": sust}
        tag = "PERSISTENT_ATTRACTOR" if sust >= 60 else ("SLOW_INTEGRATOR" if sust >= 25 else "TRANSIENT_GATE")
        print(f"    {sname:22s} ({len(s_idx):2d}n): peak={pk:5.1f} Hz | post-50ms={p50:5.1f} Hz | sustain={sust:3d} ms -> {tag}")

    # 4. State-Dependent Gain Modulation across ALL 20 Rung-3 Functional Modules!
    atlas = json.loads((FUNC_DIR / "wholebrain_atlas.json").read_text())
    ports = enumerate_all_brain_input_ports(meta)
    _, _, cmd_groups = enumerate_all_command_outputs(meta)
    mods = atlas["modules"]
    K = len(mods)

    mod_in, mod_tgt = [], []
    for m in mods:
        mod_in.append(np.unique(np.concatenate([ports[p]["idx"] for p in m["ports"]])).astype(np.int32))
        tl = [cmd_groups[bt + sfx] for bt in m["primary_command_types"] for sfx in ("_L", "_R", "_C") if bt + sfx in cmd_groups]
        mod_tgt.append(np.unique(np.concatenate(tl)).astype(np.int32))

    # Baselines for all 20 modules (200 Hz)
    base_m = np.zeros(K, dtype=np.float32)
    for m_i in range(K):
        base_m[m_i] = float(run_state_probe(brain, mod_in[m_i], np.full(len(mod_in[m_i]), 200.0, np.float32), mod_tgt[m_i]).mean())

    t_mod = time.time()
    gating_matrix = {}
    strong_gates = []
    print(f"\n  [Part B: State-Dependent Gain Modulation across ALL 20 Whole-Brain Modules (8 states x 20 modules)]")
    for sname, s_idx in switches.items():
        if len(s_idx) == 0:
            continue
        # State alone baseline on all 20 targets
        rec_u = np.ascontiguousarray(np.unique(np.concatenate(mod_tgt)), dtype=np.int32)
        rmap = {int(g): i for i, g in enumerate(rec_u)}
        r_s_alone = run_state_probe(brain, s_idx, np.full(len(s_idx), 200.0, np.float32), rec_u)
        row = {}
        n_mod_sup, n_mod_amp = 0, 0
        for m_i in range(K):
            if base_m[m_i] < 5.0:
                continue
            pos_m = np.array([rmap[int(g)] for g in mod_tgt[m_i]], dtype=np.int32)
            alone_s = float(r_s_alone[pos_m].mean())
            in_comb = np.concatenate([mod_in[m_i], s_idx])
            hz_comb = np.concatenate([np.full(len(mod_in[m_i]), 200.0, np.float32), np.full(len(s_idx), 200.0, np.float32)])
            u_i, inv = np.unique(in_comb, return_inverse=True)
            u_h = np.zeros(len(u_i), dtype=np.float32)
            np.maximum.at(u_h, inv, hz_comb)
            joint_m = float(run_state_probe(brain, u_i, u_h, mod_tgt[m_i]).mean())
            dp = ((joint_m - base_m[m_i]) / base_m[m_i]) * 100.0
            row[mods[m_i]["module_id"]] = round(float(dp), 1)
            if dp <= -15.0:
                n_mod_sup += 1
                strong_gates.append({"state": sname, "module": mods[m_i]["module_id"], "base_hz": round(float(base_m[m_i]), 1), "state_alone_hz": round(float(alone_s), 1), "joint_hz": round(float(joint_m), 1), "gain_mod_pct": round(float(dp), 1)})
            elif dp >= 15.0 and (joint_m - (base_m[m_i] + alone_s)) / base_m[m_i] >= 0.10:
                n_mod_amp += 1
                strong_gates.append({"state": sname, "module": mods[m_i]["module_id"], "base_hz": round(float(base_m[m_i]), 1), "state_alone_hz": round(float(alone_s), 1), "joint_hz": round(float(joint_m), 1), "gain_mod_pct": round(float(dp), 1)})
        gating_matrix[sname] = row
        print(f"    {sname:22s} | suppresses {n_mod_sup:2d} modules (<= -15%) | superlinearly amplifies {n_mod_amp:2d} modules (>= +15%)")

    strong_gates.sort(key=lambda r: r["gain_mod_pct"])
    print("\n  Strongest Emergent State-Dependent Gain Gates (State s modulates sensory->motor module m):")
    for g in strong_gates[:12]:
        tag = "STATE_SUPPRESS" if g["gain_mod_pct"] < 0 else "STATE_AMPLIFY "
        print(f"    [{tag}] {g['state']:20s} -> {g['module'][:32]:32s}: {g['base_hz']:5.1f} -> {g['joint_hz']:5.1f} Hz ({g['gain_mod_pct']:+6.1f}%, state alone={g['state_alone_hz']:.1f})")
    for g in strong_gates[-5:]:
        if g["gain_mod_pct"] > 0:
            print(f"    [STATE_AMPLIFY ] {g['state']:20s} -> {g['module'][:32]:32s}: {g['base_hz']:5.1f} -> {g['joint_hz']:5.1f} Hz ({g['gain_mod_pct']:+6.1f}%, state alone={g['state_alone_hz']:.1f})")

    out = {
        "n_central_other_scanned": int(len(c_idx)),
        "n_recurrent_hubs_found": len(rec_hubs),
        "top_recurrent_central_hubs": rec_hubs[:20],
        "persistence_attractor_probes": persist_res,
        "state_gain_modulation_matrix": gating_matrix,
        "strong_state_gates": strong_gates,
        "semantic_law": "y_m = f_m(x_m) * (1 + sum_s gamma_{s->m} * s); ds/dt = (-s + W_rec_s @ s + u_s) / tau_persist",
    }
    out_path = OUT_DIR / "organ4_state_switchboard_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Organ 4 Central State-Gating Switchboard Results to {out_path} in {time.time() - t0:.1f}s")
    print("=" * 92)


if __name__ == "__main__":
    main()
