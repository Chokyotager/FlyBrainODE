#!/usr/bin/env python3
"""STAGE 3 of the Self-Scaling Whole-Brain Functional Decompiler:
   Automated Whole-Brain Pairwise Conflict Arbitration Matrix (20x20 = 190 pairs)
   + Automated Causal Veto-Hub Attribution across the ENTIRE FlyWire-783 Brain!

Reads `wholebrain_atlas.json` (zero human circuit lists!), runs ALL 190 simultaneous pairwise
conflicts among ALL 20 auto-discovered functional modules in the 139,255-neuron C++ ODE,
extracts:
  1. Complete 20x20 suppression/facilitation matrix `delta_pct[challenger][victim]`
  2. Complete Action-Selection Priority Hierarchy (ranked by net dominance = out-veto - in-vetoed!)
  3. Every strong emergent veto edge (`<= -25%`) and facilitation/synergy edge (`>= +25%`)
  4. Automated causal inhibitory bridge discovery & knockout verification for the top 8
     strongest cross-module vetoes across the whole brain!

Outputs: `functional/wholebrain_arbitration.json`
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
OUT_DIR = REPO_ROOT / "results" / "functional"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NT_LABELS = ("ACh(+)", "GABA(-)", "Glut(-)", "DA", "OCT", "SER", "UNK")


def run_ode_rates(
    brain: object,
    ext_idx: np.ndarray,
    hz: float,
    rec_idx: np.ndarray,
    mod_gain: np.ndarray | None = None,
    dur_ms: int = 150,
    burn_ms: int = 40,
) -> np.ndarray:
    v5 = brain.v5
    prev = v5.mod_gain.copy()
    try:
        v5.mod_gain[:] = 1.0 if mod_gain is None else mod_gain
        v5.sync_mod_gain()
        v5.reset()
        ext_idx = np.ascontiguousarray(ext_idx, dtype=np.int32)
        ext_hz = np.full(len(ext_idx), float(hz), dtype=np.float32)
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
    finally:
        v5.mod_gain[:] = prev
        v5.sync_mod_gain()


def main():
    t0 = time.time()
    print("=" * 92)
    print("  STAGE 3: Automated Whole-Brain Pairwise Conflict Arbitration (20x20 = 190 pairs)")
    print("=" * 92, flush=True)

    atlas = json.loads((OUT_DIR / "wholebrain_atlas.json").read_text())
    brain = load_full_ode(backend="cpp")
    net, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    ports = enumerate_all_brain_input_ports(meta)
    _, _, cmd_groups = enumerate_all_command_outputs(meta)
    W_csr = net.W_csc.tocsr()
    pt, cl, hl, nt = (meta[k] for k in ("primary_type", "class", "hemilineage", "neuron_nt"))

    mods = atlas["modules"]
    K = len(mods)
    m_ids = [m["module_id"] for m in mods]

    # Build input and target neuron arrays for each of the K auto-discovered modules
    mod_in: List[np.ndarray] = []
    mod_tgt: List[np.ndarray] = []
    for m in mods:
        in_arr = np.unique(np.concatenate([ports[p]["idx"] for p in m["ports"]])).astype(np.int32)
        t_l = []
        for bt in m["primary_command_types"]:
            for sfx in ("_L", "_R", "_C"):
                if bt + sfx in cmd_groups:
                    t_l.append(cmd_groups[bt + sfx])
        tgt_arr = np.unique(np.concatenate(t_l)).astype(np.int32)
        mod_in.append(in_arr)
        mod_tgt.append(tgt_arr)

    rec_union = np.ascontiguousarray(np.unique(np.concatenate(mod_tgt)), dtype=np.int32)
    rmap = {int(g): i for i, g in enumerate(rec_union)}
    tgt_pos = [np.array([rmap[int(g)] for g in arr], dtype=np.int32) for arr in mod_tgt]

    # 1. Single-module baselines (20 runs -> ~0.5 s)
    singles = np.zeros((K, K), dtype=np.float32)  # singles[stim_m, readout_m]
    all_idx = np.arange(net.n, dtype=np.int32)
    single_all_rates = np.zeros((K, net.n), dtype=np.float32)
    for i in range(K):
        r_full = run_ode_rates(brain, mod_in[i], 200.0, all_idx, dur_ms=150, burn_ms=40)
        single_all_rates[i] = r_full
        for j in range(K):
            singles[i, j] = float(r_full[mod_tgt[j]].mean())

    # 2. All K*(K-1)/2 = 190 pairwise conflicts in 139,255-neuron ODE! (~4 s!)
    t_pw = time.time()
    # delta_pct[challenger, victim] = % change in victim's own target rate when challenger is co-active
    delta_pct = np.zeros((K, K), dtype=np.float32)
    nonlin_pct = np.zeros((K, K), dtype=np.float32)
    veto_edges = []
    synergy_edges = []

    for i in range(K):
        for j in range(i + 1, K):
            in_ij = np.unique(np.concatenate([mod_in[i], mod_in[j]])).astype(np.int32)
            r_ij = run_ode_rates(brain, in_ij, 200.0, rec_union, dur_ms=150, burn_ms=40)
            for vic, ch in [(i, j), (j, i)]:
                base_v = float(singles[vic, vic])
                base_c = float(singles[ch, vic])
                joint_v = float(r_ij[tgt_pos[vic]].mean())
                if base_v < 5.0:
                    continue
                dp = ((joint_v - base_v) / base_v) * 100.0
                nl = ((joint_v - (base_v + base_c)) / base_v) * 100.0
                delta_pct[ch, vic] = dp
                nonlin_pct[ch, vic] = nl
                if dp <= -20.0:
                    veto_edges.append({
                        "challenger": m_ids[ch], "victim": m_ids[vic],
                        "challenger_idx": ch, "victim_idx": vic,
                        "victim_alone_hz": round(base_v, 2),
                        "joint_hz": round(joint_v, 2),
                        "delta_pct": round(dp, 1),
                        "nonlin_pct": round(nl, 1),
                    })
                elif dp >= 25.0 and nl >= 15.0:
                    synergy_edges.append({
                        "challenger": m_ids[ch], "victim": m_ids[vic],
                        "challenger_idx": ch, "victim_idx": vic,
                        "victim_alone_hz": round(base_v, 2),
                        "joint_hz": round(joint_v, 2),
                        "delta_pct": round(dp, 1),
                        "nonlin_pct": round(nl, 1),
                    })

    veto_edges.sort(key=lambda e: e["delta_pct"])
    synergy_edges.sort(key=lambda e: -e["delta_pct"])
    print(f"  Ran all {K*(K-1)//2} whole-brain pairwise conflicts in {time.time() - t_pw:.2f}s!", flush=True)
    print(f"  Discovered {len(veto_edges)} strong VETO edges (<= -20%) and {len(synergy_edges)} superlinear SYNERGY edges (>= +25%)!\n")

    # 3. Compute Whole-Brain Action-Selection Priority Hierarchy!
    # Dominance score = mean suppression exerted ON others - mean suppression suffered FROM others
    hierarchy = []
    for i in range(K):
        out_sup = float(np.mean(np.maximum(0.0, -delta_pct[i, :])))
        in_sup = float(np.mean(np.maximum(0.0, -delta_pct[:, i])))
        n_vetoes_out = int(np.sum(delta_pct[i, :] <= -20.0))
        n_vetoed_in = int(np.sum(delta_pct[:, i] <= -20.0))
        hierarchy.append({
            "module_id": m_ids[i],
            "dominance_score": round(out_sup - in_sup, 2),
            "mean_suppression_exerted_pct": round(out_sup, 2),
            "mean_suppression_suffered_pct": round(in_sup, 2),
            "n_modules_vetoed": n_vetoes_out,
            "n_vetoed_by": n_vetoed_in,
        })
    hierarchy.sort(key=lambda r: -r["dominance_score"])

    print("  [Whole-Brain Emergent Action-Selection Priority Hierarchy (Top -> Bottom)]:")
    for rank_i, h in enumerate(hierarchy, 1):
        print(f"    {rank_i:2d}. {h['module_id']:44s} | Dom={h['dominance_score']:+6.2f} | "
              f"Vetoes {h['n_modules_vetoed']:2d} mods (avg {h['mean_suppression_exerted_pct']:4.1f}%) | "
              f"Vetoed by {h['n_vetoed_by']:2d} (avg {h['mean_suppression_suffered_pct']:4.1f}%)")

    # 4. Automated Causal Veto-Hub Discovery & Knockout Proof for Top 8 Strongest Whole-Brain Vetoes!
    type_labels = np.array([str(pt[u]) if str(pt[u]) else f"{cl[u] or 'UNK'}:{hl[u] or 'unk'}" for u in range(net.n)])
    type_to_idx = defaultdict(list)
    for u, lbl in enumerate(type_labels):
        type_to_idx[lbl].append(u)
    type_to_idx = {k: np.array(v, dtype=np.int32) for k, v in type_to_idx.items()}

    print("\n  [Automated Causal Inhibitory Hub Discovery for Top 8 Whole-Brain Vetoes]:")
    veto_mechanisms = []
    seen_pairs = set()
    for edge in veto_edges:
        if len(veto_mechanisms) >= 8:
            break
        ch, vic = edge["challenger_idx"], edge["victim_idx"]
        # Pick diverse challenger-victim pairs across modules
        if (ch, vic) in seen_pairs:
            continue
        seen_pairs.add((ch, vic))

        # Find inhibitory neurons (nt in {1:GABA, 2:Glut}) that are active under challenger AND inhibit victim targets (1-hop or 2-hop via victim's active upstream!)
        r_ch = single_all_rates[ch]
        r_vic = single_all_rates[vic]
        # Direct inhibition onto victim targets:
        w_to_tgt = np.asarray(W_csr[mod_tgt[vic], :].sum(axis=0)).ravel()
        # 2-hop inhibition onto victim's active interior drivers:
        vic_drivers = np.maximum(r_vic, 0.0)
        vic_drivers[mod_in[vic]] = 0.0
        vic_drivers[mod_tgt[vic]] = 0.0
        w_to_drv = np.asarray(W_csr.T.dot(np.minimum(0.0, np.asarray(W_csr[mod_tgt[vic], :].sum(axis=0)).ravel()) * 0.0))  # placeholder
        # Cleaner 2-hop: active neurons that strongly excite victim targets
        drv_w = np.maximum(np.asarray(W_csr[mod_tgt[vic], :].sum(axis=0)).ravel(), 0.0) * (r_vic > 5.0)
        inh_to_drv = np.asarray(W_csr.T.dot(drv_w)).ravel()  # negative where neuron inhibits victim's drivers!

        is_inh = (nt == 1) | (nt == 2)
        io_ex = np.zeros(net.n, dtype=bool)
        io_ex[mod_in[ch]] = True
        io_ex[mod_in[vic]] = True
        io_ex[mod_tgt[vic]] = True

        score = np.where(
            is_inh & (~io_ex),
            r_ch * (np.maximum(-w_to_tgt, 0.0) + 0.04 * np.maximum(-inh_to_drv, 0.0)),
            0.0,
        )
        t_score = defaultdict(float)
        for u in np.flatnonzero(score > 1e-4):
            t_score[type_labels[u]] += float(score[u])
        top_hub_types = [t for t, _ in sorted(t_score.items(), key=lambda x: -x[1])[:8]]
        hub_idx = np.unique(np.concatenate([type_to_idx[t] for t in top_hub_types if len(type_to_idx[t]) <= 24])).astype(np.int32) if top_hub_types else np.empty(0, dtype=np.int32)
        hub_idx = hub_idx[~io_ex[hub_idx]]

        if len(hub_idx) > 0:
            mg = np.ones(net.n, dtype=np.float32)
            mg[hub_idx] = 0.0
            in_ij = np.unique(np.concatenate([mod_in[ch], mod_in[vic]])).astype(np.int32)
            r_ko = run_ode_rates(brain, in_ij, 200.0, mod_tgt[vic], mod_gain=mg, dur_ms=150, burn_ms=40)
            ko_hz = float(r_ko.mean())
            rescue_pct = ((ko_hz - edge["joint_hz"]) / max(edge["victim_alone_hz"] - edge["joint_hz"], 1e-4)) * 100.0
        else:
            ko_hz, rescue_pct = edge["joint_hz"], 0.0

        mech = {
            "challenger": edge["challenger"],
            "victim": edge["victim"],
            "victim_alone_hz": edge["victim_alone_hz"],
            "joint_intact_hz": edge["joint_hz"],
            "veto_delta_pct": edge["delta_pct"],
            "hub_types": top_hub_types[:6],
            "n_hub_neurons": int(len(hub_idx)),
            "joint_after_hub_ko_hz": round(ko_hz, 2),
            "veto_rescue_pct": round(rescue_pct, 1),
        }
        veto_mechanisms.append(mech)
        print(f"    {edge['challenger'][:24]:24s} -| {edge['victim'][:24]:24s}: {edge['victim_alone_hz']:5.1f} -> {edge['joint_hz']:4.1f} Hz ({edge['delta_pct']:+5.1f}%) | "
              f"KO {len(hub_idx):2d}n ({','.join(top_hub_types[:3])}) -> {ko_hz:5.1f} Hz (rescue={rescue_pct:+5.1f}%)")

    out = {
        "n_modules": K,
        "module_ids": m_ids,
        "n_pairs_tested": K * (K - 1) // 2,
        "n_strong_vetoes": len(veto_edges),
        "n_strong_synergies": len(synergy_edges),
        "priority_hierarchy": hierarchy,
        "delta_pct_matrix": np.round(delta_pct, 2).tolist(),
        "nonlin_pct_matrix": np.round(nonlin_pct, 2).tolist(),
        "top_veto_edges": veto_edges[:40],
        "top_synergy_edges": synergy_edges[:25],
        "causal_veto_mechanisms": veto_mechanisms,
    }
    out_path = OUT_DIR / "wholebrain_arbitration.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Whole-Brain Arbitration Graph to {out_path} in {time.time() - t0:.1f}s")
    print("=" * 92)


if __name__ == "__main__":
    main()
