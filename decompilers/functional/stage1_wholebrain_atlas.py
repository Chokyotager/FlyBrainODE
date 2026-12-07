#!/usr/bin/env python3
"""STAGE 1 of the Self-Scaling Whole-Brain Functional Decompiler:
   Zero-Prior Whole-Brain Sensory x Command Atlas & Unsupervised Functional Module Discovery.

Automatically enumerates ALL sensory & visual-projection input populations across the entire
139,255-neuron FlyWire-783 connectome (zero hand-picked circuit lists!), sweeps every port
through the deterministic C++ 139,255-neuron ODE (`object`), records ALL 1,415
Descending + Motor neurons (519 cell types, L/R resolved), and unsupervisedly clusters the
resulting whole-brain causal transfer matrix into the fly's complete functional behavioural repertoire.

Outputs:
  - `functional/wholebrain_atlas.json`
  - `functional/wholebrain_response_matrix.npz`
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from decompilers.functional.common import ShiuNetwork, PHYSIOLOGY_FAMILY
from decompilers.functional.common import load_full_ode, PORT_NAMES

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "functional"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def enumerate_all_brain_input_ports(meta: dict) -> Dict[str, dict]:
    """Zero-prior automatic enumeration of all sensory, visual-projection & ascending input ports in FlyWire-783."""
    sc, cc, sub, pt, sd = (meta[k] for k in ("super_class", "class", "sub_class", "primary_type", "side"))
    ports: Dict[str, List[int]] = defaultdict(list)
    port_mod: Dict[str, str] = {}

    for i in range(len(sc)):
        s_i, c_i, sb_i, p_i = str(sc[i]), str(cc[i]), str(sub[i]), str(pt[i])

        if s_i == "sensory":
            if sb_i == "photo_receptor":
                continue  # raw retina; probed via all visual_projection feature channels below
            if c_i == "olfactory":
                key = f"olf:{p_i}" if p_i else f"olf:{sb_i or 'other'}"
                mod = "olfactory"
            elif c_i == "gustatory":
                key = f"gust:{sb_i or p_i or 'other'}"
                mod = "gustatory"
            elif c_i in ("thermosensory", "hygrosensory"):
                key = f"thyg:{sb_i or p_i or c_i}"
                mod = c_i
            elif c_i == "mechanosensory":
                if p_i.startswith("JO-"):
                    key = f"mech:{p_i}"
                else:
                    key = f"mech:{sb_i or p_i or 'other'}"
                mod = "mechanosensory"
            elif sb_i == "ocellar":
                key = "vis:ocellar"
                mod = "visual"
            else:
                key = f"sens:{sb_i or p_i or c_i}"
                mod = c_i or "sensory"
            ports[key].append(i)
            port_mod[key] = mod

        elif s_i == "visual_projection":
            if p_i:
                key = f"vp:{p_i}"
                ports[key].append(i)
                port_mod[key] = "visual_projection"

        elif s_i == "sensory_ascending":
            key = f"sasc:{sb_i or p_i or c_i or 'vnc_sens'}"
            ports[key].append(i)
            port_mod[key] = "sensory_ascending"

    # Keep every port with sufficient biological neuron count (>= 4 for sensory/gust/thyg, >= 12 for vp)
    clean_ports: Dict[str, dict] = {}
    for k, idxs in sorted(ports.items()):
        mod = port_mod[k]
        min_n = 12 if mod == "visual_projection" else 4
        if len(idxs) < min_n:
            continue
        arr = np.array(idxs, dtype=np.int32)
        left = arr[sd[arr] == "left"]
        right = arr[sd[arr] == "right"]
        clean_ports[k] = {
            "modality": mod,
            "idx": arr,
            "idx_L": left,
            "idx_R": right,
            "n": int(len(arr)),
            "n_L": int(len(left)),
            "n_R": int(len(right)),
        }
    return clean_ports


def enumerate_all_command_outputs(meta: dict) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
    """Enumerate ALL 1,415 Descending + Motor neurons grouped by bilateral `(primary_type, side)`."""
    sc, sub, pt, sd = (meta[k] for k in ("super_class", "sub_class", "primary_type", "side"))
    cmd_mask = (sc == "descending") | (sc == "motor")
    cmd_idx = np.flatnonzero(cmd_mask).astype(np.int32)

    groups: Dict[str, List[int]] = defaultdict(list)
    for g in cmd_idx:
        p = str(pt[g]) if str(pt[g]) else f"{sc[g]}:{sub[g] or 'unk'}"
        side_tag = "L" if sd[g] == "left" else ("R" if sd[g] == "right" else "C")
        groups[f"{p}_{side_tag}"].append(int(g))

    names = sorted(groups.keys())
    g_map = {k: np.array(groups[k], dtype=np.int32) for k in names}
    return cmd_idx, names, g_map


def sweep_port_rates(
    brain: object,
    ext_idx: np.ndarray,
    hz: float,
    rec_idx: np.ndarray,
    dur_ms: int = 160,
    burn_ms: int = 40,
) -> np.ndarray:
    """Run deterministic 139,255-neuron C++ ODE for one port; return steady-state mean Hz on `rec_idx`."""
    v5 = brain.v5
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


def silhouette_cosine(X_norm: np.ndarray, labels: np.ndarray) -> float:
    """Fast cosine silhouette score on L2-normalized rows."""
    S = X_norm @ X_norm.T
    D = np.clip(1.0 - S, 0.0, 2.0)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= len(labels):
        return -1.0
    sils = []
    for i in range(len(labels)):
        c = labels[i]
        same = (labels == c)
        n_same = int(np.sum(same))
        a_i = float(D[i, same].sum() / max(n_same - 1, 1)) if n_same > 1 else 0.0
        b_i = min(float(D[i, labels == u].mean()) for u in uniq if u != c)
        denom = max(a_i, b_i, 1e-9)
        sils.append((b_i - a_i) / denom)
    return float(np.mean(sils))


def main():
    t0 = time.time()
    print("=" * 90)
    print("  STAGE 1: Whole-Brain Zero-Prior Functional Atlas (All Sensory/VP x All 1,415 DNs/MNs)")
    print("=" * 90, flush=True)

    brain = load_full_ode(backend="cpp")
    brain.v5.mod_gain[:] = 1.0
    brain.v5.sync_mod_gain()
    _, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])

    ports = enumerate_all_brain_input_ports(meta)
    cmd_idx, cmd_names, cmd_groups = enumerate_all_command_outputs(meta)
    cmd_pos_map = {int(g): i for i, g in enumerate(cmd_idx)}
    cmd_group_pos = [np.array([cmd_pos_map[int(g)] for g in cmd_groups[k]], dtype=np.int32) for k in cmd_names]

    mod_counts = Counter(v["modality"] for v in ports.values())
    print(f"  Enumerated {len(ports)} whole-brain input ports: {dict(mod_counts)}")
    print(f"  Recording ALL {len(cmd_idx)} Descending + Motor neurons ({len(cmd_names)} bilateral L/R command types)", flush=True)

    # 1. Whole-brain impulse-response sweep across EVERY enumerated input port (200 Hz, 160 ms)
    t_sw = time.time()
    port_names = list(ports.keys())
    R_raw = np.zeros((len(port_names), len(cmd_idx)), dtype=np.float32)
    R_grp = np.zeros((len(port_names), len(cmd_names)), dtype=np.float32)

    for i, pname in enumerate(port_names):
        r_n = sweep_port_rates(brain, ports[pname]["idx"], 200.0, cmd_idx, dur_ms=160, burn_ms=40)
        R_raw[i] = r_n
        for j, pos in enumerate(cmd_group_pos):
            R_grp[i, j] = float(r_n[pos].mean())
    print(f"  Swept all {len(port_names)} ports through 139,255-neuron ODE in {time.time() - t_sw:.2f}s!", flush=True)

    # 2. Quantify whole-brain reachability & filter active causal ports
    port_max_hz = R_grp.max(axis=1)
    port_sum_hz = R_grp.sum(axis=1)
    active_port_mask = port_max_hz >= 8.0  # drives at least one DN/MN type >= 8 Hz!
    active_p_idx = np.flatnonzero(active_port_mask)
    active_cmd_mask = R_grp.max(axis=0) >= 8.0
    active_dn_neurons = int(np.sum(R_raw.max(axis=0) >= 8.0))
    active_dn_2hz = int(np.sum(R_raw.max(axis=0) >= 2.0))

    print(f"\n  [Whole-Brain Reachability]")
    print(f"    Active input ports (>=8 Hz on >=1 DN/MN) : {len(active_p_idx)} / {len(port_names)} ({100*len(active_p_idx)/len(port_names):.1f}%)")
    print(f"    Reachable command types (>=8 Hz)         : {int(active_cmd_mask.sum())} / {len(cmd_names)} bilateral DN/MN types")
    print(f"    Reachable individual DN/MN neurons       : {active_dn_neurons} (>=8 Hz) | {active_dn_2hz} (>=2 Hz) out of {len(cmd_idx)}")

    # 3. Unsupervised Functional Module Discovery via TF-IDF-Weighted Ward Clustering on R_grp[active_ports]
    # TF-IDF downweights ubiquitous general-arousal DNs so specific behavioural channels never chain together!
    R_act = R_grp[active_p_idx][:, active_cmd_mask].astype(np.float64)
    df = np.sum(R_act >= 8.0, axis=0)
    idf = np.log((len(active_p_idx) + 1.0) / (df + 1.0)) + 1.0
    X = np.log1p(R_act) * idf[None, :]
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    X_norm = X / norms

    Z = linkage(X_norm, method="ward")
    # Automatically select K in [12, 20] maximizing cosine silhouette + balanced non-singleton coverage
    best_k, best_score = 16, -9.0
    k_scores = {}
    for k in range(12, min(21, len(active_p_idx) - 1)):
        lbl = fcluster(Z, t=k, criterion="maxclust")
        n_ge2 = sum(1 for u in np.unique(lbl) if np.sum(lbl == u) >= 2)
        max_sz = int(max(np.sum(lbl == u) for u in np.unique(lbl)))
        sil = silhouette_cosine(X_norm, lbl)
        # Measure rank-1 variance explained on raw R_grp
        X_raw_act = R_grp[active_p_idx]
        X_rec = np.zeros_like(X_raw_act)
        for u in np.unique(lbl):
            m = (lbl == u)
            cent = X_raw_act[m].mean(axis=0)
            cn2 = max(float(np.dot(cent, cent)), 1e-9)
            alphas = np.maximum(0.0, (X_raw_act[m] @ cent) / cn2)
            X_rec[m] = alphas[:, None] * cent[None, :]
        r2_k = 1.0 - float(np.sum((X_raw_act - X_rec) ** 2)) / max(float(np.sum((X_raw_act - X_raw_act.mean(0, keepdims=True)) ** 2)), 1e-9)
        score = sil + 0.6 * r2_k - 0.002 * max(0, max_sz - 55)
        k_scores[k] = {"silhouette": round(sil, 4), "r2": round(r2_k, 4), "max_cluster_size": max_sz, "n_multi_port_clusters": int(n_ge2)}
        if score > best_score:
            best_score = score
            best_k = k

    labels = fcluster(Z, t=best_k, criterion="maxclust")
    # Order discovered clusters by total evoked command power (descending)
    uniq_c = sorted(np.unique(labels), key=lambda c: -float(R_grp[active_p_idx[labels == c]].sum()))

    # Measure low-rank variance explained (R^2) of replacing each active port by its cluster centroid!
    X_raw_act = R_grp[active_p_idx]
    X_recon = np.zeros_like(X_raw_act)
    for c in uniq_c:
        m = (labels == c)
        # Scale centroid to each port's norm (rank-1 per module)
        cent = X_raw_act[m].mean(axis=0)
        cn = max(float(np.linalg.norm(cent)), 1e-9)
        for idx_r in np.flatnonzero(m):
            alpha = float(np.dot(X_raw_act[idx_r], cent) / (cn * cn))
            X_recon[idx_r] = max(0.0, alpha) * cent
    ss_res = float(np.sum((X_raw_act - X_recon) ** 2))
    ss_tot = float(np.sum((X_raw_act - X_raw_act.mean(axis=0, keepdims=True)) ** 2))
    r2_atlas = 1.0 - ss_res / max(ss_tot, 1e-9)
    r_atlas = float(np.corrcoef(X_raw_act.ravel(), X_recon.ravel())[0, 1])

    print(f"\n  [Unsupervised Functional Atlas Discovery] Selected K = {best_k} modules (silhouette = {k_scores[best_k]['silhouette']:.4f})")
    print(f"    Whole-brain K-module rank-1 reconstruction of ALL {len(active_p_idx)} active ports x {len(cmd_names)} DN/MN types:")
    print(f"      Correlation r = {r_atlas:.4f} | Variance explained R2 = {r2_atlas*100:.1f}%\n")

    # 4. Probe bilateral L vs R symmetry for EVERY automatically discovered module!
    t_lr = time.time()
    modules = []
    act_cmd_names = [cmd_names[j] for j in np.flatnonzero(active_cmd_mask)]

    for m_rank, c_id in enumerate(uniq_c, start=1):
        loc = np.flatnonzero(labels == c_id)
        p_idxs = active_p_idx[loc]
        m_ports = [port_names[p] for p in p_idxs]
        mods = Counter(ports[p]["modality"] for p in m_ports)
        dom_mod = mods.most_common(1)[0][0]

        # Mean command profile across member ports
        mean_cmd = R_grp[p_idxs].mean(axis=0)
        # Global mean across all OTHER clusters -> compute specificity score = mean_in / (mean_out + 10)
        other_mask = np.ones(len(active_p_idx), dtype=bool)
        other_mask[loc] = False
        other_cmd = R_grp[active_p_idx[other_mask]].mean(axis=0) if np.any(other_mask) else np.zeros_like(mean_cmd)
        spec_score = mean_cmd * (mean_cmd / (other_cmd + 8.0))
        top_c_idx = np.argsort(-spec_score)[:8]
        top_cmds = [
            {
                "command": cmd_names[j],
                "mean_hz": round(float(mean_cmd[j]), 2),
                "other_hz": round(float(other_cmd[j]), 2),
                "specificity": round(float(mean_cmd[j] / (other_cmd[j] + 1.0)), 2),
            }
            for j in top_c_idx if mean_cmd[j] >= 5.0
        ]
        # Top raw peak commands as well
        peak_c_idx = np.argsort(-mean_cmd)[:5]
        peak_cmds = [{"command": cmd_names[j], "mean_hz": round(float(mean_cmd[j]), 2)} for j in peak_c_idx if mean_cmd[j] >= 5.0]

        # Within-module cosine coherence
        if len(loc) > 1:
            S_sub = X_norm[loc] @ X_norm[loc].T
            coh = float((S_sub.sum() - len(loc)) / (len(loc) * (len(loc) - 1)))
        else:
            coh = 1.0

        # Pool ALL member port neurons (split L vs R) to run exact unilateral L / R symmetry test!
        in_all = np.unique(np.concatenate([ports[p]["idx"] for p in m_ports])).astype(np.int32)
        in_L = np.unique(np.concatenate([ports[p]["idx_L"] for p in m_ports if len(ports[p]["idx_L"]) > 0])).astype(np.int32) if any(len(ports[p]["idx_L"]) > 0 for p in m_ports) else np.empty(0, dtype=np.int32)
        in_R = np.unique(np.concatenate([ports[p]["idx_R"] for p in m_ports if len(ports[p]["idx_R"]) > 0])).astype(np.int32) if any(len(ports[p]["idx_R"]) > 0 for p in m_ports) else np.empty(0, dtype=np.int32)

        # Target command neurons: top 6 most strongly driven commands (both L and R counterparts!)
        base_types = []
        for tc in (top_cmds[:4] + peak_cmds[:3]):
            bt = tc["command"].rsplit("_", 1)[0]
            if bt not in base_types:
                base_types.append(bt)
            if len(base_types) >= 4:
                break
        tgt_L_list, tgt_R_list, tgt_all_list = [], [], []
        for bt in base_types:
            for sfx, lst in [("_L", tgt_L_list), ("_R", tgt_R_list)]:
                ck = bt + sfx
                if ck in cmd_groups:
                    lst.append(cmd_groups[ck])
                    tgt_all_list.append(cmd_groups[ck])
            if bt + "_C" in cmd_groups:
                tgt_all_list.append(cmd_groups[bt + "_C"])
        tgt_L = np.unique(np.concatenate(tgt_L_list)).astype(np.int32) if tgt_L_list else np.empty(0, dtype=np.int32)
        tgt_R = np.unique(np.concatenate(tgt_R_list)).astype(np.int32) if tgt_R_list else np.empty(0, dtype=np.int32)
        tgt_all = np.unique(np.concatenate(tgt_all_list)).astype(np.int32) if tgt_all_list else np.empty(0, dtype=np.int32)

        # Run unilateral L, R, and bilateral sweeps on pooled module inputs!
        r_B = sweep_port_rates(brain, in_all, 200.0, cmd_idx, dur_ms=160, burn_ms=40)
        r_L = sweep_port_rates(brain, in_L, 200.0, cmd_idx, dur_ms=160, burn_ms=40) if len(in_L) > 0 else np.zeros_like(r_B)
        r_R = sweep_port_rates(brain, in_R, 200.0, cmd_idx, dur_ms=160, burn_ms=40) if len(in_R) > 0 else np.zeros_like(r_B)

        def mean_on(r_vec: np.ndarray, g_arr: np.ndarray) -> float:
            if len(g_arr) == 0:
                return 0.0
            pos = np.array([cmd_pos_map[int(g)] for g in g_arr], dtype=np.int32)
            return float(r_vec[pos].mean())

        R_LL, R_LR = mean_on(r_L, tgt_L), mean_on(r_L, tgt_R)
        R_RL, R_RR = mean_on(r_R, tgt_L), mean_on(r_R, tgt_R)
        R_BL, R_BR = mean_on(r_B, tgt_L), mean_on(r_B, tgt_R)
        ipsi = 0.5 * (R_LL + R_RR)
        contra = 0.5 * (R_LR + R_RL)
        lat_index = (ipsi - contra) / max(ipsi + contra, 1e-6)
        if abs(lat_index) < 0.20:
            sym_class = "bilateral_convergent"
        elif lat_index >= 0.60:
            sym_class = "strictly_ipsilateral"
        elif lat_index >= 0.20:
            sym_class = "ipsi_biased_bilateral"
        elif lat_index <= -0.60:
            sym_class = "strictly_contralateral"
        else:
            sym_class = "contra_biased_bilateral"

        # Auto-label from top modality + top port + top command
        top_port_short = m_ports[0].split(":", 1)[-1]
        top_cmd_short = base_types[0] if base_types else "DN"
        mod_id = f"M{m_rank:02d}_{dom_mod[:4]}_{top_port_short}_to_{top_cmd_short}"

        mod_rec = {
            "module_id": mod_id,
            "rank": m_rank,
            "dominant_modality": dom_mod,
            "modality_breakdown": dict(mods),
            "n_ports": len(m_ports),
            "ports": m_ports,
            "n_input_neurons": int(len(in_all)),
            "n_input_L": int(len(in_L)),
            "n_input_R": int(len(in_R)),
            "coherence_cosine": round(coh, 4),
            "primary_command_types": base_types,
            "top_specific_commands": top_cmds[:6],
            "top_peak_commands": peak_cmds[:5],
            "bilateral_symmetry": {
                "class": sym_class,
                "laterality_index": round(lat_index, 3),
                "R_LL": round(R_LL, 2), "R_LR": round(R_LR, 2),
                "R_RL": round(R_RL, 2), "R_RR": round(R_RR, 2),
                "R_both_L": round(R_BL, 2), "R_both_R": round(R_BR, 2),
            },
        }
        modules.append(mod_rec)

        p_preview = ", ".join(p.split(":", 1)[-1] for p in m_ports[:4]) + (f" (+{len(m_ports)-4})" if len(m_ports) > 4 else "")
        c_preview = ", ".join(f"{tc['command']}({tc['mean_hz']:.0f}Hz)" for tc in top_cmds[:3])
        print(f"  [{m_rank:02d}] {mod_id:38s} | {len(m_ports):2d} ports ({len(in_all):4d}n) | coh={coh:.2f} | {sym_class:22s} (LI={lat_index:+.2f})")
        print(f"       Inputs : {p_preview}")
        print(f"       Outputs: {c_preview}")

    print(f"\n  Bilateral symmetry probing completed in {time.time() - t_lr:.2f}s", flush=True)

    atlas = {
        "total_ports_enumerated": len(port_names),
        "active_ports_count": int(len(active_p_idx)),
        "total_dn_mn_neurons": int(len(cmd_idx)),
        "total_dn_mn_bilateral_types": int(len(cmd_names)),
        "reachable_dn_mn_types_ge8hz": int(active_cmd_mask.sum()),
        "reachable_dn_mn_neurons_ge8hz": active_dn_neurons,
        "reachable_dn_mn_neurons_ge2hz": active_dn_2hz,
        "n_discovered_modules": len(modules),
        "atlas_rank1_r": round(r_atlas, 4),
        "atlas_rank1_r2": round(r2_atlas, 4),
        "k_selection_scores": k_scores,
        "modules": modules,
    }
    out_json = OUT_DIR / "wholebrain_atlas.json"
    out_json.write_text(json.dumps(atlas, indent=2))
    np.savez_compressed(
        OUT_DIR / "wholebrain_response_matrix.npz",
        port_names=np.array(port_names),
        cmd_names=np.array(cmd_names),
        R_grp=R_grp,
        active_p_idx=active_p_idx,
        active_cmd_mask=active_cmd_mask,
    )
    print(f"\nSaved Whole-Brain Functional Atlas ({len(modules)} auto-discovered modules) to {out_json} in {time.time() - t0:.1f}s")
    print("=" * 90)


if __name__ == "__main__":
    main()
