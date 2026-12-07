#!/usr/bin/env python3
"""STAGE 2: Strictly Blind Dynamical Topology & Causal Interaction Discovery.

Takes ONLY the anonymous Stage-1 structural/causal partitions (`stage1_blind_circuits.json`)
and actively probes every circuit inside `BlindConnectomeOracle` (ZERO biological labels!).
Automatically discovers:
  2A. Persistent Bistable Attractors vs. Transient Recurrent Integrators across `REC_*`
  2B. Sparse High-Dimensional Expanders & Divisive Gain Normalisers across `INH_*`
      (via intact vs. causal inhibitory-KO gain explosion & Treves-Rolls sparseness)
  2C. S^1 Circular Manifold / Ring Attractors & Sinusoidally Phase-Tuned Downstream Readouts
      across `RING_*` (via 8-sector Laplacian angle kicks + PCA S^1 fidelity)
  2D. Exhaustive 16x16 Blind Cross-Module Causal Interaction Matrix across `MOD_*`
      (automatically uncovering nonlinear Causal Vetoes and Super-Additive Synergies!)

Outputs: `results/blind/stage2_blind_topology.json`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decompilers.blind.oracle import BlindConnectomeOracle

RESULTS_DIR = REPO_ROOT / "results" / "blind"


def _treves_rolls_sparseness(rates: np.ndarray) -> float:
    r = np.maximum(rates.astype(np.float64), 0.0)
    m2 = float(np.mean(r ** 2))
    if m2 < 1e-9:
        return 1.0
    m1 = float(np.mean(r))
    return float(np.clip(1.0 - (m1 ** 2) / m2, 0.0, 1.0))


def _circular_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Absolute circular phase tracking correlation (checking harmonic k=1 and bilateral k=2)."""
    best = 0.0
    for k in (1, 2):
        z_pos = np.abs(np.mean(np.exp(1j * (k * a - b))))
        z_neg = np.abs(np.mean(np.exp(1j * (k * a + b))))
        best = max(best, float(z_pos), float(z_neg))
    return best


def probe_recurrent_cores(oracle: BlindConnectomeOracle, recs: List[dict]) -> List[dict]:
    """2A: Impulse-response & hysteresis persistence assay across all REC_* cores."""
    amps = [0.0, 25.0, 60.0, 100.0, 150.0, 220.0]
    out = []
    for rec in recs:
        nodes = np.array(rec["nodes"], dtype=np.int32)
        peaks, persists = [], []
        trace_max = None
        for amp in amps:
            eh = np.full(len(nodes), amp, dtype=np.float32)
            tr = oracle.run_ode(
                200, 10,
                lambda t, e1=nodes, e2=eh, a=amp: (e1, e2) if (a > 0.0 and 10 <= t < 40) else (None, None),
                nodes,
            )  # [20, n_nodes]
            m_tr = tr.mean(axis=1)
            peaks.append(float(m_tr[2:4].mean()))      # t = 20..40 ms
            persists.append(float(m_tr[16:20].mean()))  # t = 160..200 ms (120..160 ms post-offset)
            if amp == amps[-1]:
                trace_max = m_tr

        base_hz = persists[0]
        max_persist = max(persists[1:])
        hyst_gap = max_persist - base_hz
        switch_thr = None
        for a, p in zip(amps[1:], persists[1:]):
            if p >= base_hz + 15.0:
                switch_thr = a
                break

        # Rough post-pulse decay time constant (ms) on max-amp trace
        tau_ms = 0.0
        if trace_max is not None and trace_max[3] > 5.0:
            p0 = float(trace_max[3])
            post = trace_max[4:]
            if hyst_gap >= 15.0:
                tau_ms = 999.0  # Persistent attractor (does not decay to zero)
            else:
                below = np.flatnonzero(post <= p0 * np.exp(-1.0))
                tau_ms = float((int(below[0]) + 1) * 10.0) if len(below) > 0 else 160.0

        if hyst_gap >= 15.0:
            cls = "persistent_bistable_attractor"
        elif max(peaks) >= 25.0:
            cls = "transient_recurrent_integrator"
        else:
            cls = "weak_or_subthreshold_core"

        out.append({
            "id": rec["id"],
            "n_nodes": rec["n_nodes"],
            "rho_signed": rec["rho_signed"],
            "amps_hz": amps,
            "peak_hz": [round(x, 2) for x in peaks],
            "persist_150ms_hz": [round(x, 2) for x in persists],
            "base_hz": round(base_hz, 2),
            "hysteresis_gap_hz": round(hyst_gap, 2),
            "switch_threshold_hz": switch_thr,
            "tau_decay_ms": round(tau_ms, 1),
            "dynamical_class": cls,
        })
    return out


def probe_inhibitory_loops(oracle: BlindConnectomeOracle, inhs: List[dict]) -> List[dict]:
    """2B: Sparseness, dimensionality, and causal inhibitory-KO gain-explosion assay across INH_*."""
    out = []
    for inh in inhs:
        inh_nodes = np.array(inh["inh_nodes"], dtype=np.int32)
        partners = np.array(inh["partner_nodes"], dtype=np.int32)
        upstream = np.array(inh["upstream_nodes"], dtype=np.int32)
        if len(upstream) == 0 or len(partners) == 0:
            continue
        rec_all = np.concatenate([partners, inh_nodes])
        n_p = len(partners)
        eh = np.full(len(upstream), 140.0, dtype=np.float32)

        tr_int = oracle.run_ode(150, 30, lambda t, e1=upstream, e2=eh: (e1, e2) if t >= 10 else (None, None), rec_all)
        tr_ko = oracle.run_ode(150, 30, lambda t, e1=upstream, e2=eh: (e1, e2) if t >= 10 else (None, None), rec_all, silenced_idx=inh_nodes)

        r_p_int = tr_int[-2:].mean(axis=0)[:n_p]
        r_i_int = tr_int[-2:].mean(axis=0)[n_p:]
        r_p_ko = tr_ko[-2:].mean(axis=0)[:n_p]

        m_int = float(r_p_int.mean())
        m_ko = float(r_p_ko.mean())
        gain_ratio = m_ko / max(m_int, 0.1)
        act_int = float(np.mean(r_p_int > 5.0))
        act_ko = float(np.mean(r_p_ko > 5.0))
        sp_int = _treves_rolls_sparseness(r_p_int)
        sp_ko = _treves_rolls_sparseness(r_p_ko)
        inh_hz = float(r_i_int.mean())
        exp_ratio = float(n_p) / max(len(upstream), 1)

        if n_p >= 400 and gain_ratio >= 1.40 and act_int <= 0.45:
            cls = "sparse_high_dim_expander"
        elif gain_ratio >= 1.20:
            cls = "divisive_gain_normaliser"
        else:
            cls = "weak_or_local_feedback"

        out.append({
            "id": inh["id"],
            "n_inh": inh["n_inh"],
            "n_partners": inh["n_partners"],
            "n_upstream": len(upstream),
            "expansion_ratio": round(exp_ratio, 2),
            "intact_partner_mean_hz": round(m_int, 2),
            "ko_partner_mean_hz": round(m_ko, 2),
            "ko_gain_explosion_ratio": round(gain_ratio, 2),
            "inh_hub_rate_hz": round(inh_hz, 2),
            "intact_active_frac": round(act_int, 4),
            "ko_active_frac": round(act_ko, 4),
            "intact_sparseness": round(sp_int, 4),
            "ko_sparseness": round(sp_ko, 4),
            "dynamical_class": cls,
        })
    return out


def probe_ring_communities(oracle: BlindConnectomeOracle, rings: List[dict]) -> List[dict]:
    """2C: 8-sector equal-size spectral-angle stimulation -> PCA S^1 fidelity & downstream phase tuning."""
    out = []
    n_sec = 8
    sector_angles = np.linspace(-np.pi, np.pi, n_sec, endpoint=False) + np.pi / n_sec
    X_sin = np.column_stack([np.ones(n_sec), np.cos(sector_angles), np.sin(sector_angles)])

    W_exc = oracle.W_out.maximum(0.0)
    for ring in rings:
        nodes = np.array(ring["nodes"], dtype=np.int32)
        angs = np.array(ring["spectral_angles_rad"], dtype=np.float64)
        out_exc = np.asarray(W_exc[nodes, :].sum(axis=0)).ravel()
        out_exc[nodes] = 0.0
        down = np.argsort(-out_exc)[:120]
        down = down[out_exc[down] > 2.0].astype(np.int32)
        rec_all = np.concatenate([nodes, down])
        n_r = len(nodes)

        order = np.argsort(angs)
        wedges = np.array_split(order, n_sec)

        R_drive = np.zeros((n_sec, n_r), dtype=np.float64)
        R_post = np.zeros((n_sec, n_r), dtype=np.float64)
        D_drive = np.zeros((n_sec, len(down)), dtype=np.float64)
        wedge_phi = np.zeros(n_sec, dtype=np.float64)

        for s in range(n_sec):
            w_idx = wedges[s]
            stim_nodes = nodes[w_idx]
            wedge_phi[s] = float(np.arctan2(np.mean(np.sin(angs[w_idx])), np.mean(np.cos(angs[w_idx]))))
            if len(stim_nodes) == 0:
                continue
            eh = np.full(len(stim_nodes), 130.0, dtype=np.float32)
            tr = oracle.run_ode(
                160, 10,
                lambda t, e1=stim_nodes, e2=eh: (e1, e2) if (10 <= t < 60) else (None, None),
                rec_all,
            )
            R_drive[s] = tr[3:6, :n_r].mean(axis=0)
            R_post[s] = tr[10:15, :n_r].mean(axis=0)
            if len(down) > 0:
                D_drive[s] = tr[3:6, n_r:].mean(axis=0)

        Rc = R_drive - R_drive.mean(axis=0, keepdims=True)
        _, sv, vt = np.linalg.svd(Rc, full_matrices=False)
        tot_var = float(np.sum(sv ** 2)) + 1e-9
        pca_2d_var = float(np.sum(sv[:2] ** 2) / tot_var) if len(sv) >= 2 else 0.0
        coords = Rc @ vt[:2].T if len(sv) >= 2 else np.zeros((n_sec, 2))
        rads = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2) + 1e-9
        pca_rad_conc = float(max(0.0, 1.0 - np.std(rads) / (np.mean(rads) + 1e-9)))
        decoded_ang = np.arctan2(coords[:, 1], coords[:, 0])
        circ_corr = max(_circular_corr(sector_angles, decoded_ang), _circular_corr(wedge_phi, decoded_ang))

        mean_drive = float(R_drive.mean())
        mean_post = float(R_post.mean())
        bump_persist = mean_post / max(mean_drive, 1e-3)

        X_dec = np.column_stack([np.ones(n_sec), np.cos(decoded_ang), np.sin(decoded_ang)])
        tuned_count = 0
        best_r2s = []
        tuned_nodes = []
        for j in range(len(down)):
            y = D_drive[:, j]
            mod_depth = float(y.max() - y.min())
            if mod_depth < 8.0:
                continue
            best_r2, best_pref = 0.0, 0.0
            for X_mat in (X_sin, X_dec):
                coef, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
                pred = X_mat @ coef
                r2 = 1.0 - float(np.sum((y - pred) ** 2)) / (float(np.sum((y - y.mean()) ** 2)) + 1e-9)
                if r2 > best_r2:
                    best_r2 = r2
                    best_pref = float(np.arctan2(coef[2], coef[1]))
            if best_r2 >= 0.72:
                tuned_count += 1
                best_r2s.append(best_r2)
                tuned_nodes.append({"node": int(down[j]), "r2": round(best_r2, 3), "mod_hz": round(mod_depth, 1), "pref_phase_rad": round(best_pref, 3)})

        tuned_nodes.sort(key=lambda x: -x["mod_hz"])
        if circ_corr >= 0.75 and tuned_count >= 3:
            cls = "s1_ring_with_phase_readout"
        elif circ_corr >= 0.65 and pca_2d_var >= 0.40:
            cls = "s1_topographic_ring"
        else:
            cls = "non_circular_or_weak_ring"

        out.append({
            "id": ring["id"],
            "n_nodes": ring["n_nodes"],
            "ring_score": ring["ring_score"],
            "pca_2d_var_frac": round(pca_2d_var, 4),
            "pca_rad_conc": round(pca_rad_conc, 4),
            "circular_tracking_corr": round(circ_corr, 4),
            "mean_drive_hz": round(mean_drive, 2),
            "mean_post_100ms_hz": round(mean_post, 2),
            "bump_persist_ratio": round(bump_persist, 4),
            "n_phase_tuned_downstream": tuned_count,
            "mean_tuned_sin_r2": round(float(np.mean(best_r2s)), 4) if best_r2s else 0.0,
            "top_tuned_downstream": tuned_nodes[:10],
            "decoded_sector_angles_rad": [round(float(a), 4) for a in decoded_ang],
            "dynamical_class": cls,
        })
    return out


def probe_module_interactions(oracle: BlindConnectomeOracle, mods: List[dict]) -> dict:
    """2D: Exhaustive M x M blind cross-module causal interaction matrix (Vetoes & Synergies)."""
    M = len(mods)
    # Build combined readout index array across all modules' out_nodes
    all_out = np.unique(np.concatenate([np.array(m["out_nodes"], dtype=np.int32) for m in mods]))
    out_map = {int(n): i for i, n in enumerate(all_out)}
    mod_out_loc = [np.array([out_map[int(n)] for n in m["out_nodes"]], dtype=np.int32) for m in mods]
    mod_in_arr = [np.array(m["in_nodes"], dtype=np.int32) for m in mods]
    mod_port_sets = [set(m["input_port_ids"]) for m in mods]

    # Solo responses: solo[src_mod, target_mod]
    solo = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        eh = np.full(len(mod_in_arr[i]), 160.0, dtype=np.float32)
        tr = oracle.run_ode(120, 30, lambda t, e1=mod_in_arr[i], e2=eh: (e1, e2) if t >= 10 else (None, None), all_out)
        r_end = tr[-2:].mean(axis=0)
        for k in range(M):
            solo[i, k] = float(r_end[mod_out_loc[k]].mean())

    # Pairwise simultaneous stimulation across all M*(M-1)/2 pairs
    pair_resp = np.zeros((M, M), dtype=np.float64)  # pair_resp[target_i, co_driver_j] = y_i(u_i, u_j)
    for i in range(M):
        pair_resp[i, i] = solo[i, i]
    for i in range(M):
        for j in range(i + 1, M):
            comb = np.unique(np.concatenate([mod_in_arr[i], mod_in_arr[j]]))
            eh = np.full(len(comb), 160.0, dtype=np.float32)
            tr = oracle.run_ode(120, 30, lambda t, e1=comb, e2=eh: (e1, e2) if t >= 10 else (None, None), all_out)
            r_end = tr[-2:].mean(axis=0)
            pair_resp[i, j] = float(r_end[mod_out_loc[i]].mean())
            pair_resp[j, i] = float(r_end[mod_out_loc[j]].mean())

    # Identify significant causal vetoes (j -| i) and nonlinear synergies (j ->+ i)
    ratio_mat = np.ones((M, M), dtype=np.float64)
    vetoes = []
    synergies = []
    for i in range(M):
        base_i = solo[i, i]
        if base_i < 15.0:
            continue
        for j in range(M):
            if i == j or len(mod_port_sets[i] & mod_port_sets[j]) > 0:
                continue
            r_ij = pair_resp[i, j] / max(base_i, 1e-6)
            ratio_mat[i, j] = r_ij
            if r_ij <= 0.80 and solo[j, i] <= 0.35 * base_i:
                vetoes.append({
                    "suppressor": mods[j]["id"],
                    "target": mods[i]["id"],
                    "target_solo_hz": round(base_i, 2),
                    "suppressor_on_target_solo_hz": round(solo[j, i], 2),
                    "joint_target_hz": round(pair_resp[i, j], 2),
                    "suppression_pct": round((1.0 - r_ij) * 100.0, 1),
                })
            elif r_ij >= 1.20 and pair_resp[i, j] > (base_i + solo[j, i] + 10.0):
                synergies.append({
                    "enhancer": mods[j]["id"],
                    "target": mods[i]["id"],
                    "target_solo_hz": round(base_i, 2),
                    "enhancer_on_target_solo_hz": round(solo[j, i], 2),
                    "joint_target_hz": round(pair_resp[i, j], 2),
                    "boost_pct": round((r_ij - 1.0) * 100.0, 1),
                })

    vetoes.sort(key=lambda x: -x["suppression_pct"])
    synergies.sort(key=lambda x: -x["boost_pct"])
    return {
        "module_ids": [m["id"] for m in mods],
        "solo_matrix_hz": np.round(solo, 2).tolist(),
        "joint_ratio_matrix": np.round(ratio_mat, 3).tolist(),
        "discovered_vetoes": vetoes,
        "discovered_synergies": synergies,
    }


def main():
    t0 = time.time()
    print("=" * 94)
    print("  STAGE 2: Strictly Blind Dynamical Topology & Causal Interaction Discovery (ZERO Labels)")
    print("=" * 94, flush=True)

    s1 = json.loads((RESULTS_DIR / "stage1_blind_circuits.json").read_text())
    oracle = BlindConnectomeOracle()

    rec_res = probe_recurrent_cores(oracle, s1["recurrent_cores"])
    n_pers = sum(1 for r in rec_res if r["dynamical_class"] == "persistent_bistable_attractor")
    print(f"  [2A] REC_* Persistence Assay: {n_pers}/{len(rec_res)} Persistent Bistable Attractors discovered!", flush=True)
    for r in [x for x in rec_res if x["dynamical_class"] == "persistent_bistable_attractor"][:5]:
        print(f"       {r['id']} (n={r['n_nodes']}, rho={r['rho_signed']}): gap=+{r['hysteresis_gap_hz']:.1f} Hz, thr={r['switch_threshold_hz']} Hz", flush=True)

    inh_res = probe_inhibitory_loops(oracle, s1["inhibitory_loops"])
    n_exp = sum(1 for h in inh_res if h["dynamical_class"] == "sparse_high_dim_expander")
    n_norm = sum(1 for h in inh_res if h["dynamical_class"] == "divisive_gain_normaliser")
    print(f"  [2B] INH_* Gain-Control Assay: {n_exp} Sparse High-Dim Expanders, {n_norm} Divisive Gain Normalisers", flush=True)
    for h in sorted(inh_res, key=lambda x: -x["ko_gain_explosion_ratio"])[:5]:
        print(f"       {h['id']} ({h['n_inh']} inh <-> {h['n_partners']}p): KO gain={h['ko_gain_explosion_ratio']:.2f}x, act={h['intact_active_frac']*100:.1f}%->{h['ko_active_frac']*100:.1f}%, class={h['dynamical_class']}", flush=True)

    ring_res = probe_ring_communities(oracle, s1["ring_communities"])
    n_r_ph = sum(1 for g in ring_res if g["dynamical_class"] == "s1_ring_with_phase_readout")
    n_r_top = sum(1 for g in ring_res if g["dynamical_class"] == "s1_topographic_ring")
    print(f"  [2C] RING_* S^1 Manifold Assay: {n_r_ph} S^1 Rings w/ Phase Readout, {n_r_top} Topographic Rings", flush=True)
    for g in sorted(ring_res, key=lambda x: (-x["n_phase_tuned_downstream"], -x["circular_tracking_corr"]))[:5]:
        print(f"       {g['id']} (n={g['n_nodes']}): circ_r={g['circular_tracking_corr']:.3f}, pca2D={g['pca_2d_var_frac']*100:.1f}%, tuned_down={g['n_phase_tuned_downstream']} (R^2={g['mean_tuned_sin_r2']:.3f}), persist={g['bump_persist_ratio']:.2f}", flush=True)

    mod_inter = probe_module_interactions(oracle, s1["sensorimotor_modules"])
    print(f"  [2D] MOD_* 16x16 Causal Matrix: {len(mod_inter['discovered_vetoes'])} Vetoes, {len(mod_inter['discovered_synergies'])} Super-Additive Synergies", flush=True)
    for v in mod_inter["discovered_vetoes"][:6]:
        print(f"       VETO: {v['suppressor']} -| {v['target']} : {v['target_solo_hz']:.1f} -> {v['joint_target_hz']:.1f} Hz (-{v['suppression_pct']:.1f}%)", flush=True)
    for s in mod_inter["discovered_synergies"][:4]:
        print(f"       SYNERGY: {s['enhancer']} ->+ {s['target']} : {s['target_solo_hz']:.1f} -> {s['joint_target_hz']:.1f} Hz (+{s['boost_pct']:.1f}%)", flush=True)

    payload = {
        "recurrent_topology": rec_res,
        "inhibitory_topology": inh_res,
        "ring_topology": ring_res,
        "module_interactions": mod_inter,
        "summary": {
            "n_persistent_bistable_attractors": n_pers,
            "n_sparse_high_dim_expanders": n_exp,
            "n_divisive_gain_normalisers": n_norm,
            "n_s1_rings_with_phase_readout": n_r_ph,
            "n_s1_topographic_rings": n_r_top,
            "n_causal_vetoes": len(mod_inter["discovered_vetoes"]),
            "n_causal_synergies": len(mod_inter["discovered_synergies"]),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "stage2_blind_topology.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"  Saved {out_path} in {payload['elapsed_s']:.2f}s")
    print("=" * 94)


if __name__ == "__main__":
    main()
