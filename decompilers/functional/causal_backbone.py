#!/usr/bin/env python3
"""Automated Causal Circuit Discovery & Minimal Backbone Extractor on the 139,255-Neuron ODE.

Uses the fast, noise-free deterministic 139,255-neuron ODE (`FlyBrainODE` v9) to automatically
discover the minimal named FlyWire-783 cell-type backbone that is BOTH causally necessary
(knocking it out breaks the intact brain's behaviour) AND causally sufficient (isolating ONLY
those cell types reproduces the behaviour when the other ~138,000 interior neurons are silenced).

Tested across 4 canonical bilateral / decision-arbitration circuits:
  1. `sez_feeding_veto`         : Sugar + Bitter GRNs -> proboscis MNs (feeding & bitter veto)
  2. `bilateral_looming_escape` : Unilateral LC4+LPLC2 L/R -> DNp02/04/11 L/R (lateralised takeoff)
  3. `bilateral_odour_steering` : Unilateral appetitive ORN L/R -> DNa01/02 L/R + desc L/R
  4. `antennal_grooming`        : Bilateral/unilateral JO-C/E + bristles -> grooming DNs

Outputs: `functional/discovered_backbones.json`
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
OUT_DIR = REPO_ROOT / "results" / "functional"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NT_LABELS = ("ACh(+)", "GABA(-)", "Glut(-)", "DA", "OCT", "SER", "UNK")


def build_4_canonical_circuits(meta: dict) -> Dict[str, dict]:
    """Define ONLY the sensory inputs & command outputs for 4 canonical circuits (zero internal hints!)."""
    sc, cc, sub, pt, sd = (meta[k] for k in ("super_class", "class", "sub_class", "primary_type", "side"))

    sugar_grn = np.flatnonzero((cc == "gustatory") & (sub == "sugar/water")).astype(np.int32)
    bitter_grn = np.flatnonzero((cc == "gustatory") & (sub == "bitter")).astype(np.int32)
    prob_mn = np.flatnonzero((sc == "motor") & (sub == "proboscis_motor_neuron")).astype(np.int32)
    haus_mn = np.flatnonzero((sc == "motor") & (sub == "haustellum_motor_neuron")).astype(np.int32)

    lc4_lplc2_L = np.flatnonzero(np.isin(pt, ["LC4", "LPLC2"]) & (sd == "left")).astype(np.int32)
    lc4_lplc2_R = np.flatnonzero(np.isin(pt, ["LC4", "LPLC2"]) & (sd == "right")).astype(np.int32)
    dn_esc_L = np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"]) & (sd == "left")).astype(np.int32)
    dn_esc_R = np.flatnonzero(np.isin(pt, ["DNp02", "DNp04", "DNp11"]) & (sd == "right")).astype(np.int32)

    olf_app_t = ["ORN_DM1", "ORN_DM2", "ORN_DM3", "ORN_DM4", "ORN_VA2", "ORN_VM2", "ORN_VM5d", "ORN_VM7d", "ORN_DM5", "ORN_DM6"]
    orn_L = np.flatnonzero((sc == "sensory") & np.isin(pt, olf_app_t) & (sd == "left")).astype(np.int32)
    orn_R = np.flatnonzero((sc == "sensory") & np.isin(pt, olf_app_t) & (sd == "right")).astype(np.int32)
    dna_L = np.flatnonzero(np.isin(pt, ["DNa01", "DNa02"]) & (sd == "left")).astype(np.int32)
    dna_R = np.flatnonzero(np.isin(pt, ["DNa01", "DNa02"]) & (sd == "right")).astype(np.int32)

    groom_L = np.flatnonzero((sc == "sensory") & (np.isin(pt, ["JO-C", "JO-E"]) | (sub == "grooming")) & (sd == "left")).astype(np.int32)
    groom_R = np.flatnonzero((sc == "sensory") & (np.isin(pt, ["JO-C", "JO-E"]) | (sub == "grooming")) & (sd == "right")).astype(np.int32)
    dn_grm_L = np.flatnonzero(np.isin(pt, ["DNb06", "DNg35", "DNg84", "DNg29"]) & (sd == "left")).astype(np.int32)
    dn_grm_R = np.flatnonzero(np.isin(pt, ["DNb06", "DNg35", "DNg84", "DNg29"]) & (sd == "right")).astype(np.int32)

    return {
        "sez_feeding_veto": {
            "description": "Sugar GRN activation & bitter GRN feeding veto -> proboscis MNs",
            "inputs": {"sugar": sugar_grn, "bitter": bitter_grn},
            "targets": {"proboscis_MN": prob_mn, "haustellum_MN": haus_mn},
            "primary_targets": ["proboscis_MN"],
            "conditions": {
                "sugar_200": {"sugar": 200.0},
                "sugar_bitter_200": {"sugar": 200.0, "bitter": 200.0},
                "bitter_200": {"bitter": 200.0},
            },
            "veto_pair": ("sugar_200", "sugar_bitter_200", "proboscis_MN"),
        },
        "bilateral_looming_escape": {
            "description": "Unilateral & bilateral LC4+LPLC2 visual looming -> lateralised DNp02/04/11 takeoff",
            "inputs": {"loom_L": lc4_lplc2_L, "loom_R": lc4_lplc2_R},
            "targets": {"DN_escape_L": dn_esc_L, "DN_escape_R": dn_esc_R},
            "primary_targets": ["DN_escape_L", "DN_escape_R"],
            "conditions": {
                "loom_L_200": {"loom_L": 200.0},
                "loom_R_200": {"loom_R": 200.0},
                "loom_both_200": {"loom_L": 200.0, "loom_R": 200.0},
            },
        },
        "bilateral_odour_steering": {
            "description": "Unilateral & bilateral appetitive ORNs -> bilateral DNa01/02 steering commands",
            "inputs": {"odour_L": orn_L, "odour_R": orn_R},
            "targets": {"DNa01_02_L": dna_L, "DNa01_02_R": dna_R},
            "primary_targets": ["DNa01_02_L", "DNa01_02_R"],
            "conditions": {
                "odour_L_200": {"odour_L": 200.0},
                "odour_R_200": {"odour_R": 200.0},
                "odour_both_200": {"odour_L": 200.0, "odour_R": 200.0},
            },
        },
        "antennal_grooming": {
            "description": "Unilateral & bilateral JO-C/E + grooming bristles -> antennal grooming DNs",
            "inputs": {"groom_L": groom_L, "groom_R": groom_R},
            "targets": {"DN_groom_L": dn_grm_L, "DN_groom_R": dn_grm_R},
            "primary_targets": ["DN_groom_L", "DN_groom_R"],
            "conditions": {
                "groom_L_200": {"groom_L": 200.0},
                "groom_R_200": {"groom_R": 200.0},
                "groom_both_200": {"groom_L": 200.0, "groom_R": 200.0},
            },
        },
    }


def run_v9_condition(
    brain: object,
    inputs: Dict[str, np.ndarray],
    cond_hz: Dict[str, float],
    targets: Dict[str, np.ndarray],
    mod_gain: np.ndarray | None = None,
    dur_ms: int = 200,
    return_all_rates: bool = False,
) -> Tuple[Dict[str, float], np.ndarray | None]:
    """Run deterministic 139k v9 ODE on one optogenetic condition; return mean target Hz (+ optional all-139k rates)."""
    v5 = brain.v5
    prev_gain = v5.mod_gain.copy()
    try:
        if mod_gain is not None:
            v5.mod_gain[:] = mod_gain
        else:
            v5.mod_gain[:] = 1.0
        v5.sync_mod_gain()
        v5.reset()

        idx_l, hz_l = [], []
        for k, hz in cond_hz.items():
            if hz > 0.0 and len(inputs[k]) > 0:
                idx_l.append(inputs[k])
                hz_l.append(np.full(len(inputs[k]), float(hz), dtype=np.float32))
        ext_idx = np.ascontiguousarray(np.concatenate(idx_l), dtype=np.int32) if idx_l else None
        ext_hz = np.ascontiguousarray(np.concatenate(hz_l), dtype=np.float32) if hz_l else None
        zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)

        if return_all_rates:
            rec_idx = np.arange(v5.n, dtype=np.int32)
        else:
            rec_idx = np.ascontiguousarray(np.unique(np.concatenate(list(targets.values()))), dtype=np.int32)
        rmap = {int(g): i for i, g in enumerate(rec_idx)}
        rbuf = np.zeros(len(rec_idx), dtype=np.float32)
        rsum = np.zeros(len(rec_idx), dtype=np.float64)

        for _ in range(dur_ms):
            v5.step_raw(zero_s, ext_idx=ext_idx, ext_hz=ext_hz)
            v5._lib.fp_get_rates(v5._h, len(rec_idx), rec_idx.ctypes.data_as(v5._pi32), rbuf.ctypes.data_as(v5._pf32))
            rsum += rbuf
        hz_arr = (rsum / float(dur_ms)) * 1000.0
        t_hz = {
            k: round(float(np.mean([hz_arr[rmap[int(j)]] for j in arr])), 3) if len(arr) else 0.0
            for k, arr in targets.items()
        }
        return t_hz, (hz_arr if return_all_rates else None)
    finally:
        v5.mod_gain[:] = prev_gain
        v5.sync_mod_gain()


def discover_circuit_backbone(
    name: str,
    spec: dict,
    brain: object,
    net: ShiuNetwork,
    meta: dict,
    n_cand_types: int = 55,
    max_backbone_types: int = 35,
) -> dict:
    """Automatically discover the minimal necessary & sufficient named cell-type backbone."""
    t0 = time.time()
    n = net.n
    pt = meta["primary_type"]
    cl = meta["class"]
    hl = meta["hemilineage"]
    nt = meta["neuron_nt"]
    sd = meta["side"]

    inputs = spec["inputs"]
    targets = spec["targets"]
    prim = spec["primary_targets"]
    conds = spec["conditions"]

    in_all = np.unique(np.concatenate(list(inputs.values()))).astype(np.int32)
    tgt_all = np.unique(np.concatenate(list(targets.values()))).astype(np.int32)
    excluded = np.zeros(n, dtype=bool)
    excluded[in_all] = True
    excluded[tgt_all] = True

    # 1. Baseline intact 139,255-neuron deterministic rollout across all conditions
    base_resp: Dict[str, Dict[str, float]] = {}
    max_rate = np.zeros(n, dtype=np.float64)
    for cname, chz in conds.items():
        thz, all_r = run_v9_condition(brain, inputs, chz, targets, dur_ms=200, return_all_rates=True)
        base_resp[cname] = thz
        max_rate = np.maximum(max_rate, all_r)

    def resp_vec(resp_dict: Dict[str, Dict[str, float]]) -> np.ndarray:
        return np.array([resp_dict[c][t] for c in conds for t in prim], dtype=np.float64)

    base_vec = resp_vec(base_resp)
    base_norm = float(np.linalg.norm(base_vec)) + 1e-9

    # 2. Bidirectional 5-hop structural + dynamical flux (forward from inputs x backward from targets)
    #    Catches deep 4-5 hop sensory->ALPN->LH/SMP->CRE/LAL->DN pathways as well as short 1-2 hop relays!
    W_abs = np.abs(net.W_csc).tocsr()    # W_abs[post, pre]
    W_abs_T = W_abs.T.tocsr()            # W_abs_T[pre, post]
    act_w = (max_rate > 1.0).astype(np.float64)

    # Backward reachability from targets (up to 5 hops)
    b_cur = np.zeros(n, dtype=np.float64)
    for tname in prim:
        b_cur[targets[tname]] = 1.0 / max(len(targets[tname]), 1)
    b_acc = np.zeros(n, dtype=np.float64)
    for hop_w in (1.0, 0.55, 0.35, 0.25, 0.18):
        b_cur = np.asarray(b_cur @ W_abs).ravel()
        b_norm = b_cur / (b_cur.max() + 1e-9)
        b_acc += hop_w * b_norm
        b_cur = b_norm * act_w

    # Forward reachability from inputs (up to 5 hops)
    f_cur = np.zeros(n, dtype=np.float64)
    f_cur[in_all] = 1.0 / max(len(in_all), 1)
    f_acc = np.zeros(n, dtype=np.float64)
    for hop_w in (1.0, 0.65, 0.45, 0.30, 0.20):
        f_cur = np.asarray(f_cur @ W_abs_T).ravel()
        f_norm = f_cur / (f_cur.max() + 1e-9)
        f_acc += hop_w * f_norm
        f_cur = f_norm * act_w

    # Combine bidirectional betweenness flux (catches upstream ALPN + mid SMP/CRE + downstream LAL!)
    flux_score = max_rate * (b_acc * (0.20 + f_acc))
    flux_score[excluded] = 0.0

    # Group interior neurons by biological cell type (`primary_type`, fallback `class|hemilineage`)
    type_to_idx: Dict[str, List[int]] = {}
    type_flux: Dict[str, float] = {}
    active_int = np.flatnonzero((flux_score > 0.0) & (~excluded))
    for i in active_int:
        lbl = str(pt[i]) if str(pt[i]) else f"{cl[i] or 'UNK'}:{hl[i] or 'unk'}"
        type_to_idx.setdefault(lbl, []).append(int(i))
        type_flux[lbl] = type_flux.get(lbl, 0.0) + float(flux_score[i])

    # Top candidate cell types by bidirectional flux (scan 90 to span full multi-hop depth!)
    cand_types = sorted(type_flux.keys(), key=lambda k: -type_flux[k])[:max(n_cand_types, 90)]

    # 3. Exact deterministic single-type knockout screen (causality test!)
    ko_records = []
    mg = np.ones(n, dtype=np.float32)
    for tlbl in cand_types:
        idx_arr = np.array(type_to_idx[tlbl], dtype=np.int32)
        mg[:] = 1.0
        mg[idx_arr] = 0.0
        ko_r = {cname: run_v9_condition(brain, inputs, chz, targets, mod_gain=mg, dur_ms=160)[0] for cname, chz in conds.items()}
        ko_vec = resp_vec(ko_r)
        diff_vec = ko_vec - base_vec  # negative = excitatory relay (KO drops output); positive = inhibitory gate (KO disinhibits!)
        l2_effect = float(np.linalg.norm(diff_vec) / base_norm)
        signed_sum = float(diff_vec.sum())

        # Extra check for veto modulation (e.g. bitter veto)
        veto_shift = 0.0
        if "veto_pair" in spec:
            c_base, c_veto, pt_k = spec["veto_pair"]
            base_drop = base_resp[c_base][pt_k] - base_resp[c_veto][pt_k]
            ko_drop = ko_r[c_base][pt_k] - ko_r[c_veto][pt_k]
            veto_shift = float(base_drop - ko_drop)  # > 0 means KO reduced bitter suppression -> causal bitter veto!

        nt_mode = int(np.bincount(nt[idx_arr]).argmax())
        n_l = int(np.sum(sd[idx_arr] == "left"))
        n_r = int(np.sum(sd[idx_arr] == "right"))
        if abs(veto_shift) > 1.5 and veto_shift > 0:
            role = "INH_VETO"
        elif signed_sum > 0.5:
            role = "INH_GATE"
        elif signed_sum < -0.5:
            role = "EXC_RELAY"
        else:
            role = "WEAK"

        ko_records.append({
            "cell_type": tlbl,
            "n_neurons": int(len(idx_arr)),
            "n_left": n_l,
            "n_right": n_r,
            "nt": NT_LABELS[nt_mode] if 0 <= nt_mode < len(NT_LABELS) else "UNK",
            "role": role,
            "ko_l2_effect": round(l2_effect, 4),
            "ko_signed_hz_sum": round(signed_sum, 2),
            "veto_shift_hz": round(veto_shift, 2),
            "flux_score": round(type_flux[tlbl], 2),
            "indices": idx_arr.tolist(),
        })

    # Rank causal types by true empirical knockout impact (plus veto shift bonus for veto circuits)
    ko_records.sort(key=lambda r: -(r["ko_l2_effect"] + 0.015 * max(0.0, r["veto_shift_hz"])))

    # 4. Minimal Sufficient Backbone Sweep (silence ALL ~138,000 other interior neurons!)
    #    Test k = 0 (monosynaptic only) -> k = 1, 2, 4, 6, 10, 15, 20, 25, 35
    #    AND test collective necessity (silence ONLY the k backbone types in the intact brain!)
    ks = [0, 1, 2, 4, 6, 10, 15, 20, 25, min(max_backbone_types, len(ko_records))]
    ks = sorted(set(k for k in ks if k <= len(ko_records)))

    curve = []
    chosen_k = ks[-1]
    for k in ks:
        bb_idx = np.unique(np.concatenate([np.array(r["indices"], dtype=np.int32) for r in ko_records[:k]])) if k > 0 else np.empty(0, dtype=np.int32)

        # (a) Sufficiency: keep ONLY inputs + targets + backbone (silence all other ~138k neurons!)
        mg_iso = np.zeros(n, dtype=np.float32)
        mg_iso[in_all] = 1.0
        mg_iso[tgt_all] = 1.0
        if len(bb_idx) > 0:
            mg_iso[bb_idx] = 1.0
        iso_r = {cname: run_v9_condition(brain, inputs, chz, targets, mod_gain=mg_iso, dur_ms=200)[0] for cname, chz in conds.items()}
        iso_vec = resp_vec(iso_r)
        suf_rel_err = float(np.linalg.norm(iso_vec - base_vec) / base_norm)
        suf_r = float(np.corrcoef(base_vec, iso_vec)[0, 1]) if (iso_vec.std() > 1e-6 and base_vec.std() > 1e-6) else 0.0
        suf_ratio = float(iso_vec.sum() / max(base_vec.sum(), 1e-9))

        # (b) Collective Necessity: silence ONLY bb_idx in the otherwise intact 139,255-neuron brain!
        mg_ko = np.ones(n, dtype=np.float32)
        if len(bb_idx) > 0:
            mg_ko[bb_idx] = 0.0
        ko_r = {cname: run_v9_condition(brain, inputs, chz, targets, mod_gain=mg_ko, dur_ms=200)[0] for cname, chz in conds.items()}
        ko_vec = resp_vec(ko_r)
        nec_drop = float(np.linalg.norm(ko_vec - base_vec) / base_norm)
        nec_ratio = float(ko_vec.sum() / max(base_vec.sum(), 1e-9))

        curve.append({
            "k_types": k,
            "n_backbone_neurons": int(len(bb_idx)),
            "sufficiency_r": round(suf_r, 4),
            "sufficiency_rel_err": round(suf_rel_err, 4),
            "sufficiency_frac": round(suf_ratio, 4),
            "necessity_l2_change": round(nec_drop, 4),
            "necessity_remaining_frac": round(nec_ratio, 4),
            "isolated_resp": iso_r,
            "knockout_resp": ko_r,
        })
        if suf_rel_err < 0.18 and suf_r > 0.96 and chosen_k == ks[-1]:
            chosen_k = k

    # Compact summary for printing & saving
    top_types = [{k: v for k, v in r.items() if k != "indices"} for r in ko_records[:20]]
    backbone_indices = np.unique(np.concatenate([np.array(r["indices"], dtype=np.int32) for r in ko_records[:chosen_k]])).tolist() if chosen_k > 0 else []

    print(f"\n[{name}] ({time.time() - t0:.1f}s) — {spec['description']}")
    print(f"  Intact 139k baseline: {base_resp}")
    print("  Top 8 causally discovered FlyWire cell types (single-type knockout in 139k ODE):")
    for r in top_types[:8]:
        extra = f" | veto_shift={r['veto_shift_hz']:+.1f}Hz" if "veto_pair" in spec else ""
        print(f"    {r['cell_type']:18s} ({r['nt']:7s}, n={r['n_neurons']:3d} [{r['n_left']}L/{r['n_right']}R]) | {r['role']:9s} | KO L2={r['ko_l2_effect']*100:5.1f}% (dHz={r['ko_signed_hz_sum']:+6.1f}){extra}")
    print("  Minimal Backbone Sufficiency (isolated) vs. Collective Necessity (KO in intact 139k):")
    for pt_c in curve:
        print(f"    k={pt_c['k_types']:2d} types ({pt_c['n_backbone_neurons']:4d}n) | Isolated: r={pt_c['sufficiency_r']:.4f}, err={pt_c['sufficiency_rel_err']*100:5.1f}%, frac={pt_c['sufficiency_frac']*100:5.1f}% | KO intact: delta={pt_c['necessity_l2_change']*100:5.1f}%, rem={pt_c['necessity_remaining_frac']*100:5.1f}%")

    return {
        "name": name,
        "description": spec["description"],
        "n_inputs": {k: int(len(v)) for k, v in inputs.items()},
        "n_targets": {k: int(len(v)) for k, v in targets.items()},
        "intact_baseline_hz": base_resp,
        "chosen_k_types": chosen_k,
        "n_chosen_neurons": len(backbone_indices),
        "chosen_cell_types": [r["cell_type"] for r in ko_records[:chosen_k]],
        "backbone_indices": backbone_indices,
        "top_causal_cell_types": top_types,
        "sufficiency_necessity_curve": curve,
    }


def main():
    t_all = time.time()
    print("=" * 84)
    print("  Automated Causal Circuit Discovery on the 139,255-Neuron FlyWire-783 ODE")
    print("=" * 84, flush=True)
    net, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    brain = load_full_ode(backend="cpp")
    circuits = build_4_canonical_circuits(meta)

    results = {}
    for name, spec in circuits.items():
        results[name] = discover_circuit_backbone(name, spec, brain, net, meta)

    out_path = OUT_DIR / "discovered_backbones.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved discovered causal backbones to {out_path} in {time.time() - t_all:.1f}s")
    print("=" * 84)


if __name__ == "__main__":
    main()
