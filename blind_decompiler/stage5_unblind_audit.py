#!/usr/bin/env python3
"""STAGE 5: Post-Hoc Unblinding Scientific Audit (`blind_decompiler/stage5_unblind_audit.py`).

ISOLATED AUDIT MODULE: This is the ONLY file in `blind_decompiler/` that reads FlyWire-783
biological annotations (`primary_type`, `super_class`, `class`, `sub_class`, `hemilineage`, `side`)
from `data/flywire_783.npz`, strictly AFTER Stages 1-4 are frozen!

Evaluates TWO core scientific questions:
  1. Independent Rediscovery: Which known biological circuits & canonical algorithms
     (Central Complex EPG/PEN/PFL ring, Mushroom Body APL/KC sparse expander, persistent
     bistable attractors, sensory-motor vetoes) were independently rediscovered blind?
  2. Novel Unannotated Motifs: Which high-confidence bistable attractors, inhibitory
     normalisers, rings, and cross-module vetoes/synergies involve uncharacterized
     central-brain / visual / GNG cell types (genuine bottom-up discovery candidates)?

Outputs: `results/blind/stage5_unblind_audit.json`
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_NPZ = REPO_ROOT / "data" / "flywire_783.npz"
RESULTS_DIR = REPO_ROOT / "results" / "blind"


def _top_counts(arr: np.ndarray, idxs: List[int], k: int = 6) -> List[dict]:
    if not idxs:
        return []
    vals = [str(arr[i]) for i in idxs]
    c = Counter(vals)
    tot = len(idxs)
    return [{"label": lbl, "count": cnt, "pct": round(100.0 * cnt / tot, 1)} for lbl, cnt in c.most_common(k)]


def _fmt_top(items: List[dict], k: int = 4) -> str:
    return ", ".join(f"{x['label']}({x['count']})" for x in items[:k])


def main():
    print("=" * 98)
    print("  STAGE 5: POST-HOC UNBLINDING AUDIT — Mapping Blind Discoveries to FlyWire-783 Anatomy")
    print("=" * 98, flush=True)

    d = np.load(DATA_NPZ, allow_pickle=False)
    ptype = d["primary_type"]
    sclass = d["super_class"]
    nclass = d["class"]
    subclass = d["sub_class"]
    hemi = d["hemilineage"]
    side = d["side"]

    s1 = json.loads((RESULTS_DIR / "stage1_blind_circuits.json").read_text())
    s2 = json.loads((RESULTS_DIR / "stage2_blind_topology.json").read_text())
    s3 = json.loads((RESULTS_DIR / "stage3_symbolic_gp_results.json").read_text())
    s4 = json.loads((RESULTS_DIR / "stage4_adversarial_swapin_results.json").read_text())

    # 1. Unblind Persistent Bistable Attractors (`REC_*`)
    print("\n  [5A] PERSISTENT BISTABLE ATTRACTORS (`REC_*` from Stage 2A):")
    rec_s1 = {r["id"]: r for r in s1["recurrent_cores"]}
    rec_s3 = {r["circuit_id"]: r for r in s3["recurrent_odes"]}
    rec_audit = []
    for r in s2["recurrent_topology"]:
        if r["dynamical_class"] != "persistent_bistable_attractor":
            continue
        nodes = rec_s1[r["id"]]["nodes"]
        pt = _top_counts(ptype, nodes, 5)
        sc = _top_counts(sclass, nodes, 3)
        hl = _top_counts(hemi, nodes, 3)
        sd = _top_counts(side, nodes, 3)
        known_textbook = any(x["label"].startswith(("pC1", "CB0216", "PS061", "CB0910")) for x in pt)
        entry = {
            "id": r["id"],
            "n_nodes": r["n_nodes"],
            "rho_signed": r["rho_signed"],
            "hysteresis_gap_hz": r["hysteresis_gap_hz"],
            "switch_threshold_hz": r["switch_threshold_hz"],
            "top_primary_types": pt,
            "top_super_classes": sc,
            "top_hemilineages": hl,
            "sides": sd,
            "gp_ode": rec_s3[r["id"]]["sympy_expr"] if r["id"] in rec_s3 else None,
            "novel_candidate": not known_textbook,
        }
        rec_audit.append(entry)
        tag = "KNOWN_ATTRACTOR" if known_textbook else "NOVEL_CANDIDATE"
        print(f"       {r['id']} (n={r['n_nodes']:2d}, gap=+{r['hysteresis_gap_hz']:5.1f} Hz) [{tag}] -> types: {_fmt_top(pt)} | hemi: {_fmt_top(hl, 2)}")

    # 2. Unblind Inhibitory Feedback Loops (`INH_*`)
    print("\n  [5B] SPARSE HIGH-DIM EXPANDERS & GAIN NORMALISERS (`INH_*` from Stage 2B):")
    inh_s1 = {h["id"]: h for h in s1["inhibitory_loops"]}
    inh_s3 = {h["circuit_id"]: h for h in s3["inhibitory_laws"]}
    inh_audit = []
    for h in sorted(s2["inhibitory_topology"], key=lambda x: -x["ko_gain_explosion_ratio"]):
        if h["dynamical_class"] == "weak_or_local_feedback":
            continue
        hs1 = inh_s1[h["id"]]
        pt_inh = _top_counts(ptype, hs1["inh_nodes"], 5)
        pt_par = _top_counts(ptype, hs1["partner_nodes"], 5)
        nc_par = _top_counts(nclass, hs1["partner_nodes"], 3)
        pt_up = _top_counts(ptype, hs1["upstream_nodes"], 4)
        is_mb = any("APL" in x["label"] for x in pt_inh) or any("Kenyon" in x["label"] for x in nc_par)
        entry = {
            "id": h["id"],
            "dynamical_class": h["dynamical_class"],
            "ko_gain_explosion_ratio": h["ko_gain_explosion_ratio"],
            "intact_active_frac": h["intact_active_frac"],
            "ko_active_frac": h["ko_active_frac"],
            "inh_hub_types": pt_inh,
            "partner_classes": nc_par,
            "partner_types": pt_par,
            "upstream_types": pt_up,
            "gp_law": inh_s3[h["id"]]["sympy_expr"] if h["id"] in inh_s3 else None,
            "is_textbook_mb_apl_kc": is_mb,
            "novel_candidate": not is_mb,
        }
        inh_audit.append(entry)
        tag = "REDISCOVERED_MB_APL_KC" if is_mb else "NOVEL_GAIN_HUB"
        print(f"       {h['id']} ({h['dynamical_class']}, KO={h['ko_gain_explosion_ratio']:.2f}x) [{tag}]")
        print(f"              inh={_fmt_top(pt_inh)} | partners={_fmt_top(nc_par, 2)} ({_fmt_top(pt_par, 3)}) | up={_fmt_top(pt_up, 3)}")

    # 3. Unblind S^1 Ring Communities (`RING_*`)
    print("\n  [5C] SPECTRAL S^1 CIRCULAR / RING COMMUNITIES (`RING_*` from Stage 2C):")
    ring_s1 = {r["id"]: r for r in s1["ring_communities"]}
    ring_s3 = {r["circuit_id"]: r for r in s3["ring_phase_laws"]}
    ring_audit = []
    for g in sorted(s2["ring_topology"], key=lambda x: (-x["n_phase_tuned_downstream"], -x["circular_tracking_corr"])):
        if g["circular_tracking_corr"] < 0.65 and g["n_phase_tuned_downstream"] == 0:
            continue
        gs1 = ring_s1[g["id"]]
        pt_ring = _top_counts(ptype, gs1["nodes"], 6)
        nc_ring = _top_counts(nclass, gs1["nodes"], 3)
        down_ids = [x["node"] for x in g["top_tuned_downstream"]]
        pt_down = _top_counts(ptype, down_ids, 6)
        is_cx = any(x["label"].startswith(("EPG", "PEN", "PEG", "Delta7", "PFL", "PFN", "hDelta", "FC")) for x in pt_ring) or any("CX" in x["label"] for x in nc_ring)
        gp_info = ring_s3.get(g["id"])
        gp_node_type = str(ptype[gp_info["readout_node"]]) if gp_info else None
        entry = {
            "id": g["id"],
            "n_nodes": g["n_nodes"],
            "dynamical_class": g["dynamical_class"],
            "circular_tracking_corr": g["circular_tracking_corr"],
            "pca_2d_var_frac": g["pca_2d_var_frac"],
            "n_phase_tuned_downstream": g["n_phase_tuned_downstream"],
            "mean_tuned_sin_r2": g["mean_tuned_sin_r2"],
            "ring_classes": nc_ring,
            "ring_types": pt_ring,
            "phase_tuned_downstream_types": pt_down,
            "gp_readout_node_type": gp_node_type,
            "gp_phase_law": gp_info["sympy_expr"] if gp_info else None,
            "is_textbook_central_complex": is_cx,
        }
        ring_audit.append(entry)
        tag = "REDISCOVERED_CX_COMPASS" if is_cx else "TOPOGRAPHIC_RING_MANIFOLD"
        print(f"       {g['id']} (n={g['n_nodes']:3d}, circ_r={g['circular_tracking_corr']:.3f}, tuned={g['n_phase_tuned_downstream']:2d}) [{tag}]")
        print(f"              ring={_fmt_top(pt_ring, 5)} | tuned_down={_fmt_top(pt_down, 4)}" + (f" | GP({gp_node_type}): {gp_info['sympy_expr']}" if gp_info else ""))

    # 4. Unblind Sensorimotor Modules (`MOD_*`), Causal Vetoes, Synergies, and Live Spiking Swap-In Targets
    print("\n  [5D] ANONYMOUS SENSORIMOTOR MODULES (`MOD_*`) & LIVE SPIKING SWAP-IN TARGETS:")
    mod_s1 = {m["id"]: m for m in s1["sensorimotor_modules"]}
    swap_s4 = {c["circuit_id"]: c for c in s4["single_circuit_swapin"]}
    mod_audit = {}
    for m in s1["sensorimotor_modules"]:
        mid = m["id"]
        in_c = _top_counts(nclass, m["in_nodes"], 3)
        in_t = _top_counts(ptype, m["in_nodes"], 4)
        out_c = _top_counts(sclass, m["out_nodes"], 3)
        out_t = _top_counts(ptype, m["out_nodes"], 4)
        int_t = _top_counts(ptype, m["interior_bottleneck"], 4)
        sw = swap_s4.get(mid)
        mod_audit[mid] = {
            "id": mid,
            "lesion_drop_pct": m["lesion_drop_pct"],
            "direct_1hop_frac": m.get("direct_1hop_frac", 0.0),
            "in_classes": in_c,
            "in_types": in_t,
            "interior_types": int_t,
            "out_super_classes": out_c,
            "out_types": out_t,
            "live_spiking_swapin_r2": sw["untouched_live_spiking_r2"] if sw else None,
        }
        sw_tag = f" | LIVE SWAP-IN rec={sw['untouched_live_spiking_r2']['rmse_recovery_pct']:.1f}%, r={sw['untouched_live_spiking_r2']['swap_temporal_r']:.3f}" if sw else ""
        print(f"       {mid} (drop={m['lesion_drop_pct']:5.1f}%): IN=[{_fmt_top(in_c, 2)}: {_fmt_top(in_t, 2)}] -> INT=[{_fmt_top(int_t, 2)}] -> OUT=[{_fmt_top(out_t, 2)}]{sw_tag}")

    print("\n  [5E] TOP BLINDLY DISCOVERED CROSS-MODULE VETOES & SYNERGIES:")
    veto_audit = []
    for v in s2["module_interactions"]["discovered_vetoes"][:10]:
        ms = mod_audit[v["suppressor"]]
        mt = mod_audit[v["target"]]
        entry = {
            **v,
            "suppressor_in": _fmt_top(ms["in_classes"], 2) + " / " + _fmt_top(ms["in_types"], 2),
            "target_in": _fmt_top(mt["in_classes"], 2) + " / " + _fmt_top(mt["in_types"], 2),
            "target_out": _fmt_top(mt["out_types"], 3),
        }
        veto_audit.append(entry)
        print(f"       VETO (-{v['suppression_pct']:4.1f}%): {v['suppressor']} [{entry['suppressor_in']}] -| {v['target']} [{entry['target_in']} -> {entry['target_out']}]")

    syn_audit = []
    for sy in s2["module_interactions"]["discovered_synergies"]:
        me = mod_audit[sy["enhancer"]]
        mt = mod_audit[sy["target"]]
        entry = {
            **sy,
            "enhancer_in": _fmt_top(me["in_classes"], 2) + " / " + _fmt_top(me["in_types"], 2),
            "target_in": _fmt_top(mt["in_classes"], 2) + " / " + _fmt_top(mt["in_types"], 2),
            "target_out": _fmt_top(mt["out_types"], 3),
        }
        syn_audit.append(entry)
        print(f"       SYNERGY (+{sy['boost_pct']:4.1f}%): {sy['enhancer']} [{entry['enhancer_in']}] ->+ {sy['target']} [{entry['target_in']} -> {entry['target_out']}]")

    # Summary scorecard
    n_cx_redisc = sum(1 for r in ring_audit if r["is_textbook_central_complex"])
    n_mb_redisc = sum(1 for h in inh_audit if h["is_textbook_mb_apl_kc"])
    n_known_attr = sum(1 for r in rec_audit if not r["novel_candidate"])
    n_novel_attr = sum(1 for r in rec_audit if r["novel_candidate"])
    n_novel_inh = sum(1 for h in inh_audit if h["novel_candidate"])

    payload = {
        "recurrent_attractors_audit": rec_audit,
        "inhibitory_loops_audit": inh_audit,
        "ring_communities_audit": ring_audit,
        "modules_audit": list(mod_audit.values()),
        "vetoes_audit": veto_audit,
        "synergies_audit": syn_audit,
        "scientific_scorecard": {
            "rediscovered_central_complex_rings": n_cx_redisc,
            "rediscovered_mushroom_body_apl_kc_expanders": n_mb_redisc,
            "rediscovered_known_bistable_attractors": n_known_attr,
            "novel_uncharacterized_bistable_attractors": n_novel_attr,
            "novel_non_mb_inhibitory_normalisers": n_novel_inh,
            "total_causal_vetoes_discovered": len(s2["module_interactions"]["discovered_vetoes"]),
            "total_causal_synergies_discovered": len(s2["module_interactions"]["discovered_synergies"]),
        },
    }
    out_path = RESULTS_DIR / "stage5_unblind_audit.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print("\n" + "-" * 98)
    print(f"  SCORECARD: CX rings={n_cx_redisc} | MB APL/KC expanders={n_mb_redisc} | Known attractors={n_known_attr} | Novel attractors={n_novel_attr} | Novel inh normalisers={n_novel_inh}")
    print(f"  Saved {out_path}")
    print("=" * 98)


if __name__ == "__main__":
    main()
