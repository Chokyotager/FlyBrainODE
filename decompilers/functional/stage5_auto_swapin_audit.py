#!/usr/bin/env python3
"""STAGE 5 of the Self-Scaling Whole-Brain Functional Decompiler:
   Automated Live Spiking Swap-In Audit on Brand-New Auto-Discovered Whole-Brain Circuits!

Reads ONLY `wholebrain_atlas.json` and `wholebrain_backbones_motifs.json` (zero hand-picked circuits!).
Automatically selects the top 4 deep polysynaptic modules discovered by Stages 1-2
(`direct_monosynaptic_pct <= 15%` and `backbone_necessity_drop_pct >= 55%`, i.e., circuits where
excising the auto-discovered interior backbone truly breaks the brain!), excises their biological
neurons from the LIVE 139,255-neuron spiking connectome (`ShiuNetwork.run_swap_in`), swaps in
a compact symbolic ODE module at the cut synaptic boundary, and verifies on 3 UNSEEN bilateral
dynamic waveforms (reporting intact ceiling, lesion collapse, and Live Swap-In recovery!).

Outputs: `functional/stage5_auto_swapin_results.json`
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from decompilers.functional.common import ShiuNetwork, PHYSIOLOGY_FAMILY
from decompilers.functional.stage1_wholebrain_atlas import (
    enumerate_all_brain_input_ports,
    enumerate_all_command_outputs,
)
from decompilers.functional.swap_in_verify import (
    SymbolicBackboneModule,
    eval_spiking_conditions,
    corr_and_rel,
)

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "functional"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_auto_waves(T: int = 500) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]]]:
    """Generic bilateral calibration (3 steps) & UNSEEN dynamic test waveforms (3 unseen patterns)."""
    t = np.linspace(0.0, 1.0, T, dtype=np.float32)
    z = np.zeros(T, dtype=np.float32)
    step = ((t >= 0.08) & (t < 0.90)).astype(np.float32)
    pulse = ((t >= 0.12) & (t < 0.84)).astype(np.float32)

    cal = {
        "cal_L_200": {"in_L": 200.0 * step, "in_R": z},
        "cal_R_200": {"in_L": z, "in_R": 200.0 * step},
        "cal_both_200": {"in_L": 200.0 * step, "in_R": 200.0 * step},
    }
    unseen = {
        "unseen_L_ramp_240": {"in_L": (240.0 * np.clip((t - 0.10) / 0.55, 0.0, 1.0) * (t < 0.86)).astype(np.float32), "in_R": z},
        "unseen_R_pulse_160": {"in_L": z, "in_R": 160.0 * pulse},
        "unseen_LR_switch_220": {
            "in_L": 220.0 * ((t >= 0.08) & (t < 0.48)).astype(np.float32),
            "in_R": 220.0 * ((t >= 0.50) & (t < 0.90)).astype(np.float32),
        },
    }
    return cal, unseen


def main():
    t0 = time.time()
    print("=" * 92)
    print("  STAGE 5: Automated Live Spiking Swap-In Audit on Brand-New Auto-Discovered Circuits")
    print("=" * 92, flush=True)

    atlas = json.loads((OUT_DIR / "wholebrain_atlas.json").read_text())
    motifs = json.loads((OUT_DIR / "wholebrain_backbones_motifs.json").read_text())
    atlas_by_id = {m["module_id"]: m for m in atlas["modules"]}

    # Automatically select top 4 deep polysynaptic modules where interior backbone is strongly necessary!
    cands = [
        mt for mt in motifs["modules"]
        if mt["direct_monosynaptic_pct"] <= 15.0
        and mt["backbone_necessity_drop_pct"] >= 55.0
        and mt["backbone_n_neurons"] <= 70
    ]
    cands.sort(key=lambda r: (-r["backbone_necessity_drop_pct"], -r["baseline_hz"]["200Hz"]))
    chosen = cands[:4]
    print(f"  Auto-selected {len(chosen)} deep polysynaptic circuits for live 139k spiking Swap-In:")
    for c in chosen:
        print(f"    - {c['module_id']:36s} | {c['classified_motif']:28s} | dir={c['direct_monosynaptic_pct']:4.1f}% | nec={c['backbone_necessity_drop_pct']:+5.1f}% | {c['backbone_n_neurons']}n")

    net, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    ports = enumerate_all_brain_input_ports(meta)
    _, _, cmd_groups = enumerate_all_command_outputs(meta)
    pt, cl, hl = meta["primary_type"], meta["class"], meta["hemilineage"]

    type_labels = np.array([str(pt[i]) if str(pt[i]) else f"{cl[i] or 'UNK'}:{hl[i] or 'unk'}" for i in range(net.n)])
    type_to_idx = defaultdict(list)
    for i, lbl in enumerate(type_labels):
        type_to_idx[lbl].append(i)
    type_to_idx = {k: np.array(v, dtype=np.int32) for k, v in type_to_idx.items()}

    cal_waves, unseen_waves = make_auto_waves(T=500)
    report = {}

    for mt in chosen:
        t_m = time.time()
        mid = mt["module_id"]
        amod = atlas_by_id[mid]

        # Build exact L/R input & target sets from Stage 1 atlas
        l_arrs = [ports[p]["idx_L"] for p in amod["ports"] if len(ports[p]["idx_L"]) > 0]
        r_arrs = [ports[p]["idx_R"] for p in amod["ports"] if len(ports[p]["idx_R"]) > 0]
        in_L = np.unique(np.concatenate(l_arrs)).astype(np.int32)
        in_R = np.unique(np.concatenate(r_arrs)).astype(np.int32)
        inputs = {"in_L": in_L, "in_R": in_R}

        tl, tr = [], []
        for bt in amod["primary_command_types"]:
            if bt + "_L" in cmd_groups:
                tl.append(cmd_groups[bt + "_L"])
            if bt + "_R" in cmd_groups:
                tr.append(cmd_groups[bt + "_R"])
        tgt_L = np.unique(np.concatenate(tl)).astype(np.int32)
        tgt_R = np.unique(np.concatenate(tr)).astype(np.int32)
        targets = {"out_L": tgt_L, "out_R": tgt_R}
        prim = ["out_L", "out_R"]

        io_set = set(np.concatenate([in_L, in_R, tgt_L, tgt_R]).tolist())
        bb_types = [h["cell_type"] for h in mt["top_causal_cell_types"]]
        bb_idx = np.unique(np.concatenate([
            np.array([i for i in type_to_idx[t] if int(i) not in io_set], dtype=np.int32)
            for t in bb_types if t in type_to_idx
        ])).astype(np.int32)

        # Auto-select grouping strategy directly from Stage 2 motif!
        # Deep bottlenecks with <= 35 neurons use exact `cell_type` with Binomial shot-noise boundary;
        # larger/population modules use compact 1-stage `role_stage` (4 ODE nodes!)
        grp = "role_stage" if len(bb_idx) <= 65 else "cell_type"
        # Wait: let's test `role_stage` (4 nodes) first — if cal_loss > 0.35, auto-escalate to `cell_type`!
        cal_gt = eval_spiking_conditions(net, inputs, targets, prim, cal_waves, n_seeds=2, seed_base=3000)

        def fit_grouping(g_mode: str) -> Tuple[SymbolicBackboneModule, float]:
            m_obj = SymbolicBackboneModule(bb_idx, net, meta, n_stages=1, grouping=g_mode)
            def loss_fn(theta):
                ge, gi, rs, th, km, sg = (float(v) for v in theta)
                if not (0.05 <= ge <= 8.0 and 0.05 <= gi <= 8.0 and 0.0 <= rs <= 6.0 and 0.5 <= th <= 15.0 and 2.0 <= km <= 120.0 and 0.1 <= sg <= 6.0):
                    return 10.0
                m_obj.params.update(gain_e=ge, gain_i=gi, rec_scale=rs, theta_mv=th, K_mv=km, sigma_mv=sg)
                pr = eval_spiking_conditions(net, inputs, targets, prim, cal_waves, n_seeds=1, seed_base=3500, deleted_idx=bb_idx, swap_module=m_obj)
                r_c, rel_c = corr_and_rel(cal_gt[:, 2:], pr[:, 2:])
                return rel_c + 0.4 * (1.0 - r_c)
            x0 = np.array([1.2, 1.0, 0.9, 4.0, 22.0, 0.8], dtype=np.float64)
            res = minimize(loss_fn, x0, method="Nelder-Mead", options={"maxiter": 35, "xatol": 0.1, "fatol": 5e-3})
            ge, gi, rs, th, km, sg = (float(v) for v in res.x)
            m_obj.params.update(gain_e=ge, gain_i=gi, rec_scale=rs, theta_mv=th, K_mv=km, sigma_mv=sg)
            return m_obj, float(res.fun)

        mod, cal_err = fit_grouping("role_stage")
        chosen_grp = "role_stage"
        if cal_err > 0.32:
            mod_ct, cal_err_ct = fit_grouping("cell_type")
            if cal_err_ct < cal_err:
                mod, cal_err, chosen_grp = mod_ct, cal_err_ct, "cell_type"

        # Evaluate on 3 UNSEEN bilateral dynamic waveforms (3-seed spiking brain + intact ceiling!)
        gt_u = eval_spiking_conditions(net, inputs, targets, prim, unseen_waves, n_seeds=3, seed_base=7000)
        gt_c = eval_spiking_conditions(net, inputs, targets, prim, unseen_waves, n_seeds=3, seed_base=9000)
        les_u = eval_spiking_conditions(net, inputs, targets, prim, unseen_waves, n_seeds=3, seed_base=7000, deleted_idx=bb_idx)
        swp_u = eval_spiking_conditions(net, inputs, targets, prim, unseen_waves, n_seeds=3, seed_base=7000, deleted_idx=bb_idx, swap_module=mod)

        r_ceil, l2_ceil = corr_and_rel(gt_u[:, 2:], gt_c[:, 2:])
        r_les, l2_les = corr_and_rel(gt_u[:, 2:], les_u[:, 2:])
        r_swp, l2_swp = corr_and_rel(gt_u[:, 2:], swp_u[:, 2:])
        sm3 = lambda x: (x[:, 2:-2] + x[:, 3:-1] + x[:, 4:]) / 3.0
        r_swp30, l2_swp30 = corr_and_rel(sm3(gt_u), sm3(swp_u))
        drop_pct = (1.0 - float(les_u[:, 2:].sum() / max(gt_u[:, 2:].sum(), 1e-6))) * 100.0
        rec_pct = float(swp_u[:, 2:].sum() / max(gt_u[:, 2:].sum(), 1e-6)) * 100.0

        print(f"\n  [{mid}] ({time.time() - t_m:.1f}s) — Excised {len(bb_idx)}n ({len(bb_types)} types) -> {mod.n_pools}-node ({chosen_grp})")
        print(f"    Intact Ceiling : r={r_ceil:.4f}, L2={l2_ceil*100:5.1f}%")
        print(f"    Spiking Lesion : r={r_les:.4f}, L2={l2_les*100:5.1f}% | rate drop = {drop_pct:+6.1f}%")
        print(f"    Live Swap-In   : r={r_swp:.4f}, L2={l2_swp*100:5.1f}% | 30ms r={r_swp30:.4f}, L2={l2_swp30*100:5.1f}% | rate rec = {rec_pct:5.1f}%")
        for i, uk in enumerate(unseen_waves.keys()):
            print(f"      {uk:22s} | Intact={[round(float(v),1) for v in gt_u[i,2:].mean(0)]} | Les={[round(float(v),1) for v in les_u[i,2:].mean(0)]} | Swap={[round(float(v),1) for v in swp_u[i,2:].mean(0)]}")

        report[mid] = {
            "motif": mt["classified_motif"],
            "n_excised_neurons": int(len(bb_idx)),
            "excised_types": bb_types,
            "auto_selected_grouping": chosen_grp,
            "n_ode_nodes": int(mod.n_pools),
            "unseen_intact_ceiling": {"r": r_ceil, "rel_l2": l2_ceil},
            "unseen_lesion": {"r": r_les, "rel_l2": l2_les, "rate_drop_pct": round(drop_pct, 2)},
            "unseen_live_swap_in": {"r": r_swp, "rel_l2": l2_swp, "r_30ms": r_swp30, "rel_l2_30ms": l2_swp30, "rate_recovery_pct": round(rec_pct, 2)},
        }

    out_path = OUT_DIR / "stage5_auto_swapin_results.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Stage 5 Auto-Discovered Live Swap-In Audit to {out_path} in {time.time() - t0:.1f}s")
    print("=" * 92)


if __name__ == "__main__":
    main()
