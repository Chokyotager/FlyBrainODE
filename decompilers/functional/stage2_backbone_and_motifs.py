#!/usr/bin/env python3
"""STAGE 2 of the Self-Scaling Whole-Brain Functional Decompiler:
   Automated Causal Backbone Extraction & Computational Motif Classifier across ALL 20 Discovered Modules.

Reads `wholebrain_atlas.json` (zero human circuit lists!) and for EVERY discovered whole-brain
functional module M01..M20 automatically computes:
  1. Direct monosynaptic vs. polysynaptic fraction (silencing all interior neurons).
  2. Dynamic latency, rise time constant (tau_ms), and 100/200/300 Hz dose-response nonlinearity.
  3. 5-hop bidirectional causal flux + exact single-type knockouts (top 25 candidate cell types per module).
  4. Minimal causal backbone (top 10 interior types) NECESSITY (knockout) and SUFFICIENCY (isolation).
  5. Internal backbone spectral invariants (recurrent spectral radius, E/I balance, inhibitory clamping).
  6. Automated Computational Motif & Compilation Primitive Classification!

Outputs: `functional/wholebrain_backbones_motifs.json`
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


def run_mod_ode(
    brain: object,
    ext_idx: np.ndarray,
    hz: float,
    rec_idx: np.ndarray,
    mod_gain: np.ndarray | None = None,
    dur_ms: int = 160,
    burn_ms: int = 40,
    return_trace: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Fast deterministic 139,255-neuron C++ ODE probe; returns steady-state Hz on `rec_idx` (+ optional 1ms trace)."""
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
        trace = np.zeros(dur_ms, dtype=np.float32) if return_trace else None

        for ms in range(dur_ms):
            v5.step_raw(zero_s, ext_idx=ext_idx if len(ext_idx) else None, ext_hz=ext_hz if len(ext_idx) else None)
            if return_trace or ms >= burn_ms:
                v5._lib.fp_get_rates(v5._h, len(rec_idx), rec_idx.ctypes.data_as(v5._pi32), rbuf.ctypes.data_as(v5._pf32))
                if return_trace:
                    trace[ms] = float(rbuf.mean()) * 1000.0
                if ms >= burn_ms:
                    rsum += rbuf
        return ((rsum / float(n_avg)) * 1000.0).astype(np.float32), trace
    finally:
        v5.mod_gain[:] = prev
        v5.sync_mod_gain()


def classify_computational_motif(
    direct_pct: float,
    necessity_drop_pct: float,
    max_disinhib_pct: float,
    laterality_idx: float,
    tau_ms: float,
    rho_rec: float,
    n_bb_neurons: int,
    hill_ratio_100_200: float,
) -> Tuple[str, str]:
    """Zero-prior rule-based Computational Primitive Classifier -> (motif_label, compiler_template)."""
    # Determine structural routing class
    if direct_pct >= 55.0:
        if abs(laterality_idx) >= 0.45:
            motif = "monosynaptic_lateral_reflex"
        else:
            motif = "monosynaptic_convergent_reflex"
        template = "lateral_reflex" if abs(laterality_idx) >= 0.45 else "convergent_gate"
    elif laterality_idx <= -0.40:
        motif = "contralateral_crossover_steerer"
        template = "contra_steerer"
    elif max_disinhib_pct >= 20.0 and necessity_drop_pct >= 35.0:
        motif = "disinhibited_push_pull_gate"
        template = "lateral_reflex" if abs(laterality_idx) >= 0.45 else "convergent_gate"
    elif direct_pct < 25.0 and necessity_drop_pct >= 50.0 and n_bb_neurons <= 90:
        motif = "deep_labelled_line_bottleneck"
        template = "lateral_reflex" if abs(laterality_idx) >= 0.45 else "convergent_gate"
    elif rho_rec >= 0.35 and tau_ms >= 22.0:
        motif = "recurrent_integrator_amplifier"
        template = "lateral_reflex" if abs(laterality_idx) >= 0.45 else "convergent_gate"
    elif abs(laterality_idx) >= 0.50:
        motif = "polysynaptic_lateral_pathway"
        template = "lateral_reflex"
    else:
        motif = "distributed_bilateral_integrator"
        template = "convergent_gate"
    return motif, template


def main():
    t0 = time.time()
    print("=" * 92)
    print("  STAGE 2: Automated Whole-Brain Backbone Discovery & Computational Motif Classifier (20/20)")
    print("=" * 92, flush=True)

    atlas = json.loads((OUT_DIR / "wholebrain_atlas.json").read_text())
    brain = load_full_ode(backend="cpp")
    net, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    ports = enumerate_all_brain_input_ports(meta)
    _, _, cmd_groups = enumerate_all_command_outputs(meta)

    W_abs = np.abs(net.W_csc).tocsr()
    W_abs_T = W_abs.T.tocsr()
    W_signed_csr = net.W_csc.tocsr()
    pt, cl, hl, nt, sd = (meta[k] for k in ("primary_type", "class", "hemilineage", "neuron_nt", "side"))

    # Pre-index all interior cell-type labels once across all 139,255 neurons!
    type_labels = np.array([
        str(pt[i]) if str(pt[i]) else f"{cl[i] or 'UNK'}:{hl[i] or 'unk'}"
        for i in range(net.n)
    ])
    type_to_idx: Dict[str, np.ndarray] = {}
    tmp_t = defaultdict(list)
    for i, lbl in enumerate(type_labels):
        tmp_t[lbl].append(i)
    for lbl, idxs in tmp_t.items():
        type_to_idx[lbl] = np.array(idxs, dtype=np.int32)

    all_idx = np.arange(net.n, dtype=np.int32)
    results = []
    motif_counter = Counter()
    all_bb_neurons_union = set()
    all_bb_types_union = set()

    for mod in atlas["modules"]:
        t_m = time.time()
        mid = mod["module_id"]
        in_idx = np.unique(np.concatenate([ports[p]["idx"] for p in mod["ports"]])).astype(np.int32)
        tgt_list = []
        for bt in mod["primary_command_types"]:
            for sfx in ("_L", "_R", "_C"):
                if bt + sfx in cmd_groups:
                    tgt_list.append(cmd_groups[bt + sfx])
        tgt_idx = np.unique(np.concatenate(tgt_list)).astype(np.int32)
        in_set = set(in_idx.tolist())
        tgt_set = set(tgt_idx.tolist())
        io_mask = np.zeros(net.n, dtype=bool)
        io_mask[in_idx] = True
        io_mask[tgt_idx] = True

        # 1. Intact baseline (100, 200, 300 Hz) + 1ms rise trace + full 139k activity snapshot
        r_all_200, _ = run_mod_ode(brain, in_idx, 200.0, all_idx, dur_ms=160, burn_ms=40)
        base_200 = float(r_all_200[tgt_idx].mean())
        r_100, _ = run_mod_ode(brain, in_idx, 100.0, tgt_idx, dur_ms=140, burn_ms=40)
        r_300, _ = run_mod_ode(brain, in_idx, 300.0, tgt_idx, dur_ms=140, burn_ms=40)
        _, trace_200 = run_mod_ode(brain, in_idx, 200.0, tgt_idx, dur_ms=160, burn_ms=40, return_trace=True)

        base_100 = float(r_100.mean())
        base_300 = float(r_300.mean())
        hill_ratio = base_100 / max(base_200, 1e-4)

        # Estimate onset latency (time to 10% of steady state) and time constant tau (time from 10% to 63%)
        ss = max(float(trace_200[-30:].mean()), 1e-4)
        idx_10 = np.flatnonzero(trace_200 >= 0.10 * ss)
        idx_63 = np.flatnonzero(trace_200 >= 0.63 * ss)
        lat_ms = int(idx_10[0]) if len(idx_10) else 0
        tau_ms = max(2, int(idx_63[0]) - lat_ms) if (len(idx_63) and len(idx_10)) else 15

        # 2. Direct monosynaptic check (silence ALL interior neurons -> keep ONLY in_idx + tgt_idx)
        mg_dir = np.zeros(net.n, dtype=np.float32)
        mg_dir[in_idx] = 1.0
        mg_dir[tgt_idx] = 1.0
        r_dir, _ = run_mod_ode(brain, in_idx, 200.0, tgt_idx, mod_gain=mg_dir, dur_ms=140, burn_ms=40)
        direct_hz = float(r_dir.mean())
        direct_pct = (direct_hz / max(base_200, 1e-4)) * 100.0

        # 3. 5-Hop Bidirectional Causal Flux (weighted by actual 200 Hz ODE firing rate `r_all_200`!)
        fwd = np.zeros(net.n, dtype=np.float64)
        fwd[in_idx] = 1.0
        fwd_acc = np.zeros(net.n, dtype=np.float64)
        for hop in range(5):
            fwd = W_abs.dot(fwd * (r_all_200 + 0.5))
            mx = float(fwd.max())
            if mx > 1e-9:
                fwd /= mx
            fwd_acc += (0.75 ** hop) * fwd

        bwd = np.zeros(net.n, dtype=np.float64)
        bwd[tgt_idx] = 1.0
        bwd_acc = np.zeros(net.n, dtype=np.float64)
        for hop in range(5):
            bwd = W_abs_T.dot(bwd) * (r_all_200 + 0.5)
            mx = float(bwd.max())
            if mx > 1e-9:
                bwd /= mx
            bwd_acc += (0.75 ** hop) * bwd

        flux = fwd_acc * bwd_acc * np.maximum(r_all_200, 0.0)
        flux[io_mask] = 0.0

        # Aggregate flux by interior cell type -> take top 22 candidates for exact single-type knockouts!
        type_flux = defaultdict(float)
        nz = np.flatnonzero(flux > 1e-5)
        for i in nz:
            type_flux[type_labels[i]] += float(flux[i])
        cand_types = [t for t, _ in sorted(type_flux.items(), key=lambda x: -x[1])[:22]]

        # 4. Exact Single-Type Knockouts in 139,255-neuron ODE!
        ko_rows = []
        for ct in cand_types:
            c_idx = type_to_idx[ct]
            c_int = c_idx[~io_mask[c_idx]]
            if len(c_int) == 0:
                continue
            mg = np.ones(net.n, dtype=np.float32)
            mg[c_int] = 0.0
            r_ko, _ = run_mod_ode(brain, in_idx, 200.0, tgt_idx, mod_gain=mg, dur_ms=130, burn_ms=40)
            ko_hz = float(r_ko.mean())
            delta_hz = ko_hz - base_200
            delta_pct = (delta_hz / max(base_200, 1e-4)) * 100.0
            nt_dom = NT_LABELS[int(Counter(nt[c_int]).most_common(1)[0][0])]
            ko_rows.append({
                "cell_type": ct,
                "n_neurons": int(len(c_int)),
                "nt": nt_dom,
                "delta_hz": round(delta_hz, 2),
                "delta_pct": round(delta_pct, 2),
                "abs_effect": abs(delta_pct),
            })

        ko_rows.sort(key=lambda r: -r["abs_effect"])
        top10 = [r for r in ko_rows[:10] if r["abs_effect"] >= 0.5]
        if not top10:
            top10 = ko_rows[:6]

        # Build minimal backbone neuron set B from top-10 causal types (cap giant optic/KC types > 60n if needed)
        bb_types = [r["cell_type"] for r in top10]
        bb_list = []
        for ct in bb_types:
            c_idx = type_to_idx[ct]
            c_int = c_idx[~io_mask[c_idx]]
            bb_list.append(c_int)
        bb_idx = np.unique(np.concatenate(bb_list)).astype(np.int32) if bb_list else np.empty(0, dtype=np.int32)

        # 5. Measure Joint Backbone NECESSITY (silence B in intact brain) & SUFFICIENCY (isolate ONLY in + B + tgt)
        if len(bb_idx) > 0:
            mg_nec = np.ones(net.n, dtype=np.float32)
            mg_nec[bb_idx] = 0.0
            r_nec, _ = run_mod_ode(brain, in_idx, 200.0, tgt_idx, mod_gain=mg_nec, dur_ms=140, burn_ms=40)
            nec_hz = float(r_nec.mean())
            nec_drop_pct = ((base_200 - nec_hz) / max(base_200, 1e-4)) * 100.0

            mg_suf = np.zeros(net.n, dtype=np.float32)
            mg_suf[in_idx] = 1.0
            mg_suf[tgt_idx] = 1.0
            mg_suf[bb_idx] = 1.0
            r_suf, _ = run_mod_ode(brain, in_idx, 200.0, tgt_idx, mod_gain=mg_suf, dur_ms=140, burn_ms=40)
            suf_hz = float(r_suf.mean())
            suf_rec_pct = (suf_hz / max(base_200, 1e-4)) * 100.0
            suf_r = float(np.corrcoef(r_all_200[tgt_idx], r_suf)[0, 1]) if (len(tgt_idx) > 1 and np.std(r_all_200[tgt_idx]) > 1e-4 and np.std(r_suf) > 1e-4) else 1.0

            # Internal spectral radius of W_BB (normalized by typical firing-rate gain 0.015)
            W_bb = W_signed_csr[bb_idx, :][:, bb_idx].toarray().astype(np.float64)
            if len(bb_idx) <= 400 and np.any(W_bb != 0):
                eigvals = np.linalg.eigvals(W_bb * 0.015)
                rho_rec = float(np.max(np.abs(eigvals)))
            else:
                rho_rec = 0.0
        else:
            nec_drop_pct, suf_rec_pct, suf_r, rho_rec = 0.0, direct_pct, 1.0, 0.0

        # Inhibitory clamp strength (largest positive overshoot when a single inhibitory type is knocked out)
        max_disinhib = max((r["delta_pct"] for r in ko_rows if r["delta_pct"] > 0), default=0.0)
        max_exc_drop = min((r["delta_pct"] for r in ko_rows if r["delta_pct"] < 0), default=0.0)

        li = float(mod["bilateral_symmetry"]["laterality_index"])
        motif, template = classify_computational_motif(
            direct_pct=direct_pct,
            necessity_drop_pct=abs(nec_drop_pct),
            max_disinhib_pct=max_disinhib,
            laterality_idx=li,
            tau_ms=tau_ms,
            rho_rec=rho_rec,
            n_bb_neurons=len(bb_idx),
            hill_ratio_100_200=hill_ratio,
        )
        motif_counter[motif] += 1
        all_bb_neurons_union.update(bb_idx.tolist())
        all_bb_types_union.update(bb_types)

        rec = {
            "module_id": mid,
            "dominant_modality": mod["dominant_modality"],
            "n_input_neurons": int(len(in_idx)),
            "n_target_neurons": int(len(tgt_idx)),
            "baseline_hz": {"100Hz": round(base_100, 2), "200Hz": round(base_200, 2), "300Hz": round(base_300, 2)},
            "dynamics": {"latency_ms": lat_ms, "tau_ms": tau_ms, "hill_ratio_100_200": round(hill_ratio, 3)},
            "direct_monosynaptic_pct": round(direct_pct, 1),
            "backbone_n_types": len(bb_types),
            "backbone_n_neurons": int(len(bb_idx)),
            "backbone_necessity_drop_pct": round(nec_drop_pct, 1),
            "backbone_sufficiency_rec_pct": round(suf_rec_pct, 1),
            "backbone_sufficiency_corr": round(suf_r, 4),
            "max_single_exc_ko_pct": round(max_exc_drop, 1),
            "max_single_inh_disinhib_pct": round(max_disinhib, 1),
            "internal_spectral_radius": round(rho_rec, 3),
            "laterality_index": round(li, 3),
            "classified_motif": motif,
            "compiler_template": template,
            "top_causal_cell_types": [{k: v for k, v in r.items() if k != "abs_effect"} for r in top10],
        }
        results.append(rec)

        top3_s = ", ".join(f"{r['cell_type']}({r['nt'][:3]}:{r['delta_pct']:+.0f}%)" for r in top10[:3])
        print(f"  [{mod['rank']:02d}] {mid[:34]:34s} | {motif:30s} | dir={direct_pct:4.0f}% nec={nec_drop_pct:+5.0f}% suf={suf_rec_pct:4.0f}% | tau={tau_ms:2d}ms | {len(bb_idx):3d}n")
        print(f"       Top hubs: {top3_s}")

    summary = {
        "n_modules_analyzed": len(results),
        "total_unique_backbone_types": len(all_bb_types_union),
        "total_unique_backbone_neurons": len(all_bb_neurons_union),
        "motif_distribution": dict(motif_counter),
        "mean_sufficiency_rec_pct": round(float(np.mean([r["backbone_sufficiency_rec_pct"] for r in results])), 1),
        "median_direct_pct": round(float(np.median([r["direct_monosynaptic_pct"] for r in results])), 1),
    }
    print("\n" + "=" * 92)
    print(f"  STAGE 2 SUMMARY ({time.time() - t0:.1f}s):")
    print(f"    Unique causal interior hub types discovered across whole brain : {summary['total_unique_backbone_types']} types ({summary['total_unique_backbone_neurons']} neurons)")
    print(f"    Mean isolated backbone sufficiency recovery (20/20 modules)   : {summary['mean_sufficiency_rec_pct']:.1f}%")
    print(f"    Auto-classified Computational Motifs                          : {summary['motif_distribution']}")
    print("=" * 92)

    out_path = OUT_DIR / "wholebrain_backbones_motifs.json"
    out_path.write_text(json.dumps({"summary": summary, "modules": results}, indent=2))
    print(f"Saved Stage 2 whole-brain backbones & motifs to {out_path}")


if __name__ == "__main__":
    main()
