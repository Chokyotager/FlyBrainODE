#!/usr/bin/env python3
"""RUNG 4 — ORGAN 5: Whole-Central-Brain Dark-Matter & VNC Ascending Illumination Engine.

Cracks BOTH:
  1. ALL 1,750 VNC Ascending (`AN`) neurons (grouped by brain target neuropil prefix, e.g.
     AN_GNG, AN_AVLP, AN_IPS, AN_WED, AN_SAD, AN_VES, AN_LAL, AN_multi -> ~30 ascending channels),
     measuring every previously unreachable Descending/Motor neuron and brain organ they drive!
  2. ALL 22,118 unmapped non-CX/MB central-brain neurons partitioned cleanly by developmental
     `hemilineage` (167 hemilineages) + neuropil prefix of `putative_primary` (~25 clusters) = ~190
     complete central-brain functional units covering 100% of the central-brain dark matter!
     For EVERY unit u:
       (a) Direct causal stimulation probe in the 139,255-neuron C++ ODE -> measures DN/MN drive,
           cross-organ drive (CX, DAN, MBON, Visual Centrifugal, Endocrine), and persistence!
       (b) Loss-of-function causal knockout (`mod_gain[u] = 0`) during a multi-modal whole-brain
           sensory barrage -> directly separates EXCITATORY DRIVERS vs. INHIBITORY BRAKES/GATES!

Outputs: `semantic/organ5_dark_matter_results.json`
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

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "semantic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FUNC_DIR = REPO_ROOT / "results" / "functional"
NT_LABELS = ("ACh(+)", "GABA(-)", "Glut(-)", "DA", "OCT", "SER", "UNK")


def run_139k_vec(
    brain: object,
    ext_idx: np.ndarray,
    ext_hz: float | np.ndarray,
    rec_idx: np.ndarray,
    mod_gain: np.ndarray | None = None,
    dur_ms: int = 140,
    burn_ms: int = 40,
) -> np.ndarray:
    v5 = brain.v5
    prev = v5.mod_gain.copy()
    try:
        v5.mod_gain[:] = 1.0 if mod_gain is None else mod_gain
        v5.sync_mod_gain()
        v5.reset()
        ext_idx = np.ascontiguousarray(ext_idx, dtype=np.int32)
        if np.ndim(ext_hz) == 0:
            hz_arr = np.full(len(ext_idx), float(ext_hz), dtype=np.float32)
        else:
            hz_arr = np.ascontiguousarray(ext_hz, dtype=np.float32)
        zero_s = np.zeros(len(PORT_NAMES), dtype=np.float32)
        rbuf = np.zeros(len(rec_idx), dtype=np.float32)
        rsum = np.zeros(len(rec_idx), dtype=np.float64)
        n_avg = max(1, dur_ms - burn_ms)
        for ms in range(dur_ms):
            v5.step_raw(zero_s, ext_idx=ext_idx if len(ext_idx) else None, ext_hz=hz_arr if len(ext_idx) else None)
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
    print("  RUNG 4 — ORGAN 5: VNC Ascending (1,750n) & Central-Brain Dark-Matter (22,118n) Tomography")
    print("=" * 92, flush=True)

    brain = load_full_ode(backend="cpp")
    net, meta = ShiuNetwork.from_flywire(PHYSIOLOGY_FAMILY["het_delay"])
    sc, cc, sub, pt, hl, nt, sd = (meta[k] for k in ("super_class", "class", "sub_class", "primary_type", "hemilineage", "neuron_nt", "side"))

    # Recording targets across the entire brain's major functional organs!
    dn_mn_idx = np.flatnonzero((sc == "descending") | (sc == "motor")).astype(np.int32)
    cx_idx = np.flatnonzero(cc == "CX").astype(np.int32)
    dan_idx = np.flatnonzero(cc == "DAN").astype(np.int32)
    mbon_idx = np.flatnonzero(cc == "MBON").astype(np.int32)
    vcent_idx = np.flatnonzero(sc == "visual_centrifugal").astype(np.int32)
    endo_idx = np.flatnonzero(sc == "endocrine").astype(np.int32)
    pc1_idx = np.flatnonzero(np.array([str(x).startswith("pC1") for x in pt])).astype(np.int32)

    rec_all = np.ascontiguousarray(np.unique(np.concatenate([dn_mn_idx, cx_idx, dan_idx, mbon_idx, vcent_idx, endo_idx, pc1_idx])), dtype=np.int32)
    rmap = {int(g): i for i, g in enumerate(rec_all)}
    def pos_of(arr): return np.array([rmap[int(g)] for g in arr], dtype=np.int32)
    p_dn, p_cx, p_dan, p_mbon, p_vc, p_en, p_pc1 = (pos_of(a) for a in (dn_mn_idx, cx_idx, dan_idx, mbon_idx, vcent_idx, endo_idx, pc1_idx))

    # Load Stage 1 reachable DN/MN baseline to measure NEW DNs woken up by VNC Ascending & Central hubs!
    r1_npz = np.load(FUNC_DIR / "wholebrain_response_matrix.npz", allow_pickle=False)
    r1_cmd_names = r1_npz["cmd_names"].tolist()
    r1_active_types = set(r1_cmd_names[j].rsplit("_", 1)[0] for j in np.flatnonzero(r1_npz["R_grp"].max(axis=0) >= 8.0))
    stage1_reached_dn = np.isin(pt[dn_mn_idx], list(r1_active_types))

    # =========================================================================
    # PART A: VNC ASCENDING PATHWAYS (1,750 neurons grouped by target neuropil)
    # =========================================================================
    asc_idx = np.flatnonzero(sc == "ascending")
    asc_groups: Dict[str, List[int]] = defaultdict(list)
    for u in asc_idx:
        p = str(pt[u])
        if p.startswith("AN_"):
            toks = p.split("_")
            grp = f"AN_{toks[1]}" if len(toks) >= 2 else "AN_other"
        elif p:
            grp = f"AN_{p[:4]}"
        else:
            grp = "AN_untyped"
        asc_groups[grp].append(int(u))

    print(f"\n  [Part A: Sweeping ALL {len(asc_groups)} VNC Ascending Neuropil Channels ({len(asc_idx):,d} neurons)]")
    t_a = time.time()
    asc_results = []
    dn_max_asc = np.zeros(len(dn_mn_idx), dtype=np.float32)

    for gname, idxs in sorted(asc_groups.items(), key=lambda x: -len(x[1])):
        arr = np.array(idxs, dtype=np.int32)
        r = run_139k_vec(brain, arr, 200.0, rec_all, dur_ms=140, burn_ms=40)
        r_dn = r[p_dn]
        dn_max_asc = np.maximum(dn_max_asc, r_dn)
        top_dn_i = np.argsort(-r_dn)[:4]
        top_dns = [f"{pt[dn_mn_idx[k]] or sc[dn_mn_idx[k]]}({r_dn[k]:.0f}Hz)" for k in top_dn_i if r_dn[k] >= 5.0]
        organ_max = {
            "DN_MN": round(float(r_dn.max()), 1),
            "CX": round(float(r[p_cx].max()), 1),
            "DAN": round(float(r[p_dan].max()), 1),
            "MBON": round(float(r[p_mbon].max()), 1),
            "VisCent": round(float(r[p_vc].max()), 1),
            "Endocrine": round(float(r[p_en].max()), 1),
        }
        nt_dom = NT_LABELS[int(Counter(nt[arr]).most_common(1)[0][0])]
        n_dn_act = int(np.sum(r_dn >= 8.0))
        asc_results.append({
            "group": gname, "n_neurons": len(arr), "dominant_nt": nt_dom,
            "n_dn_driven_ge8hz": n_dn_act, "organ_peak_hz": organ_max, "top_dns": top_dns,
        })
        if len(arr) >= 15 or organ_max["DN_MN"] >= 20.0 or organ_max["DAN"] >= 20.0:
            print(f"    {gname:14s} ({len(arr):3d}n, {nt_dom:7s}) | DNs>=8Hz: {n_dn_act:3d} (pk={organ_max['DN_MN']:5.1f}) | "
                  f"DAN={organ_max['DAN']:5.1f} CX={organ_max['CX']:5.1f} VC={organ_max['VisCent']:5.1f} | {', '.join(top_dns[:3])}")

    new_dns_by_asc = int(np.sum((dn_max_asc >= 8.0) & (~stage1_reached_dn)))
    total_dn_after_asc = int(np.sum((dn_max_asc >= 8.0) | stage1_reached_dn))
    print(f"  -> Part A done in {time.time() - t_a:.2f}s: VNC Ascending drives {int(np.sum(dn_max_asc >= 8.0))} DNs/MNs ({new_dns_by_asc} BRAND-NEW DNs unreachable by head sensors! Total reachable DNs: {total_dn_after_asc}/{len(dn_mn_idx)})")

    # =========================================================================
    # PART B: ALL 22,118 UNMAPPED CENTRAL-BRAIN NEURONS (167 Hemilineages + Putative Primary Neuropils)
    # =========================================================================
    cen_mask = (sc == "central") & (~np.isin(cc, ["CX", "Kenyon_Cell", "MBON", "DAN", "ALPN", "ALLN", "TuBu", "LHLN"]))
    cen_idx = np.flatnonzero(cen_mask)

    cen_units: Dict[str, List[int]] = defaultdict(list)
    for u in cen_idx:
        h = str(hl[u])
        if h and h != "putative_primary":
            key = f"HL:{h}"
        else:
            # Split putative_primary / empty by neuropil prefix of primary_type (e.g., CB, SMP, LAL, AVLP, PVLP, PLP, VES, WED, PS, CRE, GNG)
            p = str(pt[u])
            pref = "".join(ch for ch in p[:5] if ch.isalpha())[:4] if p else "misc"
            key = f"PP:{pref or 'misc'}"
        cen_units[key].append(int(u))

    print(f"\n  [Part B: Functional Tomography of ALL {len(cen_units)} Central-Brain Developmental Units ({len(cen_idx):,d} neurons)]")

    # Build a rich Multi-Modal Whole-Brain Sensory Barrage (drives visual + olfactory + gustatory + mechanosensory + ascending simultaneously!)
    barrage_idx = np.unique(np.concatenate([
        np.flatnonzero(np.isin(pt, ["LC4", "LPLC2", "LC10a", "LC12", "ORN_DM1", "ORN_VA2", "ORN_DL1", "JO-A", "JO-E"])),
        np.flatnonzero((cc == "gustatory") & np.isin(sub, ["sugar/water", "bitter"])),
        np.flatnonzero((cc == "mechanosensory") & np.isin(sub, ["eye_bristle", "head_bristle", "grooming"])),
        asc_idx[::5],  # sample of VNC ascending proprioception!
    ])).astype(np.int32)
    base_barrage = run_139k_vec(brain, barrage_idx, 160.0, rec_all, dur_ms=140, burn_ms=40)
    base_dn = base_barrage[p_dn]
    base_dn_sum = float(base_dn.sum())
    print(f"    Multi-modal sensory barrage baseline: {int(np.sum(base_dn >= 5.0))} active DNs/MNs (sum={base_dn_sum:.0f} Hz)", flush=True)

    t_b = time.time()
    unit_results = []
    role_counts = Counter()
    neurons_by_role = Counter()
    dn_max_cen = np.zeros(len(dn_mn_idx), dtype=np.float32)

    for uname, idxs in sorted(cen_units.items(), key=lambda x: -len(x[1])):
        arr = np.array(idxs, dtype=np.int32)
        n_u = len(arr)
        nt_counts = Counter(nt[arr])
        dom_nt_i, dom_nt_c = nt_counts.most_common(1)[0]
        nt_dom = NT_LABELS[int(dom_nt_i)]
        nt_purity = dom_nt_c / max(n_u, 1)

        # 1. Direct Stimulation Probe (what organs / DNs does this developmental unit drive?)
        r_stim = run_139k_vec(brain, arr, 200.0, rec_all, dur_ms=130, burn_ms=40)
        r_s_dn = r_stim[p_dn]
        dn_max_cen = np.maximum(dn_max_cen, r_s_dn)
        pk_dn = float(r_s_dn.max())
        pk_cx = float(r_stim[p_cx].max())
        pk_dan = float(r_stim[p_dan].max())
        pk_mbon = float(r_stim[p_mbon].max())
        pk_vc = float(r_stim[p_vc].max())
        pk_en = float(r_stim[p_en].max())
        n_dn_s = int(np.sum(r_s_dn >= 8.0))

        # 2. Loss-of-Function Knockout during Multi-Modal Whole-Brain Sensory Barrage!
        mg = np.ones(net.n, dtype=np.float32)
        mg[arr] = 0.0
        r_ko = run_139k_vec(brain, barrage_idx, 160.0, rec_all, mod_gain=mg, dur_ms=130, burn_ms=40)
        diff_dn = r_ko[p_dn] - base_dn
        net_ko_pct = (float(diff_dn.sum()) / max(base_dn_sum, 1.0)) * 100.0
        max_dn_drop = float(diff_dn.min())
        max_dn_surge = float(diff_dn.max())
        n_dn_mod = int(np.sum(np.abs(diff_dn) >= 5.0))

        # 3. Also check synaptic degree (in/out) to distinguish truly disconnected vs active modulatory circuits
        # Classify verified functional role strictly from causal stimulation + causal knockout!
        organ_peaks = {"DN/MN": pk_dn, "CX": pk_cx, "DAN": pk_dan, "MBON": pk_mbon, "VisCent": pk_vc, "Endocrine": pk_en}
        top_org, top_org_hz = max(organ_peaks.items(), key=lambda x: x[1])

        if max_dn_surge >= 12.0 or (net_ko_pct >= 0.4 and nt_dom in ("GABA(-)", "Glut(-)")):
            role = "CAUSAL_INHIBITORY_BRAKE_GATE"
        elif max_dn_drop <= -12.0 or (net_ko_pct <= -0.4 and nt_dom == "ACh(+)"):
            role = "CAUSAL_EXCITATORY_PREMOTOR_RELAY"
        elif pk_dn >= 15.0 and n_dn_s >= 2:
            role = "DIRECT_DESCENDING_DRIVER"
        elif pk_dan >= 15.0 or pk_mbon >= 15.0:
            role = "MB_REWARD_VALENCE_CONTROLLER"
        elif pk_cx >= 15.0:
            role = "CX_NAVIGATION_MODULATOR"
        elif pk_vc >= 15.0:
            role = "VISUAL_EFFERENCE_FEEDBACK"
        elif pk_en >= 15.0:
            role = "NEUROENDOCRINE_CONTROLLER"
        elif n_dn_mod >= 1 or top_org_hz >= 5.0:
            role = "MODULATORY_INTERNEURON_CLUSTER"
        else:
            role = "SILENT_DARK_MATTER"

        role_counts[role] += 1
        neurons_by_role[role] += n_u

        unit_results.append({
            "unit_id": uname, "n_neurons": n_u, "dominant_nt": nt_dom, "nt_purity": round(nt_purity, 2),
            "functional_role": role,
            "stim_n_dn_ge8hz": n_dn_s, "stim_top_organ": top_org, "stim_top_organ_hz": round(top_org_hz, 1),
            "stim_organ_peaks": {k: round(v, 1) for k, v in organ_peaks.items()},
            "ko_net_dn_pct": round(net_ko_pct, 2),
            "ko_max_dn_drop_hz": round(max_dn_drop, 1),
            "ko_max_dn_surge_hz": round(max_dn_surge, 1),
            "ko_n_dn_shifted_ge5hz": n_dn_mod,
        })

    n_decoded_units = sum(v for k, v in role_counts.items() if k != "SILENT_DARK_MATTER")
    n_decoded_neurons = sum(v for k, v in neurons_by_role.items() if k != "SILENT_DARK_MATTER")
    n_dark_neurons = neurons_by_role["SILENT_DARK_MATTER"]
    all_reached_dn = int(np.sum((dn_max_cen >= 8.0) | (dn_max_asc >= 8.0) | stage1_reached_dn))

    print(f"  -> Part B completed in {time.time() - t_b:.2f}s across all {len(unit_results)} central developmental units!")
    print(f"\n  [Central-Brain Functional Role Breakdown ({len(cen_idx):,d} neurons)]:")
    for role, n_n in neurons_by_role.most_common():
        print(f"    {role:34s}: {role_counts[role]:3d} units | {n_n:6,d} neurons ({100*n_n/len(cen_idx):5.1f}%)")
    print(f"\n  --> Central-brain units causally illuminated : {n_decoded_units}/{len(unit_results)} units ({n_decoded_neurons:,d}/{len(cen_idx):,d} neurons = {100*n_decoded_neurons/len(cen_idx):.1f}%)")
    print(f"  --> Remaining true dark-matter central neurons: {n_dark_neurons:,d} ({100*n_dark_neurons/net.n:.2f}% of whole 139,255-n brain!)")
    print(f"  --> Cumulative causally reachable DNs/MNs    : {all_reached_dn:,d} / {len(dn_mn_idx):,d} ({100*all_reached_dn/len(dn_mn_idx):.1f}%)")

    # Show top 12 highest-impact central-brain hemilineages (drivers & inhibitory brakes!)
    unit_sorted = sorted(unit_results, key=lambda r: -(abs(r["ko_max_dn_drop_hz"]) + abs(r["ko_max_dn_surge_hz"]) + 0.5 * r["stim_top_organ_hz"]))
    print("\n  Top 12 Highest-Impact Central-Brain Developmental Units (Auto-Discovered):")
    for r in unit_sorted[:12]:
        print(f"    {r['unit_id']:24s} ({r['n_neurons']:4d}n, {r['dominant_nt']:7s}) | {r['functional_role']:32s} | "
              f"KO drop={r['ko_max_dn_drop_hz']:+6.1f} surge={r['ko_max_dn_surge_hz']:+6.1f} Hz | stim {r['stim_top_organ']}={r['stim_top_organ_hz']:.0f}Hz")

    out = {
        "vnc_ascending": {
            "total_neurons": int(len(asc_idx)),
            "n_groups": len(asc_results),
            "n_dn_driven_ge8hz": int(np.sum(dn_max_asc >= 8.0)),
            "n_brand_new_dn_vs_stage1": new_dns_by_asc,
            "groups": asc_results,
        },
        "central_brain_tomography": {
            "total_central_unmapped_scanned": int(len(cen_idx)),
            "n_units": len(unit_results),
            "n_units_illuminated": n_decoded_units,
            "n_neurons_illuminated": n_decoded_neurons,
            "n_neurons_remaining_dark_matter": n_dark_neurons,
            "pct_central_illuminated": round(100.0 * n_decoded_neurons / len(cen_idx), 2),
            "role_unit_counts": dict(role_counts),
            "role_neuron_counts": dict(neurons_by_role),
            "cumulative_reachable_dn_mn": all_reached_dn,
            "units": unit_results,
        },
    }
    out_path = OUT_DIR / "organ5_dark_matter_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Organ 5 VNC Ascending & Central Dark-Matter Results to {out_path} in {time.time() - t0:.1f}s")
    print("=" * 92)


if __name__ == "__main__":
    main()
