#!/usr/bin/env python3
"""Deep Single-Neuron, Cell-Type, Temporal, Random-Perturbation & 1,000 ms Long-Horizon Audit.

Directly addresses the limitation of single-regime 250 ms accumulated-count benchmarks by testing
`FlyBrainODE(mode="full", backend="cpp")` against multi-seed 139,255-neuron spiking `shiu_sim.cpp` on:

  1. Active-only single-neuron spike counts (explicitly excluding silent `< 1 spike` neurons so zeros
     cannot inflate Pearson `r`) across 3 distinct multi-sensory regimes.
  2. Full 10 ms temporal trajectories across the top 256 active individual neurons AND top 40 distinct
     FlyWire `primary_type` cell types (with true leave-one-out single-trial spiking reference).
  3. Arbitrary random internal perturbations (pinned seed 2026): 4 random central-brain cell-type
     activations (+180 Hz) + 4 random central-brain silencing knockouts under multimodal drive,
     scored on both output buses AND downstream active individual neurons.
  4. Long-horizon 1,000 ms rollout (100 bins x 10 ms, 4x longer than 250 ms), comparing early
     (20-250 ms) vs. late (750-1000 ms) accuracy to test explicitly for long-horizon drift.

Outputs: `results/single_neuron_deep_audit.json`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fly_brain import FlyBrainODE, PORT_NAMES, RO_NAMES
from benchmark import ShiuSpikingSim, corr_and_rel, make_port_stim

OUT_PATH = REPO_ROOT / "results" / "single_neuron_deep_audit.json"


def loo_corr_and_rel(trials: np.ndarray) -> Tuple[float, float]:
    """True leave-one-out single-trial stochastic reference: each seed vs mean of remaining seeds."""
    S = trials.shape[0]
    rs, rels = [], []
    for s in range(S):
        other = np.delete(trials, s, axis=0).mean(axis=0)
        r, rel = corr_and_rel(other, trials[s])
        rs.append(r)
        rels.append(rel)
    return float(np.mean(rs)), float(np.mean(rels))


def run_ode_full_binned(
    ode: FlyBrainODE,
    waves: Dict[str, np.ndarray],
    T_ms: int,
    rec_idx: np.ndarray,
    ext_idx: np.ndarray | None = None,
    ext_hz_seq: np.ndarray | None = None,
    silenced_idx: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run full 139,255-neuron C++17 ODE for T_ms (dt=1 ms), returning:
       - ro_bins   [n_bins, 4]        (10 ms binned expected spikes across 4 output buses)
       - rec_bins  [n_bins, len(rec)] (10 ms binned expected spikes for rec_idx neurons)
       - all_cnts  [139255]           (total expected spikes over T_ms for EVERY neuron)
    """
    full = ode.full
    full.reset()
    full.mod_gain[:] = 1.0
    if silenced_idx is not None and len(silenced_idx) > 0:
        full.mod_gain[silenced_idx] = 0.0
    full.sync_mod_gain()

    n_bins = T_ms // 10
    N = full.n
    all_idx = np.ascontiguousarray(np.arange(N, dtype=np.int32))
    rbuf = np.zeros(N, dtype=np.float32)

    ro_bins = np.zeros((n_bins, len(RO_NAMES)), dtype=np.float64)
    rec_bins = np.zeros((n_bins, len(rec_idx)), dtype=np.float64)
    all_cnts = np.zeros(N, dtype=np.float64)

    # Resample waves (provided at dt=0.5 ms -> len 2*T_ms) to 1 ms steps
    n_wave = len(next(iter(waves.values())))
    step_ratio = n_wave // T_ms
    s_mat = np.zeros((T_ms, len(PORT_NAMES)), dtype=np.float32)
    for pi, pname in enumerate(PORT_NAMES):
        w = waves[pname]
        if step_ratio == 2:
            s_mat[:, pi] = 0.5 * (w[0::2][:T_ms] + w[1::2][:T_ms])
        else:
            s_mat[:, pi] = w[:T_ms]

    p_all = all_idx.ctypes.data_as(full._pi32)
    p_rbuf = rbuf.ctypes.data_as(full._pf32)
    ext_i32 = np.ascontiguousarray(ext_idx, dtype=np.int32) if ext_idx is not None and len(ext_idx) > 0 else None

    for t in range(T_ms):
        ehz = None
        if ext_i32 is not None and ext_hz_seq is not None:
            v = float(ext_hz_seq[t])
            if v > 1e-3:
                ehz = np.full(len(ext_i32), v, dtype=np.float32)
        ro = full.step_raw(s_mat[t], ext_idx=ext_i32 if ehz is not None else None, ext_hz=ehz)
        full._lib.fp_get_rates(full._h, N, p_all, p_rbuf)
        b = t // 10
        ro_bins[b] += ro
        rec_bins[b] += rbuf[rec_idx]
        all_cnts += rbuf
    return ro_bins, rec_bins, all_cnts


def make_regimes(T_halfms: int = 500) -> Dict[str, Dict[str, np.ndarray]]:
    t = np.linspace(0.0, 1.0, T_halfms)
    z = np.zeros(T_halfms, dtype=np.float32)
    def empty(): return {k: z.copy() for k in PORT_NAMES}

    # Regime 1: 14-port pink noise (unseen)
    rng = np.random.default_rng(99999)
    r1 = empty()
    for k in PORT_NAMES:
        raw = np.cumsum(rng.standard_normal(T_halfms)).astype(np.float32)
        raw -= raw.min()
        if raw.max() > 1e-6:
            raw = raw / raw.max() * float(rng.uniform(40.0, 180.0))
        raw[:40] = 0.0
        r1[k] = raw

    # Regime 2: Multi-modal sensory conflict (sugar + bitter + vis_looming + grooming_bristle + olf_appetitive)
    r2 = empty()
    r2["sugar"] = np.where((t >= 0.08) & (t < 0.90), 140.0, 0.0).astype(np.float32)
    r2["bitter"] = np.where((t >= 0.35) & (t < 0.70), 120.0, 0.0).astype(np.float32)
    r2["vis_looming"] = np.where((t >= 0.55) & (t < 0.85), 160.0, 0.0).astype(np.float32)
    r2["grooming_bristle"] = np.where((t >= 0.20) & (t < 0.55), 110.0, 0.0).astype(np.float32)
    r2["olf_appetitive"] = np.where((t >= 0.12) & (t < 0.80), 130.0, 0.0).astype(np.float32)

    # Regime 3: Antiphase oscillating visual/olfactory/mechanosensory/VNC switching
    r3 = empty()
    mask = (t >= 0.08).astype(np.float32)
    r3["vis_looming"] = (mask * 120.0 * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t))).astype(np.float32)
    r3["vis_object_flow"] = (mask * 120.0 * (0.5 - 0.5 * np.sin(2 * np.pi * 4.0 * t))).astype(np.float32)
    r3["olf_appetitive"] = (mask * 110.0 * (0.5 + 0.5 * np.cos(2 * np.pi * 3.0 * t))).astype(np.float32)
    r3["olf_aversive"] = (mask * 110.0 * (0.5 - 0.5 * np.cos(2 * np.pi * 3.0 * t))).astype(np.float32)
    r3["auditory"] = (mask * 100.0 * (0.5 + 0.5 * np.sin(2 * np.pi * 5.0 * t))).astype(np.float32)
    r3["ascending_vnc"] = (mask * 90.0).astype(np.float32)

    return {"pink_14port": r1, "multimodal_conflict": r2, "oscillating_switching": r3}


def make_long_1000ms_regime() -> Dict[str, np.ndarray]:
    T = 2000  # 1,000 ms @ dt=0.5 ms
    t = np.linspace(0.0, 1.0, T)
    z = np.zeros(T, dtype=np.float32)
    w = {k: z.copy() for k in PORT_NAMES}
    w["sugar"] = np.where((t >= 0.03) & (t < 0.95), 130.0 * (0.6 + 0.4 * np.sin(2 * np.pi * 2.5 * t)), 0.0).astype(np.float32)
    w["bitter"] = np.where((t >= 0.25) & (t < 0.45), 140.0, np.where((t >= 0.72) & (t < 0.88), 130.0, 0.0)).astype(np.float32)
    w["vis_looming"] = np.where((t >= 0.15) & (t < 0.30), 160.0, np.where((t >= 0.60) & (t < 0.80), 170.0, 0.0)).astype(np.float32)
    w["vis_object_flow"] = np.where((t >= 0.42) & (t < 0.58), 150.0, 0.0).astype(np.float32)
    w["olf_appetitive"] = np.where(t >= 0.05, 110.0 * (0.5 + 0.5 * np.cos(2 * np.pi * 3.0 * t)), 0.0).astype(np.float32)
    w["grooming_bristle"] = np.where((t >= 0.50) & (t < 0.75), 120.0, 0.0).astype(np.float32)
    w["ascending_vnc"] = np.where((t >= 0.78) & (t < 0.96), 130.0, 0.0).astype(np.float32)
    return w


def main():
    t0 = time.time()
    print("=" * 94)
    print("  DEEP AUDIT: Active-Only Single-Neuron, 10 ms Temporal, Cell-Type, Perturbation & 1,000 ms")
    print("=" * 94, flush=True)

    ode = FlyBrainODE(mode="full", backend="cpp")
    spk = ShiuSpikingSim()
    fw = np.load(REPO_ROOT / "data" / "flywire_783.npz", allow_pickle=False)
    N = int(len(fw["roots"]))
    primary_type = np.asarray(fw["primary_type"])
    super_class = np.asarray(fw["super_class"])
    sens_ports = ode.full.sens_ports
    ro_ports = ode.full.readout_ports
    all_idx = np.arange(N, dtype=np.int32)
    n_seeds = 6

    # =========================================================================
    # PART 1 & 2: Active-Only Single-Neuron Counts + 10 ms Temporal Trajectories
    #             across 3 Distinct Multi-Sensory Regimes & Top 40 Cell Types
    # =========================================================================
    regimes = make_regimes(T_halfms=500)
    part12 = {}
    for r_i, (rname, waves) in enumerate(regimes.items()):
        p_idx, p_hz = make_port_stim(sens_ports, waves)
        # First pass: 6 spiking seeds recording ALL 139,255 neurons in 25 x 10 ms bins
        # (25 * 139,255 * 4 bytes = 13.9 MB per seed -> super fast in C++!)
        spk_bins_all = np.zeros((n_seeds, 25, N), dtype=np.float32)
        for s in range(n_seeds):
            spk_bins_all[s] = spk.run_binned(500, 20, all_idx, p_idx, p_hz, seed=9100 + r_i * 100 + s * 17)

        gt_bins_all = spk_bins_all.mean(axis=0)  # [25, N]
        gt_cnts = gt_bins_all.sum(axis=0)        # [N]
        spk_cnts = spk_bins_all.sum(axis=1)      # [S, N]

        # Select top 256 active individual neurons + top 40 distinct FlyWire primary_types
        top256 = np.argsort(-gt_cnts)[:256].astype(np.int32)
        type_to_idx: Dict[str, List[int]] = {}
        active_nz = np.flatnonzero(gt_cnts >= 1.0)
        for nid in active_nz:
            pt = str(primary_type[nid])
            if pt:
                type_to_idx.setdefault(pt, []).append(int(nid))
        # Top 40 active cell types by total spike volume (with >= 2 neurons each)
        top_types = sorted(
            [(pt, np.array(idxs, dtype=np.int32)) for pt, idxs in type_to_idx.items() if len(idxs) >= 2],
            key=lambda kv: -float(gt_cnts[kv[1]].sum()),
        )[:40]

        # Run full ODE recording top256 + all 139,255 totals
        # Actually record ALL 139,255 bins (25 x 139,255) directly from ODE too so we have exact per-cell-type temporal traces!
        ode_bins_all = np.zeros((25, N), dtype=np.float32)
        full = ode.full
        full.reset(); full.mod_gain[:] = 1.0; full.sync_mod_gain()
        s_mat = np.zeros((250, len(PORT_NAMES)), dtype=np.float32)
        for pi, pname in enumerate(PORT_NAMES):
            w = waves[pname]
            s_mat[:, pi] = 0.5 * (w[0::2][:250] + w[1::2][:250])
        rbuf = np.zeros(N, dtype=np.float32)
        p_all = all_idx.ctypes.data_as(full._pi32)
        p_rbuf = rbuf.ctypes.data_as(full._pf32)
        for t in range(250):
            full.step_raw(s_mat[t])
            full._lib.fp_get_rates(full._h, N, p_all, p_rbuf)
            ode_bins_all[t // 10] += rbuf
        ode_cnts = ode_bins_all.sum(axis=0)

        # (a) Whole-brain vs Active-only (>=1 spike) vs Strongly active (>=5 spikes)
        m_act = gt_cnts >= 1.0
        m_str = gt_cnts >= 5.0
        r_all, l2_all = corr_and_rel(gt_cnts, ode_cnts)
        r_act, l2_act = corr_and_rel(gt_cnts[m_act], ode_cnts[m_act])
        r_str, l2_str = corr_and_rel(gt_cnts[m_str], ode_cnts[m_str])
        loo_act_r, loo_act_l2 = loo_corr_and_rel(spk_cnts[:, m_act])
        loo_str_r, loo_str_l2 = loo_corr_and_rel(spk_cnts[:, m_str])

        # (b) 10 ms Temporal Trajectories on Active Window (bins 2..24) for Top 256 Active Neurons
        gt_256 = gt_bins_all[2:, top256]
        ode_256 = ode_bins_all[2:, top256]
        spk_256 = spk_bins_all[:, 2:, top256]
        r_t256_pool, l2_t256_pool = corr_and_rel(gt_256, ode_256)
        loo_t256_r, loo_t256_l2 = loo_corr_and_rel(spk_256)
        per_n_rs = [corr_and_rel(gt_256[:, j], ode_256[:, j])[0] for j in range(len(top256)) if gt_256[:, j].std() > 1e-4]
        per_n_loo = [loo_corr_and_rel(spk_256[:, :, j])[0] for j in range(len(top256)) if gt_256[:, j].std() > 1e-4]

        # (c) 10 ms Temporal Trajectories across Top 40 Individual FlyWire Cell Types
        gt_ct = np.stack([gt_bins_all[2:, idxs].sum(axis=1) for _, idxs in top_types], axis=1)
        ode_ct = np.stack([ode_bins_all[2:, idxs].sum(axis=1) for _, idxs in top_types], axis=1)
        spk_ct = np.stack([spk_bins_all[:, 2:, idxs].sum(axis=2) for _, idxs in top_types], axis=2)
        r_ct_pool, l2_ct_pool = corr_and_rel(gt_ct, ode_ct)
        loo_ct_r, loo_ct_l2 = loo_corr_and_rel(spk_ct)
        per_ct_rs = [corr_and_rel(gt_ct[:, j], ode_ct[:, j])[0] for j in range(len(top_types)) if gt_ct[:, j].std() > 1e-4]

        part12[rname] = {
            "all_139k_counts": {"r": round(r_all, 4), "l2_pct": round(l2_all * 100, 2)},
            "active_ge1_counts": {
                "n_neurons": int(m_act.sum()),
                "r": round(r_act, 4),
                "l2_pct": round(l2_act * 100, 2),
                "loo_spiking_r": round(loo_act_r, 4),
                "loo_spiking_l2_pct": round(loo_act_l2 * 100, 2),
            },
            "strong_ge5_counts": {
                "n_neurons": int(m_str.sum()),
                "r": round(r_str, 4),
                "l2_pct": round(l2_str * 100, 2),
                "loo_spiking_r": round(loo_str_r, 4),
                "loo_spiking_l2_pct": round(loo_str_l2 * 100, 2),
            },
            "temporal_10ms_top256_neurons": {
                "pooled_r": round(r_t256_pool, 4),
                "pooled_l2_pct": round(l2_t256_pool * 100, 2),
                "loo_spiking_pooled_r": round(loo_t256_r, 4),
                "median_per_neuron_r": round(float(np.median(per_n_rs)), 4),
                "median_per_neuron_loo_r": round(float(np.median(per_n_loo)), 4),
            },
            "temporal_10ms_top40_cell_types": {
                "pooled_r": round(r_ct_pool, 4),
                "pooled_l2_pct": round(l2_ct_pool * 100, 2),
                "loo_spiking_pooled_r": round(loo_ct_r, 4),
                "median_per_type_r": round(float(np.median(per_ct_rs)), 4),
                "sample_types": [pt for pt, _ in top_types[:10]],
            },
        }
        print(
            f"  [{rname:22s}] All139k r={r_all:.4f} | Active(>=1, n={int(m_act.sum()):5d}) r={r_act:.4f} (L2={l2_act*100:.1f}%, LOO={loo_act_r:.4f}) "
            f"| 10ms Top256 r={r_t256_pool:.4f} (med={np.median(per_n_rs):.3f} vs LOO {np.median(per_n_loo):.3f}) "
            f"| 10ms Top40 Types r={r_ct_pool:.4f} (med={np.median(per_ct_rs):.3f})",
            flush=True,
        )

    # =========================================================================
    # PART 3: Arbitrary Random Internal Perturbations (4 Activations + 4 KOs)
    # =========================================================================
    rng_p = np.random.default_rng(2026)
    central_types: List[Tuple[str, np.ndarray]] = []
    for pt in sorted(set(str(x) for x in primary_type[super_class == "central"] if x)):
        idxs = np.flatnonzero((super_class == "central") & (primary_type == pt))
        if 12 <= len(idxs) <= 150:
            central_types.append((pt, idxs.astype(np.int32)))

    chosen_idx = rng_p.choice(len(central_types), size=8, replace=False)
    act_targets = [central_types[int(k)] for k in chosen_idx[:4]]
    ko_targets = [central_types[int(k)] for k in chosen_idx[4:]]

    part3_act, part3_ko = {}, {}
    empty_waves = {k: np.zeros(500, dtype=np.float32) for k in PORT_NAMES}
    bg_waves = regimes["multimodal_conflict"]
    bg_pidx, bg_phz = make_port_stim(sens_ports, bg_waves)

    print("\n  [Arbitrary Random Internal Perturbations (seed=2026)]", flush=True)
    for k_i, (pt, tidx) in enumerate(act_targets):
        # Direct +180 Hz activation of random central cell type for t in [20, 220] ms
        ext_hz_half = np.zeros(500, dtype=np.float32); ext_hz_half[40:440] = 180.0
        ext_hz_1ms = np.zeros(250, dtype=np.float32); ext_hz_1ms[20:220] = 180.0
        p_hz_mat = np.repeat(ext_hz_half[:, None], len(tidx), axis=1)
        spk_cnts = np.zeros((n_seeds, N), dtype=np.float32)
        for s in range(n_seeds):
            spk_cnts[s] = spk.run_binned(500, 500, all_idx, tidx, p_hz_mat, seed=9500 + k_i * 50 + s * 13)[0]
        gt_cnt = spk_cnts.mean(axis=0)
        _, _, ode_cnt = run_ode_full_binned(ode, empty_waves, 250, tidx, ext_idx=tidx, ext_hz_seq=ext_hz_1ms)
        # Downstream active neurons (excluding the directly stimulated neurons themselves!)
        down_mask = (gt_cnt >= 1.0)
        down_mask[tidx] = False
        r_down, l2_down = corr_and_rel(gt_cnt[down_mask], ode_cnt[down_mask]) if down_mask.sum() >= 5 else (0.0, 0.0)
        loo_down_r, _ = loo_corr_and_rel(spk_cnts[:, down_mask]) if down_mask.sum() >= 5 else (0.0, 0.0)
        part3_act[pt] = {
            "n_stimulated": int(len(tidx)),
            "n_downstream_active": int(down_mask.sum()),
            "downstream_active_r": round(r_down, 4),
            "downstream_active_l2_pct": round(l2_down * 100, 2),
            "loo_spiking_r": round(loo_down_r, 4),
        }
        print(f"    ACT {pt:18s} ({len(tidx):3d}n) -> {int(down_mask.sum()):4d} downstream active | r={r_down:.4f} (L2={l2_down*100:.1f}%, LOO={loo_down_r:.4f})", flush=True)

    # Compute paired intact baseline on `multimodal_conflict` using EXACT SAME seeds per KO so we can
    # evaluate causal knockout deltas: Delta_r = r_knockout - r_intact (eliminating unaffected-neuron inflation!)
    ode_intact_cnt = run_ode_full_binned(ode, bg_waves, 250, np.array([0], dtype=np.int32))[2]

    # Add 4 high-impact causal central hubs (most active central types during multimodal_conflict) alongside the 4 random KOs!
    bg_cnt_ref = part12["multimodal_conflict"]["active_ge1_counts"]
    # Find top 4 active central cell types under multimodal_conflict for strong causal delta tests
    hi_cands = []
    for pt, tidx in central_types:
        act_sum = float(ode_intact_cnt[tidx].sum())
        if act_sum > 20.0:
            hi_cands.append((act_sum, pt, tidx))
    hi_cands.sort(reverse=True)
    high_impact_ko = [(pt, tidx) for _, pt, tidx in hi_cands[:4]]

    all_ko_specs = [(f"random:{pt}", pt, tidx) for pt, tidx in ko_targets] + [(f"high_impact:{pt}", pt, tidx) for pt, tidx in high_impact_ko]

    for k_i, (label, pt, tidx) in enumerate(all_ko_specs):
        spk_ko = np.zeros((n_seeds, N), dtype=np.float32)
        spk_base = np.zeros((n_seeds, N), dtype=np.float32)
        for s in range(n_seeds):
            sd = 9700 + k_i * 50 + s * 13
            # Paired common-random-numbers intact vs KO runs!
            spk_base[s] = spk.run_binned(500, 500, all_idx, bg_pidx, bg_phz, seed=sd)[0]
            spk_ko[s] = spk.run_binned(500, 500, all_idx, bg_pidx, bg_phz, seed=sd, silenced_idx=tidx)[0]
        gt_ko = spk_ko.mean(axis=0)
        gt_base = spk_base.mean(axis=0)
        gt_delta = gt_ko - gt_base
        spk_delta = spk_ko - spk_base

        ode_ko = run_ode_full_binned(ode, bg_waves, 250, tidx, silenced_idx=tidx)[2]
        ode_delta = ode_ko - ode_intact_cnt

        # Exclude the directly silenced neurons themselves when scoring downstream causal Delta_r!
        down_mask = np.ones(N, dtype=bool)
        down_mask[tidx] = False
        # Affected downstream neurons: |Delta_r_gt| >= 0.5 spikes OR |Delta_r_ode| >= 0.5 spikes
        aff_mask = down_mask & ((np.abs(gt_delta) >= 0.5) | (np.abs(ode_delta) >= 0.5))
        r_abs, l2_abs = corr_and_rel(gt_ko[gt_ko >= 1.0], ode_ko[gt_ko >= 1.0])
        if int(aff_mask.sum()) >= 5:
            r_dr, l2_dr = corr_and_rel(gt_delta[aff_mask], ode_delta[aff_mask])
            loo_dr_r, loo_dr_l2 = loo_corr_and_rel(spk_delta[:, aff_mask])
        else:
            r_dr, l2_dr, loo_dr_r, loo_dr_l2 = 0.0, 0.0, 0.0, 0.0
        # Also report Delta_r across ALL downstream active neurons (gt_base >= 1 or gt_ko >= 1)
        act_down = down_mask & ((gt_base >= 1.0) | (gt_ko >= 1.0))
        r_dr_all, l2_dr_all = corr_and_rel(gt_delta[act_down], ode_delta[act_down])
        loo_dr_all_r, _ = loo_corr_and_rel(spk_delta[:, act_down])

        part3_ko[label] = {
            "cell_type": pt,
            "n_silenced": int(len(tidx)),
            "n_downstream_affected_ge05": int(aff_mask.sum()),
            "delta_r_affected": {
                "r": round(r_dr, 4),
                "l2_pct": round(l2_dr * 100, 2),
                "loo_spiking_r": round(loo_dr_r, 4),
                "loo_spiking_l2_pct": round(loo_dr_l2 * 100, 2),
            },
            "delta_r_all_downstream_active": {
                "n_neurons": int(act_down.sum()),
                "r": round(r_dr_all, 4),
                "l2_pct": round(l2_dr_all * 100, 2),
                "loo_spiking_r": round(loo_dr_all_r, 4),
            },
            "absolute_post_ko_active_r": round(r_abs, 4),
            "max_abs_delta_gt": round(float(np.max(np.abs(gt_delta[down_mask]))), 2),
            "max_abs_delta_ode": round(float(np.max(np.abs(ode_delta[down_mask]))), 2),
        }
        print(
            f"    KO  {label:24s} ({len(tidx):3d}n) | affected={int(aff_mask.sum()):4d}n (max|d|={np.max(np.abs(gt_delta[down_mask])):5.1f} spk) "
            f"| Delta_r={r_dr:.4f} (L2={l2_dr*100:5.1f}%, LOO={loo_dr_r:.4f}) | all-down Delta_r={r_dr_all:.4f} (LOO={loo_dr_all_r:.4f})",
            flush=True,
        )

    # =========================================================================
    # PART 4: Long-Horizon 1,000 ms Rollout (Early 20-250 ms vs Late 750-1000 ms)
    # =========================================================================
    long_waves = make_long_1000ms_regime()
    lp_idx, lp_hz = make_port_stim(sens_ports, long_waves)
    ro_union = np.unique(np.concatenate([ro_ports[k] for k in RO_NAMES])).astype(np.int32)
    ro_pos = {k: np.searchsorted(ro_union, ro_ports[k]) for k in RO_NAMES}

    spk_long_ro = np.zeros((n_seeds, 100, len(RO_NAMES)), dtype=np.float32)
    spk_long_cnt = np.zeros((n_seeds, N), dtype=np.float32)
    for s in range(n_seeds):
        # 100 bins x 10 ms on output buses + full 1,000 ms count on all 139,255 neurons
        b_ro = spk.run_binned(2000, 20, ro_union, lp_idx, lp_hz, seed=9900 + s * 19)
        for ri, rname in enumerate(RO_NAMES):
            spk_long_ro[s, :, ri] = b_ro[:, ro_pos[rname]].sum(axis=1)
        spk_long_cnt[s] = spk.run_binned(2000, 2000, all_idx, lp_idx, lp_hz, seed=9900 + s * 19)[0]

    gt_long_ro = spk_long_ro.mean(axis=0)
    gt_long_cnt = spk_long_cnt.mean(axis=0)
    ode_long_ro, _, ode_long_cnt = run_ode_full_binned(ode, long_waves, 1000, ro_union)

    r_l_full, l2_l_full = corr_and_rel(gt_long_ro[2:], ode_long_ro[2:])
    r_l_early, l2_l_early = corr_and_rel(gt_long_ro[2:25], ode_long_ro[2:25])
    r_l_late, l2_l_late = corr_and_rel(gt_long_ro[75:100], ode_long_ro[75:100])
    loo_l_r, loo_l_l2 = loo_corr_and_rel(spk_long_ro[:, 2:])
    m_lact = gt_long_cnt >= 2.0
    r_lcnt_all, l2_lcnt_all = corr_and_rel(gt_long_cnt, ode_long_cnt)
    r_lcnt_act, l2_lcnt_act = corr_and_rel(gt_long_cnt[m_lact], ode_long_cnt[m_lact])
    loo_lcnt_r, _ = loo_corr_and_rel(spk_long_cnt[:, m_lact])

    part4 = {
        "duration_ms": 1000,
        "output_buses_20_1000ms": {
            "r": round(r_l_full, 4),
            "l2_pct": round(l2_l_full * 100, 2),
            "loo_spiking_r": round(loo_l_r, 4),
            "loo_spiking_l2_pct": round(loo_l_l2 * 100, 2),
        },
        "early_window_20_250ms": {"r": round(r_l_early, 4), "l2_pct": round(l2_l_early * 100, 2)},
        "late_window_750_1000ms": {"r": round(r_l_late, 4), "l2_pct": round(l2_l_late * 100, 2)},
        "single_neuron_1000ms_all_139k": {"r": round(r_lcnt_all, 4), "l2_pct": round(l2_lcnt_all * 100, 2)},
        "single_neuron_1000ms_active_ge2": {
            "n_neurons": int(m_lact.sum()),
            "r": round(r_lcnt_act, 4),
            "l2_pct": round(l2_lcnt_act * 100, 2),
            "loo_spiking_r": round(loo_lcnt_r, 4),
        },
    }
    print(
        f"\n  [1,000 ms Long Horizon] Output buses: full r={r_l_full:.4f} (L2={l2_l_full*100:.1f}%, LOO={loo_l_r:.4f}) "
        f"| Early(20-250ms) r={r_l_early:.4f} (L2={l2_l_early*100:.1f}%) vs Late(750-1000ms) r={r_l_late:.4f} (L2={l2_l_late*100:.1f}%)"
    )
    print(
        f"                          1,000 ms Single-Neuron Active(>=2, n={int(m_lact.sum()):5d}): r={r_lcnt_act:.4f} (L2={l2_lcnt_act*100:.1f}%, LOO={loo_lcnt_r:.4f})"
    )

    out = {
        "n_seeds_spiking": n_seeds,
        "part12_multiregime_active_and_temporal": part12,
        "part3_random_internal_perturbations": {"activations": part3_act, "knockouts": part3_ko},
        "part4_long_horizon_1000ms": part4,
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\n  Saved {OUT_PATH} in {out['elapsed_s']:.2f}s")
    print("=" * 94)


if __name__ == "__main__":
    main()
