#!/usr/bin/env python3
"""Reproduce calibration of the 4 universal dimensionless constants strictly on `Train-14`.

Locks all label/observer/readout/flux/threshold parameters strictly to their physical defaults:
  gain = 1.0, ro_scales = 1.0, thr = 0.0, c_flux = 0.0, c_skew = 0.0, c_res == c_bs.
Optimises ONLY the 4 universal constants (tau_base_ms, c_adapt_tau, c_bs, c_var_scale) on the
14 basic training regimes (`Train-14`, 6-seed spiking GT), then evaluates zero-shot on
`Held-Out-4`, `OOD-5`, and `Fresh-8`.

Usage:
  make build
  python3 scripts/calibrate_full.py --maxiter 60 --out data/calibrated_full.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fly_brain import FlyBrainODE, UNIVERSAL_PARAMS
from benchmark import (
    SEEDS,
    ShiuSpikingSim,
    build_fresh8_suite,
    build_repertoire_suite,
    corr_and_rel,
    run_gt_suite,
)


def _set_4_universal_params(exact_ode, tau_base: float, c_adapt: float, c_bs: float, c_var: float) -> None:
    p = exact_ode.params
    p["tau_base_ms"] = float(tau_base)
    p["c_adapt_tau"] = float(c_adapt)
    p["c_bs"] = float(c_bs)
    p["c_res"] = float(c_bs)
    p["c_var_scale"] = float(c_var)
    if exact_ode.backend == "cpp":
        pf32 = exact_ode._pf32
        ones4 = np.ones(4, dtype=np.float32)
        zeros4 = np.zeros(4, dtype=np.float32)
        rc = exact_ode._lib.fp_set_params(
            exact_ode._h,
            ctypes.c_float(tau_base), ctypes.c_float(c_adapt),
            ctypes.c_float(c_bs), ctypes.c_float(c_bs),
            ctypes.c_float(c_var), ctypes.c_float(1.0),
            ctypes.c_float(0.0), ctypes.c_float(1.0),
            ctypes.c_float(1.0), ctypes.c_float(0.0),
            ctypes.c_float(p["sigma_0"]),
            ones4.ctypes.data_as(pf32), zeros4.ctypes.data_as(pf32), ones4.ctypes.data_as(pf32),
        )
        if rc != 0:
            raise ValueError(f"Native fp_set_params rejected ({tau_base}, {c_adapt}, {c_bs}, {c_var}).")
    else:
        exact_ode._refresh_numpy_derived()


def main():
    ap = argparse.ArgumentParser(description="Calibrate the 4 universal constants strictly on Train-14.")
    ap.add_argument("--maxiter", type=int, default=60, help="Maximum Nelder-Mead iterations")
    ap.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    t0 = time.time()
    sim = ShiuSpikingSim()
    brain = FlyBrainODE(mode="full", backend="auto")
    sp_p, ro_p = brain.full.sens_ports, brain.full.readout_ports
    train_reg, held_reg, ood_reg = build_repertoire_suite(T=500)
    fresh_reg = build_fresh8_suite(T=500)

    print("[1] Generating 6-seed spiking GT strictly on Train-14 (plus unseen eval sets)...", flush=True)
    _, Y_tr_gt, _ = run_gt_suite(sim, sp_p, ro_p, train_reg, n_seeds=6, seed_base=SEEDS["train_base"])
    _, Y_ho_gt, _ = run_gt_suite(sim, sp_p, ro_p, held_reg, n_seeds=6, seed_base=SEEDS["heldout_base"])
    ood_names, Y_ood_gt, _ = run_gt_suite(sim, sp_p, ro_p, ood_reg, n_seeds=6, seed_base=SEEDS["ood_base"])
    _, Y_fr_gt, _ = run_gt_suite(sim, sp_p, ro_p, fresh_reg, n_seeds=8, seed_base=SEEDS["fresh8_base"])
    act_ood = [i for i, nm in enumerate(ood_names) if nm != "ood_silent"]

    train_waves = list(train_reg.values())
    eval_calls = [0]

    def loss_fn(theta: np.ndarray) -> float:
        tau_b, c_adp, c_bs, c_var = (float(v) for v in theta)
        if not (4.0 <= tau_b <= 25.0 and 0.5 <= c_adp <= 30.0 and 0.1 <= c_bs <= 2.5 and 0.1 <= c_var <= 2.0):
            return 10.0
        _set_4_universal_params(brain.exact, tau_b, c_adp, c_bs, c_var)
        preds = np.stack([brain.run(w)["motor_bins"] for w in train_waves], axis=0)
        r_tr, rel_tr = corr_and_rel(Y_tr_gt[:, 2:], preds[:, 2:])
        eval_calls[0] += 1
        return rel_tr + 0.5 * (1.0 - r_tr)

    # Neutral biophysical initial guess (tau_base=12ms, c_adapt=8, c_bs=0.8, c_var=0.5)
    x0 = np.array([12.0, 8.0, 0.80, 0.50], dtype=np.float64)
    print(f"[2] Optimising 4 universal constants on Train-14 (maxiter={args.maxiter})...", flush=True)
    res = minimize(loss_fn, x0, method="Nelder-Mead", options={"maxiter": args.maxiter, "xatol": 1e-2, "fatol": 1e-4})
    tau_b, c_adp, c_bs, c_var = (float(v) for v in res.x)
    _set_4_universal_params(brain.exact, tau_b, c_adp, c_bs, c_var)

    def _eval(reg_dict, y_gt, idx_slice=None):
        yp = np.stack([brain.run(w)["motor_bins"] for w in reg_dict.values()], axis=0)
        if idx_slice is not None:
            y_gt, yp = y_gt[idx_slice], yp[idx_slice]
        return corr_and_rel(y_gt[:, 2:], yp[:, 2:]), corr_and_rel(y_gt, yp)

    (r_tr, e_tr), _ = _eval(train_reg, Y_tr_gt)
    (r_ho, e_ho), (r_ho0, e_ho0) = _eval(held_reg, Y_ho_gt)
    (r_ood, e_ood), (r_ood0, e_ood0) = _eval(ood_reg, Y_ood_gt, act_ood)
    (r_fr, e_fr), (r_fr0, e_fr0) = _eval(fresh_reg, Y_fr_gt)

    print(f"[3] Calibration finished in {time.time() - t0:.1f}s ({eval_calls[0]} evals):")
    print(f"    Calibrated : tau_base={tau_b:.4f}, c_adapt={c_adp:.4f}, c_bs=c_res={c_bs:.4f}, c_var={c_var:.4f}")
    print(f"    Shipped    : tau_base={UNIVERSAL_PARAMS['tau_base_ms']:.4f}, c_adapt={UNIVERSAL_PARAMS['c_adapt_tau']:.4f}, c_bs=c_res={UNIVERSAL_PARAMS['c_bs']:.4f}, c_var={UNIVERSAL_PARAMS['c_var_scale']:.4f}")
    print(f"    Train-14   : r={r_tr:.4f} ({e_tr*100:.2f}% L2)")
    print(f"    Fresh-8    : 20-250ms r={r_fr:.4f} ({e_fr*100:.2f}%) | 0-250ms r={r_fr0:.4f} ({e_fr0*100:.2f}%)")
    print(f"    OOD-5      : 20-250ms r={r_ood:.4f} ({e_ood*100:.2f}%) | 0-250ms r={r_ood0:.4f} ({e_ood0*100:.2f}%)")
    print(f"    Held-Out-4 : 20-250ms r={r_ho:.4f} ({e_ho*100:.2f}%) | 0-250ms r={r_ho0:.4f} ({e_ho0*100:.2f}%)")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "calibrated_params": {"tau_base_ms": round(tau_b, 4), "c_adapt_tau": round(c_adp, 4), "c_bs": round(c_bs, 4), "c_res": round(c_bs, 4), "c_var_scale": round(c_var, 4)},
            "shipped_params": UNIVERSAL_PARAMS,
            "metrics_20_250ms": {"train_14": [round(r_tr, 4), round(e_tr, 4)], "fresh_8": [round(r_fr, 4), round(e_fr, 4)], "ood_5": [round(r_ood, 4), round(e_ood, 4)], "held_out_4": [round(r_ho, 4), round(e_ho, 4)]},
            "metrics_0_250ms": {"fresh_8": [round(r_fr0, 4), round(e_fr0, 4)], "ood_5": [round(r_ood0, 4), round(e_ood0, 4)], "held_out_4": [round(r_ho0, 4), round(e_ho0, 4)]},
        }, indent=2))
        print(f"    Saved to {out_p}")


if __name__ == "__main__":
    main()
