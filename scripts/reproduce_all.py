#!/usr/bin/env python3
"""Master End-to-End Reproduction Script (`scripts/reproduce_all.py`).

Independently regenerates EVERY fitted constant, compiled brain, benchmark, executable conformance
check, and Lean 4 formal proof in the repository from pinned upstream FlyWire-783 Codex files:

  Stage 0 (Setup)  : Fetch & SHA-256-verify all 5 FlyWire-783 Codex files (`scripts/fetch_flywire.py`)
                     and compile C++17 OpenMP engines (`cpp/flybrain_ode.so`, `cpp/shiu_sim.so`).
  Stage 1 (Rung 2) : Recalibrate the 4 universal ODE constants strictly on Train-14
                     (`scripts/calibrate_full.py`), re-distil compressed neuropil models + scaling
                     sweep (`scripts/distill.py`), and reproduce all Rung-2 benchmarks
                     (`scripts/benchmark.py` -> `results/benchmark_results.json`).
  Stage 2 (Rung 3) : Reproduce the 5-stage self-scaling functional decompiler + live Swap-In audits
                     (`functional/run_rung3_decompiler.py`) and canonical circuits (`causal_backbone`,
                     `swap_in_verify`, `cx_and_arbitration`, `functional_brain`, `closed_loop_arena`).
  Stage 3 (Rung 4) : Reproduce all 6 cognitive organs + all 6 closing levers (`semantic/run_rung4_semantic.py`
                     + `semantic/lever6_symbolic_arbiter_decompiler.py` -> regenerates `decoded_fly_brain.py`).
  Stage 4 (Formal) : Run Lean 4.34.1 kernel verification on all 41 theorems (`lean/verify_lean.py`)
                     and execute the C++17 + Python conformance bridge (`lean/check_conformance.py`).

Usage:
  python3 scripts/reproduce_all.py --quick   # Zero-connectome verification (< 5 s): standalone brains + Lean + conformance
  python3 scripts/reproduce_all.py           # Full end-to-end reproduction from FlyWire-783 CSVs (all rungs)
  python3 scripts/reproduce_all.py --rung2 --lean   # Run selected stages only
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run_step(label: str, cmd: list[str], steps_log: list[dict]) -> None:
    print(f"\n{'=' * 88}\n  [REPRODUCE] {label}\n  $ {' '.join(cmd)}\n{'=' * 88}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    dt = round(time.time() - t0, 2)
    entry = {"label": label, "cmd": cmd, "exit_code": proc.returncode, "elapsed_s": dt}
    steps_log.append(entry)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({proc.returncode}): {label}")
    print(f"  [OK] {label} finished in {dt:.2f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce all FlyBrainODE constants, benchmarks, brains, and proofs.")
    ap.add_argument("--quick", action="store_true", help="Zero-connectome verification (standalone brains, Lean 4, conformance).")
    ap.add_argument("--skip-fetch", action="store_true", help="Skip downloading FlyWire-783 CSVs (assume data/ exists).")
    ap.add_argument("--rung2", action="store_true", help="Run Rung 2 calibration, distillation, and benchmark reproduction.")
    ap.add_argument("--rung3", action="store_true", help="Run Rung 3 self-scaling functional decompiler & Swap-In audits.")
    ap.add_argument("--rung4", action="store_true", help="Run Rung 4 cognitive organs, levers, and symbolic brain emission.")
    ap.add_argument("--lean", action="store_true", help="Run Lean 4.34.1 verification (41 theorems) & conformance bridge.")
    args = ap.parse_args()

    t_all = time.time()
    steps_log: list[dict] = []

    if args.quick:
        run_step("Rung-2 zero-connectome self-test", [PY, "fly_brain.py", "--verify"], steps_log)
        run_step("Single-file Rung-4 decoded brain self-test", [PY, "decoded_fly_brain.py"], steps_log)
        run_step("Strictly blind compiled brain self-test", [PY, "decompilers/blind/blind_compiled_brain.py"], steps_log)
        run_step("Static blindness audit (9 discovery + compiled files)", [PY, "decompilers/blind/verify_blindness.py"], steps_log)
        run_step("3-trial embodied cognitive arena", [PY, "decompilers/semantic/lever5_multitrial_arena.py"], steps_log)
        run_step("Lean 4.34.1 verification (41 theorems)", [PY, "lean/verify_lean.py"], steps_log)
        run_step("Executable-to-Lean conformance bridge", [PY, "lean/check_conformance.py"], steps_log)
    else:
        any_sel = args.rung2 or args.rung3 or args.rung4 or args.lean
        do_r2 = args.rung2 or not any_sel
        do_r3 = args.rung3 or not any_sel
        do_r4 = args.rung4 or not any_sel
        do_lean = args.lean or not any_sel

        if (do_r2 or do_r3 or do_r4) and not args.skip_fetch:
            run_step("Fetch & SHA-256-verify FlyWire-783 + 3D coordinates", [PY, "scripts/fetch_flywire.py"], steps_log)
        if do_r2 or do_r3 or do_r4 or do_lean:
            run_step("Compile C++17 OpenMP engines", ["make", "build"], steps_log)

        if do_r2:
            run_step("Rung 2: Calibrate 4 universal constants (Train-14)", [PY, "scripts/calibrate_full.py"], steps_log)
            run_step("Rung 2: Re-distil compressed models & scaling sweep", [PY, "scripts/distill.py", "--scaling-sweep"], steps_log)
            run_step("Rung 2: Full independent benchmark suite", [PY, "scripts/benchmark.py"], steps_log)
            run_step("Rung 2: Active-only, 10 ms temporal, cell-type, perturbation & 1,000 ms audit", [PY, "scripts/audit_single_neuron_dynamics.py"], steps_log)

        if do_r3:
            run_step("Rung 3: 5-stage self-scaling functional decompiler", [PY, "decompilers/functional/run_rung3_decompiler.py"], steps_log)
            run_step("Rung 3: Canonical causal backbones", [PY, "decompilers/functional/causal_backbone.py"], steps_log)
            run_step("Rung 3: Canonical live spiking Swap-In (4/4)", [PY, "decompilers/functional/swap_in_verify.py"], steps_log)
            run_step("Rung 3: CX vector steering & 7-drive arbitration", [PY, "decompilers/functional/cx_and_arbitration.py"], steps_log)
            run_step("Rung 3: 6-module functional brain & 2D arena", [PY, "decompilers/functional/functional_brain.py"], steps_log)
            run_step("Rung 3: 5-second closed-loop 2D arena", [PY, "decompilers/functional/closed_loop_arena.py"], steps_log)

        if do_r4:
            run_step("Rung 4: Cognitive organs 1-6 & levers 1-5", [PY, "decompilers/semantic/run_rung4_semantic.py"], steps_log)
            run_step("Rung 4: Lever 6 symbolic arbiter & regenerate decoded_fly_brain.py", [PY, "decompilers/semantic/lever6_symbolic_arbiter_decompiler.py"], steps_log)
            run_step("Rung 4: Self-test regenerated decoded_fly_brain.py", [PY, "decoded_fly_brain.py"], steps_log)
            run_step("Blind Decompiler: 6-stage zero-label discovery, live Swap-In & compiler", [PY, "decompilers/blind/run_blind_decompiler.py"], steps_log)

        if do_lean:
            run_step("Lean 4.34.1 verification (41 theorems)", [PY, "lean/verify_lean.py"], steps_log)
            run_step("Executable-to-Lean conformance bridge", [PY, "lean/check_conformance.py"], steps_log)

    manifest = {
        "mode": "quick" if args.quick else "full",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "steps": steps_log,
        "all_passed": True,
    }
    out_path = REPO_ROOT / "results" / "reproduction_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nALL {len(steps_log)} REPRODUCTION STEPS PASSED in {manifest['total_elapsed_s']:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
