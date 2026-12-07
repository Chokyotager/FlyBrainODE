#!/usr/bin/env python3
"""Master End-to-End Self-Scaling Rung 3 Functional Decompiler Pipeline.

Runs all 5 fully automated, zero-prior stages on the 139,255-neuron FlyWire-783 connectome:
  Stage 1: Whole-brain zero-prior sensory x command atlas (200 ports x 1,415 DNs/MNs -> 20 modules)
  Stage 2: Automated causal backbone discovery + computational motif classifier (20/20 modules)
  Stage 3: Automated 20x20 whole-brain pairwise arbitration graph + causal inhibitory hub proofs
  Stage 4: Automated functional code compiler -> standalone `compiled_functional_fly_brain.py`
  Stage 5: Automated Live Spiking Swap-In audit on brand-new auto-discovered deep circuits

Usage:
  PYTHONPATH=. python functional/run_rung3_decompiler.py            # Stages 1-4 (~45s)
  PYTHONPATH=. python functional/run_rung3_decompiler.py --swap-in  # Stages 1-5 (includes live 139k spiking Swap-In)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_stage(script_name: str) -> None:
    t0 = time.time()
    print(f"\n>>> Running {script_name} ...", flush=True)
    subprocess.run([sys.executable, str(HERE / script_name)], check=True)
    print(f"<<< Finished {script_name} in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap-in", action="store_true", help="Also run Stage 5 Live Spiking Swap-In audit (~3-4 min).")
    args = ap.parse_args()

    t_all = time.time()
    run_stage("stage1_wholebrain_atlas.py")
    run_stage("stage2_backbone_and_motifs.py")
    run_stage("stage3_wholebrain_arbitration.py")
    run_stage("stage4_auto_compiler.py")
    if args.swap_in:
        run_stage("stage5_auto_swapin_audit.py")
    print(f"\nAll requested Rung 3 Functional Decompiler stages finished in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
