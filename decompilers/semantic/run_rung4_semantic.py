#!/usr/bin/env python3
"""Master End-to-End Rung 4 Whole-Brain Semantic Decompiler Pipeline.

Runs all 4 major cognitive organ decompilers + Pillar 2 Semantic Compiler & 139,255-neuron Audit:
  1. Organ 1: Optic Lobe spatiotemporal vision & 4-cardinal motion basis (77,873n)
  2. Organ 2: Mushroom Body sparse expansion, APL knockout & associative learning (5,610n)
  3. Organ 3: Central Complex full vector-navigation algebra (PEN + PFNv/hDeltaB + PFL2/3, 2,878n)
  4. Organ 4: Central-brain recurrent attractors (CB0216/PS061/CB0910) & state-gating (pC1/mAL)
  5. Pillar 2: Auto-emit executable `semantic_fly_brain.py` + 4-tier 139,255-neuron audit + 5 cognitive checks
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    for script in [
        "organ1_optic_lobe.py",
        "organ2_mushroom_body.py",
        "organ3_cx_algebra.py",
        "organ4_state_switchboard.py",
        "organ5_dark_matter_and_ascending.py",
        "organ6_optic_complete.py",
        "stage4_v2_wholebrain_compiler.py",
        "pillar2_semantic_compiler.py",
    ]:
        ts = time.time()
        print(f"\n>>> Running {script} ...", flush=True)
        subprocess.run([sys.executable, str(HERE / script)], check=True)
        print(f"<<< Finished {script} in {time.time() - ts:.1f}s", flush=True)
    print(f"\nAll Rung 4 Semantic Decompiler stages completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
