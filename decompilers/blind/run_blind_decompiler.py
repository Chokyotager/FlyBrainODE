#!/usr/bin/env python3
"""Master Reproducible Runner for the 6-Stage Strictly Blind Connectome Decompiler.

Executes in clean causal isolation:
  Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 -> Stage 6 -> verify_blindness.py -> Stage 5 (Post-Hoc Unblind)

Notice that Stage 5 (the ONLY script allowed to read biological metadata) runs LAST,
purely to audit the already-frozen blind discoveries and compiled executable!
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

BLIND_DIR = Path(__file__).resolve().parent
STEPS = [
    ("Stage 1: Blind Structural & Causal Partitioning", BLIND_DIR / "stage1_blind_partition.py"),
    ("Stage 2: Blind Dynamical Topology & Interaction Discovery", BLIND_DIR / "stage2_blind_topology.py"),
    ("Stage 3: Open-Ended Symbolic GP Equation Discovery", BLIND_DIR / "stage3_symbolic_gp.py"),
    ("Stage 4: Adversarial Probing & Live Spiking Swap-In", BLIND_DIR / "stage4_adversarial_swapin.py"),
    ("Stage 6: Blind Standalone Compiler & Untouched Verification", BLIND_DIR / "stage6_blind_compiler.py"),
    ("Stage 6B: Blind Computational-Semantic Organ Compiler", BLIND_DIR / "stage6_blind_semantic_compiler.py"),
    ("Static Blindness Auditor (All Discovery + Compiled Files)", BLIND_DIR / "verify_blindness.py"),
    ("Stage 5: Post-Hoc Unblinding Scientific Audit (Frozen Results)", BLIND_DIR / "stage5_unblind_audit.py"),
]


def main():
    t0 = time.time()
    for title, script in STEPS:
        print(f"\n>>> Running {title} ({script.name}) ...", flush=True)
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            print(f"FAILED at {script.name} (exit code {res.returncode})")
            sys.exit(res.returncode)
    print(f"\nALL 6 STAGES + STATIC BLINDNESS AUDIT COMPLETED IN {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
