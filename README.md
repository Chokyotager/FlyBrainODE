# FlyBrainODE

**Decompiling the 139,255-neuron *Drosophila* LIF connectome (Shiu et al., 2024 / FlyWire v783) into deterministic ODEs, functional & semantic brains, a strictly blind bottom-up symbolic discovery engine, and 41 Lean 4 theorems.**

![The Connectome Decompilation Funnel](assets/decompilation_ladder.png)

> **Scope note:** This repository approximates and decompiles the **Shiu et al. (2024) LIF connectome simulator** (extended in one explicit vision test with local dendritic shunting on `T4/T5`), not a wet-lab biological fly brain (no gap junctions, neuropeptides, compartmental dendritic ion channels, or VNC/male circuits). Fidelity decreases monotonically as models become more abstract.

![FlyBrainODE vs. 139,255-neuron spiking connectome](assets/ode_vs_spiking.png)

## Rung 2: Dynamical ODE Approximation

| Mode | State & Parameters | Connectome? | Fresh-8 (`r` / L2) | Worst Unseen (`r` / L2) | Runtime (250 ms) |
|---|---|---|---|---|---|
| **`full`** | 139,255n × 5 ODE states, **4 universal constants** | Yes | **0.992** (10.6%) | **0.934** (32.2%) | ~60-144 ms (C++17) |
| **`distilled`** | 30 Dale's-law neuropils ([JSON](params/distilled_30neuropils.json)) | No | **0.988** (12.5%) | **0.900** (36.8%) | ~5.7 ms (NumPy) |
| **[`symbolic`](symbolic_brain.py)** | 9 anatomical compartments (310 const) | No | **0.983** (14.0%) | **0.798** (52.9%) | ~5.5 ms (NumPy) |
| **[`high_level_symbolic`](high_level_symbolic.py)** | 0 matrices; 3 brakes + 4 readouts (115 const) | No | **0.968** (19.1%) | **0.767** (52.7%) | ~2.1 ms (Python) |

* **`full` single-neuron & causal audit** ([`scripts/audit_single_neuron_dynamics.py`](scripts/audit_single_neuron_dynamics.py), [results](results/single_neuron_deep_audit.json)): Zero per-neuron fitting (`8/8` Shiu optogenetic assays `r = 0.991`; 15k-neuron cortical transfer `r = 0.962`). Against 6-seed `shiu_sim.cpp`: active-only single-neuron counts `r = 0.942-0.966` (`17.4-20.7%` L2, `7.5k-23.6k` active neurons); 10 ms temporal median `r = 0.923-0.966` on top-256 single cells & `0.961-0.993` on top-40 cell types; random excitatory perturbations `r = 0.982-0.996`; paired causal knockout deltas ($\Delta r = r_{\mathrm{KO}} - r_{\mathrm{intact}}$) on 4 central hubs `r = 0.742-0.943`; 1,000 ms rollout `r = 0.989` (zero drift, active-only single-cell `r = 0.974`).
* **`distilled` / `symbolic` / `high_level_symbolic`** are reduced-order controllers for the **14 pooled inputs -> 4 aggregate outputs** bus over 250 ms (not whole-brain or single-cell compressions; full breakdown in [`results/benchmark_results.json`](results/benchmark_results.json)).

## Rungs 3-4: Functional & Semantic Decompilation ([`functional/`](functional/), [`semantic/`](semantic/), [`decoded_fly_brain.py`](decoded_fly_brain.py))

* **Rung 3 ([`functional/run_rung3_decompiler.py`](functional/run_rung3_decompiler.py)):** Discovers **20 bilateral modules** (`r = 0.8904`), **53 causal vetoes** (`8/8` rescued by inhibitory-hub KOs), **8/8 live spiking Swap-Ins** (`SEZ 0.957`, `Looming 0.991`, `Grooming 0.942`, `M18 0.925`, `M03 0.895`), and compiles [`compiled_functional_fly_brain.py`](functional/compiled_functional_fly_brain.py) (`r = 0.851`, `134×` speedup) + 2D arena ([`closed_loop_arena.py`](functional/closed_loop_arena.py)).
* **Rung 4 ([`decoded_fly_brain.py`](decoded_fly_brain.py)):** Standalone single-file NumPy brain (0 external files, 0 dense matrices) combining 4 connectome-informed organ abstractions (Optic `T4/T5` shunting vision, Mushroom Body `APL/KC` sparsification + LTD, Central Complex `EPG/PEN/PFL3` steering, bistable switchboard) with **568 explicit named sparse rules** selected strictly on internal train/val splits. Directly evaluated on an **untouched blind 10-test suite** (incl. 1,000 ms): **`Global r = 0.8929` (`37.67%` L2)**, `24-Hub r = 0.8101` (rounding parity `0.17 Hz`); simultaneous 10-organ live spiking Swap-In (`7,664` excised neurons) recovers lesion `r = 0.760 -> 0.879`; illumination covers `98.78%` (`137,558 / 139,255`) across live Swap-In, causal perturbations, and optic filter-class laws (`220` central / `1,477` peripheral neurons unilluminated).
* *Caveat:* Organs 1-4 inside `decoded_fly_brain.py` are **connectome-informed analytical abstractions**, not blindly discovered from scratch—motivating the strictly blind decompiler below.

## Strictly Blind Bottom-Up Decompiler ([`blind_decompiler/`](blind_decompiler/))

A 6-stage zero-label, zero-template discovery engine ([`run_blind_decompiler.py`](blind_decompiler/run_blind_decompiler.py)) that reads **only** the anonymous signed graph `(src, dst, w)` through [`oracle.py`](blind_decompiler/oracle.py) (`verify_blindness.py` statically confirms **zero** metadata keys or biological names across all 9 discovery and compiled files):

| Stage | Strictly Blind Operation | Empirical Result (Post-Hoc Unblinded Only in [`stage5_unblind_audit.py`](blind_decompiler/stage5_unblind_audit.py)) |
|---|---|---|
| **1. Graph & Causal Partition** | Flow asymmetry, Tarjan SCC + spectral radius, bidirectional E↔I loops, Laplacian $S^1$ circularity, NMF probing | **39** `IN_*` ports, **20** `REC_*` cores, **12** `INH_*` loops, **10** `RING_*` manifolds, **16** `MOD_*` modules (`63.6%` mean bottleneck lesion drop) |
| **2. Dynamical Probing** | Impulse hysteresis, inhibitory-KO gain explosion, 8-sector angular kicks, $16\times 16$ causal interaction matrix | **7** persistent bistable attractors, **5** gain-control hubs (`KO 1.61-4.99×`), **2** $S^1$ phase-readout rings, **17** vetoes (`-47.3%`), **2** synergies (`+94.1%`) |
| **3. Open-Ended Symbolic GP** | Template-free AST genetic programming (`11` primitives), strict train/val-BIC/untouched-test splits | **14** equations (mean untouched test **`r = 0.8848`**): `RING_03` cosine law `0.796 - 0.702*cos(phi + 0.089)` (**`r = 0.9984`**), `INH_*` (`R^2 = 0.979-0.983`), 2-input `MOD_*` vetoes (`R^2 = 0.884-1.000`), `REC_02` closed-loop bistable rollout (**`r = 0.975`**) |
| **4. Live Spiking Swap-In** | Excise bottlenecks in live 139,255n `shiu_sim.so` + adversarial active-probing refinement | Individual Swap-In recovers `52.9-80.1%` lesion RMSE (`MOD_14`: **`80.1%`, `r = 0.946`**; `MOD_06`: **`78.7%`, `r = 0.928`**); **simultaneous 4-circuit Swap-In** (`197n` excised) recovers **`68.8%` RMSE (`r = 0.9240`)** |
| **5. Post-Hoc Unblinding** | Isolated biological audit of frozen Stages 1-4 discoveries | **Rediscovered:** CX `EPG/PEG/PEN` ring compass (`RING_03`, GP cosine on `PEN_b/PEN2`), bilateral MB `APL↔KC` expanders (`INH_02/00`, `4.99×/3.99×`), optic `CT1/DCH/VCH↔T4/Tm9` (`2.10×`), `CB0216`/`PS061` attractors, Giant Fiber `T2a→DNp01` (`MOD_06`). **Novel:** 5 uncharacterized persistent attractors (`lLN1_bc`, `CB0553/DNge080/059`, `VA2/VA6_adPN`), bilateral `AVLP082/544/084` normalisers (`1.66×`), `+94.1%` `JO-B → R1-6/PPM1201` synergy |
| **6. Blind Compiler** | Auto-emits zero-dense-matrix [`blind_compiled_brain.py`](blind_decompiler/blind_compiled_brain.py) (`370` lines, `strictly_blind: true`) | Directly evaluated on **Untouched Blind-10:** global **`r = 0.8407`** (active `r = 0.7984`, 1,000 ms `r = 0.8108`); **paired causal KO $\Delta r$:** pooled **`r = 0.9622`** (`MOD_14: 0.9917`, `MOD_06: 0.9785`) |

## Quickstart

```bash
pip install -r requirements.txt

python3 scripts/reproduce_all.py --quick          # < 5 s: standalone brains + 41 Lean theorems + conformance
python3 scripts/reproduce_all.py                  # Full end-to-end FlyWire-783 calibration, C++17 & benchmarks
python3 blind_decompiler/run_blind_decompiler.py  # Full 6-stage strictly blind decompiler + blindness audit
python3 decoded_fly_brain.py                      # Single-file Rung-4 brain (568 named rules)
make lean && make conformance                     # 41 Lean 4.34.1 theorems + C++17/Python conformance bridge
```

## Formal Verification & Failure Boundaries

* **Lean 4.34.1 ([`lean/verify_lean.py`](lean/verify_lean.py)) + Conformance ([`lean/check_conformance.py`](lean/check_conformance.py)):** **41 / 41 theorems** (`0 sorry`, `0` custom axioms) across [`FlyBrainVerified.lean`](lean/FlyBrainVerified.lean) (31 dynamical theorems: full 6-state trajectory label invariance Thm 25, multi-step time-scale equivariance Thm 26, uniform 6-state invariant box Thm 29, multi-step filtered first-moment equivalence Thm 30, distributional `¬ ∃ f` synchrony impossibility Thm 31) and [`SemanticFlyBrainProofs.lean`](lean/SemanticFlyBrainProofs.lean) (10 cognitive invariants), empirically cross-checked against compiled C++17 & Python binaries (`drift < 1.3e-7`).
* **Known failure boundaries:** (1) Shared-input spike synchrony (Thm 31 impossibility). (2) Sparse microbursts (`32-53%` L2) and dense 3-way VNC/GNG/AVLP interference (`r = 0.59-0.75`). (3) Additive point-neuron LIF lacks `T4/T5` shunting multiplication without dendritic conductance ([`lever1_shunting_vision.py`](semantic/lever1_shunting_vision.py)). (4) Open-ended blind GP without fixed-point priors drifted off rest on 2/4 bistable ODE rollouts (`REC_00/09`), overshot amplitude on a sharp optic-lobe bump (`RING_09`), and recovers less RMSE on wide 150-neuron bottlenecks (`52.9%`) than compact 15-neuron bottlenecks (`78.7-80.1%`).

## Repository Layout

* [`blind_decompiler/`](blind_decompiler/) - 6-stage strictly blind decompiler (`stage1..6`, `oracle.py`, `verify_blindness.py`, auto-compiled [`blind_compiled_brain.py`](blind_decompiler/blind_compiled_brain.py)).
* [`decoded_fly_brain.py`](decoded_fly_brain.py), [`high_level_symbolic.py`](high_level_symbolic.py), [`symbolic_brain.py`](symbolic_brain.py), [`fly_brain.py`](fly_brain.py) - Standalone Rung-4 & Rung-2 brains and CLI (`--verify`, `--decompile`).
* [`cpp/`](cpp/), [`functional/`](functional/), [`semantic/`](semantic/), [`lean/`](lean/), [`scripts/`](scripts/), [`results/`](results/) - C++17 ODE & LIF simulators, Rung 3-4 pipelines, 41 Lean 4 proofs, master reproducer, and archived JSON results.

## References & Licence

Shiu et al. (2024), *Nature* 634, 210-219; Dorkenwald et al. (2024), *Nature* 634, 124-138 (FlyWire v783); Brunel & Sergi (1998) / Fourcaud & Brunel (2002). Released under the [MIT Licence](LICENSE).
