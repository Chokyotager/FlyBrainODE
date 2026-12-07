# FlyBrainODE

**Decompiling the 139,255-neuron *Drosophila* LIF connectome (Shiu et al., 2024 / FlyWire v783) into deterministic ODEs, functional & semantic brains, a strictly blind bottom-up symbolic discovery engine, and 41 Lean 4 theorems.**

![The Connectome Decompilation Funnel](assets/decompilation_ladder.png)

> **Scope note:** This repository approximates and decompiles the **Shiu et al. (2024) LIF connectome simulator** (extended in one explicit vision test with local dendritic shunting on `T4/T5`), not a wet-lab biological fly brain (no gap junctions, neuropeptides, compartmental dendritic ion channels, or VNC/male circuits). Quantitative fidelity decreases monotonically as abstractions become more compact.

![FlyBrainODE vs. 139,255-neuron spiking connectome](assets/ode_vs_spiking.png)

## Rung 2: Dynamical ODE Approximation

| Mode | State & Parameters | Connectome? | Fresh-8 (`r` / L2) | Worst Unseen (`r` / L2) | Runtime (250 ms) |
|---|---|---|---|---|---|
| **`full`** | 139,255n × 5 ODE states, **4 universal constants** | Yes | **0.992** (10.6%) | **0.934** (32.2%) | ~60-144 ms (C++17) |
| **`distilled`** | 30 Dale's-law neuropils ([JSON](models/distilled_30neuropils.json)) | No | **0.988** (12.5%) | **0.900** (36.8%) | ~5.7 ms (NumPy) |
| **[`symbolic`](models/symbolic_brain.py)** | 9 anatomical compartments (310 const) | No | **0.983** (14.0%) | **0.798** (52.9%) | ~5.5 ms (NumPy) |
| **[`high_level_symbolic`](models/high_level_symbolic.py)** | 0 matrices; 3 brakes + 4 readouts (115 const) | No | **0.968** (19.1%) | **0.767** (52.7%) | ~2.1 ms (Python) |

* **`full` single-neuron & causal audit** ([`audit_single_neuron_dynamics.py`](scripts/audit_single_neuron_dynamics.py), [results](results/single_neuron_deep_audit.json)): Zero per-neuron fitting (`8/8` Shiu optogenetic assays `r = 0.991`; 15k-neuron cortical transfer `r = 0.962`). Against 6-seed `shiu_sim.cpp`: active-only single-neuron counts `r = 0.942-0.966` (`17.4-20.7%` L2, `7.5k-23.6k` active cells); 10 ms temporal median `r = 0.923-0.966` on top-256 single cells & `0.961-0.993` on top-40 cell types; random excitatory perturbations `r = 0.982-0.996`; paired causal knockout deltas ($\Delta r = r_{\mathrm{KO}} - r_{\mathrm{intact}}$) on 4 central hubs `r = 0.742-0.943`; 1,000 ms rollout `r = 0.989` (zero drift, active-only single-cell `r = 0.974`).
* **`distilled` / `symbolic` / `high_level_symbolic`** are reduced-order controllers for the **14 pooled inputs -> 4 aggregate outputs** bus over 250 ms (full breakdown in [`benchmark_results.json`](results/benchmark_results.json)).

## Rungs 3-4: Connectome-Informed Functional & Semantic Brains

* **Rung 3 ([`decompilers/functional/`](decompilers/functional/)):** Discovers **20 bilateral modules** (`r = 0.8904`), **53 causal vetoes** (`8/8` rescued by inhibitory-hub KOs), **8/8 live spiking Swap-Ins** (`SEZ 0.957`, `Looming 0.991`, `Grooming 0.942`, `M18 0.925`, `M03 0.895`), and compiles [`compiled_functional_fly_brain.py`](decompilers/functional/compiled_functional_fly_brain.py) (`r = 0.851`, `134×` speedup) + 2D arena ([`closed_loop_arena.py`](decompilers/functional/closed_loop_arena.py)).
* **Rung 4 ([`decoded_fly_brain.py`](decoded_fly_brain.py), [`decompilers/semantic/`](decompilers/semantic/)):** Single-file NumPy brain (0 external files, 0 dense matrices) pairing 4 connectome-informed organ abstractions (Optic `T4/T5` shunting, MB `APL/KC` + LTD, CX `EPG/PEN/PFL3` steering, bistable switchboard) with **568 named sparse rules** selected strictly on internal train/val splits. Directly evaluated on an **untouched blind 10-test suite**: **`r = 0.8929` (`37.67%` L2)**, `24-Hub r = 0.8101` (rounding parity `0.17 Hz`); simultaneous 10-organ live spiking Swap-In (`7,664` excised neurons) recovers lesion `r = 0.760 -> 0.879`; `98.78%` (`137,558 / 139,255`) illuminated across Swap-In, perturbations, and optic filter laws (`220` central / `1,477` peripheral neurons unilluminated).
* *Caveat:* Organs 1-4 inside `decoded_fly_brain.py` are manually structured analytical abstractions parameterised from connectome experiments—motivating the strictly blind bottom-up discovery engine below.

## Strictly Blind Bottom-Up Decompiler ([`decompilers/blind/`](decompilers/blind/))

A deterministic 6-stage zero-label, zero-template discovery engine ([`run_blind_decompiler.py`](decompilers/blind/run_blind_decompiler.py)) reading **only** the anonymous signed graph `(src, dst, w)` through [`oracle.py`](decompilers/blind/oracle.py) (`verify_blindness.py` statically verifies **zero** FlyWire metadata keys or biological names across all 9 discovery and compiled files):

| Stage | Strictly Blind Method | Verified Result (Post-Hoc Unblinded Only in [`stage5_unblind_audit.py`](decompilers/blind/stage5_unblind_audit.py)) |
|---|---|---|
| **1. Graph & Causal Partition** | Flow asymmetry, Tarjan SCC + spectral radius, E↔I loops, Laplacian $S^1$ circularity, NMF probing | **39** `IN_*` ports, **20** `REC_*` cores, **12** `INH_*` loops, **10** `RING_*` manifolds, **16** `MOD_*` modules (`64.4%` mean lesion drop) |
| **2. Dynamical Probing** | Impulse hysteresis, inhibitory-KO gain explosion, 8-sector kicks, $16\times 16$ interaction matrix | **7** persistent bistable attractors, **5** gain-control hubs (`KO 1.61-4.99×`), **2** $S^1$ phase-readout rings, **20** vetoes (`-47.3%`), **4** synergies (`+160.5%`) |
| **3. Open-Ended Symbolic GP** | Template-free AST GP (`11` primitives) + continuous ODE shooting + canonical $S^1$ `(cos phi, sin phi)` coords; train/val-BIC/untouched-test | **14** equations (mean untouched test **`r = 0.9165`**, non-ODE **`R^2 = 0.8543`**): **4/4** closed-loop bistable attractor rollouts (**`r = 0.9883`**, `REC_00: 0.9914`, `REC_04: 0.9908`), `RING_03` cosine readout (`r = 0.959`), `INH_*` (`R^2 = 0.965-0.974`), 2-input `MOD_*` vetoes (`R^2 = 0.897-1.000`) |
| **4. Live Spiking Swap-In** | Direct `shiu_sim.so` calibration (`seed=42`), Rank-2 NMF bottleneck modes, delay-cascade filters, validation-gated adversarial refinement | **Simultaneous 4-circuit Swap-In** (`213` excised neurons concurrently): **`81.9%` RMSE recovery (`80.1 -> 14.5 Hz`, `r = 0.9706`)**; single-circuit mean **`68.0%` (`r = 0.9189`)** (`MOD_14: 83.5% / 0.957`, `MOD_10: 78.3% / 0.923`, `MOD_01: 65.2% / 0.924`, `MOD_02: 45.1% / 0.872`) |
| **5. Post-Hoc Unblinding** | Isolated anatomical audit of frozen Stages 1-4 | **Rediscovered:** CX `EPG/PEG/PEN` ring compass (`RING_03`, `circ_r = 0.972`, 31 phase-tuned readouts), bilateral MB `APL↔KC` expanders (`INH_02/00`, `4.99×/3.99×`), optic `CT1/DCH/VCH↔T4/Tm9` (`2.10×`), `CB0216`/`PS061` attractors, Giant Fiber `T2a→DNp01` (`MOD_10`). **Novel:** 5 uncharacterized persistent attractors (`lLN1_bc`, `CB0553/DNge080/059`, `VA2/VA6_adPN`), bilateral `AVLP082/544/084` normalisers (`1.66×`), cross-modal synergies |
| **6. Blind Compiler** | Auto-emits zero-dense-matrix [`blind_compiled_brain.py`](decompilers/blind/blind_compiled_brain.py) (`306` lines, `536` sparse rules, `20` blind hubs + validation-gated attractors) | Directly evaluated: **Untouched Blind-10 `r = 0.9535`** (active `0.9378`, L2 `26.2%`, 1,000 ms `0.9571`); **Sealed Holdout-10 `r = 0.9636`** (active `0.9509`, L2 `22.4%`, 1,000 ms `0.9846`); **Paired Causal KO $\Delta r$:** 4-deep **`r = 0.9890`**, 8-deep **`r = 0.9872`** (`0.961-0.997` across all 8 modules) |

## Quickstart

```bash
pip install -r requirements.txt

python3 scripts/reproduce_all.py --quick          # < 10 s: standalone brains + blindness check + 41 Lean theorems
python3 scripts/reproduce_all.py                  # Full FlyWire-783 calibration, C++17, Rungs 2-4 & blind pipeline
make blind                                        # Full 6-stage strictly blind decompiler + static blindness audit
python3 decoded_fly_brain.py                      # Single-file Rung-4 brain (568 named rules)
make lean && make conformance                     # 41 Lean 4.34.1 theorems + C++17/Python conformance bridge
```

## Formal Verification & Failure Boundaries

* **Lean 4.34.1 ([`lean/verify_lean.py`](lean/verify_lean.py)) + Conformance ([`lean/check_conformance.py`](lean/check_conformance.py)):** **41 / 41 theorems** (`0 sorry`, `0` custom axioms) across [`FlyBrainVerified.lean`](lean/FlyBrainVerified.lean) (31 dynamical theorems: 6-state trajectory label invariance Thm 25, multi-step time-scale equivariance Thm 26, uniform 6-state invariant box Thm 29, multi-step filtered first-moment equivalence Thm 30, distributional `¬ ∃ f` synchrony impossibility Thm 31) and [`SemanticFlyBrainProofs.lean`](lean/SemanticFlyBrainProofs.lean) (10 cognitive invariants), cross-checked against compiled C++17 & Python binaries (`drift < 1.3e-7`).
* **Known failure boundaries:** (1) Shared-input spike synchrony (Thm 31 impossibility). (2) Sparse microbursts (`32-53%` L2) and dense 3-way VNC/GNG/AVLP interference (`r = 0.59-0.75`). (3) Additive point-neuron LIF lacks `T4/T5` shunting multiplication without dendritic conductance ([`lever1_shunting_vision.py`](decompilers/semantic/lever1_shunting_vision.py)). (4) In the blind decompiler, a localized optic-lobe bump (`RING_09`, node `79408`) yields negative test $R^2 = -0.20$ on interleaved points, and wide 150-neuron visual bottlenecks (`MOD_02`, `45.1%` RMSE rec) compress less cleanly than compact 15-35n bottlenecks (`78.3-83.5%`).

## Repository Layout

* [`fly_brain.py`](fly_brain.py) & [`decoded_fly_brain.py`](decoded_fly_brain.py) - Flagship Rung-2 API/CLI (`--verify`, `--decompile`) and standalone zero-dense-matrix Rung-4 brain.
* [`decompilers/`](decompilers/) - [`blind/`](decompilers/blind/) (6-stage strictly blind discovery & [`blind_compiled_brain.py`](decompilers/blind/blind_compiled_brain.py)), [`functional/`](decompilers/functional/) (Rung 3), and [`semantic/`](decompilers/semantic/) (Rung 4).
* [`models/`](models/) - Reduced-order ODE models ([`symbolic_brain.py`](models/symbolic_brain.py), [`high_level_symbolic.py`](models/high_level_symbolic.py), [`distilled_30neuropils.json`](models/distilled_30neuropils.json)).
* [`cpp/`](cpp/), [`lean/`](lean/), [`scripts/`](scripts/), [`results/`](results/), [`assets/`](assets/) - C++17 ODE & LIF simulators, 41 Lean 4 proofs + conformance bridge, reproducer/benchmark scripts, archived JSON outputs, and figures.

## References & Licence

Shiu et al. (2024), *Nature* 634, 210-219; Dorkenwald et al. (2024), *Nature* 634, 124-138 (FlyWire v783); Brunel & Sergi (1998) / Fourcaud & Brunel (2002). Released under the [MIT Licence](LICENSE).
