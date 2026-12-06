# FlyBrainODE

**From the 139,255-neuron *Drosophila* LIF connectome (Shiu et al., 2024 / FlyWire v783) to a deterministic ODE, self-scaling functional modules, and a single-file Rung-4 decoded brain, backed by 41 Lean 4 theorems.**

![The Connectome Decompilation Funnel](assets/decompilation_ladder.png)

> **Scope note:** This repository approximates and decompiles the **Shiu et al. (2024) LIF connectome simulator** (extended in one explicit vision test with local dendritic shunting on `T4/T5`), not a wet-lab biological fly brain (no gap junctions, neuropeptides, compartmental dendritic ion channels, or ventral nerve cord / male circuits).

![FlyBrainODE vs. 139,255-neuron spiking connectome](assets/ode_vs_spiking.png)

## Rung 2: Dynamical ODE Approximation

| Mode | State & Parameters | Connectome? | Fresh-8 (`r` / L2) | Worst Unseen (`r` / L2) | Runtime (250 ms) |
|---|---|---|---|---|---|
| **`full`** | 139,255n × 5 ODE states, **4 universal constants** | Yes | **0.992** (10.6%) | **0.934** (32.2%) | ~60-144 ms (C++17) |
| **`distilled`** | 30 Dale's-law neuropils ([JSON](params/distilled_30neuropils.json)) | No | **0.988** (12.5%) | **0.900** (36.8%) | ~5.7 ms (NumPy) |
| **[`symbolic`](symbolic_brain.py)** | 9 anatomical compartments (310 const) | No | **0.983** (14.0%) | **0.798** (52.9%) | ~5.5 ms (NumPy) |
| **[`high_level_symbolic`](high_level_symbolic.py)** | 0 matrices; 3 brakes + 4 readouts (115 const) | No | **0.968** (19.1%) | **0.767** (52.7%) | ~2.1 ms (Python) |

* **`full`** is a calibrated moment-closure approximation (Fokker-Planck + Campbell jump-diffusion) with zero per-neuron or readout-specific fitting (`8/8` Shiu optogenetic assays `r = 0.991`; 15,000-neuron cortical transfer `r = 0.962`). Beyond pooled 4-bus benchmarks, [`scripts/audit_single_neuron_dynamics.py`](scripts/audit_single_neuron_dynamics.py) ([results](results/single_neuron_deep_audit.json)) audits single-cell dynamics directly against 6-seed 139,255-neuron spiking `shiu_sim.cpp`:
  * **Active-only single-neuron counts (excluding silent `< 1` spike neurons):** `r = 0.942-0.966` (`17.4-20.7%` L2 across 3 regimes, `7,530-23,647` active neurons; matching/exceeding single-trial LOO spiking `0.937-0.966`, vs. `0.976-0.983` when silent zeros are included).
  * **10 ms temporal trajectories:** median per-neuron `r = 0.923-0.966` on the top 256 active single neurons (vs. LOO `0.760-0.887`, pooled `r = 0.860-0.953`) and pooled `r = 0.961-0.993` (median `0.973-0.989`) across the top 40 distinct FlyWire cell types.
  * **Arbitrary random & high-impact internal perturbations (`seed = 2026`):** `r = 0.982-0.996` on downstream active neurons for excitatory activations (`CB1078`: 360 downstream active; inhibitory `WED033`/`FB7G` stay identically `0` on a silent brain). Scoring **causal knockout deltas ($\Delta r = r_{\mathrm{KO}} - r_{\mathrm{intact}}$)** on paired seeds (preventing unaffected neurons from masking errors): 4 high-impact central hub KOs (`lLN1_bc`, `lLN2X12`, `lLN2P_a`, `lLN2P_b`; `1,889-2,576` downstream affected neurons, `max |Δ| = 21-65` spikes) achieve causal $\Delta r$ `r = 0.742-0.943` (`33.4-71.9%` L2 vs. LOO `0.799-0.975`); 3 of 4 random KOs were silent under this background task (`0` affected neurons), and the weakly active random KO (`AVLP232`, `max |Δ| = 1.0` spk) achieved `r = 0.366` vs. LOO `0.331`.
  * **Long-horizon 1,000 ms rollout (4× longer):** output buses `r = 0.989` (`12.4%` L2) with zero drift between early `20-250 ms` (`r = 0.985`, `11.6%` L2) and late `750-1000 ms` (`r = 0.988`, `10.1%` L2); 1,000 ms active-only single-neuron counts (`22,278` neurons `>= 2` spikes): `r = 0.974` (`16.6%` L2).
* **`distilled`**, **`symbolic`**, and **`high_level_symbolic`** are task-specific reduced-order controllers for the **14 pooled inputs -> 4 aggregate outputs** bus over 250 ms (not whole-brain or single-cell compressions). Across all 17 unseen active regimes, the hardest case is `fresh_sparse_microbursts` (full breakdown in [`results/benchmark_results.json`](results/benchmark_results.json)).

![Asymptotic convergence with neuropil count](assets/neuropil_scaling.png)

## Rung 3: Self-Scaling Functional Decompilation ([`functional/`](functional/))

[`functional/run_rung3_decompiler.py`](functional/run_rung3_decompiler.py) automates functional decompilation across the connectome:
1. **Atlas & backbones:** Probes 200 input ports × 1,415 DNs/MNs to discover **20 bilateral modules** (`R^2 = 72.8%`, `r = 0.8904`) and 174 causal interior hub types (`643n`, `98.4%` isolated sufficiency).
2. **All-pairs arbitration:** Tests all 190 module pairs, finding **53 causal vetoes** and **14 synergies** (`8/8` rescued by automated inhibitory-hub knockouts, e.g. `M02 -| M04`: `-87.3%` rescued to `105.5%` by 18 neurons).
3. **Live Spiking Swap-In (`8/8`):** Excising interior interneurons inside the **live 139,255-neuron spiking simulator** and substituting compact 2-to-5-node ODEs restores 4 canonical circuits (`SEZ r = 0.957 @ 30 ms`, `Looming 0.991`, `Grooming 0.942`, `Odour 0.649` vs. ceiling `0.895`) and 4 auto-discovered deep modules (`M18 0.925`, `M03 0.895`, `M13 0.772`, `M19 0.716`). Also compiles a standalone 20-module brain ([`compiled_functional_fly_brain.py`](functional/compiled_functional_fly_brain.py), `r = 0.851`, `134×` speedup) and verifies CX vector steering (`DNa_L - DNa_R = 2.77 + 12.57 sin(theta - theta_g)`) plus a 5 s 2D arena ([`closed_loop_arena.py`](functional/closed_loop_arena.py)).

## Rung 4: Whole-Brain Semantic Brain ([`decoded_fly_brain.py`](decoded_fly_brain.py) & [`semantic/`](semantic/))

[`decoded_fly_brain.py`](decoded_fly_brain.py) packages the Rung-4 decoded brain into **one standalone NumPy file (0 external files, 0 dense black-box matrices)** combining 4 connectome-informed cognitive organ abstractions with **568 explicit named sparse rules** (`15.1×` sparser than the 8,600-entry dense baseline; [`lever6_symbolic_arbiter_decompiler.py`](semantic/lever6_symbolic_arbiter_decompiler.py)). Sparsity hyperparameters are selected strictly on an internal `390/80` train/validation split (zero test contact), and the **actual exported `decoded_fly_brain.py` executable** is evaluated directly on a **brand-new untouched blind 10-test suite** (including a 1,000 ms rollout): **`Global r = 0.8929`**, **`Global L2 = 37.67%`**, `24-Hub r = 0.8101` (rounding parity vs. in-memory floats: `max |dy| = 0.17 Hz`, `max |dh| = 0.007 Hz`; vs. dense 8,600-entry `r = 0.9179 / 33.48%` L2, `hub r = 0.7949`; on Original-10: `r = 0.8471 / 46.94%` L2, `hub r = 0.8834` vs. dense `0.8310 / 47.97%`):

| Cognitive Organ / Lever | Mechanistic Result (FlyWire-783) | Source |
|---|---|---|
| **1. Optic Lobe Vision (`77,873n`)** | 4-cardinal `Mi9->Mi4` basis on `T4a-d` (`-174°, +16°, -63°, +108°`); `HS = 356 vs 0 Hz`, `H2 = 433 vs 0 Hz`; surround-normaliser KO (`21,546n`) boosts `LC4_L` `+531%`; 2D pixel movies with `T4/T5` shunting drive `HS 43×` & `DNa02 12×`. | [`organ1`](semantic/organ1_optic_lobe.py), [`organ6`](semantic/organ6_optic_complete.py), [`lever1`](semantic/lever1_shunting_vision.py) |
| **2. Mushroom Body (`5,610n`)** | `4.11%` KC sparseness; 2-neuron `APL` KO explodes KC rate `+459.5%`; `ORN_DL1` LTD selectively depresses `DNp10_L` (`-5.2` vs `-0.2 Hz` control). | [`organ2`](semantic/organ2_mushroom_body.py) |
| **3. Central Complex (`2,878n`)** | `42/42` `PEN_a/b` opposite-sign L/R shifts (`+5.9°/-3.6°`); orthogonal `PFNv` (`-80.4°`) + `hDeltaB` (`+114.2°`) allocentric transform + `PFL3` steering. | [`organ3`](semantic/organ3_cx_algebra.py) |
| **4. State Switchboard** | 3 bistable 2-neuron persistent attractors (`CB0216`, `PS061`, `CB0910`); `pC1` amplifies `M07` (`+129%`) and suppresses `M18` (`-63%`). | [`organ4`](semantic/organ4_state_switchboard.py) |
| **5. Simultaneous 10-Organ Swap-In** | Excising **7,664 interior neurons across 10 organs at once** inside the live spiking brain: lesion `r = 0.760` (`62.3%` L2) -> Swap-In **`r = 0.879`** (`43.8%` L2; `0.943` on 5-modal storm). | [`lever3`](semantic/lever3_simultaneous_swapin.py) |
| **6. Dark-Matter Illumination & Arena** | VNC ascending (`1,750n`) + central tomography (`22,118n`) + `295` coincidence AND-gate DNs illuminate **`98.78%` (`137,558 / 139,255`)** of the connectome (`220n / 0.16%` residual central dark matter). Passes `3/3` closed-loop learning + escape + CX homing trials in `0.35 s`. | [`organ5`](semantic/organ5_dark_matter_and_ascending.py), [`lever4`](semantic/lever4_conjunction_tomography.py), [`lever5`](semantic/lever5_multitrial_arena.py) |

* **Verification tiers (do not conflate):** `98.78%` spans live spiking Swap-In (`8` circuits + `7,664n` simultaneous), direct causal perturbations/KOs (`25` modules, `21,898n` central tomography, `1,200+` DNs, `21,546n` optic surround KO), and organ/filter-class algorithmic laws (`77,370n` optic filter bank). `220` central neurons (`0.16%`) and `1,477` peripheral neurons (`1.06%`) remain unilluminated.
* **Connectome-informed reconstruction vs. blind bottom-up discovery:** While Rung 3's module/hub/veto decompiler, Organ 4's central attractor scan, and Lever 6's 568-rule arbiter are automated bottom-up, Organs 1-4 inside [`decoded_fly_brain.py`](decoded_fly_brain.py) (percentile KC thresholding + random projection + prescribed LTD, analytical `sin(err)` CX steering, and threshold latches) are **manually specified analytical abstractions parameterised from connectome experiments**, not algorithms blindly discovered from scratch. As a first proof-of-concept towards genuine zero-prior discovery, [`semantic/blind_symbolic_discoverer.py`](semantic/blind_symbolic_discoverer.py) ([results](results/semantic/blind_symbolic_discovery_results.json)) competes a unified BIC-penalised equation library on 4 unlabelled FlyWire-783 perturbation suites with zero circuit-type hints (`3/4` mechanisms rediscovered: `CB0216` bistable Hill attractor `r = 0.981 / 5.8% L2`, `APL -> KC` nonlinear gain suppression `r = 0.985 / 2.0% L2`, `CX PFL3` trigonometric steering `r = 0.681`; while `Bitter -| Proboscis MN` preferred linear subtraction `r = 0.857`). Fully autonomous discovery of circuit boundaries, latent coordinates, and governing equations across all 139,255 neurons remains an open research frontier.
* **Fidelity vs. abstraction trade-off:** Moving down the funnel trades quantitative single-cell fidelity for semantic readability. Against the 139,255-neuron spiking simulator, `FlyBrainODE(mode="full")` achieves `r = 0.992` (`10.6%` L2) on 4-bus rollouts and `r = 0.942-0.974` (`16.6-20.7%` L2) on active-only single neurons; live 10-organ Swap-In reaches `r = 0.879` (`43.8%` L2); and standalone [`decoded_fly_brain.py`](decoded_fly_brain.py) achieves **`r = 0.8929` (`37.67%` L2)** on the untouched blind 10-test suite and **`r = 0.8471` (`46.94%` L2)** on the original 10-test suite (dropping to `r = 0.69-0.72` / `68-87%` L2 on dense 3-way VNC/auditory conflicts in [`lever6_symbolic_arbiter_results.json`](results/semantic/lever6_symbolic_arbiter_results.json)). [`decoded_fly_brain.py`](decoded_fly_brain.py) explicitly abstracts away single-cell micro-ablations and literal cell-by-cell organ wiring (e.g. using 1,000 random-projection KCs instead of the 5,177 FlyWire KC graph, and analytical `sin(err)` steering instead of 42 `PEN` + 16 `EPG` columns). Against a **real living fly**, the underlying Shiu et al. (2024) LIF simulator itself omits gap junctions, neuropeptides, compartmental dendritic ion channels, short-term plasticity, VNC motor CPGs, and male-specific circuits.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Zero-connectome quick verification (< 5 s: standalone brains + 41 Lean theorems + conformance)
python3 scripts/reproduce_all.py --quick

# 2. Single-command full end-to-end reproduction (fetches FlyWire-783, compiles C++17, recalibrates
#    all constants, regenerates decoded_fly_brain.py, benchmarks all rungs, verifies Lean + C++ bridge)
python3 scripts/reproduce_all.py

# 3. Or run individual components directly
python3 decoded_fly_brain.py                   # Single-file Rung-4 brain (568 named rules, ~30 ms)
python3 fly_brain.py --decompile DNp02         # Inspect any single neuron's ODE
make lean && make conformance                  # 41 Lean 4.34.1 proofs + C++17/Python conformance bridge
```

## Formal Verification & Known Failure Boundaries

* **Lean 4.34.1 ([`lean/verify_lean.py`](lean/verify_lean.py)) + Executable Conformance ([`lean/check_conformance.py`](lean/check_conformance.py)):** **41 / 41 theorems** (`0 sorry`, `0` custom axioms, `0` warnings) across [`FlyBrainVerified.lean`](lean/FlyBrainVerified.lean) (31 dynamical theorems, including full 6-state coupled trajectory label invariance in Theorem 25, multi-step continuous time-scale equivariance in Theorem 26, uniform invariant-box bounds on all 6 state variables `(rate, g, mu, gv, var, p_ref)` in Theorem 29, multi-step ZOH-filtered synaptic & passive membrane first-moment equivalence in Theorem 30, and a formal distributional `¬ ∃ f` synchrony impossibility proof over explicit valid probability distributions in Theorem 31) and [`SemanticFlyBrainProofs.lean`](lean/SemanticFlyBrainProofs.lean) (10 cognitive invariants: `HS/H2` exclusivity, sparse-KC LTD locality/bounds, `PFL3` Lyapunov descent, `PEN` antisymmetry, bistable hysteresis, `pC1` gain inversion, and apex looming veto bound). [`lean/check_conformance.py`](lean/check_conformance.py) empirically checks Theorems 1, 17, 25 (`drift < 1.3e-7`), 26 (`0.0` error at `0.5×`/`2.0×`), 29, 31 (live 4-neuron motif in `cpp/shiu_sim.so`: `p_sync = 0.258` vs. `p_indep = 0.088`), and all 10 semantic invariants directly against the compiled C++17 and Python executables.
* **Failure boundaries:** (1) Shared-input spike synchrony (PING gamma; formally proven impossibility for $O(N)$ marginal closures in Theorem 31). (2) Sparse microbursts (`fresh_sparse_microbursts`, `32-53%` L2) and dense VNC+GNG+AVLP interference (`unseen_vnc_gng_avlp_vs_feeding`, `r = 0.59-0.75`). (3) Additive point-neuron LIF cannot multiply spatiotemporal offsets on `T4/T5` without local dendritic shunting ([`lever1_shunting_vision.py`](semantic/lever1_shunting_vision.py)). (4) Wall-boundary chaotic divergence in 5 s autonomous arena rollouts (`99.6%` sensory-matched vs. `52.4%` autonomous). (5) Finite-basis compiled brains are reduced-order models, not lossless replacements for arbitrary single-neuron micro-interventions.

## Repository Layout

* [`decoded_fly_brain.py`](decoded_fly_brain.py) - **single-file zero-dense-matrix Rung-4 decoded brain** (all 5 organs + 568 explicit named symbolic rules for 24 central hubs & 50 bilateral commands, NumPy only, 0 external files).
* [`high_level_symbolic.py`](high_level_symbolic.py), [`symbolic_brain.py`](symbolic_brain.py), [`fly_brain.py`](fly_brain.py) - Rung-2 standalone ODEs, unified Python API, `--verify`, and `--decompile`.
* [`cpp/flybrain_ode.cpp`](cpp/flybrain_ode.cpp) & [`cpp/shiu_sim.cpp`](cpp/shiu_sim.cpp) - C++17 OpenMP full-graph ODE engine and reference spiking LIF simulator (with live Swap-In hooks).
* [`functional/`](functional/) & [`semantic/`](semantic/) - Rung 3 self-scaling functional decompiler and Rung 4 cognitive organ + 6-lever pipelines.
* [`lean/`](lean/) - 41 Lean 4.34.1 theorems ([`FlyBrainVerified.lean`](lean/FlyBrainVerified.lean), [`SemanticFlyBrainProofs.lean`](lean/SemanticFlyBrainProofs.lean)), kernel verifier, and C++17/Python conformance bridge ([`check_conformance.py`](lean/check_conformance.py)).
* [`scripts/`](scripts/) & [`results/`](results/) - single-command master reproducer ([`reproduce_all.py`](scripts/reproduce_all.py)), SHA-256-pinned FlyWire-783 fetcher, calibration, distillation, benchmark scripts, pinned [`requirements-lock.txt`](requirements-lock.txt), and archived JSON/NPZ outputs.

## References & Licence

Shiu et al. (2024), *Nature* 634, 210-219; Dorkenwald et al. (2024), *Nature* 634, 124-138 (FlyWire v783); Brunel & Sergi (1998) / Fourcaud & Brunel (2002). Released under the [MIT Licence](LICENSE).
