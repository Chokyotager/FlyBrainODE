# FlyBrainODE

**Deterministic ODE reduction, self-scaling functional decompilation, and whole-brain semantic compilation of the 139,255-neuron *Drosophila* LIF connectome model (Shiu et al., 2024 / FlyWire v783).**

`FlyBrainODE` climbs the connectome decompilation ladder from **structural wiring** (Rung 1) to **zero-spiking Fokker-Planck dynamics** (Rung 2), **self-scaling multi-module functional decompilation with live spiking Swap-In proofs** (Rung 3), and **whole-brain semantic cognitive organs covering 98.78% of the connectome** (Rung 4), backed by **41 machine-checked Lean 4 theorems**.

> **Scope note:** This repository decompiles and approximates the **Shiu et al. (2024) leaky integrate-and-fire (LIF) connectome simulator** (extended in one explicit vision module with a local dendritic shunting term on `T4/T5`), not a wet-lab biological fly brain (no gap junctions, neuromodulatory peptides, compartmental dendritic ion channels, or ventral nerve cord / male-specific circuitry).

![FlyBrainODE vs. 139,255-neuron spiking connectome](assets/ode_vs_spiking.png)

## Rung 2: Dynamical Modes (Zero-Spiking ODE Reduction)

| Mode | Dynamical State | Parameters | Connectome Required? | Pooled Fresh-8 (`r` / L2) | Worst Unseen Regime (`r` / L2) | Runtime (250 ms) |
|---|---|---|---|---|---|---|
| **`full`** | 139,255 neurons × 5 ODE states | **4 universal constants** on the FlyWire graph | Yes (`flywire_783.npz`) | **0.992** (10.6%) | **0.934** (32.2%) | **~60-144 ms** (C++17) |
| **`distilled`** | 30 Dale's-law neuropils (20 E + 10 I) | Plain JSON ([distilled_30neuropils.json](params/distilled_30neuropils.json)) | No | **0.988** (12.5%) | **0.900** (36.8%) | **~5.7 ms** (NumPy) |
| **[`symbolic`](symbolic_brain.py)** | 9 named anatomical compartments (6 E + 3 I) | Standalone ([symbolic_brain.py](symbolic_brain.py), 310 const) | No | **0.983** (14.0%) | **0.798** (52.9%) | **~5.5 ms** (NumPy) |
| **[`high_level_symbolic`](high_level_symbolic.py)** | Zero recurrent matrices; 3 scalar brakes + 4 readout ODEs | Standalone ([high_level_symbolic.py](high_level_symbolic.py), 115 const) | No | **0.968** (19.1%) | **0.767** (52.7%) | **~2.1 ms** (Python) |

* `full` is a **full-resolution deterministic approximation** on the 139,255-neuron FlyWire graph using **zero** per-neuron, per-class, or readout-specific fitting (`0.00%` drift under neuron relabelling, readout-tag flips, sensory-tag flips, parallel-edge splitting, and continuous time-scale rescaling). Under a single 14-port pink-noise stimulus (`fresh_random_14port_pink`), its **250 ms accumulated spike counts** across all 139,255 individual neurons achieve `r = 0.9822` (`92.1%` within 1 spike); it passes `8/8` Shiu et al. (2024) optogenetic assays (`r = 0.991`), transfers zero-shot to a synthetic 15,000-neuron mammalian-cortex E/I network (`r = 0.962` vs. single-trial LOO spiking reference `r = 0.778`), and runs in `~144 ms` on dense 14-port input (`~60-87 ms` on sparse stimuli) vs. `~255 ms` per single spiking seed.
* `distilled`, `symbolic`, and `high_level_symbolic` compress only the **14 pooled sensory inputs -> 4 aggregate output buses** mapping over **250 ms** rollouts (not full brain computation, spatial vision, or single-neuron readouts):
  * `distilled` uses 30 named Dale's-law neuropils (`r = 0.993` OOD, `r = 0.988` Fresh-8).
  * `symbolic` lives in **[`symbolic_brain.py`](symbolic_brain.py)** (9 named compartments, zero external files; `r = 0.992` OOD, `r = 0.983` Fresh-8).
  * `high_level_symbolic` lives in **[`high_level_symbolic.py`](high_level_symbolic.py)** (zero recurrent matrices, 115 explicit scalar terms; `r = 0.984` OOD, `r = 0.968` Fresh-8, `r = 0.964` Held-Out).
* Pooled correlations weight high-amplitude regimes heavily and can hide weaker individual cases; for all four modes, the hardest individual regime across all 17 unseen active regimes is `fresh_sparse_microbursts` (reported in the **Worst Unseen Regime** column above, with full per-regime breakdowns in [`results/benchmark_results.json`](results/benchmark_results.json)).

### Asymptotic Scaling with Neuropil Count

Adding Dale's-law neuropil compartments (`K = 6 -> 9 -> 12 -> 18 -> 30 -> 48 -> 139,255`) monotonically reduces generalisation error across every unseen suite towards the full-graph ODE and the single-trial leave-one-out spiking reference (`Fresh-8`: `r = 0.991`, `10.2%` L2):

![Asymptotic convergence with neuropil count](assets/neuropil_scaling.png)

All scores compare 10 ms binned motor/descending/endocrine traces (`250 ms` rollouts) against the multi-seed ensemble mean of the 139,255-neuron spiking simulator using Pearson correlation `r` and relative L2 error `% L2` (`||y_ode - y_gt|| / ||y_gt||`). Headline numbers use the active stimulus window (`20-250 ms`, bins 2-24, excluding pre-onset baseline ticks before stimulus onset at `12.5-25 ms`); full `0-250 ms` scores (all 25 bins, within `0.001` of active-window `r`) are reported alongside them in [`results/benchmark_results.json`](results/benchmark_results.json). The dotted line shows the true leave-one-out single-trial spiking reference (each seed scored against the mean of the remaining seeds) - a Monte Carlo variability reference rather than a hard accuracy ceiling, as a deterministic predictor of the ensemble mean has zero trial-to-trial variance and can exceed a single stochastic realisation.

## Rung 3: Self-Scaling Functional Decompilation (`functional/`)

To move from dynamics to verifiable function without hand-picking circuits, [`functional/run_rung3_decompiler.py`](functional/run_rung3_decompiler.py) runs a **5-stage automated functional decompiler** directly over the FlyWire-783 connectome:

1. **Whole-brain sensorimotor atlas ([`stage1_wholebrain_atlas.py`](functional/stage1_wholebrain_atlas.py)):** Probes all 200 sensory/visual/central input ports against all 1,415 descending and motor neurons (DNs/MNs), automatically discovering **20 bilateral functional modules** via NMF (`R^2 = 72.8%`, `r = 0.8904`; 152 active ports, 873 reachable DNs/MNs).
2. **Causal interior backbones & motifs ([`stage2_backbone_and_motifs.py`](functional/stage2_backbone_and_motifs.py)):** Identifies 174 unique causal interior hub cell types (`643` neurons) achieving **98.4%** mean isolated sufficiency across `20/20` modules, and auto-classifies each module into 6 computational motifs (including ipsilateral/contralateral steering, divisive gain control, and bilateral synchrony).
3. **All-pairs cross-module arbitration ([`stage3_wholebrain_arbitration.py`](functional/stage3_wholebrain_arbitration.py)):** Tests all `20 × 20` (`190` unordered pairs), discovering **53 causal cross-module vetoes** and **14 synergies**, with `8/8` automated inhibitory-hub knockouts rescuing vetoed modules (e.g. `M02 -| M04`: `-87.3%` suppression rescued to `105.5%` by silencing 18 GABA/Glut hub neurons).
4. **Standalone whole-brain functional compiler ([`stage4_auto_compiler.py`](functional/stage4_auto_compiler.py) -> [`compiled_functional_fly_brain.py`](functional/compiled_functional_fly_brain.py)):** Automatically emits a zero-dependency 20-module / 40-channel bilateral Python brain (`r = 0.8509`, `L2 = 46.7%`, mean module `r = 0.8555`, `134×` faster than the full spiking connectome).
5. **Live Spiking Swap-In proofs ([`swap_in_verify.py`](functional/swap_in_verify.py), [`stage5_auto_swapin_audit.py`](functional/stage5_auto_swapin_audit.py)):** Excises the interior interneurons inside the **live 139,255-neuron spiking simulator** and replaces them with compact 2-to-5-node ODE equations at runtime. **8 / 8** circuits (4 canonical + 4 newly auto-discovered deep circuits) pass live Swap-In:
   * Canonical (`4/4`): `SEZ Feeding` (`r = 0.8863 / 0.9568 @ 30 ms`, `95.2%` recovery), `Looming Escape` (`r = 0.9913`, `99.0%` recovery), `Antennal Grooming` (`r = 0.9415`, `93.9%` recovery), `Olfactory Pursuit` (`r = 0.5948 / 0.6492 @ 30 ms` vs. single-trial spiking ceiling `0.7571 / 0.8946`, `100.2%` recovery).
   * Auto-discovered deep modules (`4/4`): `M18` (`-100%` lesion -> `r = 0.9247 @ 30 ms` with a 4-node ODE), `M03 LC10a/AOTU025/019` (`-74.7%` -> `r = 0.8946 @ 30 ms`), `M13` contralateral (`r = 0.7721 @ 30 ms`), `M19` (`-100%` -> `r = 0.7160 @ 30 ms`).
* Also includes connectome-native **Central Complex vector steering & 7-drive arbitration** ([`cx_and_arbitration.py`](functional/cx_and_arbitration.py): `PFL3_L = -113.7°`, `PFL3_R = +105.1°`, `DNa_L - DNa_R = +2.77 + 12.57 sin(theta - theta_g - 0.01)`; looming left suppresses `DNa_L` by `-99.3%` while exciting `DNa_R` `+53 Hz`, rescued `0.4 -> 40.0 Hz` by 16-neuron GABA/Glut KO) and a **5-second closed-loop 2D arena** ([`closed_loop_arena.py`](functional/closed_loop_arena.py): `toxic_border_groom_wall` autonomous `r = 0.9560`, `90.6%` ethogram match, `8.51 mm` final position difference; `plume_forage_predator_ambush` `99.6%` sensory-matched vs. `52.4%` autonomous due to wall-boundary chaotic divergence).

## Rung 4: Whole-Brain Semantic Decompilation (`semantic/`)

Rung 4 decompiles the **6 major cognitive organs** of the FlyWire-783 connectome and executes **6 closing levers** unifying vision, memory, navigation, internal state, simultaneous multi-organ Swap-In, dark-matter illumination, embodied behaviour, and formal proofs:

### Decompiled Cognitive Organs

| Organ / Subsystem | Neurons Covered | Mechanistic Discovery & Causal Verification | Script |
|---|---|---|---|
| **1. Optic Lobe Vision & Filter Bank** | **77,873** (`77,370` in 197 types classified into 9 filter classes + 522 visual centrifugal) | Pure-synapse 4-cardinal `Mi9 -> Mi4` spatial basis on `T4a-d` (`-174.1°, +15.6°, -62.8°, +108.3°`, Rayleigh `0.71-0.73`); Lobula Plate motion steering (`HS = 356 vs 0 Hz`, `H2 = 433 vs 0 Hz`, `VS = 116 vs 0 Hz`, `DNa02 = 233 vs 6 Hz`); knocking out `SURROUND_DIVISIVE_NORMALIZER` (`21,546n`) makes `LC4_L` surge `+531.3%` (`16.4 -> 103.6 Hz`). | [`organ1_optic_lobe.py`](semantic/organ1_optic_lobe.py), [`organ6_optic_complete.py`](semantic/organ6_optic_complete.py) |
| **2. Mushroom Body Memory** | **5,610** | `4.11%` KC population sparseness, `+14.4%` ALPN->KC decorrelation; causal 2-neuron `APL` KO explodes KC firing `+459.5%` (`3.74% -> 16.78%` active); in-silico `ORN_DL1` LTD selectively depresses `DNp10_L` (`-5.2 Hz` vs `-0.2 Hz` control) and `DNp32_L` (`-3.4` vs `0.0 Hz`). | [`organ2_mushroom_body.py`](semantic/organ2_mushroom_body.py) |
| **3. Central Complex Vector Algebra** | **2,878** | `42/42` (`100%`) `PEN_a/b` loops exhibit opposite-sign L/R phase shifts (`+5.9°/-3.6°`, `+6.3°/-6.2°`, Rayleigh `0.996-0.999`); `PFNv_L/R` form an orthogonal `-80.4°` basis (`R = 0.791`); `hDeltaB` implements a `+114.2°` fan-shaped-body vector shift (`R = 0.629`). | [`organ3_cx_algebra.py`](semantic/organ3_cx_algebra.py) |
| **4. Central State Switchboard** | Persistent latches + modulatory hubs | 3 unsupervised bistable 2-neuron persistent attractors (`CB0216`: `322.2 Hz` for 200 ms, `PS061`: `193.9 Hz` for 200 ms, `CB0910`: `161.0 Hz` for 106 ms); `pC1` female state amplifies `M07` (`+129.1%`) while suppressing `M18` (`-63.3%`), `M13` (`-32.7%`), and `M17` (`-21.4%`); `mAL` boosts `M16` (`+19.5%`). | [`organ4_state_switchboard.py`](semantic/organ4_state_switchboard.py) |
| **5. VNC Ascending + Central Tomography** | **1,750** ascending + **22,118** central | `AN_IPS` (`49n`) broadcasts to `DNa02 = 276`, `VisCent = 275`, `DAN = 212`, `CX = 201 Hz`; 53 previously silent DNs woken by VNC ascending drive; `157/224` central units (`18,648n`) pass strict `>=12 Hz KO / >=15 Hz stim` tomography. | [`organ5_dark_matter_and_ascending.py`](semantic/organ5_dark_matter_and_ascending.py) |

### Six Closing Levers

1. **End-to-End 2D Pixels-to-Steering ([`lever1_shunting_vision.py`](semantic/lever1_shunting_vision.py)):** Adding a biophysical `T4/T5` dendritic shunting nonlinearity (required because pure additive LIF cannot multiply spatiotemporal offsets) turns raw 2D drifting pixel movies directly into connectome-native steering: `HS_L = 125.7 vs 2.9 Hz` (`43×`, `DSI = 0.554`), `DNa02_L = 36.2 vs 3.0 Hz` (`12×`, `DSI = 0.534`, full-field flash rejected at `4.1 Hz`).
2. **2-Stage Central-Hub Whole-Brain Compiler ([`lever2_2stage_hub_compiler.py`](semantic/lever2_2stage_hub_compiler.py) -> [`compiled_wholebrain_2stage.py`](semantic/compiled_wholebrain_2stage.py)):** Compiles a `50 -> 24 Central Hubs -> 50` 25-module brain that improves mean module correlation (`0.8373 -> 0.8729`) and global L2 (`52.4% -> 49.7%`) while predicting the 24 internal central-brain hub traces zero-shot (`r = 0.8599`, up to `0.982` on `olf_vs_loom`) at `116×` real-time speedup.
3. **Simultaneous 10-Organ Live Spiking Swap-In ([`lever3_simultaneous_swapin.py`](semantic/lever3_simultaneous_swapin.py)):** Excises **7,664 interior neurons across 10 functional organs simultaneously** inside the live 139,255-neuron spiking connectome and runs compact ODE equations in their place: lesion degrades whole-brain output to `r = 0.7600 / L2 = 62.3%`, and simultaneous 10-organ Swap-In restores it to **`r = 0.8788 / L2 = 43.8%`** (`r = 0.9425 / L2 = 30.6%` on the simultaneous 5-modal sensory storm).
4. **Silent-DN Conjunction & Tier-D Dark-Matter Illumination ([`lever4_conjunction_tomography.py`](semantic/lever4_conjunction_tomography.py)):** Pairwise cross-modal conjunctions wake **357** previously unreached DNs (**295** true Coincidence AND-Gates across 82 DN types) plus **2** tonic disinhibition gates; Tier-D central probing illuminates `3,250 / 3,470` remaining central neurons, leaving only **220 neurons (`0.16%`)** of true residual central dark matter and bringing total illuminated connectome coverage to **`98.78%` (`137,558 / 139,255`)**.
5. **Full-Stack 3-Trial Embodied Cognitive Arena ([`semantic_fly_brain.py`](semantic/semantic_fly_brain.py), [`lever5_multitrial_arena.py`](semantic/lever5_multitrial_arena.py)):** Unifies all 5 cognitive organs into a zero-connectome standalone `SemanticFlyBrain` that passes `3/3` closed-loop 2D cognitive trials in `0.36 s`:
   * *Trial 1:* Naive fly tracks Odour A, hits Bitter toxin, triggers aversive PPL1 dopamine, and depresses ONLY Odour A's sparse KC engram (`valence_A: +0.00 -> -0.90`, `valence_B: +0.00 -> -0.02`).
   * *Trial 2:* Conditioned fly rejects Odour A (`min_dist = 7.23 mm`), feeds on safe Odour B (`207` ticks), executes apex-veto predator escape (`42` ticks), and uses CX path integration + `PFL3` steering to home back to `(0, 0)` (`29.14 -> 1.42 mm`, `0.000 mm` path-integration drift).
   * *Trial 3:* `pC1` female state amplifies `M07` visual tracking (`2.29×`) while suppressing `M18` (`0.37×`), `CB0216` stays latched for `250 ms` after trigger removal, and `HS/H2` deliver opposite-polarity optomotor stabilisation (`354.1 vs 0.0 Hz`).
6. **Formal Semantic Verification ([`lean/SemanticFlyBrainProofs.lean`](lean/SemanticFlyBrainProofs.lean)):** Proves 10 new Rung-4 cognitive invariants in pure Lean 4.34.1 (`0 sorry`, `0` custom axioms, `0` warnings).

### Honest Breakdown of Verification Depth

Total illuminated coverage (`98.78%` / `137,558` neurons) spans distinct evidentiary tiers that should not be conflated:
* **Live Spiking Swap-In (strictest causal proof):** `8/8` individual circuits + `7,664` interior neurons simultaneously swapped inside the live 139,255-neuron spiking brain (`r = 0.8788`).
* **Direct Causal Perturbation / KO / Conjunction:** `25` sensorimotor modules, `18,648` Tier-A/B/C central neurons (`157/224` units), `3,250` Tier-D central neurons, `1,200+` reachable DNs (including `295` coincidence AND-gates), `APL` KO, `ORN_DL1` LTD, `pC1`/`mAL` state switches, `CB0216`/`PS061`/`CB0910` latches, and `21,546`-neuron optic surround normaliser KO.
* **Organ & Filter-Class Algorithmic Law:** `77,370 / 77,873` (`99.35%`) optic-lobe neurons mapped to 9 filter classes and verified via directional tuning, surround KO, and 2D pixel movies (`T4/T5` shunting extension).
* **Residual Unilluminated / Dark Matter:** `220` central neurons (`0.16%`) plus `1,477` peripheral/unclassified neurons (`1.06%`) remain outside current causal coverage (likely requiring unmodelled VNC/neuromodulatory/male-specific or slow developmental drives).

## Quickstart

```bash
pip install -r requirements.txt

# 1. Zero-connectome standalone dynamical & semantic brains (0 external files)
python3 high_level_symbolic.py
python3 symbolic_brain.py
python3 fly_brain.py --verify
python3 semantic/lever5_multitrial_arena.py   # 3-trial embodied learning + escape + CX homing (~0.36 s)

# 2. Formal verification of all 41 Lean 4.34.1 theorems (31 dynamical + 10 semantic)
make lean

# 3. Optional: download FlyWire-783 (SHA-256 verified), compile C++17 engines & reproduce Rung 2 benchmarks
python3 scripts/fetch_flywire.py
make build
python3 fly_brain.py --verify
python3 scripts/benchmark.py   # Held-Out-4, OOD-5, Fresh-8, 139k counts, 8 opto assays, cortex & runtimes

# 4. Optional: inspect single-neuron ODEs or reproduce Rung 3 / Rung 4 pipelines on the full connectome
python3 fly_brain.py --decompile DNp02
python3 functional/run_rung3_decompiler.py
python3 semantic/run_rung4_semantic.py
```

Note: `semantic/organ1_optic_lobe.py`, `semantic/organ6_optic_complete.py`, and `semantic/lever1_shunting_vision.py` additionally read 3D FlyWire soma coordinates from `data/flywire_783_xyz.npz` for retinotopic spatial-offset analysis; all standalone compiled brains (`high_level_symbolic.py`, `symbolic_brain.py`, `functional/compiled_functional_fly_brain.py`, `semantic/compiled_wholebrain_25mod.py`, `semantic/compiled_wholebrain_2stage.py`, `semantic/semantic_fly_brain.py`) and `lever5_multitrial_arena.py` run with **zero external connectome files**.

Minimal Python API:

```python
from fly_brain import FlyBrainODE

brain = FlyBrainODE(mode="distilled")   # or "high_level_symbolic", "symbolic", "full"
out = brain.run({"sugar": 100.0, "bitter": 0.0}, duration_ms=250.0)
print(out["totals"])                    # {'desc_left': ..., 'desc_right': ..., 'motor': ..., 'endocrine': ...}
```

## Formal Verification (Lean 4)

`make lean` runs [`lean/verify_lean.py`](lean/verify_lean.py) against Lean 4.34.1 and verifies **41 / 41 theorems** (`0 sorry`, `0` custom axioms, `0` warnings):

* [`lean/FlyBrainVerified.lean`](lean/FlyBrainVerified.lean) (**31 theorems**): resting zero-hallucination, refractory bounds, Campbell variance non-negativity, graph-isomorphism and label-free invariance, exact ZOH discretisation, continuous time-scale invariance, coupled $N$-neuron global boundedness for all $t \in \mathbb{N}$, exact first-moment equivalence with the spiking simulator, and the shared-input synchrony impossibility boundary.
* [`lean/SemanticFlyBrainProofs.lean`](lean/SemanticFlyBrainProofs.lean) (**10 theorems**): whole-brain zero-rest semantic non-hallucination, `HS`/`H2` opposite-polarity mutual exclusivity and strict directional separation, sparse-KC associative learning locality and bounded monotone LTD, `PFL3` vector-steering Lyapunov descent (`dV/dt = -kappa sin^2(err) <= 0`), `PEN_a/b` antisymmetric angular-velocity integration, bistable 2-neuron attractor hysteresis for all $t \in \mathbb{N}$, `pC1` state gain inversion (`M07 > 2×`, `M18 < 0.5×`), and apex predator looming veto upper bound (`<= 6%`).

## Known Failure Boundaries

1. **Shared-input spike synchrony (PING gamma):** When synchronous co-arrival from correlated upstream neurons is required to cross threshold, $O(N)$ marginal-rate ODEs underestimate coincident firing (formally proven as an impossibility boundary in Theorem 31 of [`FlyBrainVerified.lean`](lean/FlyBrainVerified.lean)).
2. **Sparse microbursts & hard individual regimes:** Brief 15 ms impulse bursts (`fresh_sparse_microbursts`) produce the largest dynamical L2 errors (`32%` for `full`; `37-53%` for compressed Rung-2 modes). In the 25-module Rung-4 whole-brain compiler, dense multi-organ VNC+GNG+AVLP interference (`unseen_vnc_gng_avlp_vs_feeding`) remains the weakest individual test (`r = 0.59-0.75`).
3. **Additive LIF dendritic-multiplication boundary:** Pure additive point-neuron LIF cannot compute multiplicative motion detection on `T4/T5` from raw 2D pixel movies; [`lever1_shunting_vision.py`](semantic/lever1_shunting_vision.py) explicitly documents and crosses this boundary by adding a biophysical local dendritic shunting term on `T4/T5` only.
4. **Closed-loop autonomous trajectory divergence:** Near arena wall boundaries (`plume_forage_predator_ambush`), tiny heading differences amplify chaotically over 5 s (`99.6%` sensory-matched vs. `52.4%` autonomous ethogram overlap).
5. **Biological scope:** The underlying simulator is the fixed-synapse Shiu et al. (2024) female adult brain LIF model without gap junctions, neuropeptides, compartmental dendritic ion channels, or ventral nerve cord / male circuits.

## Repository Layout

* [`high_level_symbolic.py`](high_level_symbolic.py) - standalone zero-matrix equation-only ODE (115 explicit scalar terms, `r = 0.984` OOD, `r = 0.968` Fresh-8).
* [`symbolic_brain.py`](symbolic_brain.py) - standalone 9-compartment anatomical Dale's-law ODE (`r = 0.983` Fresh-8, `r = 0.992` OOD, NumPy only, zero external files).
* [`fly_brain.py`](fly_brain.py) - unified Python interface (`full`, `distilled`, `symbolic`, `high_level_symbolic`), pure-NumPy solver, `--verify`, and `--decompile`.
* [`cpp/flybrain_ode.cpp`](cpp/flybrain_ode.cpp) & [`cpp/shiu_sim.cpp`](cpp/shiu_sim.cpp) - C++17 OpenMP full-graph ODE engine (`~60-144 ms` / 250 ms) and reference spiking LIF simulator (with live Swap-In external conductance hooks).
* [`functional/`](functional/) - Rung 3 self-scaling 5-stage functional decompiler ([`run_rung3_decompiler.py`](functional/run_rung3_decompiler.py)), live Swap-In verifiers ([`swap_in_verify.py`](functional/swap_in_verify.py), [`stage5_auto_swapin_audit.py`](functional/stage5_auto_swapin_audit.py)), CX steering & arbitration ([`cx_and_arbitration.py`](functional/cx_and_arbitration.py)), 2D closed-loop arena ([`closed_loop_arena.py`](functional/closed_loop_arena.py)), and standalone 20-module compiled brain ([`compiled_functional_fly_brain.py`](functional/compiled_functional_fly_brain.py)).
* [`semantic/`](semantic/) - Rung 4 cognitive organ decompilers (`organ1`-`organ6`), all 6 closing levers (`lever1`-`lever5`), standalone 25-module ([`compiled_wholebrain_25mod.py`](semantic/compiled_wholebrain_25mod.py)) and 2-stage 24-hub ([`compiled_wholebrain_2stage.py`](semantic/compiled_wholebrain_2stage.py)) compiled brains, unified 5-organ [`semantic_fly_brain.py`](semantic/semantic_fly_brain.py), and 3-trial embodied arena ([`lever5_multitrial_arena.py`](semantic/lever5_multitrial_arena.py)).
* [`lean/FlyBrainVerified.lean`](lean/FlyBrainVerified.lean), [`lean/SemanticFlyBrainProofs.lean`](lean/SemanticFlyBrainProofs.lean) & [`lean/verify_lean.py`](lean/verify_lean.py) - 41 formal Lean 4 theorems (31 dynamical + 10 semantic) and automated kernel verifier.
* [`params/distilled_30neuropils.json`](params/distilled_30neuropils.json) - plain human-inspectable weights for the 30-neuropil ODE.
* [`scripts/`](scripts/) - FlyWire-783 SHA-256 fetcher (`fetch_flywire.py`), benchmark suite (`benchmark.py`), 4-constant calibration (`calibrate_full.py`), and PyTorch distillation / scaling sweep (`distill.py`).
* [`results/`](results/) - archived JSON metrics and trajectories for Rung 2 (`benchmark_results.json`), Rung 3 ([`results/functional/`](results/functional/)), and Rung 4 ([`results/semantic/`](results/semantic/)).
* [`requirements-lock.txt`](requirements-lock.txt) - exact pinned NumPy/SciPy versions used to generate the archived results.

## References & Licence

* Shiu, P. K. et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature 634, 210-219.
* Dorkenwald, S. et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature 634, 124-138 (FlyWire v783).
* Brunel, N. & Sergi, S. (1998) / Fourcaud & Brunel (2002). *Coloured-noise LIF Fokker-Planck boundary shift.*

Released under the [MIT Licence](LICENSE).
