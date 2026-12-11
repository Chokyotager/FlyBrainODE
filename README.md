# FlyBrainODE

**Fast, interpretable ODE approximations and circuit decompilers for the 139,255-neuron *Drosophila* LIF connectome simulator (Shiu et al., 2024 / FlyWire v783).**

FlyBrainODE takes a full-brain spiking Leaky Integrate-and-Fire (LIF) model of the fruit fly and compresses it step-by-step — from 139,255 spiking neurons down to deterministic differential equations, modular circuits, and standalone equation-only brains that run in a few milliseconds in Python.

![The Connectome Decompilation Funnel](assets/decompilation_ladder.png)

> **What this models (and what it doesn't):** Everything here approximates and analyzes a **FlyWire v783 point-neuron LIF connectome simulator** (`tau_m = 20 ms`, `tau_s = 5 ms`, `v_thr = 7 mV`, `tau_ref = 2.2 ms`, Poisson drive `w_poi = 68.75 mV`, fast-transmitter ACh/GABA/Glu polarity, heterogeneous 1–3 ms axonal delays, continuous voltage-valued synaptic drive `G` across refractory, and `G`-coupled Poisson sensory drive), not a wet-lab biological fly brain. Compared to the literal Shiu et al. (2024) `model.py` (FlyWire v630, fixed 1.8 ms delay, excitatory monoamines, `g = 0` reset + `g (unless refractory)`, and `PoissonInput(N=1)` directly into `v`), `cpp/shiu_sim.cpp` supports **both** the default continuous-`G` mode and the literal `model.py` `g=0 / unless refractory` mode (`sim_set_shiu_exact_refractory(S, 1)`), with both verified tick-for-tick on selected 1-, 2-, and 6-neuron deterministic fixtures against live **Brian2 2.10.1** (when installed; Poisson drive moments are tested separately). It does not include gap junctions, neuromodulators, compartmental dendrites (except one explicit T4/T5 shunting test), or the ventral nerve cord.

---

## Quickstart

```bash
pip install -r requirements.txt
make build          # Compile C++17 LIF simulator and ODE engine
make test           # Run unit & physics regression tests
```

Run a 250 ms simulation in Python (no connectome download needed for reduced modes):

```python
from fly_brain import FlyBrainODE

# Fast equation-only model (0 external data files, ~2 ms)
brain = FlyBrainODE(mode="high_level_symbolic")
print(brain.run({"sugar": 180.0})["totals"])
print(brain.run({"sugar": 180.0, "bitter": 180.0})["totals"])  # bitter vetoes feeding

# Full 139,255-neuron ODE (requires data/flywire_783.npz via `make fetch`)
full = FlyBrainODE(mode="full")
print(full.run_optogenetics("sugar", hz=200.0))
```

Common commands:

```bash
python3 scripts/reproduce_all.py --quick   # <10 s: self-tests, blindness check, Lean 4 proofs & conformance
make verify                                # Verify reduced modes (+ full ODE when flywire_783.npz is present, and C++/NumPy parity when cpp/flybrain_ode.so is built)
make benchmark                             # Reproduce full Rung-2 benchmark vs. spiking LIF
make blind                                 # Run the 6-stage blind decompiler + blindness check
make lean && make conformance              # Verify all 41 Lean 4 theorems + C++/Python conformance
```

---

## How It Works

The project is organized as a ladder of progressively simpler approximations, each validated against the 139,255-neuron spiking LIF simulator (`cpp/shiu_sim.cpp`, whose update/reset/delay rules are verified tick-for-tick on 1-, 2-, and 6-neuron deterministic fixtures against live **Brian2 2.10.1**, with Poisson moments tested separately) or its deterministic whole-brain ODE (`FullGraphODE`):

### 1. Deterministic Whole-Brain & Reduced ODEs (`fly_brain.py`)

Instead of simulating stochastic spikes, `FullGraphODE` integrates continuous population equations (4 ODE states `g, gv, mu_v, var_v` + firing rate per neuron) using Brunel–Sergi colored-noise Siegert rates plus a Poisson-overlap jump term. Three smaller reduced-order models distill the 14 sensory inputs → 4 aggregate outputs (left/right descending, motor, endocrine) for millisecond execution without the connectome file.

![FlyBrainODE vs. 139,255-neuron spiking connectome](assets/ode_vs_spiking.png)

| Mode | Description | Needs Connectome? | Unseen Fresh-8 (`r` / L2) | Runtime (250 ms) |
|---|---|---|---:|---:|
| **`full`** | 139,255n deterministic ODE (C++17 / NumPy) | Yes | **0.992** (10.8%) | ~135 ms |
| **`distilled`** | 30 excitatory/inhibitory neuropils ([JSON](models/distilled_30neuropils.json)) | No | **0.989** (11.3%) | ~5.8 ms |
| **`symbolic`** | 9 anatomical compartments ([code](models/symbolic_brain.py)) | No | **0.984** (13.4%) | ~5.6 ms |
| **`high_level_symbolic`** | Equation-only, 0 matrices ([code](models/high_level_symbolic.py)) | No | **0.969** (18.4%) | ~2.1 ms |

* **Reference noise floor:** Single-trial spiking leave-one-out on Fresh-8 is `r = 0.992` (`9.7%` L2); 1-seed C++ spiking runtime is `~251 ms`.
* **Single-neuron & transfer checks:** `full` mode achieves `r = 0.984` across all 139,255 individual neurons, passes **8/8** Shiu et al. (2024) optogenetic assays (`r = 0.992`), transfers zero-shot to a synthetic 15,000-neuron cortical network (`r = 0.960`), and stays drift-free over 1,000 ms rollouts ([benchmark_results.json](results/benchmark_results.json), [single_neuron_deep_audit.json](results/single_neuron_deep_audit.json)).

### 2. Connectome-Guided Circuit Decompilers (`decompilers/functional/`, `decoded_fly_brain.py`)

* **Functional Swap-In ([`decompilers/functional/`](decompilers/functional/)):** Extracts compact multi-node modules for specific circuits and tests them by **excising the real neurons** inside the live 139,255-neuron spiking simulator and plugging the symbolic equations in their place (`SEZ feeding` 30 ms-avg `r = 0.938`, `Looming escape` `r = 0.997`, `Antennal grooming` `r = 0.967`; `Odour steering` is harder at `r = 0.568` / `92.4%` rate recovery).
* **Single-File Decoded Brain ([`decoded_fly_brain.py`](decoded_fly_brain.py)):** Standalone NumPy model (0 external data files) combining 5 connectome-parameterized organ models (optic motion, mushroom body associative LTD, central complex vector homing, bistable state latches, and a 568-rule symbolic arbiter compiled into compact NumPy arrays; `r = 0.893` on a held-out 10-test suite).

### 3. Strictly Blind Bottom-Up Decompiler (`decompilers/blind/`)

To avoid baking biological assumptions into the model, the blind pipeline strictly requires the isolated graph-only archive (`data/blind_graph_only.npz`: exact keys `n_nodes, src, dst, weight_mv`) through [`oracle.py`](decompilers/blind/oracle.py), paired with a static Python AST source scan in [`verify_blindness.py`](decompilers/blind/verify_blindness.py) (a static token/import scanner over `decompilers/blind/`, not an OS/process sandbox) checking forbidden imports (including `stage5_unblind_audit` and relative/dynamic imports), metadata keys/attributes/kwargs, and biological terms:

1. **Partition & Probe (`stage1`, `stage2`):** Uses graph topology and impulse/knockout probing to find input ports, persistent attractors, inhibitory gain hubs, ring manifolds, and sensorimotor modules.
2. **Symbolic Discovery (`stage3`):** Fits compact mathematical expressions via genetic programming on train/validation splits (`mean untouched test r = 0.917`).
3. **Live Spiking Swap-In (`stage4`):** Excises the top-4 circuits from the Stage 3 transfer-law candidate pool (ranked by Stage-1 lesion drop) inside `shiu_sim.so` and replaces them live with probe-rate-driven mean-conductance cascades (calibrated on seeds `42..53`, per-seed NNLS-projected transients `42..43`, Round-2 steady-state active probing on `seeds 70..81` with a regime-stratified `4+4` train / `2+2` val split, scan/gain `seed=777`, independent acceptance gate `seed=778`, equal-footing Rank-1 vs. Rank-2 NMF with explicit eligibility gates `n >= 20`, `>= 6` active train rows, `val_err1 > 1e-6`, `> 20%` val MSE drop & both mode peaks `> 5 Hz`, instantaneous summed outgoing weight map with per-mode cascade latency, matched sensory Poisson replay, and disjoint neuron ownership across overlapping circuits) — recovering **68.7% seed-averaged RMSE (`63.3%` paired-seed recovery, `r = 0.911`)** across 4 individual circuits (`MOD_14: 84.9%`, `MOD_10: 83.6%`, `MOD_01: 54.4%`, `MOD_02: 51.8%`) on held-out waveform amplitude/seed configurations (`seeds 101, 202, 303`), and **78.3% seed-averaged RMSE (`108.3 -> 23.5 Hz`) / 75.8% paired-seed RMSE (`108.9 -> 26.4 Hz`, pooled `r = 0.971`, mean within-module `r = 0.939`)** when all 4 circuits (213 neurons; `0` probes inside excision, `314` cross-circuit cut edges, `1,194` stored adjacencies within the excised union) are excised simultaneously. Lossless spatial bases, ordered `excised_node_ids`, `blind_graph_sha256`, upstream artifact hashes, and full-precision gate scores are archived for replay in `results/blind/stage4_adversarial_swapin_results.json`.
4. **Post-Hoc Unblinding & Compilation (`stage5`, `stage6`, `stage6b`):** Only *after* freezing stages 1–4 does `stage5_unblind_audit.py` look up FlyWire labels — confirming blind rediscovery of the central complex ring compass (`EPG/PEN`), mushroom body `APL↔KC` normalizer, and giant fiber escape pathway. Stage 6 provides two standalone strictly-blind compilers fitted to the deterministic blind ODE (both passing the static AST source scan in `verify_blindness.py` with 0 violations):
   - **Typed Computational-Semantic Brain ([`blind_semantic_brain.py`](decompilers/blind/blind_semantic_brain.py)):** Array-free, NMF-free program (SHA-256 archived in results) compiled into four typed organ classes (`5` exact-separatrix & rollout-verified persistent `BistableLatch`, `16 SensorimotorPathway`, `185` named predictive links with `drive * synergy / (1 + veto)` fitted via fast 2-stage binned-weight + exact 1 ms asymmetric-`tau` decomposition and gated on internal validation `val_r = 0.919 >= 0.85`, plus `2` standalone `RingIntegrator` and `5` standalone `DivisiveNormalizer` organ models, and `.describe()`). Held-out pathway/latch rollout measurements against the blind ODE: **`r = 0.932`** on Untouched Blind-10 (`L2 = 29.5%`), **`r = 0.958`** on Fixed Holdout-10 (`1000 ms: r = 0.978`), and **`r = 0.780`** on a direct 4-trial 3-seed live-spiking LIF spot-check. Across 8 single-module knockouts (single-KO calibrated API): **`r = 0.838`** pooled (note: pooled correlation includes Stage-1 calibrated diagonal self-lesions) and **`r = 0.796`** off-diagonal (modeled `>= 15%` overlap: `30` pairs, `r = 0.904`, `57.0 Hz` vs. `109.3 Hz` zero-predictor RMSE; unmodeled `0% < overlap < 15%`: `33` pairs, `41.3 Hz` zero-predictor RMSE; strictly-disjoint `0%` overlap: `57` pairs, `20.9 Hz` zero-predictor RMSE). Standalone organ checks verify `RingIntegrator` directly against the Stage-3 GP curves across 72 phases (`RING_03 r = 1.0000 / 0.00 Hz RMSE`, `RING_09 r = 0.9999 / 0.29 Hz RMSE`, gated on both correlation and Hz RMSE) plus algebraic phase/decay consistency, and verify `DivisiveNormalizer` algebraic KO-ratio consistency at 100 Hz.
   - **NMF/OMP Polynomial Brain ([`blind_compiled_brain.py`](decompilers/blind/blind_compiled_brain.py)):** Higher-capacity sparse polynomial surrogate (20 NMF latent hubs, 536 OMP rules) achieving **`r = 0.954`** Blind-10, **`r = 0.964`** Fixed Holdout-10, and **`r = 0.987`** 8-KO pooled delta vs. the blind ODE.

---

## Verification & Limitations

* **Tests (`make test`):** [`tests/test_flybrain.py`](tests/test_flybrain.py) tests **live Brian2 2.10.1 tick-for-tick (`V`, `G`) and spike-for-spike parity** on selected 1-, 2-, and 6-neuron deterministic fixtures for both default continuous-`G` mode and literal Shiu `model.py` (`g=0`, `g unless refractory`) mode (`dt = 0.1 ms` & `0.5 ms`, `delay = 0 ms`, `tau_ref = 2.3 ms` truncation, 6-neuron E/I recurrent microcircuit; skipped if Brian2 is not installed), with exact Poisson mean & variance (`lambda = 1` & `40`) verified separately, plus OpenMP 1-vs-2-vs-8 bit-exact invariance, Siegert deterministic/tail/extreme-negative/huge-refractory/wide-interval limits, Shewchuk exact parallel-edge cancellation, ABI bounds/index-width/copy/re-entry guards, `ShiuNetwork` live Swap-In, reduced-model conservation, and AST blindness auditing.
* **Formal Proofs (`make lean && make conformance`):** 41 Lean 4 theorems (`0 sorry`, `0` custom axioms) in [`FlyBrainVerified.lean`](lean/FlyBrainVerified.lean) and [`SemanticFlyBrainProofs.lean`](lean/SemanticFlyBrainProofs.lean), empirically spot-checked against compiled C++17 (`flybrain_ode.so`, `shiu_sim.so`) and Python (`decoded_fly_brain.py`) by [`check_conformance.py`](lean/check_conformance.py) (including the continuous-time ODE refractory ceiling `r <= 1 / tau_ref = 5/11 spk/ms` under 2,000 Hz overdrive — distinct from discrete `dt = 0.5 ms` LIF where Brian2's `floor(2.2/0.5 + 1e-3) = 4` ticks yields a `0.5 spk/ms` = 500 Hz refractory ceiling — plus S1–S10 semantic invariants).
* **Known Limitations:**
  1. **Correlated spike synchrony & multi-delay covariance:** Any marginal-rate ODE fails when postsynaptic firing depends on coincident presynaptic spikes (formally proved in Lean Theorem 31), and `FullGraphODE` treats distinct-delay parallel edges from the same source as independent in variance (omitting their cross-delay covariance term).
  2. **Phenomenological jump-diffusion & deterministic autapse closures:** While only 4 universal constants are calibrated, both the super-threshold/mid-jump diffusion blend and the zero-variance self-coupling (`autapse`) closure in `flybrain_ode.cpp` are phenomenological mean-field closures rather than exact sparse-coincidence or self-spike variance expansions.
  3. **Reduced models are phenomenological:** `distilled`, `symbolic`, `high_level_symbolic`, `decoded_fly_brain.py`, `blind_semantic_brain.py`, and `blind_compiled_brain.py` are rate-based approximations fitted to simulator trajectories, not mechanistic LIF networks.
  4. **Dendritic nonlinearities:** In our tested T4/T5 circuit and parameterization ([`lever1_shunting_vision.py`](decompilers/semantic/lever1_shunting_vision.py)), additive point-neuron LIF did not reproduce motion direction selectivity without conductance shunting (though delayed asymmetric inputs can produce order sensitivity in general).

---

## Repository Map

| Path | Contents |
|---|---|
| [`fly_brain.py`](fly_brain.py) | Main Python API & CLI (`full`, `distilled`, `symbolic`, `high_level_symbolic`) |
| [`decoded_fly_brain.py`](decoded_fly_brain.py) | Standalone 5-organ symbolic fly brain (0 external files) |
| [`cpp/`](cpp/) | C++17 LIF spiking simulator (`shiu_sim.cpp`) and ODE engine (`flybrain_ode.cpp`) |
| [`models/`](models/) | Standalone reduced ODEs (`symbolic_brain.py`, `high_level_symbolic.py`, `distilled_30neuropils.json`) |
| [`decompilers/`](decompilers/) | `blind/` (zero-label decompiler), `functional/` (Rung 3), `semantic/` (Rung 4) |
| [`tests/`](tests/) | Unit, physics, and integration tests (`test_flybrain.py`) |
| [`lean/`](lean/) | 41 Lean 4 theorems + executable C++/Python conformance bridge |
| [`scripts/`](scripts/) | Data fetcher, calibration, distillation, benchmarking, and single-neuron audits |
| [`results/`](results/) | Archived JSON metrics and trajectory outputs |

---

## References & Licence

Shiu et al. (2024), *Nature* 634, 210–219; Dorkenwald et al. (2024), *Nature* 634, 124–138 (FlyWire v783); Brunel & Sergi (1998) / Fourcaud & Brunel (2002). Released under the [MIT Licence](LICENSE).
