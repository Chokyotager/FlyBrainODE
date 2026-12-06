# FlyBrainODE

**Deterministic, zero-spiking ODE approximation of the 139,255-neuron *Drosophila* LIF connectome model (Shiu et al., 2024 / FlyWire v783).**

`FlyBrainODE` replaces discrete Monte Carlo spike trains on the full 139,255-neuron, 2.75M-synapse FlyWire-783 connectome with a smooth continuous-time Fokker-Planck + Campbell jump-diffusion ODE - plus a hierarchy of compact Dale's-law neuropil ODEs that asymptotically approach the full-graph model - alongside 31 machine-checked Lean 4 theorems.

> **Scope note:** This repository approximates the **Shiu et al. (2024) leaky integrate-and-fire (LIF) connectome simulator**, not a wet-lab biological fly brain (no gap junctions, neuromodulation, dendritic morphology, or plasticity).

![FlyBrainODE vs. 139,255-neuron spiking connectome](assets/ode_vs_spiking.png)

## Modes

| Mode | Dynamical State | Parameters | Connectome Required? | Pooled Fresh-8 (`r` / L2) | Worst Unseen Regime (`r` / L2) | Runtime (250 ms) |
|---|---|---|---|---|---|---|
| **`full`** | 139,255 neurons × 5 ODE states | **4 universal constants** on the FlyWire graph | Yes (`flywire_783.npz`) | **0.992** (10.6%) | **0.934** (32.2%) | **~60-144 ms** (C++17) |
| **`distilled`** | 30 Dale's-law neuropils (20 E + 10 I) | Plain JSON ([distilled_30neuropils.json](params/distilled_30neuropils.json)) | No | **0.988** (12.5%) | **0.900** (36.8%) | **~5.7 ms** (NumPy) |
| **[`symbolic`](symbolic_brain.py)** | 9 named anatomical compartments (6 E + 3 I) | Standalone ([symbolic_brain.py](symbolic_brain.py), 310 const) | No | **0.983** (14.0%) | **0.798** (52.9%) | **~5.5 ms** (NumPy) |
| **[`high_level_symbolic`](high_level_symbolic.py)** | Zero recurrent matrices; 3 scalar brakes + 4 readout ODEs | Standalone ([high_level_symbolic.py](high_level_symbolic.py), 115 const) | No | **0.968** (19.1%) | **0.767** (52.7%) | **~2.1 ms** (Python) |

* `full` is a **full-resolution deterministic approximation** on the 139,255-neuron FlyWire graph using **zero** per-neuron, per-class, or readout-specific fitting (`0.00%` drift under neuron relabelling, readout-tag flips, sensory-tag flips, parallel-edge splitting, and continuous time-scale rescaling). Under a single 14-port pink-noise stimulus (`fresh_random_14port_pink`), its **250 ms accumulated spike counts** across all 139,255 individual neurons achieve `r = 0.9822` (`92.1%` within 1 spike); it passes `8/8` Shiu et al. (2024) optogenetic assays (`r = 0.991`), transfers zero-shot to a synthetic 15,000-neuron mammalian-cortex E/I network (`r = 0.962` vs. single-trial LOO spiking reference `r = 0.778`), and runs in `~144 ms` on dense 14-port input (`~60-87 ms` on sparse stimuli) vs. `~255 ms` per single spiking seed.
* `distilled`, `symbolic`, and `high_level_symbolic` compress only the **14 pooled sensory inputs → 4 aggregate output buses** mapping over **250 ms** rollouts (not full brain computation, spatial vision, or single-neuron readouts):
  * `distilled` uses 30 named Dale's-law neuropils (`r = 0.993` OOD, `r = 0.988` Fresh-8).
  * `symbolic` lives in **[`symbolic_brain.py`](symbolic_brain.py)** (9 named compartments, zero external files; `r = 0.992` OOD, `r = 0.983` Fresh-8).
  * `high_level_symbolic` lives in **[`high_level_symbolic.py`](high_level_symbolic.py)** (zero recurrent matrices, 115 explicit scalar terms; `r = 0.984` OOD, `r = 0.968` Fresh-8, `r = 0.964` Held-Out).
* Pooled correlations weight high-amplitude regimes heavily and can hide weaker individual cases; for all four modes, the hardest individual regime across all 17 unseen active regimes is `fresh_sparse_microbursts` (reported in the **Worst Unseen Regime** column above, with full per-regime breakdowns in [`results/benchmark_results.json`](results/benchmark_results.json)).

## Asymptotic Scaling with Neuropil Count

Adding Dale's-law neuropil compartments (`K = 6 → 9 → 12 → 18 → 30 → 48 → 139,255`) monotonically reduces generalisation error across every unseen suite towards the full-graph ODE and the single-trial leave-one-out spiking reference (`Fresh-8`: `r = 0.991`, `10.2%` L2):

![Asymptotic convergence with neuropil count](assets/neuropil_scaling.png)

All scores compare 10 ms binned motor/descending/endocrine traces (`250 ms` rollouts) against the multi-seed ensemble mean of the 139,255-neuron spiking simulator using Pearson correlation `r` and relative L2 error `% L2` (`||y_ode - y_gt|| / ||y_gt||`). Headline numbers use the active stimulus window (`20-250 ms`, bins 2-24, excluding pre-onset baseline ticks before stimulus onset at `12.5-25 ms`); full `0-250 ms` scores (all 25 bins, within `0.001` of active-window `r`) are reported alongside them in [`results/benchmark_results.json`](results/benchmark_results.json). The dotted line shows the true leave-one-out single-trial spiking reference (each seed scored against the mean of the remaining seeds) - a Monte Carlo variability reference rather than a hard accuracy ceiling, as a deterministic predictor of the ensemble mean has zero trial-to-trial variance and can exceed a single stochastic realisation. Models are derived strictly on 14 basic training regimes (plus procedural probes for distilled/symbolic modes) and tested on three unseen suites:

* **Held-Out-4:** 4 unseen multi-sensory combinations (whole-brain multimodal, flight + looming, feeding-grooming conflict, social walking).
* **OOD-5:** 5 out-of-distribution temporal waveforms (rapid switching, antiphase oscillations, double startle, slow ramp, overdrive; plus a silent zero-input check).
* **Fresh-8:** 8 adversarial stress tests (chirp sweeps, sparse microbursts, near-threshold low-rate drive, bitter-override pulses, thermo-courtship, 14-port pink noise, 350 Hz overdrive, flight avoidance).

You can also inspect the continuous ODE equation generated for any individual FlyWire neuron by cell type, FlyWire root ID, or index (`0..139,254`):

```bash
python3 fly_brain.py --decompile DNp02
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Run the equation-only high-level ODE or 9-compartment symbolic ODE directly (0 external files)
python3 high_level_symbolic.py
python3 symbolic_brain.py

# 2. Zero-connectome self-test (high_level_symbolic + symbolic + distilled 30-neuropil modes)
python3 fly_brain.py --verify

# 3. Optional: download FlyWire-783 (SHA-256 verified), compile C++17 engines & reproduce every headline benchmark
python3 scripts/fetch_flywire.py
make build
python3 fly_brain.py --verify
python3 scripts/benchmark.py   # reproduces Held-Out-4, OOD-5, Fresh-8, 139k counts, 8 opto assays, cortex & runtimes

# 4. Optional: reproduce 4-constant calibration, zero-leak distillation, scaling sweep, or Lean 4.34.1 proofs
python3 scripts/calibrate_full.py
python3 scripts/distill.py --model high_level_symbolic --export data/high_level_params.json
python3 scripts/distill.py --scaling-sweep
make lean
```

Minimal Python API:

```python
from fly_brain import FlyBrainODE

brain = FlyBrainODE(mode="distilled")   # or "high_level_symbolic", "symbolic", "full"
out = brain.run({"sugar": 100.0, "bitter": 0.0}, duration_ms=250.0)
print(out["totals"])                    # {'desc_left': ..., 'desc_right': ..., 'motor': ..., 'endocrine': ...}
```

## Formal Verification (Lean 4)

[lean/FlyBrainVerified.lean](lean/FlyBrainVerified.lean) proves **31 / 31 theorems** in Lean 4.34.1 (`0 sorry`, `0` custom axioms, `0` warnings) covering resting zero-hallucination, refractory bounds, Campbell variance non-negativity, graph-isomorphism and label-free invariance, exact ZOH discretisation, continuous time-scale invariance, coupled $N$-neuron global boundedness for all $t \in \mathbb{N}$, exact first-moment equivalence with the spiking simulator, and the synchrony impossibility boundary below.

## Known Failure Boundaries

An $O(N)$ marginal-rate ODE is an approximation, not an exact general solution to a spiking network:

1. **Shared-input spike synchrony (PING gamma):** When synchronous co-arrival from correlated upstream neurons is required to cross threshold, marginal rates underestimate coincident firing (formally proven as an impossibility boundary in Theorem 31 of [FlyBrainVerified.lean](lean/FlyBrainVerified.lean)).
2. **Sparse microbursts & finite-size shot noise:** Brief 15 ms impulse bursts (`fresh_sparse_microbursts`) and tiny micro-circuits (`<10` spikes) produce the largest relative L2 errors (`32%` for `full`; `37-53%` for compressed modes).
3. **Compressed-model & biological scope:** Compressed modes capture only a 14→4 I/O transfer over 250 ms (no spatial vision, unilateral steering, or single-cell readouts); the full model itself follows the fixed-synapse Shiu et al. (2024) LIF abstraction (no gap junctions, plasticity, or neuromodulators).

## Repository Layout

* [`high_level_symbolic.py`](high_level_symbolic.py) - standalone zero-matrix equation-only ODE (115 explicit scalar terms, `r = 0.984` OOD, `r = 0.968` Fresh-8).
* [`symbolic_brain.py`](symbolic_brain.py) - standalone 9-compartment anatomical Dale's-law ODE (`r = 0.983` Fresh-8, `r = 0.992` OOD, NumPy only, zero external files).
* [`fly_brain.py`](fly_brain.py) - unified Python interface (`full`, `distilled`, `symbolic`, `high_level_symbolic`), pure-NumPy solver, `--verify`, and `--decompile`.
* [`cpp/flybrain_ode.cpp`](cpp/flybrain_ode.cpp) - C++17 OpenMP full-graph ODE engine (`~60-144 ms` / 250 ms).
* [`cpp/shiu_sim.cpp`](cpp/shiu_sim.cpp) - reference spiking LIF simulator for parity benchmarking.
* [`params/distilled_30neuropils.json`](params/distilled_30neuropils.json) - plain human-inspectable weights for the 30-neuropil ODE.
* [`lean/FlyBrainVerified.lean`](lean/FlyBrainVerified.lean) & [`lean/verify_lean.py`](lean/verify_lean.py) - 31 formal Lean 4 theorems and automated verifier.
* [`scripts/fetch_flywire.py`](scripts/fetch_flywire.py) - generation- and SHA-256-pinned FlyWire-783 Codex fetcher (all 4 input files verified).
* [`scripts/benchmark.py`](scripts/benchmark.py) - end-to-end independent reproduction of Held-Out-4, OOD-5, Fresh-8 (true LOO reference, `20-250 ms` and `0-250 ms`), 139,255-neuron 250 ms counts, 8 Shiu optogenetic assays, mammalian-cortex transfer, and timed runtimes (~38 s).
* [`scripts/calibrate_full.py`](scripts/calibrate_full.py) - reproduces calibration of the 4 universal constants strictly on `Train-14`.
* [`scripts/distill.py`](scripts/distill.py) - reproducible zero-leak PyTorch distillation, parameter export (`--export`), and neuropil-scaling sweep (`--scaling-sweep`).
* [`results/benchmark_results.json`](results/benchmark_results.json) & [`results/benchmark_trajectories.npz`](results/benchmark_trajectories.npz) - archived raw metrics, pinned seeds, environment metadata, commit hash, and binned reference/model trajectories (`46 KB`).
* [`requirements-lock.txt`](requirements-lock.txt) - exact pinned NumPy/SciPy versions used to generate the archived results.

## References & Licence

* Shiu, P. K. et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature 634, 210-219.
* Dorkenwald, S. et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature 634, 124-138 (FlyWire v783).
* Brunel, N. & Sergi, S. (1998) / Fourcaud & Brunel (2002). *Coloured-noise LIF Fokker-Planck boundary shift.*

Released under the [MIT Licence](LICENSE).
