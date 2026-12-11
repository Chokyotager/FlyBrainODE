# FlyBrainODE

**Decompile a 139,255-neuron spiking fruit-fly brain into 557 lines of readable Python — with zero biological labels.**

Give FlyBrainODE an unlabelled wiring diagram (just node IDs and signed synapse weights). It simulates the full spiking brain, probes how signals flow through it, discovers functional circuits automatically, and compiles the whole system into a standalone Python file you can read, run, and perturb in milliseconds.

![The Connectome Decompilation Funnel](assets/decompilation_ladder.png)

> **What this models:** Everything here simulates and decompiles the **FlyWire v783 spiking LIF connectome model** (Shiu et al., 2024; verified tick-for-tick against **Brian2 2.10.1**), not a wet-lab biological fly.

---

## Try the Decompiled Brain (0 Dependencies, 0 Data Files)

The final output of the blind decompiler is **[`decompilers/blind/blind_semantic_brain.py`](decompilers/blind/blind_semantic_brain.py)** — a single standard-library Python file with no matrices, no neural-network weights, and no connectome download required:

```python
from decompilers.blind.blind_semantic_brain import BlindSemanticBrain

brain = BlindSemanticBrain()
print(brain.describe())                                        # Inspect discovered latches, rings, normalisers & pathways
rates = brain.step({"MOD_06": 150.0})                          # Drive a module and read all 16 pathway outputs
lesion = brain.step({"MOD_06": 150.0}, silenced_modules={"MOD_06"})  # Test a virtual knockout in 1 line
```

### What the Blind Decompiler Discovers (`decompilers/blind/`)

All discovery and compilation steps see **only** the anonymous graph (`n_nodes, src, dst, weight_mv`), checked statically by [`verify_blindness.py`](decompilers/blind/verify_blindness.py) (0 violations across 11/11 files).

| Step | What it does & verified result |
|---|---|
| **1. Find Circuits** (`stage1–2`) | Finds 16 input–output pathways, 5 memory latches, 2 ring manifolds, and 5 inhibitory gain hubs |
| **2. Discover Equations** (`stage3`) | Fits compact symbolic transfer laws (**unseen test `r = 0.917`**) |
| **3. Live Spiking Swap-In** (`stage4`) | Cuts out 4 circuits (213 neurons) inside the live 139,255-neuron spiking brain and plugs in the discovered equations: **78.3%** error recovery, **`r = 0.971`** ([results](results/blind/stage4_adversarial_swapin_results.json)) |
| **4. Compile Readable Brain** (`stage6b`) | Emits [`blind_semantic_brain.py`](decompilers/blind/blind_semantic_brain.py) (185 named links, 0 arrays): **`r = 0.932–0.958`** on unseen stimulus suites, **`r = 0.780`** vs. live spiking, **`r = 0.838`** on knockout perturbations ([results](results/blind/stage6_blind_semantic_results.json)) |
| **5. Unblind Check** (`stage5`, run last) | Compares frozen blind discoveries against FlyWire annotations: confirms blind rediscovery of the fly's compass ring (`EPG/PEN`), memory gain normaliser (`APL↔KC`), and giant fibre escape circuit |

---

## Use It on Your Own Connectome (or Simulate the Fly Brain)

1. **Decompile any signed wiring diagram:** Save your graph as `data/blind_graph_only.npz` with four arrays (`n_nodes`, `src`, `dst`, `weight_mv`) and run `make blind`. The pipeline is graph-agnostic (only the final post-hoc `stage5` audit uses FlyWire names).
2. **Simulate the full 139,255-neuron brain fast:** Instead of slow stochastic spiking runs, `FullGraphODE` ([`fly_brain.py`](fly_brain.py)) solves a deterministic differential equation for every neuron (~135 ms per 250 ms simulated), alongside three instant connectome-free reduced models:

![FlyBrainODE vs. 139,255-neuron spiking connectome](assets/ode_vs_spiking.png)

| Mode | What it runs | Needs Connectome? | Unseen Accuracy (`r` / error) | Runtime (250 ms) |
|---|---|---|---:|---:|
| **`full`** | All 139,255 neurons (C++17 / NumPy) | Yes | **0.992** (10.8%) | ~135 ms |
| **`distilled`** | 30 brain regions ([JSON](models/distilled_30neuropils.json)) | No | **0.989** (11.3%) | ~5.8 ms |
| **`symbolic`** | 9 anatomical compartments ([code](models/symbolic_brain.py)) | No | **0.984** (13.4%) | ~5.6 ms |
| **`high_level_symbolic`** | Pure scalar equations, 0 matrices ([code](models/high_level_symbolic.py)) | No | **0.969** (18.4%) | ~2.1 ms |

*(Spiking single-trial noise floor: `r = 0.992`, `9.7%` error, ~251 ms/seed. Full benchmarks in [`results/benchmark_results.json`](results/benchmark_results.json).)*

---

## Quickstart

```bash
pip install -r requirements.txt
make build                                # Compile C++17 spiking simulator & ODE engine
make test                                 # 28 unit, physics & live-Brian2 parity tests
make fetch && make blind                  # Download FlyWire-783 & run the full blind decompiler
python3 scripts/reproduce_all.py --quick  # Run self-tests, blindness check, 41 Lean 4 proofs & conformance
```

---

## Verification & Limitations

* **Verified end-to-end:** 28 unit & live-Brian2 parity tests ([`tests/test_flybrain.py`](tests/test_flybrain.py)), static AST blindness audit ([`verify_blindness.py`](decompilers/blind/verify_blindness.py)), and 41 zero-`sorry` Lean 4 proofs checked against C++/Python ([`lean/`](lean/)).
* **Limitations:** Rate-based ODEs cannot capture coincident spike synchrony (proved in Lean Theorem 31); reduced and compiled brains are phenomenological approximations of the simulator; and the base point-neuron model omits gap junctions, neuromodulators, and dendritic shunting.

---

## Repository Map

| Path | Contents |
|---|---|
| [`decompilers/blind/`](decompilers/blind/) | Blind connectome decompiler + final **[`blind_semantic_brain.py`](decompilers/blind/blind_semantic_brain.py)** |
| [`fly_brain.py`](fly_brain.py) | Whole-brain & reduced ODE Python API |
| [`cpp/`](cpp/) | C++17 spiking LIF simulator (`shiu_sim.cpp`) and ODE engine (`flybrain_ode.cpp`) |
| [`models/`](models/) | Standalone reduced models (`symbolic_brain.py`, `high_level_symbolic.py`, `distilled_30neuropils.json`) |
| [`tests/`](tests/) & [`lean/`](lean/) | 28 unit/Brian2 tests, 41 Lean 4 proofs, and C++/Python conformance checks |
| [`results/`](results/) | Archived JSON metrics for blind decompilation, swap-in, and benchmarks |

Shiu et al. (2024), *Nature* 634, 210–219; Dorkenwald et al. (2024), *Nature* 634, 124–138 (FlyWire v783); Brunel & Sergi (1998) / Fourcaud & Brunel (2002). Released under the [MIT Licence](LICENSE).
