#!/usr/bin/env python3
"""Run Lean 4.34.1 kernel verification on FlyBrainVerified.lean (31) and SemanticFlyBrainProofs.lean (10)."""

import glob
import json
import os
import re
import shutil
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
LEAN_FILES = [
    ("FlyBrainVerified", os.path.join(ROOT, "FlyBrainVerified.lean")),
    ("SemanticFlyBrainProofs", os.path.join(ROOT, "SemanticFlyBrainProofs.lean")),
]
OUT_JSON = os.path.join(ROOT, "lean_verification_report.json")


def _find_lean_bin() -> str:
    candidates = []
    env_bin = os.environ.get("LEAN_BIN")
    if env_bin:
        candidates.append(env_bin)
    which_bin = shutil.which("lean")
    if which_bin:
        candidates.append(which_bin)
    home = os.path.expanduser("~")
    candidates.extend(sorted(glob.glob(os.path.join(home, ".elan", "toolchains", "*", "bin", "lean")), reverse=True))
    for cand in candidates:
        if os.path.isfile(cand):
            try:
                if subprocess.run([cand, "--version"], capture_output=True).returncode == 0:
                    return cand
            except OSError:
                pass
    raise FileNotFoundError("Working Lean 4 binary not found. Install Lean 4 via elan or set LEAN_BIN=/path/to/lean.")


LEAN_BIN = _find_lean_bin()

THEOREM_META = [
    (
        "zero_hallucination_fixed_point",
        "Zero-Hallucination / Resting Fixed-Point Theorem",
        "Under zero sensory input and resting initial state, for ALL t : Nat, g = gv = mu_v = var_v = rate = 0 identically.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "refractory_rate_ceiling",
        "Refractory Firing-Rate Ceiling Invariant",
        "For all raw rates, clamped output strictly obeys 0 <= rate <= 5/11 = 1/2.2 spk/ms (Shiu et al. 2024 tau_ref = 2.2 ms).",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "refractory_availability_bounds",
        "Refractory Availability Lower/Upper Bound",
        "Clamping p_ref in [0, 24/25] guarantees strictly positive non-refractory availability avail in [1/25, 1].",
        "cpp/flybrain_ode.cpp",
    ),
    (
        "campbell_variance_nonneg",
        "Campbell Membrane-Filtered Variance Non-Negativity",
        "For arbitrary excitatory or inhibitory weights w and r >= 0, gv >= 0 and var_v >= 0 for ALL t : Nat (no sqrt domain errors).",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "exact_epsp_superthreshold_criterion",
        "Exact Single-Spike Super-Threshold Jump Criterion",
        "For tau_m=20ms, tau_s=5ms (peak factor 0.15749), w=44.45 mV crosses v_thr=7.0 mV and external Poisson w=68.75 mV strictly exceeds 10.8 mV.",
        "cpp/flybrain_ode.cpp",
    ),
    (
        "brunel_sergi_threshold_monotone",
        "Brunel-Sergi Colored-Noise Threshold Monotonicity",
        "Effective colored-noise threshold theta_eff(sigma) = 7 + c_bs * sigma >= 7 and increases monotonically with membrane noise sigma.",
        "cpp/flybrain_ode.cpp",
    ),
    (
        "kramers_contraction_soundness",
        "Kramers Sub-Threshold Contraction Soundness",
        "Any Kramers barrier factor k in [0, 1] preserves non-negativity and contracts sub-threshold firing rates (0 <= k*r <= r).",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "richardson_adaptive_relaxation_stable",
        "Richardson Adaptive LIF Relaxation Overshoot-Freedom",
        "Clamping k_rel in [0, 17/20] guarantees convex relaxation mu' in [min(mu, g), max(mu, g)] with zero numerical oscillation.",
        "cpp/flybrain_ode.cpp",
    ),
    (
        "dales_law_bitter_veto_monotone",
        "Dale's Law Monotone Bitter-Veto Theorem",
        "Increasing inhibitory bitter drive monotonically suppresses feeding_motor output under positive sugar drive.",
        "fly_brain.py",
    ),
    (
        "master_brake_disinhibition",
        "Master Brake Disinhibition & Odour-Feeding Veto Theorem",
        "Lesioning the Wedge/PVLP/AVLP Global Brake strictly increases positive motor output.",
        "fly_brain.py",
    ),
    (
        "bilateral_mirror_twin_symmetry",
        "Bilateral Mirror-Twin Exact Symmetry Theorem",
        "Under symmetric L/R inputs and mirror-symmetric bilateral weights, desc_L = desc_R identically and steering bias = 0.",
        "fly_brain.py",
    ),
    (
        "connectome_accounting_and_noise_ceiling_certificate",
        "100.00% FlyWire-783 Disjoint Partition Certificate",
        "Exact kernel-verified arithmetic proving 139,255/139,255 disjoint coverage: 85,557 visual + 32,903 central + 19,300 sensory/ascending + 1,495 outputs = 139,255.",
        "fly_brain.py",
    ),
    (
        "asymmetric_flux_pathology_and_symmetric_passivity",
        "Asymmetric Flux Pathology vs. Symmetric Flux Cycle Passivity",
        "Proves one-sided rectified flux c*max(0, dmu) injects strictly positive DC bias on any cycle, while symmetric flux sums to EXACTLY 0 on any closed cycle of arbitrary length.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "unit_readout_scale_exact_conservation",
        "Unit Readout Scale Conservation & Unpooled Bias Elimination",
        "Proves ro_scale = 1 guarantees exact pooled = unpooled sum conservation across all neurons, while any ro_scale > 1 strictly distorts pooled vs. individual neuron firing rates.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "delta_rate_propagation_exact_and_linf_bound",
        "Exact Delay-Ring Delta-Rate Propagation & l_inf Error Bound",
        "Proves incremental delta-rate accumulation A(t)=A(t-1)+dA(t) is identically exact for eps=0 across heterogeneous delays, and strictly bounded by |A_exact - A_delta| <= eps * sum(|w_j|) for eps >= 0.",
        "cpp/flybrain_ode.cpp (8-stripe OpenMP)",
    ),
    (
        "subthreshold_contraction_monotone_decay",
        "Sub-Threshold Contraction & Monotone Extinction Invariant",
        "Proves passive sub-threshold contraction 0 <= rho <= 1 ensures non-negative monotone decay x_{t+1} <= x_t for all t : Nat, ruling out spurious post-stimulus re-ignition.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "connectome_isomorphism_equivariance",
        "Exact Connectome Graph-Isomorphism Equivariance & Edge-Order Invariance",
        "Proves for ANY neuron relabelling bijection pi, ANY weight graph W, ANY rate field r, and ANY cumulant kernel K (w*r, w^2*r, w^3*r, jump), relabelled aggregation is IDENTICALLY EQUAL (=) and invariant to edge storage order.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "connectome_topology_invariant_physics_bundle",
        "Universal Connectome-Topology Independence of All Biophysical Invariants",
        "Certifies that all core invariants (refractory bounds, availability, Richardson stability, cycle passivity, unit readout conservation, delta-rate l_inf bound, monotone extinction) hold universally for EVERY finite weighted connectome.",
        "lean/FlyBrainVerified.lean / fly_brain.py",
    ),
    (
        "dynamic_ring_delay_exact_no_aliasing",
        "Dynamic Ring-Buffer Exact Delay Scheduling & Zero Aliasing",
        "Proves for any max delay D_max and ring size R > D_max, scheduled arrivals never alias onto current slot t % R and distinct delays map to strictly distinct slots.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "competing_risks_jump_no_double_counting_and_exact_sparse_limit",
        "Competing-Risks Jump-Diffusion: Exact Sparse Limit & Zero Double-Counting",
        "Proves maxQ(r_sieg, r_jump) gives exact unattenuated jump rate when r_sieg = 0, never double-counts (<= r_sieg + r_jump), and preserves refractory ceiling <= rMax.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "voltage_scale_invariance",
        "Exact Dimensionless Voltage-Scale Invariance",
        "Proves scaling all voltages, thresholds, weights, and noise by ANY lambda > 0 leaves every dimensionless ratio (v_thr - mu)/sigma and scaled synaptic arrival identically invariant.",
        "cpp/flybrain_ode.cpp (fp_set_biophysics)",
    ),
    (
        "graph_embedding_and_zero_padding_invariance",
        "Graph-Embedding & Disconnected-Neuron Padding Invariance",
        "Proves embedding any connectome inside an arbitrarily larger graph by appending disconnected or zero-weight neurons leaves every active neuron's synaptic arrival identically equivalent.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "probabilistic_union_jump_exact_bounds",
        "Probabilistic Union Jump-Diffusion Exact Algebraic Laws",
        "Proves all 4 laws of r_u = a + b - a*b/rMax: exact sparse limit r_u(0,b)=b, exact super-threshold limit r_u(a,0)=a, refractory ceiling 0 <= r_u <= rMax, and exact sub-additivity max(a,b) <= r_u <= a+b.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "exact_zoh_steady_state_invariance",
        "Exact Zero-Order-Hold Discretisation Steady-State Time-Constant Invariance",
        "Proves g' = alpha*g + tau_s*(1-alpha)*J has exact fixed point g* = tau_s*J identically for ALL dt > 0 and ALL tau_s > 0.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "observer_and_label_free_invariance",
        "Complete Multi-Step Network Label & Observer Trajectory Invariance",
        "Proves by induction on t : Nat that the ENTIRE 6-component coupled N-neuron network state trajectory (g, gv, mu, var, p_ref, rate) is identically equal (=) under ANY reassignment of neuron class, readout tag, or sensory tag labels.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "exact_continuous_time_scale_invariance",
        "Complete Multi-Step Continuous Time-Scale Trajectory Equivariance",
        "Proves by induction on t : Nat that rescaling (tau_m, tau_s, tau_ref, dt, 1/I, 1/r0) by ANY alpha > 0 leaves every voltage/occupancy trajectory state (g, mu, p_ref) identically invariant and scales r'(t) = r(t)/alpha for ALL t : Nat.",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "parallel_edge_coalescing_invariance",
        "Parallel-Edge Coalescing Exactness & Uncoalesced Variance Pathology",
        "Proves merging parallel synapses (w1+w2) preserves exact mean arrival while uncoalesced (w1^2+w2^2)*r strictly under-estimates simultaneous-arrival variance (w1+w2)^2*r by 2*w1*w2*r > 0.",
        "cpp/flybrain_ode.cpp (fp_create_ex)",
    ),
    (
        "renewal_autapse_bounded_and_zero_self_variance",
        "Renewal-Process Autapse Bounded Attenuation & Zero Self-Poisson Variance",
        "Proves post-refractory attenuated autapse drive stays bounded in [0, w*r] and eliminates spurious independent-Poisson self-variance w^2*r >= 0.",
        "cpp/flybrain_ode.cpp (fp_phase2_stripe)",
    ),
    (
        "coupled_network_global_boundedness_all_t",
        "Uniform Multi-Step Global Boundedness on ALL 6 State Variables",
        "Proves explicit time-independent invariant-box bounds for ALL N, ALL weighted graphs W, ALL t : Nat, and ALL neurons i : Fin N on all 6 state variables: rate in [0, rMax], g and mu in [-G_max, G_max], gv and var in [0, GV_max], and p_ref in [0, 24/25].",
        "cpp/flybrain_ode.cpp / fly_brain.py",
    ),
    (
        "exact_first_moment_spiking_equivalence",
        "Multi-Step First-Moment Filtered Synaptic & Passive Membrane Equivalence",
        "Proves by induction on t : Nat for EVERY weighted connectome W and EVERY correlated joint spike-train history distribution: exact expectation equivalence of instantaneous synaptic arrival, multi-step ZOH-filtered synaptic conductance E[g_spk(t)] = g_ode(t), and passive linear membrane potential E[v_spk(t)] = v_ode(t) (linear filter pipeline only; threshold crossing separated in Theorem 31).",
        "cpp/shiu_sim.cpp <-> cpp/flybrain_ode.cpp",
    ),
    (
        "shared_input_synchrony_impossibility_boundary",
        "Formal Distributional Shared-Input Synchrony Impossibility Theorem",
        "Constructs explicit valid joint probability distributions distSync(p) and distIndep(p) over the 4-neuron LIF motif A -> {B,C} -> D (w=25 mV, vThr=7 mV), proves identical marginals (p, p), exact physical firing rates p vs p^2, strict separation, and universal non-existence (not exists f : Q -> Q -> Q) of any marginal-rate closure matching both.",
        "cpp/shiu_sim.cpp <-> cpp/flybrain_ode.cpp",
    ),
]

SEMANTIC_THEOREM_META = [
    (
        "zero_rest_semantic_non_hallucination",
        "Whole-Brain Zero-Rest Semantic Non-Hallucination",
        "Under zero input across all 5 cognitive organs, every organ output is identically zero.",
        "decompilers/semantic/semantic_fly_brain.py",
    ),
    (
        "optic_flow_opposite_polarity_exclusivity",
        "Optic Lobe HS/H2 Opposite-Polarity Mutual Exclusivity",
        "For EVERY horizontal optic-flow velocity vx, HS and H2 can never co-activate: opticHS(vx) * opticH2(vx) = 0.",
        "decompilers/semantic/organ1_optic_lobe.py / decompilers/semantic/lever1_shunting_vision.py",
    ),
    (
        "optic_flow_directional_separation",
        "Optic Lobe Strict Directional Separation",
        "Strict front-to-back motion (vx > 0) drives H2 > 0 with HS = 0; back-to-front (vx < 0) drives HS > 0 with H2 = 0.",
        "decompilers/semantic/organ1_optic_lobe.py / decompilers/semantic/lever1_shunting_vision.py",
    ),
    (
        "mb_associative_learning_strict_locality",
        "Mushroom Body Sparse-KC Associative Learning Strict Locality",
        "When an odour does not activate a KC (kc = 0), DAN-gated LTD leaves that KC->MBON synapse identically unchanged.",
        "decompilers/semantic/organ2_mushroom_body.py / decompilers/semantic/semantic_fly_brain.py",
    ),
    (
        "mb_aversive_ltd_monotone_and_bounded",
        "Mushroom Body Aversive LTD Monotonicity & Non-Negative Weight Floor",
        "DAN-gated aversive LTD strictly decreases weights for active KC + DAN > 0 while clamping w_new in [0, w].",
        "decompilers/semantic/organ2_mushroom_body.py / decompilers/semantic/semantic_fly_brain.py",
    ),
    (
        "cx_lyapunov_steering_descent",
        "Central Complex PFL3 Vector-Steering Lyapunov Descent",
        "Under d(theta)/dt = -kappa * sin(theta - theta_g) with kappa > 0, V = 1 - cos(err) satisfies dV/dt = -kappa * sin^2(err) <= 0 (strictly < 0 whenever sin(err) != 0).",
        "decompilers/semantic/organ3_cx_algebra.py / decompilers/functional/cx_and_arbitration.py",
    ),
    (
        "cx_pen_antisymmetric_integration",
        "Central Complex PEN_a/b Antisymmetric Angular-Velocity Integration",
        "Swapping left and right PEN drives negates angular velocity omega = penL - penR, and symmetric drive yields zero heading drift.",
        "decompilers/semantic/organ3_cx_algebra.py",
    ),
    (
        "bistable_attractor_hysteresis_persistence",
        "Bistable 2-Neuron Persistent Attractor Hysteresis",
        "Once kicked above threshold, the 2-neuron recurrent latch (CB0216/PS061/CB0910) persists at full activity for ALL t : Nat under zero external drive.",
        "decompilers/semantic/organ4_state_switchboard.py",
    ),
    (
        "pc1_state_gain_inversion_and_positivity",
        "pC1 Female Internal-State Gain Inversion & Non-Negativity",
        "Activating pC1 simultaneously amplifies M07 > 2x (2.29x), suppresses M18 < 0.5x (0.37x), and preserves non-negativity.",
        "decompilers/semantic/organ4_state_switchboard.py / decompilers/semantic/semantic_fly_brain.py",
    ),
    (
        "apex_predator_looming_veto_bound",
        "Apex Predator Looming Shunting Veto Bound",
        "Under the looming shunting veto (0 <= g_veto <= 0.06), feeding output is bounded in [0, 0.06 * exc_feed] for all non-negative sugar drives.",
        "decompilers/semantic/semantic_fly_brain.py / decompilers/functional/cx_and_arbitration.py",
    ),
]


def main():
    ver = subprocess.check_output([LEAN_BIN, "--version"], text=True).strip()
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    file_metas = [
        ("FlyBrainVerified", os.path.join(ROOT, "FlyBrainVerified.lean"), THEOREM_META),
        ("SemanticFlyBrainProofs", os.path.join(ROOT, "SemanticFlyBrainProofs.lean"), SEMANTIC_THEOREM_META),
    ]

    theorems = []
    sorry_count = 0
    forbidden_axioms = []
    file_reports = []
    total_elapsed = 0.0
    all_exit_zero = True

    for ns, path, meta_list in file_metas:
        t0 = time.time()
        proc = subprocess.run([LEAN_BIN, path], capture_output=True, text=True)
        elapsed_s = time.time() - t0
        total_elapsed += elapsed_s
        if proc.returncode != 0:
            all_exit_zero = False

        axioms_map = {}
        for m in re.finditer(rf"'{ns}\.([^']+)' depends on axioms: \[([^\]]*)\]", proc.stdout, re.S):
            ax = [a.strip() for a in m.group(2).split(",") if a.strip()]
            axioms_map[m.group(1)] = ax
        for m in re.finditer(rf"'{ns}\.([^']+)' does not depend on any axioms", proc.stdout):
            axioms_map[m.group(1)] = []

        f_verified = 0
        for name, title, statement, target in meta_list:
            ax = axioms_map.get(name, [])
            has_sorry = "sorryAx" in ax
            bad = [a for a in ax if a not in allowed]
            if has_sorry:
                sorry_count += 1
            forbidden_axioms.extend(bad)
            ok = proc.returncode == 0 and name in axioms_map and not bad
            if ok:
                f_verified += 1
            theorems.append({
                "namespace": ns,
                "id": name,
                "title": title,
                "statement": statement,
                "target_module": target,
                "axioms": ax,
                "verified": ok,
            })
        file_reports.append({
            "file": f"lean/{os.path.basename(path)}",
            "exit_code": proc.returncode,
            "elapsed_s": round(elapsed_s, 3),
            "total_theorems": len(meta_list),
            "verified_theorems": f_verified,
            "stderr": proc.stderr.strip(),
        })

    report = {
        "lean_version": ver,
        "files": file_reports,
        "elapsed_s": round(total_elapsed, 3),
        "total_theorems": len(theorems),
        "verified_theorems": sum(1 for t in theorems if t["verified"]),
        "sorry_count": sorry_count,
        "forbidden_axioms": sorted(set(forbidden_axioms)),
        "all_passed": (
            all_exit_zero
            and sorry_count == 0
            and len(forbidden_axioms) == 0
            and len(theorems) == sum(1 for t in theorems if t["verified"])
        ),
        "theorems": theorems,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "theorems"}, indent=2))
    assert report["all_passed"], f"Lean verification failed: {file_reports}"


if __name__ == "__main__":
    main()
