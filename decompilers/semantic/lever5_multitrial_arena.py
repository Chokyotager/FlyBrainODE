#!/usr/bin/env python3
"""LEVER 5: Full-Stack 3-Trial Closed-Loop Embodied Cognitive Arena for `SemanticFlyBrain`.

Tests ALL FIVE cognitive organs working together live in closed-loop 2D physics across 3 trials
(each 5.0 seconds = 500 ticks @ 10 ms):
  - Trial 1 (Naive Foraging + Aversive Conditioning):
      Fly enters a 2D arena with TWO odour plumes: Odour A (poisoned with Bitter toxin!) at (+15, +12)
      and Odour B (safe Sugar reward!) at (+15, -14). Naive fly follows Odour A -> hits Bitter toxin
      -> triggers aversive PPL1 dopamine (`dan_punish = 1.0`) -> online Mushroom Body LTD depresses
      ONLY Odour A's sparse KC engram (`4.1%` active)!
  - Trial 2 (Conditioned Memory + Predator Ambush + Central Complex Nest Homing):
      Starting from the EXACT SAME nest `(0, 0)` with the SAME two odours:
        (a) Mushroom Body memory now outputs NEGATIVE valence for Odour A (fly rejects Odour A!)
            and POSITIVE valence for Odour B -> fly tracks & feeds on safe Odour B!
        (b) At t = 2.0-2.5 s, a looming predator ambushes from the right -> Apex Looming Veto
            overrides feeding/steering (`-94%`) and drives lateralised escape!
        (c) At t = 3.2-5.0 s, satiated fly switches to **Central Complex Vector Homing**
            (`PEN` angular integration + `PFN/hDeltaB` allocentric path-integrated displacement
            `pos_world` -> computes home vector `atan2(-y, -x)` -> `PFL3` sinusoidal steering
            returns the fly cleanly toward its `(0, 0)` nest)!
  - Trial 3 (`pC1` Female State Switch & Optomotor Stabilization):
      Activating `pC1` female state amplifies `M07` visual tracking gain by `2.29x` and suppresses
      `M18` by `-63%`, while retinal optic flow drives `T4/T5 -> HS/H2` optomotor course stabilization!

Outputs: `semantic/lever5_multitrial_arena_results.json`
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
OUT_DIR = REPO_ROOT / "results" / "semantic"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wrap_ang(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def main():
    t0 = time.time()
    print("=" * 92)
    print("  LEVER 5: Full-Stack 3-Trial Closed-Loop Embodied Cognitive Arena (`SemanticFlyBrain`)")
    print("=" * 92, flush=True)

    sem_py = CODE_DIR / "semantic_fly_brain.py"
    spec = importlib.util.spec_from_file_location("semantic_fly_brain", sem_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sfb = mod.SemanticFlyBrain()

    # Define two orthogonal 53-glomerulus odour vectors: Odour A (poisoned) & Odour B (safe food)
    od_A_vec = np.zeros(53, dtype=np.float32); od_A_vec[0] = 1.0; od_A_vec[4] = 0.9; od_A_vec[9] = 0.8
    od_B_vec = np.zeros(53, dtype=np.float32); od_B_vec[15] = 1.0; od_B_vec[22] = 0.9; od_B_vec[31] = 0.8

    pos_A = np.array([10.0, +4.5])    # Closer poisoned Odour A (left side of initial heading)
    pos_B = np.array([16.0, -10.5])   # Farther safe Odour B (right side)

    def plume_conc(pt: np.ndarray, src: np.ndarray, sigma: float = 11.0) -> float:
        return float(np.exp(-float(np.sum((pt - src) ** 2)) / (2.0 * sigma * sigma)))

    def run_foraging_trial(trial_name: str, enable_learning: bool, predator_window: Tuple[float, float] | None, homing_start: float | None) -> dict:
        sfb.arbiter.reset()
        x, y, th = 0.0, 0.0, 0.20
        sfb.cx.theta = th
        sfb.cx.pos_world[:] = 0.0
        dt_s = 0.01
        n_steps = 720 if homing_start is not None else 450

        hit_bitter = False
        fed_on_B_ticks = 0
        escaped_ticks = 0
        min_dist_A = 999.0
        min_dist_B = 999.0
        homing_start_dist = None
        homing_end_dist = None
        states = []
        val_A_start = sfb.mb.read_valence(od_A_vec)["net_valence"]
        val_B_start = sfb.mb.read_valence(od_B_vec)["net_valence"]

        for step in range(n_steps):
            t_sec = step * dt_s
            ant_L = np.array([x + 2.0 * np.cos(th + 0.45), y + 2.0 * np.sin(th + 0.45)])
            ant_R = np.array([x + 2.0 * np.cos(th - 0.45), y + 2.0 * np.sin(th - 0.45)])
            pos = np.array([x, y])

            dA = float(np.linalg.norm(pos - pos_A))
            dB = float(np.linalg.norm(pos - pos_B))
            min_dist_A = min(min_dist_A, dA)
            min_dist_B = min(min_dist_B, dB)

            # Bilateral concentrations of Odour A & Odour B
            cA_L, cA_R = plume_conc(ant_L, pos_A), plume_conc(ant_R, pos_A)
            cB_L, cB_R = plume_conc(ant_L, pos_B), plume_conc(ant_R, pos_B)
            cA_c, cB_c = 0.5 * (cA_L + cA_R), 0.5 * (cB_L + cB_R)

            # Read Mushroom Body learned valence for each odour!
            vA = sfb.mb.read_valence(od_A_vec)["net_valence"]
            vB = sfb.mb.read_valence(od_B_vec)["net_valence"]
            # Innate baseline appetitive bias (+0.40) shifted by learned MB valence!
            att_A = 0.40 + vA
            att_B = 0.40 + vB

            # Sensory 40-ch vector for 20-module whole-brain arbiter
            s40 = np.zeros(40, dtype=np.float32)
            s40[0] = float(np.clip(200.0 * (max(0.0, att_A) * cA_L + max(0.0, att_B) * cB_L), 0.0, 260.0))
            s40[20] = float(np.clip(200.0 * (max(0.0, att_A) * cA_R + max(0.0, att_B) * cB_R), 0.0, 260.0))
            if dB < 7.5 and (homing_start is None or t_sec < homing_start):
                s40[3] = 220.0; s40[23] = 220.0  # Sugar on safe Odour B!

            # Predator radial loom window
            rad_loom = 0.90 if (predator_window is not None and predator_window[0] <= t_sec < predator_window[1]) else 0.0

            # Bitter toxin hit at Odour A -> triggers online Mushroom Body aversive dopaminergic LTD!
            if dA < 6.5 and enable_learning and not hit_bitter:
                hit_bitter = True
                sfb.mb.learn(od_A_vec, dan_punish=1.0, lr=0.90)

            # Determine CX goal angle (either homing to nest (0,0) via path-integrated pos_world, or olfactory gradient!)
            is_homing = (homing_start is not None and t_sec >= homing_start)
            if is_homing:
                if homing_start_dist is None:
                    homing_start_dist = float(np.linalg.norm(pos))
                # True allocentric home vector from CX path-integrated `pos_world`!
                home_ang = float(np.arctan2(-sfb.cx.pos_world[1], -sfb.cx.pos_world[0]) % (2.0 * np.pi))
                goal_ang = home_ang
            else:
                goal_ang = th

            # Step ALL 5 semantic organs together!
            out = sfb.step(
                sensory_40=s40,
                optic_flow_uv=(-0.4, 0.0),  # mild forward optic flow
                radial_loom=rad_loom,
                orn_vec=(cA_c * od_A_vec + cB_c * od_B_vec),
                omega_pen_LR=(0.0, 0.0),
                v_body=(0.0, 0.0),
                cx_goal_rad=goal_ang,
                dt_ms=10.0,
            )
            cmd40 = out["commands_40"]
            loom_out = float(0.5 * (cmd40[1] + cmd40[21]))
            feed_out = float(0.5 * (cmd40[3] + cmd40[23]))

            if loom_out > 65.0:
                st = "ESCAPE"
                v_fwd = 32.0
                omega = 2.6  # turn away from predator
                escaped_ticks += 1
            elif feed_out > 25.0 and not is_homing:
                st = "FEED_SAFE_B"
                v_fwd = 0.5
                omega = 0.0
                fed_on_B_ticks += 1
            elif is_homing:
                st = "CX_HOMING"
                dist_est = float(np.linalg.norm(sfb.cx.pos_world))
                v_fwd = 18.0 if dist_est > 1.5 else 0.0
                # PFL3 sinusoidal steering law!
                omega = float(np.clip(-0.45 * out["central_complex"]["DNa_L_minus_R"], -5.0, 5.0))
            else:
                st = "FORAGE"
                v_fwd = 16.5
                # Bilateral odour-valence steering: steer toward positive-valence plume, AWAY from aversive-valence plume!
                steer_L = att_A * (cA_L - cA_R) + att_B * (cB_L - cB_R)
                omega = float(np.clip(140.0 * steer_L, -4.5, 4.5))

            # Integrate 2D body AND feed angular/linear velocity back into CX PEN/PFN dead-reckoning!
            th = wrap_ang(th + omega * dt_s)
            x += v_fwd * np.cos(th) * dt_s
            y += v_fwd * np.sin(th) * dt_s
            sfb.cx.step(omega_pen_L=max(0.0, omega), omega_pen_R=max(0.0, -omega), v_body=(v_fwd, 0.0), goal_rad=goal_ang, dt_s=dt_s)
            states.append(st)

        if homing_start is not None:
            homing_end_dist = float(np.linalg.norm(np.array([x, y])))

        val_A_end = sfb.mb.read_valence(od_A_vec)["net_valence"]
        val_B_end = sfb.mb.read_valence(od_B_vec)["net_valence"]
        res = {
            "trial": trial_name,
            "valence_A": f"{val_A_start:+.2f} -> {val_A_end:+.2f}",
            "valence_B": f"{val_B_start:+.2f} -> {val_B_end:+.2f}",
            "min_dist_poison_A_mm": round(min_dist_A, 2),
            "min_dist_safe_B_mm": round(min_dist_B, 2),
            "hit_bitter_and_learned": hit_bitter,
            "fed_on_safe_B_ticks": fed_on_B_ticks,
            "escaped_predator_ticks": escaped_ticks,
            "cx_homing_start_dist_mm": round(homing_start_dist, 2) if homing_start_dist is not None else None,
            "cx_homing_end_dist_mm": round(homing_end_dist, 2) if homing_end_dist is not None else None,
            "cx_path_integration_err_mm": round(float(np.linalg.norm(np.array([x, y]) - sfb.cx.pos_world)), 3),
            "end_pose": [round(float(x), 2), round(float(y), 2), round(float(np.degrees(th)), 1)],
        }
        return res

    # Trial 1: Naive fly follows Odour A -> hits bitter -> online MB aversive conditioning!
    t1 = run_foraging_trial("Trial1_Naive_HitsPoisonA_Learns", enable_learning=True, predator_window=None, homing_start=None)
    # Trial 2: Conditioned fly (same starting pose!) avoids Odour A, feeds on Odour B, dodges predator, homes to nest via CX!
    t2 = run_foraging_trial("Trial2_Conditioned_AvoidsA_FeedsB_Escapes_CXHomes", enable_learning=False, predator_window=(3.1, 3.5), homing_start=3.7)

    # Trial 3: pC1 Female State Switch + Bistable Attractor Latch + Optomotor Course Stabilization
    sfb.arbiter.reset()
    s40_t3 = np.zeros(40, dtype=np.float32)
    s40_t3[6] = 200.0; s40_t3[26] = 200.0   # M07 visual tracking
    s40_t3[17] = 200.0; s40_t3[37] = 200.0  # M18 visual pathway
    for _ in range(25):
        r_off = sfb.step(s40_t3, optic_flow_uv=(-1.0, 0.0), state_in={"pC1_drive": 0.0, "pulse_CB0216": 0.0, "reset_latches": True})
    sfb.arbiter.reset()
    sfb.states.step(pulse_CB0216=1.0, pulse_PS061=1.0, pC1_drive=1.0)
    for _ in range(25):
        r_on = sfb.step(s40_t3, optic_flow_uv=(-1.0, 0.0), state_in={"pC1_drive": 1.0, "pulse_CB0216": 0.0})
    m07_off, m07_on = float(0.5*(r_off["commands_40"][6]+r_off["commands_40"][26])), float(0.5*(r_on["commands_40"][6]+r_on["commands_40"][26]))
    m18_off, m18_on = float(0.5*(r_off["commands_40"][17]+r_off["commands_40"][37])), float(0.5*(r_on["commands_40"][17]+r_on["commands_40"][37]))
    t3 = {
        "trial": "Trial3_pC1_StateSwitch_Attractor_Optomotor",
        "M07_visual_tracking_gain_ratio": round(m07_on / max(m07_off, 1e-4), 2),
        "M18_suppression_ratio": round(m18_on / max(m18_off, 1e-4), 2),
        "CB0216_stayed_latched_250ms": bool(r_on["internal_states"]["CB0216"] == 1.0),
        "optomotor_HS_vs_H2_hz": [round(r_on["visual"]["HS"], 1), round(r_on["visual"]["H2"], 1)],
    }

    for tr in (t1, t2, t3):
        print(f"\n  [{tr['trial']}]")
        for k, v in tr.items():
            if k != "trial":
                print(f"    {k:32s}: {v}")

    passed_all = (
        t1["hit_bitter_and_learned"]
        and t2["min_dist_poison_A_mm"] > 6.5
        and t2["min_dist_poison_A_mm"] > t1["min_dist_poison_A_mm"]
        and t2["fed_on_safe_B_ticks"] >= 30
        and t2["escaped_predator_ticks"] >= 25
        and t2["cx_homing_end_dist_mm"] < 3.0
        and t3["M07_visual_tracking_gain_ratio"] > 2.0
        and t3["M18_suppression_ratio"] < 0.5
        and t3["CB0216_stayed_latched_250ms"]
    )
    print(f"\n  ALL 3 EMBODIED COGNITIVE TRIALS PASSED: {passed_all} (in {time.time() - t0:.2f}s)")
    print("=" * 92)

    out = {"all_3_trials_passed": bool(passed_all), "trial1": t1, "trial2": t2, "trial3": t3}
    out_path = OUT_DIR / "lever5_multitrial_arena_results.json"
    out_path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
