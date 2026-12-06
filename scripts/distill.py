#!/usr/bin/env python3
"""Zero-leak distillation, weight export, and neuropil-scaling sweep for FlyBrainODE (PyTorch).

Trains compact continuous-time Dale's-law ODEs strictly from:
  1. The 14 basic training regimes (`Train-14`, 6-seed spiking GT from `cpp/shiu_sim.so`), AND
  2. Procedural random multi-port probes (`seed = 77777`) rolled out by `mode="exact"`.

ZERO overlap with the held-out evaluation suites (`Held-Out-4`, `OOD-5`, `Fresh-8`).
Requires PyTorch (`pip install torch`) in addition to `requirements.txt`.

Usage:
  python3 scripts/distill.py --model distilled --export data/distilled_30neuropils.json
  python3 scripts/distill.py --model symbolic --export data/symbolic_params.json
  python3 scripts/distill.py --model high_level_symbolic --export data/high_level_params.json
  python3 scripts/distill.py --scaling-sweep --out data/scaling_sweep.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fly_brain import FlyBrainODE, PORT_NAMES, EXC_NEUROPILS, INH_NEUROPILS
from benchmark import (
    SEEDS,
    ShiuSpikingSim,
    build_fresh8_suite,
    build_repertoire_suite,
    corr_and_rel,
    run_gt_suite,
)


def make_synthetic_probes(n_probes: int = 320, T_1ms: int = 250, seed: int = 77777) -> np.ndarray:
    """Procedurally generate diverse multi-port stimuli (steps, pulses, ramps, bursts, chirps, pink noise)."""
    rng = np.random.default_rng(seed)
    n_p = len(PORT_NAMES)
    t = np.linspace(0.0, 1.0, T_1ms, dtype=np.float32)
    S = np.zeros((n_probes, T_1ms, n_p), dtype=np.float32)
    for k in range(n_probes):
        kind = k % 10
        if kind == 0:
            p = (k // 10) % n_p
            t0 = rng.uniform(0.05, 0.35)
            t1 = rng.uniform(t0 + 0.15, 0.95)
            amp = float(np.exp(rng.uniform(np.log(15.0), np.log(380.0))))
            S[k, :, p] = amp * ((t >= t0) & (t <= t1))
        elif kind == 1:
            for p in rng.choice(n_p, size=2, replace=False):
                t0 = rng.uniform(0.05, 0.45)
                S[k, :, p] = rng.uniform(30.0, 320.0) * ((t >= t0) & (t <= rng.uniform(t0 + 0.15, 0.95)))
        elif kind == 2:
            S[k, :, 0] = rng.uniform(60.0, 260.0) * ((t >= 0.08) & (t <= 0.90))
            b0 = rng.uniform(0.25, 0.55)
            S[k, :, 1] = rng.uniform(40.0, 300.0) * ((t >= b0) & (t <= b0 + 0.25))
        elif kind == 3:
            for p in rng.choice(n_p, size=rng.integers(2, 6), replace=False):
                for _ in range(rng.integers(2, 5)):
                    c = rng.integers(15, T_1ms - 25)
                    S[k, c:c + rng.integers(8, 28), p] = rng.uniform(50.0, 340.0)
        elif kind == 4:
            for p in rng.choice(n_p, size=rng.integers(2, 6), replace=False):
                f0, f1 = rng.uniform(1.0, 14.0), rng.uniform(1.0, 14.0)
                env = ((t >= rng.uniform(0.02, 0.20)) & (t <= rng.uniform(0.70, 0.98))).astype(np.float32)
                S[k, :, p] = rng.uniform(30.0, 240.0) * (0.5 + 0.5 * np.sin(2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t) + rng.uniform(0, 6.28))) * env
        elif kind == 5:
            for p in rng.choice(n_p, size=rng.integers(2, 8), replace=False):
                S[k, :, p] = rng.uniform(5.0, 65.0) * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(1.0, 6.0) * t + rng.uniform(0, 6.28)))
        elif kind == 6:
            for p in rng.choice(n_p, size=rng.integers(3, 8), replace=False):
                t0 = rng.uniform(0.05, 0.30)
                S[k, :, p] = rng.uniform(150.0, 400.0) * ((t >= t0) & (t <= rng.uniform(0.65, 0.95)))
        elif kind == 7:
            for p in rng.choice(n_p, size=rng.integers(4, 11), replace=False):
                z = rng.normal(0.0, 1.0, T_1ms)
                a = np.exp(-1.0 / rng.uniform(6.0, 35.0))
                y = np.zeros(T_1ms, dtype=np.float32)
                for ti in range(1, T_1ms):
                    y[ti] = a * y[ti - 1] + (1.0 - a) * z[ti]
                y = (y - y.min()) / max(y.max() - y.min(), 1e-5)
                S[k, :, p] = rng.uniform(40.0, 260.0) * y * (t >= 0.04)
        elif kind == 8:
            for p in rng.choice(n_p, size=rng.integers(2, 6), replace=False):
                amp = rng.uniform(50.0, 300.0)
                S[k, :, p] = amp * (np.clip((t - 0.1) / 0.5, 0, 1) * (t <= 0.70) if rng.random() < 0.5 else np.clip((0.75 - t) / 0.5, 0, 1) * (t >= 0.10))
        else:
            for p in range(n_p):
                if rng.random() < 0.65:
                    S[k, :, p] = rng.uniform(15.0, 180.0) * np.maximum(0.0, np.sin(2 * np.pi * rng.uniform(0.8, 10.0) * t + rng.uniform(0, 6.28)))
    return S


class DistilledNeuropilNet(nn.Module):
    """K-compartment (n_e E + n_i I) Dale's-law neuropil ODE (`distilled` mode uses 20 E + 10 I)."""

    def __init__(self, n_e: int = 20, n_i: int = 10, dt_ms: float = 2.0):
        super().__init__()
        self.n_e, self.n_i, self.dt_ms = n_e, n_i, dt_ms
        self.log_K1 = nn.Parameter(torch.full((14,), -0.7))
        self.log_K2 = nn.Parameter(torch.full((14,), -0.2))
        self.raw_tau_s = nn.Parameter(torch.full((14,), -1.0))
        self.raw_tau_e = nn.Parameter(torch.linspace(-2.0, 0.5, n_e))
        self.raw_tau_i = nn.Parameter(torch.linspace(-1.8, 1.2, n_i))

        def pos(shape, sc=0.15):
            return nn.Parameter(torch.randn(*shape) * 0.35 - 2.0 + np.log(max(sc, 1e-3)))

        self.r_W_se1, self.r_W_se2 = pos((n_e, 14), 0.35), pos((n_e, 14), 0.25)
        self.r_W_ee = pos((n_e, n_e), 0.05)
        self.r_W_ie_sub, self.r_W_ie_sh = pos((n_e, n_i), 0.08), pos((n_e, n_i), 0.15)
        self.r_W_si1, self.r_W_si2 = pos((n_i, 14), 0.30), pos((n_i, 14), 0.20)
        self.r_W_ei = pos((n_i, n_e), 0.08)
        self.r_W_ii_sub, self.r_W_ii_sh = pos((n_i, n_i), 0.05), pos((n_i, n_i), 0.10)
        self.r_W_eo, self.r_W_so = pos((4, n_e), 0.50), pos((4, 14), 0.08)
        self.r_W_io_sub, self.r_W_io_sh = pos((4, n_i), 0.10), pos((4, n_i), 0.20)
        self.log_out_scale = nn.Parameter(torch.full((4,), 2.0))

    def forward(self, S_2ms: torch.Tensor) -> torch.Tensor:
        B, T2, _ = S_2ms.shape
        u = torch.clamp(S_2ms, min=0.0) / 200.0
        K1, K2 = torch.exp(self.log_K1).clamp(0.03, 5.0), torch.exp(self.log_K2).clamp(0.03, 5.0)
        phi1, phi2 = u / (K1 + u), (u * u) / (K2 * K2 + u * u)
        dec_s = torch.exp(-self.dt_ms / (2.0 + 25.0 * torch.sigmoid(self.raw_tau_s)))
        dec_e = torch.exp(-self.dt_ms / (2.5 + 110.0 * torch.sigmoid(self.raw_tau_e)))
        dec_i = torch.exp(-self.dt_ms / (2.5 + 150.0 * torch.sigmoid(self.raw_tau_i)))
        eye_e, eye_i = torch.eye(self.n_e, device=S_2ms.device), torch.eye(self.n_i, device=S_2ms.device)

        W_se1, W_se2 = F.softplus(self.r_W_se1), F.softplus(self.r_W_se2)
        W_ee = F.softplus(self.r_W_ee) * (1.0 - eye_e)
        W_ie_sub, W_ie_sh = F.softplus(self.r_W_ie_sub), F.softplus(self.r_W_ie_sh)
        W_si1, W_si2 = F.softplus(self.r_W_si1), F.softplus(self.r_W_si2)
        W_ei = F.softplus(self.r_W_ei)
        W_ii_sub, W_ii_sh = F.softplus(self.r_W_ii_sub) * (1.0 - eye_i), F.softplus(self.r_W_ii_sh) * (1.0 - eye_i)
        W_eo, W_so = F.softplus(self.r_W_eo), F.softplus(self.r_W_so)
        W_io_sub, W_io_sh = F.softplus(self.r_W_io_sub), F.softplus(self.r_W_io_sh)
        osc = torch.exp(self.log_out_scale)

        s1 = torch.zeros(B, 14, device=S_2ms.device); s2 = torch.zeros_like(s1)
        p1p = torch.zeros_like(s1); p2p = torch.zeros_like(s2)
        e = torch.zeros(B, self.n_e, device=S_2ms.device); inh = torch.zeros(B, self.n_i, device=S_2ms.device)
        outs = []
        for t in range(T2):
            s1 = dec_s * s1 + (1.0 - dec_s) * p1p
            s2 = dec_s * s2 + (1.0 - dec_s) * p2p
            p1p, p2p = phi1[:, t], phi2[:, t]
            e_inf = F.relu(s1 @ W_se1.T + s2 @ W_se2.T + e @ W_ee.T - inh @ W_ie_sub.T) / (1.0 + inh @ W_ie_sh.T)
            i_inf = F.relu(s1 @ W_si1.T + s2 @ W_si2.T + e @ W_ei.T - inh @ W_ii_sub.T) / (1.0 + inh @ W_ii_sh.T)
            e = dec_e * e + (1.0 - dec_e) * e_inf
            inh = dec_i * inh + (1.0 - dec_i) * i_inf
            outs.append(osc * F.relu(e @ W_eo.T + s1 @ W_so.T - inh @ W_io_sub.T) / (1.0 + inh @ W_io_sh.T))
        return torch.stack(outs, dim=1).reshape(B, 25, 5, 4).sum(dim=2)

    def export_params(self) -> Dict[str, object]:
        with torch.no_grad():
            eye_e, eye_i = torch.eye(self.n_e), torch.eye(self.n_i)
            return {
                "dt_ms": self.dt_ms,
                "exc_neuropils": list(EXC_NEUROPILS[:self.n_e]),
                "inh_neuropils": list(INH_NEUROPILS[:self.n_i]),
                "K1": torch.exp(self.log_K1).clamp(0.03, 5.0).numpy().round(4).tolist(),
                "K2": torch.exp(self.log_K2).clamp(0.03, 5.0).numpy().round(4).tolist(),
                "tau_s": (2.0 + 25.0 * torch.sigmoid(self.raw_tau_s)).numpy().round(4).tolist(),
                "tau_e": (2.5 + 110.0 * torch.sigmoid(self.raw_tau_e)).numpy().round(4).tolist(),
                "tau_i": (2.5 + 150.0 * torch.sigmoid(self.raw_tau_i)).numpy().round(4).tolist(),
                "W_se1": F.softplus(self.r_W_se1).numpy().round(4).tolist(),
                "W_se2": F.softplus(self.r_W_se2).numpy().round(4).tolist(),
                "W_ee": (F.softplus(self.r_W_ee) * (1.0 - eye_e)).numpy().round(4).tolist(),
                "W_ie_sub": F.softplus(self.r_W_ie_sub).numpy().round(4).tolist(),
                "W_ie_sh": F.softplus(self.r_W_ie_sh).numpy().round(4).tolist(),
                "W_si1": F.softplus(self.r_W_si1).numpy().round(4).tolist(),
                "W_si2": F.softplus(self.r_W_si2).numpy().round(4).tolist(),
                "W_ei": F.softplus(self.r_W_ei).numpy().round(4).tolist(),
                "W_ii_sub": (F.softplus(self.r_W_ii_sub) * (1.0 - eye_i)).numpy().round(4).tolist(),
                "W_ii_sh": (F.softplus(self.r_W_ii_sh) * (1.0 - eye_i)).numpy().round(4).tolist(),
                "W_eo": F.softplus(self.r_W_eo).numpy().round(4).tolist(),
                "W_so": F.softplus(self.r_W_so).numpy().round(4).tolist(),
                "W_io_sub": F.softplus(self.r_W_io_sub).numpy().round(4).tolist(),
                "W_io_sh": F.softplus(self.r_W_io_sh).numpy().round(4).tolist(),
                "out_scale": torch.exp(self.log_out_scale).numpy().round(4).tolist(),
            }


class SymbolicAnatomicalNet(nn.Module):
    """9-compartment (6 E + 3 I) anatomical symbolic ODE (`symbolic_brain.py`)."""

    def __init__(self, dt_ms: float = 2.0):
        super().__init__()
        self.dt_ms = dt_ms
        self.log_K = nn.Parameter(torch.zeros(14))
        self.log_tau_s = nn.Parameter(torch.full((14,), float(np.log(4.0))))
        self.raw_phasic = nn.Parameter(torch.full((14,), 0.3))
        self.raw_w_pe = nn.Parameter(torch.full((14,), 0.5))
        self.raw_w_pp = nn.Parameter(torch.full((14,), 0.1))
        self.raw_w_pb = nn.Parameter(torch.full((14,), 0.1))
        self.raw_w_bit = nn.Parameter(torch.tensor(1.0))
        self.log_tau_e = nn.Parameter(torch.tensor([np.log(8.0), np.log(10.0), np.log(7.0), np.log(8.0), np.log(9.0), np.log(12.0)], dtype=torch.float32))
        self.log_tau_i = nn.Parameter(torch.tensor([np.log(8.0), np.log(14.0), np.log(35.0)], dtype=torch.float32))
        self.raw_W_ee = nn.Parameter(torch.full((6, 6), -1.5))
        self.raw_W_ie_sub = nn.Parameter(torch.full((3, 6), -1.5))
        self.raw_W_ie_sh = nn.Parameter(torch.full((3, 6), -1.5))
        self.raw_W_ei = nn.Parameter(torch.full((6, 3), -0.5))
        self.raw_W_ii_sub = nn.Parameter(torch.full((3, 3), -2.0))
        self.raw_W_ii_sh = nn.Parameter(torch.full((3, 3), -2.0))
        self.raw_W_eo = nn.Parameter(torch.full((6, 4), 0.2))
        self.raw_W_so = nn.Parameter(torch.full((14, 4), -1.5))
        self.raw_W_io_sub = nn.Parameter(torch.full((3, 4), -1.5))
        self.raw_W_io_sh = nn.Parameter(torch.full((3, 4), -1.5))
        self.log_out_scale = nn.Parameter(torch.tensor([np.log(80.0), np.log(80.0), np.log(40.0), np.log(5.0)], dtype=torch.float32))
        M = torch.zeros(14, 5)
        M[2:6, 0] = 1.0; M[0, 1] = 1.0; M[6:9, 2] = 1.0; M[11:14, 3] = 1.0; M[9:11, 4] = 1.0
        self.register_buffer("M_anat", M)

    def forward(self, S_2ms: torch.Tensor) -> torch.Tensor:
        B, T2, _ = S_2ms.shape
        x = S_2ms / 200.0
        p = x / (0.08 + F.softplus(self.log_K) + x + 1e-6)
        dec_s = torch.exp(-self.dt_ms / (1.5 + F.softplus(self.log_tau_s)))
        dec_e = torch.exp(-self.dt_ms / (2.0 + F.softplus(self.log_tau_e)))
        dec_i = torch.exp(-self.dt_ms / (2.0 + F.softplus(self.log_tau_i)))
        g_ph, w_pe, w_pp, w_pb, w_bit = (F.softplus(t) for t in (self.raw_phasic, self.raw_w_pe, self.raw_w_pp, self.raw_w_pb, self.raw_w_bit))
        W_ee, W_ie_sub, W_ie_sh = F.softplus(self.raw_W_ee), F.softplus(self.raw_W_ie_sub), F.softplus(self.raw_W_ie_sh)
        W_ei, W_ii_sub, W_ii_sh = F.softplus(self.raw_W_ei), F.softplus(self.raw_W_ii_sub), F.softplus(self.raw_W_ii_sh)
        W_eo, W_so, W_io_sub, W_io_sh = F.softplus(self.raw_W_eo), F.softplus(self.raw_W_so), F.softplus(self.raw_W_io_sub), F.softplus(self.raw_W_io_sh)
        osc = F.softplus(self.log_out_scale)

        u1 = torch.zeros(B, 14, device=S_2ms.device); u2 = torch.zeros_like(u1)
        e = torch.zeros(B, 6, device=S_2ms.device); inh = torch.zeros(B, 3, device=S_2ms.device)
        outs = []
        for t in range(T2):
            u1 = dec_s * u1 + (1.0 - dec_s) * p[:, t]
            u2 = dec_s * u2 + (1.0 - dec_s) * u1
            ue = u2 + g_ph * F.relu(u1 - u2)
            d_e = torch.cat([(ue * w_pe) @ self.M_anat, (ue * w_pp).sum(dim=1, keepdim=True)], dim=1)
            d_i = torch.cat([ue[:, 1:2] * w_bit, (ue * w_pb).sum(dim=1, keepdim=True), torch.zeros(B, 1, device=S_2ms.device)], dim=1)
            e = dec_e * e + (1.0 - dec_e) * (F.relu(d_e + e @ W_ee - inh @ W_ie_sub) / (1.0 + inh @ W_ie_sh))
            inh = dec_i * inh + (1.0 - dec_i) * (F.relu(d_i + e @ W_ei - inh @ W_ii_sub) / (1.0 + inh @ W_ii_sh))
            outs.append(osc * F.relu(e @ W_eo + ue @ W_so - inh @ W_io_sub) / (1.0 + inh @ W_io_sh))
        return torch.stack(outs, dim=1).reshape(B, 25, 5, 4).mean(dim=2)

    def export_params(self) -> Dict[str, object]:
        with torch.no_grad():
            return {
                "K": (0.08 + F.softplus(self.log_K)).numpy().round(4).tolist(),
                "tau_s": (1.5 + F.softplus(self.log_tau_s)).numpy().round(4).tolist(),
                "g_ph": F.softplus(self.raw_phasic).numpy().round(4).tolist(),
                "w_pe": F.softplus(self.raw_w_pe).numpy().round(4).tolist(),
                "w_pp": F.softplus(self.raw_w_pp).numpy().round(4).tolist(),
                "w_pb": F.softplus(self.raw_w_pb).numpy().round(4).tolist(),
                "w_bit": round(float(F.softplus(self.raw_w_bit).item()), 4),
                "tau_e": (2.0 + F.softplus(self.log_tau_e)).numpy().round(4).tolist(),
                "tau_i": (2.0 + F.softplus(self.log_tau_i)).numpy().round(4).tolist(),
                "W_ee": F.softplus(self.raw_W_ee).numpy().round(4).tolist(),
                "W_ie_sub": F.softplus(self.raw_W_ie_sub).numpy().round(4).tolist(),
                "W_ie_sh": F.softplus(self.raw_W_ie_sh).numpy().round(4).tolist(),
                "W_ei": F.softplus(self.raw_W_ei).numpy().round(4).tolist(),
                "W_ii_sub": F.softplus(self.raw_W_ii_sub).numpy().round(4).tolist(),
                "W_ii_sh": F.softplus(self.raw_W_ii_sh).numpy().round(4).tolist(),
                "W_eo": F.softplus(self.raw_W_eo).numpy().round(4).tolist(),
                "W_so": F.softplus(self.raw_W_so).numpy().round(4).tolist(),
                "W_io_sub": F.softplus(self.raw_W_io_sub).numpy().round(4).tolist(),
                "W_io_sh": F.softplus(self.raw_W_io_sh).numpy().round(4).tolist(),
                "out_scale": F.softplus(self.log_out_scale).numpy().round(4).tolist(),
            }


class HighLevelSymbolicNet(nn.Module):
    """Zero-matrix, equation-only high-level ODE (`high_level_symbolic.py`, pruned at thr=0.05 -> 115 constants)."""

    def __init__(self, dt_ms: float = 2.0):
        super().__init__()
        self.dt_ms = dt_ms
        self.log_K3 = nn.Parameter(torch.tensor([-2.0, 0.8, 1.0]))
        self.log_tau3 = nn.Parameter(torch.tensor([np.log(10.0), np.log(6.0), np.log(5.0)], dtype=torch.float32))
        self.raw_ph3 = nn.Parameter(torch.tensor([-1.5, -0.5, 0.2], dtype=torch.float32))
        self.log_tau_i = nn.Parameter(torch.tensor([np.log(9.0), np.log(8.0), np.log(18.0)], dtype=torch.float32))
        self.raw_w_brk = nn.Parameter(torch.full((14,), -0.5))
        self.raw_w_bit = nn.Parameter(torch.tensor(0.5))
        self.raw_w_adp = nn.Parameter(torch.full((14,), -0.5))
        self.log_tau_o = nn.Parameter(torch.tensor([np.log(5.0), np.log(5.0), np.log(7.0), np.log(9.0)], dtype=torch.float32))
        self.raw_W_so = nn.Parameter(torch.full((14, 4), 0.2))
        self.raw_W_sub = nn.Parameter(torch.full((3, 4), -1.0))
        self.raw_W_sh = nn.Parameter(torch.full((3, 4), -1.0))
        self.raw_w_bilat = nn.Parameter(torch.tensor(-1.0))
        self.register_buffer("idx_K", torch.tensor([1, 0, 1, 1, 1, 1, 2, 2, 2, 1, 2, 2, 2, 2], dtype=torch.long))
        self.register_buffer("idx_M", torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 2], dtype=torch.long))

    def forward(self, S_2ms: torch.Tensor) -> torch.Tensor:
        B, T2, _ = S_2ms.shape
        x = S_2ms / 200.0
        K = (0.05 + F.softplus(self.log_K3))[self.idx_K]
        p = x / (K + x + 1e-6)
        dec_s = torch.exp(-self.dt_ms / (1.5 + F.softplus(self.log_tau3))[self.idx_M])
        ph = F.softplus(self.raw_ph3)[self.idx_M]
        dec_i = torch.exp(-self.dt_ms / (2.0 + F.softplus(self.log_tau_i)))
        dec_o = torch.exp(-self.dt_ms / (1.5 + F.softplus(self.log_tau_o)))
        w_brk, w_bit, w_adp = F.softplus(self.raw_w_brk), F.softplus(self.raw_w_bit), F.softplus(self.raw_w_adp)
        W_so, W_sub, W_sh = F.softplus(self.raw_W_so), F.softplus(self.raw_W_sub), F.softplus(self.raw_W_sh)
        w_bi = 0.35 * torch.sigmoid(self.raw_w_bilat)

        u1 = torch.zeros(B, 14, device=S_2ms.device); u2 = torch.zeros_like(u1)
        inh = torch.zeros(B, 3, device=S_2ms.device); y = torch.zeros(B, 4, device=S_2ms.device)
        outs = []
        for t in range(T2):
            u1 = dec_s * u1 + (1.0 - dec_s) * p[:, t]
            u2 = dec_s * u2 + (1.0 - dec_s) * u1
            u = u2 + ph * F.relu(u1 - u2)
            i_tgt = torch.stack([w_bit * u[:, 1], (u * w_brk).sum(dim=1), (u * w_adp).sum(dim=1)], dim=1)
            inh = dec_i * inh + (1.0 - dec_i) * i_tgt
            exc = u @ W_so
            yn = y / 25.0
            exc_bi = torch.stack([exc[:, 0] + w_bi * yn[:, 1], exc[:, 1] + w_bi * yn[:, 0], exc[:, 2], exc[:, 3]], dim=1)
            y = dec_o * y + (1.0 - dec_o) * (25.0 * F.relu(exc_bi - inh @ W_sub) / (1.0 + inh @ W_sh))
            outs.append(y)
        return torch.stack(outs, dim=1).reshape(B, 25, 5, 4).mean(dim=2)

    def export_params(self, prune_thr: float = 0.05) -> Dict[str, object]:
        with torch.no_grad():
            def pr(t):
                a = F.softplus(t).numpy()
                return np.where(a >= prune_thr, a, 0.0).round(4).tolist()
            return {
                "prune_thr": prune_thr,
                "K3": (0.05 + F.softplus(self.log_K3)).numpy().round(4).tolist(),
                "tau3": (1.5 + F.softplus(self.log_tau3)).numpy().round(4).tolist(),
                "ph3": F.softplus(self.raw_ph3).numpy().round(4).tolist(),
                "tau_i": (2.0 + F.softplus(self.log_tau_i)).numpy().round(4).tolist(),
                "tau_o": (1.5 + F.softplus(self.log_tau_o)).numpy().round(4).tolist(),
                "w_bit": round(float(F.softplus(self.raw_w_bit).item()), 4),
                "w_bi": round(float((0.35 * torch.sigmoid(self.raw_w_bilat)).item()), 4),
                "w_brk": pr(self.raw_w_brk),
                "w_adp": pr(self.raw_w_adp),
                "W_so": pr(self.raw_W_so),
                "W_sub": pr(self.raw_W_sub),
                "W_sh": pr(self.raw_W_sh),
            }


def train_model(mdl: nn.Module, S_all: torch.Tensor, Y_all: torch.Tensor, W_t: torch.Tensor, epochs: int, l1_coef: float = 0.0) -> nn.Module:
    opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-4)
    psc = torch.tensor([1.0, 1.0, 1.8, 8.0])[None, None, :]
    best_l, best_st = 1e9, None
    for _ in range(epochs):
        opt.zero_grad()
        pr = mdl(S_all)
        df = pr[:, 1:] - Y_all[:, 1:]
        loss = ((df * psc) ** 2 * W_t).mean() + 1.5 * ((df.abs() * psc) * W_t).mean()
        if l1_coef > 0.0 and isinstance(mdl, HighLevelSymbolicNet):
            loss = loss + l1_coef * (F.softplus(mdl.raw_W_so).mean() + F.softplus(mdl.raw_W_sub).mean() + F.softplus(mdl.raw_W_sh).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 10.0)
        opt.step(); sched.step()
        if float(loss.item()) < best_l:
            best_l = float(loss.item())
            best_st = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
    mdl.load_state_dict(best_st)
    return mdl


def main():
    ap = argparse.ArgumentParser(description="Zero-leak distillation & compartment-scaling sweep for FlyBrainODE.")
    ap.add_argument("--model", choices=("distilled", "symbolic", "high_level_symbolic"), default="high_level_symbolic")
    ap.add_argument("--scaling-sweep", action="store_true", help="Reproduce K = 6, 12, 18, 30, 48 neuropil scaling sweep")
    ap.add_argument("--n-probes", type=int, default=300, help="Number of procedural random probes from exact ODE")
    ap.add_argument("--epochs", type=int, default=550, help="Training epochs")
    ap.add_argument("--seed", type=int, default=42, help="PyTorch RNG seed")
    ap.add_argument("--export", type=str, default=None, help="Export full trained parameters JSON to path")
    ap.add_argument("--out", type=str, default=None, help="Optional metrics summary JSON path")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    sim = ShiuSpikingSim()
    exact_brain = FlyBrainODE(mode="exact", backend="auto")
    sp_p, ro_p = exact_brain.exact.sens_ports, exact_brain.exact.readout_ports
    train_reg, held_reg, ood_reg = build_repertoire_suite(T=500)
    fresh_reg = build_fresh8_suite(T=500)

    print(f"[1] Building zero-leak training set (Train-14 GT + {args.n_probes} procedural probes)...", flush=True)
    _, Y_tr_gt, _ = run_gt_suite(sim, sp_p, ro_p, train_reg, n_seeds=6, seed_base=SEEDS["train_base"])
    _, Y_ho_gt, _ = run_gt_suite(sim, sp_p, ro_p, held_reg, n_seeds=6, seed_base=SEEDS["heldout_base"])
    ood_names, Y_ood_gt, _ = run_gt_suite(sim, sp_p, ro_p, ood_reg, n_seeds=6, seed_base=SEEDS["ood_base"])
    _, Y_fr_gt, _ = run_gt_suite(sim, sp_p, ro_p, fresh_reg, n_seeds=8, seed_base=SEEDS["fresh8_base"])
    act_ood = [i for i, nm in enumerate(ood_names) if nm != "ood_silent"]

    def stack_1ms(reg_dict):
        return np.stack([np.column_stack([w[k][:500].reshape(250, 2).mean(1).astype(np.float32) for k in PORT_NAMES]) for w in reg_dict.values()], 0)

    S_tr_1ms = stack_1ms(train_reg)
    S_syn_1ms = make_synthetic_probes(n_probes=args.n_probes, T_1ms=250, seed=77777)
    Y_syn_ex = np.zeros((len(S_syn_1ms), 25, 4), dtype=np.float32)
    for i in range(len(S_syn_1ms)):
        waves_i = {k: np.repeat(S_syn_1ms[i, :, p], 2) for p, k in enumerate(PORT_NAMES)}
        Y_syn_ex[i] = exact_brain.run(waves_i)["motor_bins"]

    S_all = torch.from_numpy(np.concatenate([S_tr_1ms, S_syn_1ms], 0).reshape(-1, 125, 2, 14).mean(2))
    Y_all = torch.from_numpy(np.concatenate([Y_tr_gt, Y_syn_ex], 0))
    W_t = torch.from_numpy(np.concatenate([np.full(len(S_tr_1ms), 4.0, np.float32), np.ones(len(S_syn_1ms), np.float32)]))[:, None, None]
    Sho2 = torch.from_numpy(stack_1ms(held_reg).reshape(-1, 125, 2, 14).mean(2))
    Sood2 = torch.from_numpy(stack_1ms(ood_reg).reshape(-1, 125, 2, 14).mean(2))
    Sfr2 = torch.from_numpy(stack_1ms(fresh_reg).reshape(-1, 125, 2, 14).mean(2))

    if args.scaling_sweep:
        sweep = []
        for (ne, ni) in [(4, 2), (8, 4), (12, 6), (20, 10), (32, 16)]:
            K = ne + ni
            torch.manual_seed(args.seed + K)
            mdl = train_model(DistilledNeuropilNet(n_e=ne, n_i=ni), S_all, Y_all, W_t, epochs=args.epochs)
            with torch.no_grad():
                r_fr, e_fr = corr_and_rel(Y_fr_gt[:, 2:], mdl(Sfr2).numpy()[:, 2:])
                r_ood, e_ood = corr_and_rel(Y_ood_gt[act_ood, 2:], mdl(Sood2).numpy()[act_ood, 2:])
                r_ho, e_ho = corr_and_rel(Y_ho_gt[:, 2:], mdl(Sho2).numpy()[:, 2:])
            row = {"K": K, "n_e": ne, "n_i": ni, "fresh_8": [round(r_fr, 4), round(e_fr, 4)], "ood_5": [round(r_ood, 4), round(e_ood, 4)], "held_out_4": [round(r_ho, 4), round(e_ho, 4)]}
            sweep.append(row)
            print(f"  [Scale K={K:2d} ({ne}E+{ni}I)] Fresh-8 r={r_fr:.4f} ({e_fr*100:.2f}%) | OOD r={r_ood:.4f} ({e_ood*100:.2f}%) | HeldOut r={r_ho:.4f} ({e_ho*100:.2f}%)", flush=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"seed": args.seed, "n_probes": args.n_probes, "epochs": args.epochs, "scaling_sweep": sweep}, indent=2))
        return

    mdl = {"distilled": DistilledNeuropilNet, "symbolic": SymbolicAnatomicalNet, "high_level_symbolic": HighLevelSymbolicNet}[args.model]()
    l1_c = 0.08 if args.model == "high_level_symbolic" else 0.0
    print(f"[2] Training `{args.model}` ({sum(p.numel() for p in mdl.parameters())} params, {args.epochs} epochs)...", flush=True)
    mdl = train_model(mdl, S_all, Y_all, W_t, epochs=args.epochs, l1_coef=l1_c)

    with torch.no_grad():
        yfr, yood, yho = mdl(Sfr2).numpy(), mdl(Sood2).numpy(), mdl(Sho2).numpy()
        r_fr, e_fr = corr_and_rel(Y_fr_gt[:, 2:], yfr[:, 2:])
        r_ood, e_ood = corr_and_rel(Y_ood_gt[act_ood, 2:], yood[act_ood, 2:])
        r_ho, e_ho = corr_and_rel(Y_ho_gt[:, 2:], yho[:, 2:])
        r_fr0, e_fr0 = corr_and_rel(Y_fr_gt, yfr)
        r_ood0, e_ood0 = corr_and_rel(Y_ood_gt[act_ood], yood[act_ood])
        r_ho0, e_ho0 = corr_and_rel(Y_ho_gt, yho)
        sil = float(mdl(torch.zeros(1, 125, 14)).abs().max().item())

    print(f"[3] Unseen evaluation ({time.time() - t0:.1f}s):")
    print(f"    Fresh-8    : 20-250ms r={r_fr:.4f} ({e_fr*100:.2f}%) | 0-250ms r={r_fr0:.4f} ({e_fr0*100:.2f}%)")
    print(f"    OOD-5      : 20-250ms r={r_ood:.4f} ({e_ood*100:.2f}%) | 0-250ms r={r_ood0:.4f} ({e_ood0*100:.2f}%)")
    print(f"    Held-Out-4 : 20-250ms r={r_ho:.4f} ({e_ho*100:.2f}%) | 0-250ms r={r_ho0:.4f} ({e_ho0*100:.2f}%)")
    print(f"    Silent max : {sil:.8f}")

    export_target = args.export or args.out
    if export_target:
        out_p = Path(export_target)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, object] = {
            "model": args.model,
            "seed": args.seed,
            "n_probes": args.n_probes,
            "epochs": args.epochs,
            "metrics_20_250ms": {"fresh_8": [round(r_fr, 4), round(e_fr, 4)], "ood_5": [round(r_ood, 4), round(e_ood, 4)], "held_out_4": [round(r_ho, 4), round(e_ho, 4)], "silent_max": sil},
            "metrics_0_250ms": {"fresh_8": [round(r_fr0, 4), round(e_fr0, 4)], "ood_5": [round(r_ood0, 4), round(e_ood0, 4)], "held_out_4": [round(r_ho0, 4), round(e_ho0, 4)]},
            "params": mdl.export_params(),
        }
        out_p.write_text(json.dumps(payload, indent=2))
        print(f"    Exported trained parameters & metrics to {out_p}")


if __name__ == "__main__":
    main()
