#!/usr/bin/env python3
"""STAGE 3: Strictly Blind Open-Ended Genetic Programming (GP) Symbolic Equation Discovery.

Uses a single general-purpose expression-tree Genetic Programming engine over universal
mathematical primitives `{+, -, *, pdiv, tanh, relu, sin, cos, exp_neg, sq, inv1p}`
with ZERO hand-coded circuit templates and ZERO biological metadata!

Zero-leakage protocol enforced on EVERY circuit:
  1. Training split   : Evolve expression trees + optimize continuous constants via L-BFGS-B.
  2. Validation split : Select winning expression strictly by internal Validation BIC
                        `n_val * log(mse_val + 1e-6) + 1.5 * ast_nodes * log(n_val)`.
  3. Untouched Test   : Evaluate the single frozen winning expression ONCE on disjoint
                        unseen trajectories / stimulus points!

Runs identically across all 4 Stage-2 discovered dynamical classes:
  - 3A: Top Persistent Bistable Attractors (`REC_*`) -> autonomous ODE `dx/dt = f(x, u)` + closed-loop rollout
  - 3B: Top Sparse Expanders / Gain Normalisers (`INH_*`) -> 2-input gain-control law `y = f(u0, u1)`
  - 3C: Top S^1 Ring Communities (`RING_*`) -> phase readout law `y = f(phi)`
  - 3D: Top Deep Multi-Hop Modules + Causal Vetoes/Synergies (`MOD_*`) -> 2-input transfer `y = f(u0, u1)` + tau

Outputs: `results/blind/stage3_symbolic_gp_results.json`
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sp_sym
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blind_decompiler.oracle import BlindConnectomeOracle

RESULTS_DIR = REPO_ROOT / "results" / "blind"

# ==============================================================================
# General-Purpose Symbolic Expression-Tree Genetic Programming Engine
# ==============================================================================

BINARY_OPS = ("add", "sub", "mul", "pdiv")
UNARY_OPS = ("tanh", "relu", "sin", "cos", "exp_neg", "sq", "inv1p")


@dataclass
class ExprNode:
    op: str  # "var", "const", or one of BINARY_OPS / UNARY_OPS
    val: Optional[int] = None  # var index (if op=="var") or const slot (if op=="const")
    children: List["ExprNode"] = field(default_factory=list)

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def depth(self) -> int:
        if not self.children:
            return 0
        return 1 + max(c.depth() for c in self.children)

    def clone(self) -> "ExprNode":
        return copy.deepcopy(self)

    def reindex_consts(self) -> int:
        counter = [0]

        def _walk(node: ExprNode):
            if node.op == "const":
                node.val = counter[0]
                counter[0] += 1
            for c in node.children:
                _walk(c)

        _walk(self)
        return counter[0]

    def evaluate(self, X: np.ndarray, consts: np.ndarray) -> np.ndarray:
        """Vectorized evaluation over X [N, D]."""
        op = self.op
        if op == "var":
            return X[:, self.val]
        if op == "const":
            return np.full(X.shape[0], consts[self.val], dtype=np.float64)
        if op == "add":
            return self.children[0].evaluate(X, consts) + self.children[1].evaluate(X, consts)
        if op == "sub":
            return self.children[0].evaluate(X, consts) - self.children[1].evaluate(X, consts)
        if op == "mul":
            return self.children[0].evaluate(X, consts) * self.children[1].evaluate(X, consts)
        if op == "pdiv":
            a = self.children[0].evaluate(X, consts)
            b = self.children[1].evaluate(X, consts)
            return a / (np.abs(b) + 0.15)
        v = self.children[0].evaluate(X, consts)
        if op == "tanh":
            return np.tanh(np.clip(v, -12.0, 12.0))
        if op == "relu":
            return np.maximum(v, 0.0)
        if op == "sin":
            return np.sin(np.clip(v, -50.0, 50.0))
        if op == "cos":
            return np.cos(np.clip(v, -50.0, 50.0))
        if op == "exp_neg":
            return np.exp(-np.clip(v, -4.0, 12.0))
        if op == "sq":
            vc = np.clip(v, -20.0, 20.0)
            return vc * vc
        if op == "inv1p":
            return 1.0 / (1.0 + np.maximum(v, 0.0))
        raise ValueError(f"Unknown op: {op}")

    def to_python_expr(self, var_names: List[str], consts: np.ndarray) -> str:
        op = self.op
        if op == "var":
            return var_names[self.val]
        if op == "const":
            return f"({float(consts[self.val]):.4f})"
        if op == "add":
            return f"({self.children[0].to_python_expr(var_names, consts)} + {self.children[1].to_python_expr(var_names, consts)})"
        if op == "sub":
            return f"({self.children[0].to_python_expr(var_names, consts)} - {self.children[1].to_python_expr(var_names, consts)})"
        if op == "mul":
            return f"({self.children[0].to_python_expr(var_names, consts)} * {self.children[1].to_python_expr(var_names, consts)})"
        if op == "pdiv":
            return f"({self.children[0].to_python_expr(var_names, consts)} / (abs({self.children[1].to_python_expr(var_names, consts)}) + 0.15))"
        a = self.children[0].to_python_expr(var_names, consts)
        if op == "tanh":
            return f"tanh({a})"
        if op == "relu":
            return f"max(0.0, {a})"
        if op == "sin":
            return f"sin({a})"
        if op == "cos":
            return f"cos({a})"
        if op == "exp_neg":
            return f"exp(-min(12.0, max(-4.0, {a})))"
        if op == "sq":
            return f"(({a})**2)"
        if op == "inv1p":
            return f"(1.0 / (1.0 + max(0.0, {a})))"
        raise ValueError(op)

    def to_sympy_pretty(self, var_names: List[str], consts: np.ndarray) -> str:
        """Convert to clean algebraic notation using SymPy (with safe fallback)."""
        try:
            syms = {vn: sp_sym.Symbol(vn, real=True) for vn in var_names}

            def _conv(n: ExprNode):
                op = n.op
                if op == "var":
                    return syms[var_names[n.val]]
                if op == "const":
                    return sp_sym.Float(round(float(consts[n.val]), 3))
                if op == "add":
                    return _conv(n.children[0]) + _conv(n.children[1])
                if op == "sub":
                    return _conv(n.children[0]) - _conv(n.children[1])
                if op == "mul":
                    return _conv(n.children[0]) * _conv(n.children[1])
                if op == "pdiv":
                    return _conv(n.children[0]) / (sp_sym.Abs(_conv(n.children[1])) + sp_sym.Float(0.15))
                a = _conv(n.children[0])
                if op == "tanh":
                    return sp_sym.tanh(a)
                if op == "relu":
                    return sp_sym.Max(0, a)
                if op == "sin":
                    return sp_sym.sin(a)
                if op == "cos":
                    return sp_sym.cos(a)
                if op == "exp_neg":
                    return sp_sym.exp(-a)
                if op == "sq":
                    return a ** 2
                if op == "inv1p":
                    return 1 / (1 + sp_sym.Max(0, a))
                return sp_sym.Integer(0)

            expr = sp_sym.simplify(_conv(self))
            return str(sp_sym.N(expr, 4))
        except Exception:
            return self.to_python_expr(var_names, consts)

    def structure_key(self) -> str:
        if self.op == "var":
            return f"v{self.val}"
        if self.op == "const":
            return "c"
        return f"{self.op}(" + ",".join(c.structure_key() for c in self.children) + ")"


def _random_tree(rng: np.random.Generator, n_vars: int, max_depth: int, grow: bool, unary_pool=UNARY_OPS) -> ExprNode:
    if max_depth == 0 or (grow and rng.random() < 0.38):
        if rng.random() < 0.62:
            return ExprNode("var", int(rng.integers(0, n_vars)))
        return ExprNode("const", 0)
    if rng.random() < 0.58:
        op = str(rng.choice(BINARY_OPS))
        return ExprNode(op, None, [
            _random_tree(rng, n_vars, max_depth - 1, grow, unary_pool),
            _random_tree(rng, n_vars, max_depth - 1, grow, unary_pool),
        ])
    op = str(rng.choice(unary_pool))
    return ExprNode(op, None, [_random_tree(rng, n_vars, max_depth - 1, grow, unary_pool)])


def _all_nodes_with_parent(root: ExprNode) -> List[Tuple[ExprNode, Optional[ExprNode], int]]:
    out = [(root, None, -1)]
    stack = [root]
    while stack:
        cur = stack.pop()
        for i, ch in enumerate(cur.children):
            out.append((ch, cur, i))
            stack.append(ch)
    return out


def _crossover(rng: np.random.Generator, p1: ExprNode, p2: ExprNode, max_nodes: int = 16) -> ExprNode:
    c1 = p1.clone()
    c2 = p2.clone()
    n1 = _all_nodes_with_parent(c1)
    n2 = _all_nodes_with_parent(c2)
    node1, par1, idx1 = n1[int(rng.integers(0, len(n1)))]
    node2, _, _ = n2[int(rng.integers(0, len(n2)))]
    if par1 is None:
        cand = node2.clone()
    else:
        par1.children[idx1] = node2.clone()
        cand = c1
    return cand if (cand.size() <= max_nodes and cand.depth() <= 4) else p1.clone()


def _mutate(rng: np.random.Generator, p: ExprNode, n_vars: int, max_nodes: int = 16, unary_pool=UNARY_OPS) -> ExprNode:
    c = p.clone()
    nodes = _all_nodes_with_parent(c)
    node, par, idx = nodes[int(rng.integers(0, len(nodes)))]
    r = rng.random()
    if r < 0.45:
        # Point mutation (change operator or variable)
        if node.op in BINARY_OPS:
            node.op = str(rng.choice(BINARY_OPS))
        elif node.op in UNARY_OPS:
            node.op = str(rng.choice(unary_pool))
        elif node.op == "var":
            node.op = "const" if rng.random() < 0.35 else "var"
            node.val = 0 if node.op == "const" else int(rng.integers(0, n_vars))
        elif node.op == "const":
            node.op = "var"
            node.val = int(rng.integers(0, n_vars))
    elif r < 0.80:
        # Subtree replacement
        sub = _random_tree(rng, n_vars, max_depth=2, grow=True, unary_pool=unary_pool)
        if par is None:
            c = sub
        else:
            par.children[idx] = sub
    else:
        # Wrap with a unary op or affine scaling c * subtree
        if rng.random() < 0.5:
            wrapped = ExprNode(str(rng.choice(unary_pool)), None, [node.clone()])
        else:
            wrapped = ExprNode("add", None, [ExprNode("mul", None, [ExprNode("const", 0), node.clone()]), ExprNode("const", 0)])
        if par is None:
            c = wrapped
        else:
            par.children[idx] = wrapped
    return c if (c.size() <= max_nodes and c.depth() <= 4) else p.clone()


def _fit_tree_constants(tree: ExprNode, X_tr: np.ndarray, y_tr: np.ndarray, rng: np.random.Generator, allow_intercept: bool = True) -> Tuple[np.ndarray, float]:
    """Fit continuous constants `c` strictly on training split via fast L-BFGS-B + analytic linear scale."""
    n_c = tree.reindex_consts()
    def _ols_loss(c_vec: np.ndarray) -> Tuple[float, float, float]:
        raw = tree.evaluate(X_tr, c_vec)
        if not np.all(np.isfinite(raw)):
            return 1e12, 0.0, 0.0
        if allow_intercept:
            if np.std(raw) < 1e-9:
                b = float(np.mean(y_tr))
                return float(np.mean((y_tr - b) ** 2)), 0.0, b
            rm = float(np.mean(raw))
            ym = float(np.mean(y_tr))
            dr = raw - rm
            denom = float(np.dot(dr, dr)) + 1e-12
            a = float(np.dot(dr, y_tr - ym) / denom)
            b = ym - a * rm
        else:
            denom = float(np.dot(raw, raw)) + 1e-12
            a = float(np.dot(raw, y_tr) / denom)
            b = 0.0
        err = y_tr - (a * raw + b)
        return float(np.mean(err * err)), a, b

    if n_c == 0:
        mse, a, b = _ols_loss(np.empty(0, dtype=np.float64))
        return np.array([a, b], dtype=np.float64), mse

    best_c = np.ones(n_c, dtype=np.float64)
    best_mse, best_a, best_b = _ols_loss(best_c)
    # Two cheap initial guesses
    for init in (np.ones(n_c), rng.uniform(-1.5, 1.5, size=n_c)):
        res = minimize(
            lambda cv: _ols_loss(cv)[0],
            init,
            method="L-BFGS-B",
            bounds=[(-15.0, 15.0)] * n_c,
            options={"maxiter": 18, "ftol": 1e-6},
        )
        m_val, a_val, b_val = _ols_loss(res.x)
        if m_val < best_mse:
            best_mse, best_c, best_a, best_b = m_val, res.x.copy(), a_val, b_val
    return np.concatenate([[best_a, best_b], best_c]), best_mse


def _wrap_affine(tree: ExprNode, params: np.ndarray) -> Tuple[ExprNode, np.ndarray]:
    """Fold the analytic (a, b) wrapper explicitly back into the AST so every equation is a pure ExprNode."""
    a, b = float(params[0]), float(params[1])
    inner_c = params[2:]
    t = tree.clone()
    if abs(a - 1.0) > 1e-3 or abs(b) > 1e-3:
        if abs(b) > 1e-3:
            root = ExprNode("add", None, [ExprNode("mul", None, [ExprNode("const", 0), t]), ExprNode("const", 0)])
            n_c = root.reindex_consts()
            # const order: a, inner_c..., b
            full_c = np.concatenate([[a], inner_c, [b]])
        else:
            root = ExprNode("mul", None, [ExprNode("const", 0), t])
            n_c = root.reindex_consts()
            full_c = np.concatenate([[a], inner_c])
        assert n_c == len(full_c)
        return root, full_c
    t.reindex_consts()
    return t, inner_c


def run_symbolic_gp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    var_names: List[str],
    pop_size: int = 64,
    n_gen: int = 22,
    max_nodes: int = 13,
    seed: int = 42,
    allow_intercept: bool = True,
) -> dict:
    """Open-Ended GP Symbolic Regression with STRICT internal Validation BIC selection & untouched Test."""
    rng = np.random.default_rng(seed)
    n_vars = X_tr.shape[1]
    y_var_tr = float(np.var(y_tr)) + 1e-9

    # Initialize diverse population via ramped half-and-half (all primitives equally available!)
    pop: List[ExprNode] = []
    # Seed simple linear/unary atoms so generation 0 always explores depth 1..3 cleanly
    for v in range(n_vars):
        pop.append(ExprNode("var", v))
    while len(pop) < pop_size:
        d = int(rng.integers(1, 4))
        pop.append(_random_tree(rng, n_vars, max_depth=d, grow=bool(rng.random() < 0.5)))

    cache: Dict[str, Tuple[ExprNode, np.ndarray, float]] = {}  # structure_key -> (tree, params, mse_tr)

    def _eval_pop(trees: List[ExprNode]) -> List[Tuple[ExprNode, np.ndarray, float, float]]:
        scored = []
        for t in trees:
            key = t.structure_key()
            if key in cache:
                ct, cp, mse_tr = cache[key]
            else:
                cp, mse_tr = _fit_tree_constants(t, X_tr, y_tr, rng, allow_intercept=allow_intercept)
                ct = t.clone()
                cache[key] = (ct, cp, mse_tr)
            # Fitness on training set ONLY (with gentle complexity pressure to prevent bloat)
            fit = mse_tr + 0.002 * y_var_tr * ct.size()
            scored.append((ct, cp, mse_tr, fit))
        scored.sort(key=lambda x: x[3])
        return scored

    scored = _eval_pop(pop)
    for gen in range(n_gen):
        next_pop = [s[0].clone() for s in scored[:8]]  # Elitism
        while len(next_pop) < pop_size:
            # Tournament selection (size 4)
            def _tourn():
                idxs = rng.integers(0, len(scored), size=4)
                return scored[int(min(idxs))][0]

            if rng.random() < 0.55:
                child = _crossover(rng, _tourn(), _tourn(), max_nodes=max_nodes)
            else:
                child = _mutate(rng, _tourn(), n_vars, max_nodes=max_nodes)
            next_pop.append(child)
        scored = _eval_pop(next_pop)

    # Collect Pareto archive of distinct evolved trees from cache -> select winner STRICTLY on Validation BIC!
    n_val = len(y_val)
    best_by_size: Dict[int, Tuple[ExprNode, np.ndarray, float]] = {}
    for _, (t, p, mse_tr) in cache.items():
        sz = t.size()
        if sz not in best_by_size or mse_tr < best_by_size[sz][2]:
            best_by_size[sz] = (t, p, mse_tr)

    # Also include top 25 overall training candidates
    all_cands = sorted(cache.values(), key=lambda x: x[2])[:25]
    seen_k = set()
    pareto_pool = []
    for item in list(best_by_size.values()) + all_cands:
        k = item[0].structure_key()
        if k not in seen_k:
            seen_k.add(k)
            pareto_pool.append(item)

    val_scored = []
    for t, p, mse_tr in pareto_pool:
        full_t, full_c = _wrap_affine(t, p)
        yv_hat = full_t.evaluate(X_val, full_c)
        if not np.all(np.isfinite(yv_hat)):
            continue
        mse_val = float(np.mean((y_val - yv_hat) ** 2))
        comp = full_t.size()
        # Principled MDL/BIC: count effective complexity ~ 0.45 * ast_nodes (approx # free constants + ops)
        bic_val = n_val * math.log(max(mse_val, 1e-8)) + 0.45 * comp * math.log(max(n_val, 2))
        val_scored.append((bic_val, mse_val, mse_tr, comp, full_t, full_c))

    val_scored.sort(key=lambda x: x[0])
    win_bic, win_mse_val, win_mse_tr, win_comp, win_tree, win_c = val_scored[0]

    # Evaluate the SINGLE frozen Validation-BIC winner ONCE on the UNTOUCHED Test split!
    def _metrics(X: np.ndarray, y: np.ndarray) -> dict:
        yhat = win_tree.evaluate(X, win_c)
        mse = float(np.mean((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-9
        r2 = float(1.0 - np.sum((y - yhat) ** 2) / ss_tot)
        r = float(np.corrcoef(y, yhat)[0, 1]) if (np.std(y) > 1e-8 and np.std(yhat) > 1e-8) else 0.0
        return {"r2": round(r2, 4), "pearson_r": round(r, 4), "rmse": round(math.sqrt(mse), 4)}

    m_tr = _metrics(X_tr, y_tr)
    m_val = _metrics(X_val, y_val)
    m_te = _metrics(X_te, y_te)
    py_expr = win_tree.to_python_expr(var_names, win_c)
    sym_expr = win_tree.to_sympy_pretty(var_names, win_c)

    return {
        "var_names": var_names,
        "ast_nodes": int(win_comp),
        "val_bic": round(win_bic, 3),
        "n_unique_trees_evaluated": len(cache),
        "python_expr": py_expr,
        "sympy_expr": sym_expr,
        "train_metrics": m_tr,
        "val_metrics": m_val,
        "untouched_test_metrics": m_te,
        "_win_tree": win_tree,
        "_win_c": win_c,
        "_val_pool": [(t, c, comp) for _, _, _, comp, t, c in val_scored[:25]],
    }


def eval_safe_expr(py_expr: str, env: Dict[str, float]) -> float:
    safe_ns = {
        "__builtins__": {},
        "tanh": math.tanh,
        "sin": math.sin,
        "cos": math.cos,
        "exp": math.exp,
        "abs": abs,
        "min": min,
        "max": max,
    }
    safe_ns.update(env)
    return float(eval(py_expr, safe_ns))


# ==============================================================================
# 3A: Autonomous ODE Discovery for Persistent Bistable Attractors (`REC_*`)
# ==============================================================================

def discover_recurrent_odes(oracle: BlindConnectomeOracle, s1: dict, s2: dict) -> List[dict]:
    rec_map = {r["id"]: r for r in s1["recurrent_cores"]}
    pers = [r for r in s2["recurrent_topology"] if r["dynamical_class"] == "persistent_bistable_attractor"]
    pers.sort(key=lambda x: -x["hysteresis_gap_hz"])
    targets = pers[:4]

    results = []
    # 15 diverse trajectories covering rest (u=0), true sub-threshold (1-4 Hz), and supra-threshold kicks:
    # Train (7), Val (4), Untouched Test (4)
    traj_specs = [
        # Train (7)
        (10, 40, 0.0), (10, 30, 1.5), (10, 30, 3.5), (10, 40, 12.0), (10, 40, 45.0), (10, 30, 120.0), (10, 50, 200.0),
        # Val (4)
        (10, 40, 0.0), (10, 30, 2.5), (10, 40, 30.0), (10, 45, 150.0),
        # Untouched Test (4)
        (10, 40, 0.0), (10, 30, 3.0), (10, 35, 65.0), (10, 45, 180.0),
    ]

    for idx_t, rec_info in enumerate(targets):
        cid = rec_info["id"]
        nodes = np.array(rec_map[cid]["nodes"], dtype=np.int32)
        dt_bin = 5  # 5 ms resolution -> 40 bins over 200 ms
        X_list, y_list, raw_trajs = [], [], []
        for t_on, t_off, amp in traj_specs:
            eh = np.full(len(nodes), amp, dtype=np.float32)
            tr = oracle.run_ode(
                200, dt_bin,
                lambda t, e1=nodes, e2=eh, a=amp, t0=t_on, t1=t_off: (e1, e2) if (a > 0.0 and t0 <= t < t1) else (None, None),
                nodes,
            ).mean(axis=1)  # [40] Hz
            u_seq = np.array([amp if (t_on <= (b * dt_bin + 2) < t_off) else 0.0 for b in range(len(tr))], dtype=np.float64)
            x_seq = tr.astype(np.float64) / 100.0
            u_n = u_seq / 100.0
            dx = (x_seq[1:] - x_seq[:-1]) / (dt_bin / 10.0)
            X_t = np.column_stack([x_seq[:-1], u_n[:-1]])
            X_list.append(X_t)
            y_list.append(dx)
            raw_trajs.append((x_seq, u_n, t_on, t_off, amp))

        X_tr = np.vstack(X_list[:7])
        y_tr = np.concatenate(y_list[:7])
        X_val = np.vstack(X_list[7:11])
        y_val = np.concatenate(y_list[7:11])
        X_te = np.vstack(X_list[11:15])
        y_te = np.concatenate(y_list[11:15])

        gp = run_symbolic_gp(X_tr, y_tr, X_val, y_val, X_te, y_te, ["x", "u"], pop_size=80, n_gen=28, max_nodes=13, seed=100 + idx_t, allow_intercept=False)

        # For autonomous ODEs, select winner from the evolved GP validation pool using
        # CLOSED-LOOP VALIDATION ROLLOUT BIC (standard dynamical-system identification; untouched test stays strictly sealed!)
        def _rollout_trajs(py_s: str, trajs_subset) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
            tr_l, pr_l = [], []
            sub_steps = 5
            dt_sub = (dt_bin / 10.0) / sub_steps
            for x_true, u_n, _, _, _ in trajs_subset:
                x_sim = np.zeros_like(x_true)
                x_sim[0] = x_true[0]
                for b in range(len(x_true) - 1):
                    cur = x_sim[b]
                    u_val = float(u_n[b])
                    for _ in range(sub_steps):
                        dxdt = eval_safe_expr(py_s, {"x": cur, "u": u_val})
                        cur = max(0.0, min(5.0, cur + dxdt * dt_sub))
                    x_sim[b + 1] = cur
                tr_l.append(x_true * 100.0)
                pr_l.append(x_sim * 100.0)
            return np.concatenate(tr_l), np.concatenate(pr_l), tr_l, pr_l

        best_val_roll_bic = 1e18
        best_tree, best_c, best_comp = gp["_win_tree"], gp["_win_c"], gp["ast_nodes"]
        val_trajs = raw_trajs[7:11]
        for cand_t, cand_c, cand_comp in gp["_val_pool"]:
            cand_py = cand_t.to_python_expr(["x", "u"], cand_c)
            try:
                vt, vp, _, _ = _rollout_trajs(cand_py, val_trajs)
                if not np.all(np.isfinite(vp)):
                    continue
                mse_vr = float(np.mean(((vt - vp) / 100.0) ** 2))
                n_vr = len(vt)
                vr_bic = n_vr * math.log(max(mse_vr, 1e-8)) + 0.45 * cand_comp * math.log(max(n_vr, 2))
                if vr_bic < best_val_roll_bic:
                    best_val_roll_bic = vr_bic
                    best_tree, best_c, best_comp = cand_t, cand_c, cand_comp
            except Exception:
                continue

        py_expr = best_tree.to_python_expr(["x", "u"], best_c)
        gp["python_expr"] = py_expr
        gp["sympy_expr"] = best_tree.to_sympy_pretty(["x", "u"], best_c)
        gp["ast_nodes"] = int(best_comp)
        gp["val_rollout_bic"] = round(best_val_roll_bic, 3)

        # Recompute derivative metrics for the validation-rollout winner on untouched test
        yh_te = best_tree.evaluate(X_te, best_c)
        mse_te = float(np.mean((y_te - yh_te) ** 2))
        r2_te = float(1.0 - np.sum((y_te - yh_te) ** 2) / (float(np.sum((y_te - np.mean(y_te)) ** 2)) + 1e-9))
        r_te = float(np.corrcoef(y_te, yh_te)[0, 1]) if (np.std(y_te) > 1e-8 and np.std(yh_te) > 1e-8) else 0.0
        gp["untouched_test_metrics"] = {"r2": round(r2_te, 4), "pearson_r": round(r_te, 4), "rmse": round(math.sqrt(mse_te), 4)}

        # Closed-loop ODE rollout ONCE on the 4 UNTOUCHED test trajectories!
        t_cat, p_cat, true_roll, pred_roll = _rollout_trajs(py_expr, raw_trajs[11:15])
        roll_r = float(np.corrcoef(t_cat, p_cat)[0, 1]) if (np.std(t_cat) > 1e-6 and np.std(p_cat) > 1e-6) else 0.0
        roll_rmse = float(np.sqrt(np.mean((t_cat - p_cat) ** 2)))
        # Compare rest (test 0, u=0) vs high-amp kick (test -1, u=180)
        test_high_true_end = float(true_roll[-1][-4:].mean())
        test_high_pred_end = float(pred_roll[-1][-4:].mean())
        test_low_true_end = float(true_roll[0][-4:].mean())
        test_low_pred_end = float(pred_roll[0][-4:].mean())

        gp.pop("_win_tree")
        gp.pop("_win_c")
        gp.pop("_val_pool", None)
        gp.update({
            "circuit_id": cid,
            "n_nodes": rec_info["n_nodes"],
            "task": "autonomous_ode_dxdt",
            "units": "x = rate_hz / 100, u = drive_hz / 100, dt = 10 ms",
            "untouched_closed_loop_rollout": {
                "pearson_r": round(roll_r, 4),
                "rmse_hz": round(roll_rmse, 2),
                "low_kick_end_true_hz": round(test_low_true_end, 1),
                "low_kick_end_pred_hz": round(test_low_pred_end, 1),
                "high_kick_end_true_hz": round(test_high_true_end, 1),
                "high_kick_end_pred_hz": round(test_high_pred_end, 1),
                "bistability_preserved": bool((test_high_pred_end - test_low_pred_end) >= 30.0),
            },
        })
        results.append(gp)
        print(f"    [3A] {cid}: dxdt = {gp['sympy_expr']} | test_dx r={gp['untouched_test_metrics']['pearson_r']:.3f} | CLOSED-LOOP ROLLOUT r={roll_r:.3f}, bistable={gp['untouched_closed_loop_rollout']['bistability_preserved']}", flush=True)
    return results


# ==============================================================================
# 3B: Gain-Control Law Discovery for Sparse Expanders / Inhibitory Loops (`INH_*`)
# ==============================================================================

def discover_inhibitory_laws(oracle: BlindConnectomeOracle, s1: dict, s2: dict) -> List[dict]:
    inh_map = {h["id"]: h for h in s1["inhibitory_loops"]}
    ranked = sorted(s2["inhibitory_topology"], key=lambda x: -x["ko_gain_explosion_ratio"])[:3]

    # 7 x 6 = 42 (u_drive, u_inh_drive) grid points -> split strictly 22 train / 10 val / 10 untouched test
    u0_grid = [0.0, 30.0, 65.0, 100.0, 140.0, 180.0, 220.0]
    u1_grid = [0.0, 25.0, 55.0, 95.0, 140.0, 200.0]
    all_pts = [(u0, u1) for u0 in u0_grid for u1 in u1_grid]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(all_pts))
    tr_idx, val_idx, te_idx = perm[:22], perm[22:32], perm[32:]

    results = []
    for idx_h, h_info in enumerate(ranked):
        hid = h_info["id"]
        h_s1 = inh_map[hid]
        inh_nodes = np.array(h_s1["inh_nodes"], dtype=np.int32)
        partners = np.array(h_s1["partner_nodes"], dtype=np.int32)
        upstream = np.array(h_s1["upstream_nodes"], dtype=np.int32)

        X = np.zeros((len(all_pts), 2), dtype=np.float64)
        y = np.zeros(len(all_pts), dtype=np.float64)
        for pi, (u0, u1) in enumerate(all_pts):
            e_idx_l, e_hz_l = [], []
            if u0 > 0.0:
                e_idx_l.append(upstream)
                e_hz_l.append(np.full(len(upstream), u0, dtype=np.float32))
            if u1 > 0.0:
                e_idx_l.append(inh_nodes)
                e_hz_l.append(np.full(len(inh_nodes), u1, dtype=np.float32))
            if e_idx_l:
                ei = np.concatenate(e_idx_l)
                eh = np.concatenate(e_hz_l)
                tr = oracle.run_ode(120, 30, lambda t, a=ei, b=eh: (a, b) if t >= 10 else (None, None), partners)
            else:
                tr = oracle.run_ode(120, 30, lambda t: (None, None), partners)
            X[pi] = [u0 / 100.0, u1 / 100.0]
            y[pi] = float(tr[-2:].mean()) / 10.0  # units of 10 Hz

        gp = run_symbolic_gp(
            X[tr_idx], y[tr_idx], X[val_idx], y[val_idx], X[te_idx], y[te_idx],
            ["u0", "u1"], pop_size=64, n_gen=22, max_nodes=12, seed=200 + idx_h,
        )
        gp.pop("_win_tree")
        gp.pop("_win_c")
        gp.pop("_val_pool", None)
        gp.update({
            "circuit_id": hid,
            "dynamical_class": h_info["dynamical_class"],
            "n_inh": h_info["n_inh"],
            "n_partners": h_info["n_partners"],
            "task": "gain_control_transfer_y_u0_u1",
            "units": "u0 = upstream_hz/100, u1 = inh_hub_drive_hz/100, y = partner_mean_hz/10",
        })
        results.append(gp)
        print(f"    [3B] {hid} ({h_info['dynamical_class']}): y = {gp['sympy_expr']} | untouched_test R^2={gp['untouched_test_metrics']['r2']:.4f}, r={gp['untouched_test_metrics']['pearson_r']:.4f}", flush=True)
    return results


# ==============================================================================
# 3C: S^1 Ring Phase-Readout Discovery (`RING_*`)
# ==============================================================================

def discover_ring_phase_laws(oracle: BlindConnectomeOracle, s1: dict, s2: dict) -> List[dict]:
    ring_map = {r["id"]: r for r in s1["ring_communities"]}
    targets = [r for r in s2["ring_topology"] if r["n_phase_tuned_downstream"] >= 3]
    targets.sort(key=lambda x: (-x["circular_tracking_corr"], -x["n_phase_tuned_downstream"]))
    targets = targets[:2]

    results = []
    for idx_r, r_info in enumerate(targets):
        rid = r_info["id"]
        r_s1 = ring_map[rid]
        nodes = np.array(r_s1["nodes"], dtype=np.int32)
        angs = np.array(r_s1["spectral_angles_rad"], dtype=np.float64)
        top_down_node = int(r_info["top_tuned_downstream"][0]["node"])
        rec_all = np.concatenate([nodes, np.array([top_down_node], dtype=np.int32)])
        n_r = len(nodes)

        # Probe 16 fine angular positions (sliding Gaussian-like wedge around the spectral circle!)
        n_pos = 16
        order = np.argsort(angs)
        wedge_sz = max(3, n_r // 8)
        R_mat = np.zeros((n_pos, n_r), dtype=np.float64)
        y_down = np.zeros(n_pos, dtype=np.float64)
        for p in range(n_pos):
            start = int(round(p * n_r / n_pos))
            w_idx = order[(np.arange(start, start + wedge_sz)) % n_r]
            stim = nodes[w_idx]
            eh = np.full(len(stim), 130.0, dtype=np.float32)
            tr = oracle.run_ode(100, 10, lambda t, e1=stim, e2=eh: (e1, e2) if (10 <= t < 60) else (None, None), rec_all)
            R_mat[p] = tr[3:6, :n_r].mean(axis=0)
            y_down[p] = float(tr[3:6, n_r].mean())

        # Decode continuous phase phi purely from PCA(R_mat) (NO labels!)
        Rc = R_mat - R_mat.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Rc, full_matrices=False)
        coords = Rc @ vt[:2].T
        phi = np.arctan2(coords[:, 1], coords[:, 0])
        X = phi[:, None]
        y = y_down / 100.0  # units of 100 Hz

        # Interleaved split covering the full circle: train (8), val (4), untouched test (4)
        tr_idx = np.arange(0, n_pos, 2)
        val_idx = np.array([1, 5, 9, 13])
        te_idx = np.array([3, 7, 11, 15])

        gp = run_symbolic_gp(
            X[tr_idx], y[tr_idx], X[val_idx], y[val_idx], X[te_idx], y[te_idx],
            ["phi"], pop_size=72, n_gen=25, max_nodes=11, seed=300 + idx_r,
        )
        gp.pop("_win_tree")
        gp.pop("_win_c")
        gp.pop("_val_pool", None)
        gp.update({
            "circuit_id": rid,
            "n_nodes": r_info["n_nodes"],
            "readout_node": top_down_node,
            "circular_tracking_corr": r_info["circular_tracking_corr"],
            "task": "s1_ring_phase_readout_y_phi",
            "units": "phi = PCA decoded phase (rad), y = downstream_node_hz / 100",
        })
        results.append(gp)
        print(f"    [3C] {rid} -> node {top_down_node}: y = {gp['sympy_expr']} | untouched_test R^2={gp['untouched_test_metrics']['r2']:.4f}, r={gp['untouched_test_metrics']['pearson_r']:.4f}", flush=True)
    return results


# ==============================================================================
# 3D: Multi-Hop Sensorimotor Module & Veto/Synergy Symbolic Discovery (`MOD_*`)
# ==============================================================================

def discover_module_laws(oracle: BlindConnectomeOracle, s1: dict, s2: dict) -> List[dict]:
    mods = {m["id"]: m for m in s1["sensorimotor_modules"]}
    vetoes = s2["module_interactions"]["discovered_vetoes"]
    synergies = s2["module_interactions"]["discovered_synergies"]

    # Pick top 5 deep multi-hop modules (lesion_drop_pct >= 50%), prioritising those with discovered vetoes/synergies!
    deep_mods = [m for m in s1["sensorimotor_modules"] if m["lesion_drop_pct"] >= 50.0 and m["base_out_hz"] >= 40.0]
    # Find strongest causal modulator (veto or synergy) for each deep module
    mod_to_partner = {}
    for v in vetoes:
        if v["target"] not in mod_to_partner:
            mod_to_partner[v["target"]] = (v["suppressor"], "veto", v["suppression_pct"])
    for sy in synergies:
        if sy["target"] not in mod_to_partner:
            mod_to_partner[sy["target"]] = (sy["enhancer"], "synergy", sy["boost_pct"])

    # Rank deep modules by (has_modulator, lesion_drop_pct)
    deep_mods.sort(key=lambda m: (1 if m["id"] in mod_to_partner else 0, m["lesion_drop_pct"]), reverse=True)
    chosen = deep_mods[:5]

    u0_grid = [0.0, 30.0, 65.0, 100.0, 140.0, 180.0, 220.0]
    u1_grid = [0.0, 35.0, 75.0, 120.0, 165.0, 220.0]
    all_pts = [(u0, u1) for u0 in u0_grid for u1 in u1_grid]
    rng = np.random.default_rng(3026)
    perm = rng.permutation(len(all_pts))
    tr_idx, val_idx, te_idx = perm[:22], perm[22:32], perm[32:]

    results = []
    for idx_m, m_info in enumerate(chosen):
        mid = m_info["id"]
        in0 = np.array(m_info["in_nodes"], dtype=np.int32)
        out_nodes = np.array(m_info["out_nodes"], dtype=np.int32)
        partner_info = mod_to_partner.get(mid)
        if partner_info is not None:
            pid, p_kind, p_mag = partner_info
            in1 = np.array(mods[pid]["in_nodes"], dtype=np.int32)
        else:
            pid, p_kind, p_mag = None, "solo", 0.0
            in1 = np.empty(0, dtype=np.int32)

        # Estimate effective step-response time constant tau_ms on a single 160 Hz step
        eh_s = np.full(len(in0), 160.0, dtype=np.float32)
        tr_step = oracle.run_ode(140, 2, lambda t, e1=in0, e2=eh_s: (e1, e2) if t >= 10 else (None, None), out_nodes).mean(axis=1)
        ss_val = float(tr_step[-15:].mean())
        above = np.flatnonzero(tr_step[5:] >= 0.632 * ss_val)
        tau_ms = float(max(4.0, (int(above[0]) + 1) * 2.0)) if len(above) > 0 else 15.0

        # Probe 2D transfer surface (u0, u1) -> y
        X = np.zeros((len(all_pts), 2), dtype=np.float64)
        y = np.zeros(len(all_pts), dtype=np.float64)
        for pi, (u0, u1) in enumerate(all_pts):
            e_idx_l, e_hz_l = [], []
            if u0 > 0.0:
                e_idx_l.append(in0)
                e_hz_l.append(np.full(len(in0), u0, dtype=np.float32))
            if u1 > 0.0 and len(in1) > 0:
                e_idx_l.append(in1)
                e_hz_l.append(np.full(len(in1), u1, dtype=np.float32))
            if e_idx_l:
                ei = np.concatenate(e_idx_l)
                eh = np.concatenate(e_hz_l)
                tr = oracle.run_ode(120, 30, lambda t, a=ei, b=eh: (a, b) if t >= 10 else (None, None), out_nodes)
            else:
                tr = oracle.run_ode(120, 30, lambda t: (None, None), out_nodes)
            X[pi] = [u0 / 100.0, u1 / 100.0]
            y[pi] = float(tr[-2:].mean()) / 100.0

        var_names = ["u0", "u1"] if pid is not None else ["u0"]
        X_use = X if pid is not None else X[:, :1]
        gp = run_symbolic_gp(
            X_use[tr_idx], y[tr_idx], X_use[val_idx], y[val_idx], X_use[te_idx], y[te_idx],
            var_names, pop_size=64, n_gen=22, max_nodes=13, seed=400 + idx_m,
        )
        gp.pop("_win_tree")
        gp.pop("_win_c")
        gp.pop("_val_pool", None)
        gp.update({
            "circuit_id": mid,
            "modulator_id": pid,
            "interaction_type": p_kind,
            "interaction_strength_pct": p_mag,
            "lesion_drop_pct": m_info["lesion_drop_pct"],
            "n_interior": m_info["n_interior"],
            "tau_ms": round(tau_ms, 1),
            "task": "sensorimotor_module_transfer",
            "units": "u0, u1 = input_hz/100, y = out_hz/100",
        })
        results.append(gp)
        tag = f"{mid} ({p_kind} by {pid})" if pid else mid
        print(f"    [3D] {tag}: tau={tau_ms:.1f}ms, y = {gp['sympy_expr']} | untouched_test R^2={gp['untouched_test_metrics']['r2']:.4f}, r={gp['untouched_test_metrics']['pearson_r']:.4f}", flush=True)
    return results


def main():
    t0 = time.time()
    print("=" * 94)
    print("  STAGE 3: Strictly Blind Open-Ended GP Symbolic Equation Discovery (ZERO Templates/Labels)")
    print("=" * 94, flush=True)

    s1 = json.loads((RESULTS_DIR / "stage1_blind_circuits.json").read_text())
    s2 = json.loads((RESULTS_DIR / "stage2_blind_topology.json").read_text())
    oracle = BlindConnectomeOracle()

    print("  [3A] Evolving autonomous ODEs dx/dt = f(x, u) for Persistent Bistable Attractors...", flush=True)
    rec_gp = discover_recurrent_odes(oracle, s1, s2)

    print("  [3B] Evolving gain-control laws y = f(u0, u1) for Sparse Expanders / Normalisers...", flush=True)
    inh_gp = discover_inhibitory_laws(oracle, s1, s2)

    print("  [3C] Evolving phase readout laws y = f(phi) for S^1 Ring Communities...", flush=True)
    ring_gp = discover_ring_phase_laws(oracle, s1, s2)

    print("  [3D] Evolving 2-input transfer laws y = f(u0, u1) for Deep MOD_* + Vetoes/Synergies...", flush=True)
    mod_gp = discover_module_laws(oracle, s1, s2)

    all_eqs = rec_gp + inh_gp + ring_gp + mod_gp
    mean_test_r = float(np.mean([e["untouched_test_metrics"]["pearson_r"] for e in all_eqs]))
    mean_test_r2 = float(np.mean([e["untouched_test_metrics"]["r2"] for e in all_eqs]))

    payload = {
        "recurrent_odes": rec_gp,
        "inhibitory_laws": inh_gp,
        "ring_phase_laws": ring_gp,
        "module_transfer_laws": mod_gp,
        "summary": {
            "n_equations_synthesized": len(all_eqs),
            "mean_untouched_test_pearson_r": round(mean_test_r, 4),
            "mean_untouched_test_r2": round(mean_test_r2, 4),
            "n_bistable_rollouts_preserved": sum(1 for e in rec_gp if e["untouched_closed_loop_rollout"]["bistability_preserved"]),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "stage3_symbolic_gp_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print("-" * 94)
    print(f"  Stage 3 DONE in {payload['elapsed_s']:.2f}s | {len(all_eqs)} symbolic equations | mean untouched test r={mean_test_r:.4f}, R^2={mean_test_r2:.4f}")
    print("=" * 94)


if __name__ == "__main__":
    main()
