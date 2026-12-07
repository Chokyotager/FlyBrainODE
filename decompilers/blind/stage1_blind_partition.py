#!/usr/bin/env python3
"""STAGE 1: Strictly Blind Bottom-Up Structural & Causal Circuit Partitioning.

Reads ONLY the anonymous signed weighted graph `(src, dst, w)` from `BlindConnectomeOracle`
(ZERO biological metadata, ZERO neuron/organ names!). Automatically discovers:
  1. Anonymous Input Boundary Ports (`IN_00..IN_47`) & Output Boundary Sinks (`S_out`)
     purely from directed synapse-flow asymmetry + SVD spherical clustering.
  2. Autonomous Recurrent Cores (`REC_00..REC_19`) purely from Tarjan SCCs + spectral radius
     on the excitatory subgraph.
  3. High-Gain Inhibitory Feedback Loops (`INH_00..INH_11`) purely from bidirectional E<->I
     fan-in x fan-out coupling on the signed graph.
  4. Topologically Cyclic / Ring Communities (`RING_00..RING_09`) purely from normalized
     graph Laplacian eigenvector circularity on strongly-connected interior subgraphs.
  5. Anonymous Sensorimotor Functional Modules (`MOD_00..MOD_15`) + causal interior bottlenecks
     purely from active perturbation probing of `IN_00..IN_47` + NMF on `S_out`.

Outputs: `results/blind/stage1_blind_circuits.json`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import svds

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decompilers.blind.oracle import BlindConnectomeOracle

OUT_DIR = REPO_ROOT / "results" / "blind"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def spherical_kmeans(X: np.ndarray, k: int, n_iter: int = 35, seed: int = 42) -> np.ndarray:
    """Fast cosine spherical k-means (pure NumPy, zero sklearn dependency)."""
    rng = np.random.default_rng(seed)
    nrm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Xn = X / nrm
    n = Xn.shape[0]
    k = min(k, n)
    # k-means++ cosine seeding
    centers = np.zeros((k, Xn.shape[1]), dtype=np.float32)
    centers[0] = Xn[int(rng.integers(0, n))]
    min_d = np.full(n, 2.0, dtype=np.float32)
    for c in range(1, k):
        d = 1.0 - (Xn @ centers[c - 1])
        min_d = np.minimum(min_d, np.maximum(d, 0.0))
        probs = min_d / (float(min_d.sum()) + 1e-12)
        centers[c] = Xn[int(rng.choice(n, p=probs))]
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        sims = Xn @ centers.T
        new_lbl = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_lbl, labels):
            break
        labels = new_lbl
        for c in range(k):
            m = labels == c
            if np.any(m):
                v = Xn[m].mean(axis=0)
                centers[c] = v / (float(np.linalg.norm(v)) + 1e-9)
            else:
                # Re-seed empty cluster to the point worst-served by current centers!
                best_sim = np.max(Xn @ centers.T, axis=1)
                far_pt = int(np.argmin(best_sim))
                centers[c] = Xn[far_pt]
    return labels


def nmf_mu(V: np.ndarray, k: int, n_iter: int = 120, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy multiplicative-updates NMF: V ~ W @ H (V >= 0)."""
    rng = np.random.default_rng(seed)
    m, n = V.shape
    W = rng.uniform(0.05, 1.0, size=(m, k)).astype(np.float64)
    H = rng.uniform(0.05, 1.0, size=(k, n)).astype(np.float64)
    V64 = np.maximum(V.astype(np.float64), 0.0)
    eps = 1e-9
    for _ in range(n_iter):
        H *= (W.T @ V64) / (W.T @ W @ H + eps)
        W *= (V64 @ H.T) / (W @ (H @ H.T) + eps)
    # Normalise columns of W
    s = np.maximum(W.max(axis=0), eps)
    W /= s[None, :]
    H *= s[:, None]
    return W, H


def discover_boundary_ports(oracle: BlindConnectomeOracle, n_in_ports: int = 36) -> dict:
    """Discover anonymous source/sink boundary sets purely from directed synapse-flow asymmetry."""
    N = oracle.n
    w_abs = np.abs(oracle.w)
    insyn = np.bincount(oracle.dst, weights=w_abs, minlength=N)
    outsyn = np.bincount(oracle.src, weights=w_abs, minlength=N)
    tot = insyn + outsyn + 1e-9

    # Pure source boundary: >= 90% of synaptic weight is outgoing, and non-trivial total output
    s_in = np.flatnonzero((outsyn / tot >= 0.90) & (outsyn >= 3.0)).astype(np.int32)
    # Pure sink boundary: >= 90% of synaptic weight is incoming, and non-trivial total input
    s_out = np.flatnonzero((insyn / tot >= 0.90) & (insyn >= 3.0)).astype(np.int32)

    # Cluster input boundary nodes purely by shared outgoing target similarity (cosine graph -> Louvain + SVD k-means)
    M_in = oracle.W_abs_out[s_in, :].astype(np.float64)
    rn = np.sqrt(np.asarray(M_in.multiply(M_in).sum(axis=1)).ravel()) + 1e-9
    M_in_n = sp.diags(1.0 / rn) @ M_in
    k_svd = min(64, M_in_n.shape[0] - 2)
    v0_det = np.random.default_rng(42).standard_normal(min(M_in_n.shape))
    u, s, _ = svds(M_in_n, k=k_svd, v0=v0_det)
    emb = (u[:, ::-1] * s[::-1][None, :]).astype(np.float32)

    # Drop zero-projection rows into a separate k-means or keep unit-norm active rows
    norms = np.linalg.norm(emb, axis=1)
    active_m = norms > 1e-5
    lbl_in = np.full(len(s_in), -1, dtype=np.int32)
    lbl_act = spherical_kmeans(emb[active_m], k=n_in_ports, n_iter=50, seed=42)
    lbl_in[active_m] = lbl_act

    # Split any oversized heterogeneous clusters (> 450 nodes) once via sub-clustering to preserve fine sensory bundles
    raw_groups = []
    for c in range(n_in_ports):
        loc = np.flatnonzero(lbl_in == c)
        if len(loc) < 5:
            continue
        if len(loc) > 450:
            sub_k = min(3, max(2, len(loc) // 250))
            sub_lbl = spherical_kmeans(emb[loc], k=sub_k, n_iter=35, seed=100 + c)
            for sc in range(sub_k):
                sloc = loc[sub_lbl == sc]
                if len(sloc) >= 5:
                    raw_groups.append(s_in[sloc])
        else:
            raw_groups.append(s_in[loc])

    in_ports = []
    raw_groups.sort(key=lambda arr: -len(arr))
    for idx, nodes in enumerate(raw_groups[:48]):
        in_ports.append({"id": f"IN_{idx:02d}", "nodes": nodes.tolist(), "n_nodes": int(len(nodes))})

    return {"source_nodes": s_in, "sink_nodes": s_out, "in_ports": in_ports}


def discover_recurrent_cores(oracle: BlindConnectomeOracle, top_k: int = 20) -> List[dict]:
    """Pure spectral-radius scan over small excitatory Tarjan SCCs -> autonomous recurrent cores."""
    N = oracle.n
    pos = oracle.w > 0.0
    src_p, dst_p, w_p = oracle.src[pos], oracle.dst[pos], oracle.w[pos]

    candidates = []
    seen_sets = set()
    # Multi-scale edge-weight thresholding to catch 2-neuron tight loops AND 3..25-neuron excitatory cores
    for w_thr in (2.0, 4.0, 7.0, 12.0, 20.0):
        m = w_p >= w_thr
        A = sp.csr_matrix((w_p[m], (src_p[m], dst_p[m])), shape=(N, N))
        n_comp, labels = connected_components(A, directed=True, connection="strong")
        counts = np.bincount(labels)
        small_comps = np.flatnonzero((counts >= 2) & (counts <= 24))
        for cid in small_comps:
            nodes = np.flatnonzero(labels == cid).astype(np.int32)
            key = tuple(nodes.tolist())
            if key in seen_sets:
                continue
            seen_sets.add(key)
            sub = oracle.W_out[nodes, :][:, nodes].toarray()
            sub_exc = np.maximum(sub, 0.0)
            np.fill_diagonal(sub_exc, 0.0)
            ev = np.linalg.eigvals(sub_exc)
            rho = float(np.max(np.real(ev)))
            if rho >= 18.0:
                # Also record signed spectral radius (including internal inhibition)
                ev_s = np.linalg.eigvals(sub)
                rho_signed = float(np.max(np.real(ev_s)))
                candidates.append({
                    "nodes": nodes.tolist(),
                    "n_nodes": int(len(nodes)),
                    "rho_exc": round(rho, 2),
                    "rho_signed": round(rho_signed, 2),
                    "w_thr_found": w_thr,
                })

    # Deduplicate overlapping subsets (keep highest rho_signed per disjoint core)
    candidates.sort(key=lambda x: (-x["rho_signed"], x["n_nodes"]))
    picked = []
    used_nodes = set()
    for c in candidates:
        s_c = set(c["nodes"])
        if len(s_c & used_nodes) > 0:
            continue
        used_nodes |= s_c
        c["id"] = f"REC_{len(picked):02d}"
        picked.append(c)
        if len(picked) >= top_k:
            break
    return picked


def discover_inhibitory_feedback_loops(oracle: BlindConnectomeOracle, top_k: int = 12) -> List[dict]:
    """Pure graph-theoretic discovery of high-gain bidirectional E<->I feedback hubs."""
    N = oracle.n
    exc_mask = oracle.w > 0.0
    inh_mask = oracle.w < 0.0

    # Identify inhibitory nodes purely from outgoing synapse sign (> 80% negative weight)
    out_pos = np.bincount(oracle.src[exc_mask], weights=oracle.w[exc_mask], minlength=N)
    out_neg = np.bincount(oracle.src[inh_mask], weights=-oracle.w[inh_mask], minlength=N)
    inh_nodes = np.flatnonzero((out_neg > 4.0 * out_pos) & (out_neg >= 200.0)).astype(np.int32)

    # Compute bidirectional E<->I loop score for every inhibitory node:
    # partner e has W[e, i] > 0 AND W[i, e] < 0
    W_exc = sp.csr_matrix((oracle.w[exc_mask], (oracle.src[exc_mask], oracle.dst[exc_mask])), shape=(N, N)).tocsc()
    W_inh = sp.csr_matrix((-oracle.w[inh_mask], (oracle.src[inh_mask], oracle.dst[inh_mask])), shape=(N, N)).tocsr()

    scored = []
    for i in inh_nodes:
        # Incoming excitatory edges to i
        col = W_exc.getcol(int(i))
        e_in = col.indices
        w_in = col.data
        if len(e_in) < 10:
            continue
        # Outgoing inhibitory edges from i
        row = W_inh.getrow(int(i))
        e_out = row.indices
        w_out = row.data
        if len(e_out) < 10:
            continue
        # Intersection = true bidirectional E<->I feedback partners!
        common, idx_in, idx_out = np.intersect1d(e_in, e_out, return_indices=True)
        if len(common) < 15:
            continue
        w_fb = np.sqrt(w_in[idx_in] * w_out[idx_out])
        loop_score = float(w_fb.sum())
        scored.append((loop_score, int(i), common, w_fb))

    scored.sort(key=lambda x: -x[0])

    # Merge inhibitory nodes sharing >= 40% of their bidirectional excitatory partners (e.g., bilateral pairs!)
    groups = []
    for score, i_node, partners, w_fb in scored[:150]:
        pset = set(partners.tolist())
        merged = False
        for g in groups:
            inter = len(pset & g["pset"])
            union = len(pset | g["pset"])
            if inter / max(union, 1) >= 0.35 or inter / max(min(len(pset), len(g["pset"])), 1) >= 0.55:
                g["inh_nodes"].append(i_node)
                g["pset"] |= pset
                g["score"] += score
                merged = True
                break
        if not merged:
            groups.append({"inh_nodes": [i_node], "pset": pset, "score": score})

    groups.sort(key=lambda g: -g["score"])
    out_loops = []
    for g in groups[:top_k]:
        partners_arr = np.array(sorted(g["pset"]), dtype=np.int32)
        # Also find top excitatory upstream drivers INTO the partner set (excluding partners & inh_nodes)
        excl = g["pset"] | set(g["inh_nodes"])
        in_to_p = np.asarray(W_exc[:, partners_arr].sum(axis=1)).ravel()
        for ex in excl:
            in_to_p[ex] = 0.0
        top_up = np.argsort(-in_to_p)[:80]
        top_up = top_up[in_to_p[top_up] > 5.0].astype(np.int32)
        out_loops.append({
            "id": f"INH_{len(out_loops):02d}",
            "inh_nodes": g["inh_nodes"],
            "n_inh": len(g["inh_nodes"]),
            "partner_nodes": partners_arr.tolist(),
            "n_partners": int(len(partners_arr)),
            "upstream_nodes": top_up.tolist(),
            "feedback_score": round(float(g["score"]), 1),
        })
    return out_loops


def _score_ring_candidate(oracle: BlindConnectomeOracle, nodes: np.ndarray, tag: str, param: float) -> dict | None:
    """Evaluate normalized graph Laplacian circularity (S^1 topology) on an anonymous node subset."""
    sub = oracle.W_out[nodes, :][:, nodes].toarray().astype(np.float64)
    np.fill_diagonal(sub, 0.0)
    A_sym = np.abs(sub) + np.abs(sub.T)
    deg = A_sym.sum(axis=1)
    if float(deg.min()) < 1e-6:
        return None
    # Verify single undirected connected component
    n_cc, _ = connected_components(sp.csr_matrix(A_sym), directed=False)
    if n_cc > 1:
        return None
    inv_sq = 1.0 / np.sqrt(deg)
    L = np.eye(len(nodes)) - (inv_sq[:, None] * A_sym * inv_sq[None, :])
    evals, evecs = np.linalg.eigh(L)
    if len(evals) < 4:
        return None
    x1, x2 = evecs[:, 1], evecs[:, 2]
    rad = np.sqrt(x1 ** 2 + x2 ** 2) + 1e-9
    ang = np.arctan2(x2, x1)
    rad_conc = float(max(0.0, 1.0 - np.std(rad) / (np.mean(rad) + 1e-9)))
    ang_bal = float(max(0.0, 1.0 - abs(np.mean(np.exp(1j * ang)))))
    sectors = len(set(((ang + np.pi) / (2.0 * np.pi) * 8.0).astype(int) % 8)) / 8.0
    u_idx, v_idx = np.nonzero(A_sym > 0.0)
    ew = A_sym[u_idx, v_idx]
    cos_adj = float(np.sum(ew * np.cos(ang[u_idx] - ang[v_idx])) / (np.sum(ew) + 1e-9))
    ev_deg = float(max(0.0, 1.0 - abs(evals[2] - evals[1]) / (evals[2] + 1e-6)))
    skew = sub - sub.T
    skew_ratio = float(np.linalg.norm(skew) / (np.linalg.norm(sub) + 1e-9))

    ring_score = rad_conc * ang_bal * sectors * max(0.0, cos_adj) * (0.5 + 0.5 * ev_deg)
    if ring_score <= 0.12 or sectors < 0.75:
        return None

    out_proj = np.asarray(oracle.W_abs_out[nodes, :].sum(axis=0)).ravel()
    out_proj[nodes] = 0.0
    top_down = np.argsort(-out_proj)[:40]
    top_down = top_down[out_proj[top_down] > 5.0].astype(np.int32)
    return {
        "nodes": nodes.tolist(),
        "n_nodes": int(len(nodes)),
        "ring_score": round(ring_score, 4),
        "rad_conc": round(rad_conc, 3),
        "ang_bal": round(ang_bal, 3),
        "cos_locality": round(cos_adj, 3),
        "ev_degeneracy": round(ev_deg, 3),
        "skew_ratio": round(skew_ratio, 3),
        "method": tag,
        "param": param,
        "spectral_angles_rad": [round(float(a), 4) for a in ang],
        "downstream_nodes": top_down.tolist(),
    }


def discover_ring_communities(oracle: BlindConnectomeOracle, boundary: dict, top_k: int = 10) -> List[dict]:
    """Pure spectral-Laplacian circularity scan over strongly-connected & Louvain interior communities.
    Detects topologically circular (S^1) recurrent manifolds purely from unlabelled adjacency `W`!
    """
    N = oracle.n
    is_bnd = np.zeros(N, dtype=bool)
    is_bnd[boundary["source_nodes"]] = True
    is_bnd[boundary["sink_nodes"]] = True

    interior_edge = (~is_bnd[oracle.src]) & (~is_bnd[oracle.dst]) & (oracle.src != oracle.dst)
    src_i, dst_i, w_i = oracle.src[interior_edge], oracle.dst[interior_edge], oracle.w[interior_edge]
    w_abs_i = np.abs(w_i)

    ring_cands = []
    seen = set()

    # Source A: Multi-scale Tarjan SCCs
    for sign_mode in ("exc_only", "all_signed"):
        for w_thr in (1.5, 2.0, 2.5, 3.5, 5.0, 7.0, 10.0, 14.0):
            m = (w_i >= w_thr) if sign_mode == "exc_only" else (w_abs_i >= w_thr)
            A = sp.csr_matrix((w_abs_i[m], (src_i[m], dst_i[m])), shape=(N, N))
            _, labels = connected_components(A, directed=True, connection="strong")
            counts = np.bincount(labels)
            for cid in np.flatnonzero((counts >= 14) & (counts <= 320)):
                nodes = np.flatnonzero(labels == cid).astype(np.int32)
                key = (len(nodes), int(nodes[0]), int(nodes[-1]))
                if key in seen:
                    continue
                seen.add(key)
                cand = _score_ring_candidate(oracle, nodes, f"scc_{sign_mode}", w_thr)
                if cand is not None:
                    ring_cands.append(cand)

    # Source B: Unsupervised Louvain communities on strong interior subgraph (prevents rings from being swallowed by giant SCC)
    m_str = w_abs_i >= 4.0
    G = nx.Graph()
    for u, v, wa in zip(src_i[m_str].tolist(), dst_i[m_str].tolist(), w_abs_i[m_str].tolist()):
        if G.has_edge(u, v):
            G[u][v]["weight"] += wa
        else:
            G.add_edge(u, v, weight=wa)
    for res in (1.5, 3.5, 8.0):
        comms = nx.algorithms.community.louvain_communities(G, weight="weight", resolution=res, seed=42)
        for comm in comms:
            if 16 <= len(comm) <= 280:
                nodes = np.array(sorted(comm), dtype=np.int32)
                key = (len(nodes), int(nodes[0]), int(nodes[-1]))
                if key in seen:
                    continue
                seen.add(key)
                cand = _score_ring_candidate(oracle, nodes, "louvain", res)
                if cand is not None:
                    ring_cands.append(cand)

    ring_cands.sort(key=lambda x: -x["ring_score"])
    picked = []
    used = []
    for c in ring_cands:
        sc = set(c["nodes"])
        if any(len(sc & u) / max(min(len(sc), len(u)), 1) > 0.45 for u in used):
            continue
        used.append(sc)
        c["id"] = f"RING_{len(picked):02d}"
        picked.append(c)
        if len(picked) >= top_k:
            break
    return picked


def discover_sensorimotor_modules(
    oracle: BlindConnectomeOracle,
    boundary: dict,
    k_modules: int = 16,
) -> Tuple[List[dict], np.ndarray]:
    """Actively probe all anonymous input ports `IN_*` -> record all anonymous sink nodes `S_out` -> NMF."""
    in_ports = boundary["in_ports"]
    s_out = boundary["sink_nodes"]
    P = len(in_ports)
    Q = len(s_out)

    R = np.zeros((P, Q), dtype=np.float32)
    for pi, port in enumerate(in_ports):
        p_nodes = np.array(port["nodes"], dtype=np.int32)
        eh = np.full(len(p_nodes), 180.0, dtype=np.float32)
        tr = oracle.run_ode(130, 10, lambda t, e1=p_nodes, e2=eh: (e1, e2) if t >= 10 else (None, None), s_out)
        R[pi] = tr[-4:].mean(axis=0)

    # Filter active ports & reachable sinks
    active_p = np.flatnonzero(R.max(axis=1) >= 8.0)
    active_q = np.flatnonzero(R.max(axis=0) >= 8.0)
    R_sub = R[np.ix_(active_p, active_q)]
    k_eff = min(k_modules, len(active_p), len(active_q))
    W_nmf, H_nmf = nmf_mu(R_sub, k=k_eff, n_iter=150, seed=42)
    recon = W_nmf @ H_nmf
    r2 = float(1.0 - np.sum((R_sub - recon) ** 2) / (np.sum((R_sub - R_sub.mean()) ** 2) + 1e-9))

    # Extract each anonymous module's primary input port(s), output sink nodes, and causal interior bottleneck!
    is_bnd = np.zeros(oracle.n, dtype=bool)
    is_bnd[boundary["source_nodes"]] = True
    is_bnd[boundary["sink_nodes"]] = True

    modules = []
    for m in range(k_eff):
        top_p_loc = np.argsort(-W_nmf[:, m])[:2]
        top_p_loc = [int(i) for i in top_p_loc if W_nmf[i, m] >= 0.35 * float(W_nmf[:, m].max())]
        p_ids = [in_ports[int(active_p[i])]["id"] for i in top_p_loc]
        in_nodes = np.unique(np.concatenate([np.array(in_ports[int(active_p[i])]["nodes"], dtype=np.int32) for i in top_p_loc]))

        h_row = H_nmf[m]
        top_q_loc = np.argsort(-h_row)[:25]
        top_q_loc = top_q_loc[h_row[top_q_loc] >= 0.20 * float(h_row.max())]
        out_nodes = s_out[active_q[top_q_loc]].astype(np.int32)

        # Find causal interior bottleneck purely via structural 2-hop throughput (in_nodes -> interior -> out_nodes)
        # multiplied by live activity during input drive!
        eh = np.full(len(in_nodes), 180.0, dtype=np.float32)
        all_idx = np.arange(oracle.n, dtype=np.int32)
        r_all = oracle.run_ode(120, 40, lambda t, e1=in_nodes, e2=eh: (e1, e2) if t >= 10 else (None, None), all_idx)[-1]
        # Excitatory-weighted 2-hop throughput onto out_nodes + direct 1-hop fraction diagnostic
        W_exc = oracle.W_out.maximum(0.0)
        direct_w = float(W_exc[in_nodes, :][:, out_nodes].sum())
        total_in_out = float(W_exc[:, out_nodes].sum()) + 1e-9
        direct_1hop_frac = direct_w / total_in_out

        to_out = np.asarray(W_exc[:, out_nodes].sum(axis=1)).ravel()
        to_out_2 = to_out + 0.30 * np.asarray(W_exc @ to_out).ravel()
        score_int = r_all * to_out_2
        score_int[is_bnd] = 0.0
        score_int[in_nodes] = 0.0
        score_int[out_nodes] = 0.0
        # Adaptive causal interior bottleneck: grow top-ranked interior nodes until lesion drop >= 80% (max 150n)
        ranked_int = np.argsort(-score_int)[:150]
        ranked_int = ranked_int[score_int[ranked_int] > 0.0].astype(np.int32)
        base_out = float(r_all[out_nodes].mean())
        top_int = ranked_int[:35]
        ko_out = base_out
        lesion_drop_pct = 0.0
        for sz in (15, 35, 75, 150):
            cand = ranked_int[:sz]
            if len(cand) == 0:
                break
            ko_tr = oracle.run_ode(120, 40, lambda t, e1=in_nodes, e2=eh: (e1, e2) if t >= 10 else (None, None), out_nodes, silenced_idx=cand)[-1]
            ko_v = float(ko_tr.mean())
            drop_v = float((base_out - ko_v) / max(base_out, 1e-6) * 100.0)
            top_int, ko_out, lesion_drop_pct = cand, ko_v, drop_v
            if drop_v >= 80.0 or len(cand) < sz:
                break

        modules.append({
            "id": f"MOD_{m:02d}",
            "input_port_ids": p_ids,
            "in_nodes": in_nodes.tolist(),
            "n_in": int(len(in_nodes)),
            "out_nodes": out_nodes.tolist(),
            "n_out": int(len(out_nodes)),
            "interior_bottleneck": top_int.tolist(),
            "n_interior": int(len(top_int)),
            "direct_1hop_frac": round(direct_1hop_frac, 3),
            "base_out_hz": round(base_out, 2),
            "lesion_out_hz": round(ko_out, 2),
            "lesion_drop_pct": round(lesion_drop_pct, 1),
        })
    return modules, R, r2


def main():
    t0 = time.time()
    print("=" * 94)
    print("  STAGE 1: Strictly Blind Bottom-Up Structural & Causal Circuit Partitioning (ZERO Labels)")
    print("=" * 94, flush=True)

    oracle = BlindConnectomeOracle()
    bnd = discover_boundary_ports(oracle, n_in_ports=36)
    print(f"  [1A] Boundary discovery: {len(bnd['source_nodes']):,} source nodes -> {len(bnd['in_ports'])} anonymous IN ports | {len(bnd['sink_nodes']):,} sink nodes", flush=True)

    recs = discover_recurrent_cores(oracle, top_k=20)
    print(f"  [1B-1] Autonomous recurrent cores (REC_*): {len(recs)} found (top rho_signed={recs[0]['rho_signed']:.1f}, n={recs[0]['n_nodes']})", flush=True)

    inhs = discover_inhibitory_feedback_loops(oracle, top_k=12)
    print(f"  [1B-2] High-gain E<->I feedback loops (INH_*): {len(inhs)} found (top score={inhs[0]['feedback_score']:.1f}, {inhs[0]['n_inh']} inh <-> {inhs[0]['n_partners']} partners)", flush=True)

    rings = discover_ring_communities(oracle, bnd, top_k=10)
    print(f"  [1B-3] Spectral circular/ring communities (RING_*): {len(rings)} found" + (f" (top score={rings[0]['ring_score']:.3f}, n={rings[0]['n_nodes']}, cos_loc={rings[0]['cos_locality']:.3f})" if rings else ""), flush=True)

    mods, R, nmf_r2 = discover_sensorimotor_modules(oracle, bnd, k_modules=16)
    mean_drop = float(np.mean([m["lesion_drop_pct"] for m in mods]))
    print(f"  [1C] Active-probing NMF sensorimotor modules (MOD_*): {len(mods)} found (NMF R^2={nmf_r2*100:.1f}%, mean bottleneck lesion drop={mean_drop:.1f}%)", flush=True)

    payload = {
        "n_nodes": oracle.n,
        "n_edges": oracle.nnz,
        "boundary_summary": {
            "n_source_nodes": int(len(bnd["source_nodes"])),
            "n_sink_nodes": int(len(bnd["sink_nodes"])),
            "n_in_ports": len(bnd["in_ports"]),
        },
        "in_ports": bnd["in_ports"],
        "recurrent_cores": recs,
        "inhibitory_loops": inhs,
        "ring_communities": rings,
        "sensorimotor_modules": mods,
        "nmf_r2": round(nmf_r2, 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = OUT_DIR / "stage1_blind_circuits.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"  Saved {out_path} in {payload['elapsed_s']:.2f}s")
    print("=" * 94)


if __name__ == "__main__":
    main()
