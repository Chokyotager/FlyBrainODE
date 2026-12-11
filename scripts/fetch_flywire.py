#!/usr/bin/env python3
"""Fetch and verify pinned FlyWire FAFB v783 connectome CSVs and build `data/flywire_783.npz` & `data/flywire_783_xyz.npz`.

Data source: FlyWire Connectome Codex (FAFB v783, CC-BY-4.0; Dorkenwald et al., Nature 2024;
Schlegel et al., Nature 2024).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

FILES = {
    "connections.csv.gz": {
        "url": "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/connections.csv.gz?generation=1733428416885848",
        "sha256": "d49dd692e59e153aa3c83f5257bfc0eff51247b86d7bb183386c6d1622c70fc9",
    },
    "neurons.csv.gz": {
        "url": "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/neurons.csv.gz?generation=1733428446832038",
        "sha256": "6a6b3759e635f0f35a677d169052362131ec61d95f55919298b55c43fce4e719",
    },
    "classification.csv.gz": {
        "url": "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/classification.csv.gz?generation=1771945205700934",
        "sha256": "e946b552f4056dfc977707be0674609832c3f64332a22d69dc0d9615e7aae663",
    },
    "consolidated_cell_types.csv.gz": {
        "url": "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/consolidated_cell_types.csv.gz?generation=1771945190208855",
        "sha256": "8aba246d71dc40361677493629972ce3883048c3d02010adc42bda22962a1a2d",
    },
    "coordinates.csv.gz": {
        "url": "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/coordinates.csv.gz?generation=1733428431583877",
        "sha256": "14337121f451f98c2576cee72c24409ada5aaf7948b7c7ca8de9040296840e05",
    },
}

NT_CODE = {"ACH": 0, "GABA": 1, "GLUT": 2, "DA": 3, "OCT": 4, "SER": 5, "": 6}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all() -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for fname, meta in FILES.items():
        dst = RAW_DIR / fname
        if not dst.exists():
            print(f"Downloading {fname} ...", flush=True)
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(meta["url"], tmp)
            tmp.rename(dst)
        digest = sha256_file(dst)
        if meta["sha256"] is not None and digest != meta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: {digest} != {meta['sha256']}")
        receipts[fname] = {"sha256": digest, "bytes": dst.stat().st_size, "url": meta["url"]}
        print(f"  ok {fname} ({dst.stat().st_size:,} bytes, sha256={digest[:12]}...)", flush=True)
    (DATA_DIR / "manifest.json").write_text(json.dumps(receipts, indent=2))
    return receipts


def build_npz() -> Path:
    out_npz = DATA_DIR / "flywire_783.npz"
    if out_npz.exists():
        print(f"{out_npz} already exists; skipping rebuild.", flush=True)
        return out_npz

    print("Parsing neurons.csv.gz ...", flush=True)
    roots, neuron_nt, nt_score = [], [], []
    with gzip.open(RAW_DIR / "neurons.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            roots.append(int(row["root_id"]))
            neuron_nt.append(NT_CODE.get(row.get("nt_type", "").upper(), 6))
            s = row.get("nt_type_score", "")
            nt_score.append(float(s) if s else 0.0)
    roots = np.asarray(roots, dtype=np.int64)
    order = np.argsort(roots)
    roots = roots[order]
    neuron_nt = np.asarray(neuron_nt, dtype=np.int8)[order]
    nt_score = np.asarray(nt_score, dtype=np.float32)[order]
    n = len(roots)
    rid_to_idx = {int(r): i for i, r in enumerate(roots)}
    print(f"  {n:,} neurons loaded", flush=True)

    fields = ["flow", "super_class", "class", "sub_class", "hemilineage", "side", "nerve"]
    cls_data = {k: [""] * n for k in fields}
    with gzip.open(RAW_DIR / "classification.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            idx = rid_to_idx.get(int(row["root_id"]))
            if idx is not None:
                for k in fields:
                    cls_data[k][idx] = row.get(k, "") or ""

    primary_type = [""] * n
    with gzip.open(RAW_DIR / "consolidated_cell_types.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            idx = rid_to_idx.get(int(row["root_id"]))
            if idx is not None:
                primary_type[idx] = row.get("primary_type", "") or ""
    print(f"  {sum(1 for x in primary_type if x):,} / {n:,} neurons have consolidated primary_type", flush=True)

    print("Parsing connections.csv.gz and aggregating parallel neuropil edges ...", flush=True)
    src_l, dst_l, syn_l, ent_l = [], [], [], []
    with gzip.open(RAW_DIR / "connections.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            u = rid_to_idx.get(int(row["pre_root_id"]))
            v = rid_to_idx.get(int(row["post_root_id"]))
            if u is None or v is None:
                continue
            src_l.append(u)
            dst_l.append(v)
            syn_l.append(int(row["syn_count"]))
            ent_l.append(NT_CODE.get((row.get("nt_type") or "").upper(), 6))

    src = np.asarray(src_l, dtype=np.int32)
    dst = np.asarray(dst_l, dtype=np.int32)
    syn = np.asarray(syn_l, dtype=np.int32)
    ent = np.asarray(ent_l, dtype=np.int8)

    key = (src.astype(np.int64) * n + dst.astype(np.int64)) * 8 + ent.astype(np.int64)
    ord_e = np.argsort(key, kind="mergesort")
    key = key[ord_e]
    src, dst, syn, ent = src[ord_e], dst[ord_e], syn[ord_e], ent[ord_e]
    uniq_mask = np.empty(len(key), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = key[1:] != key[:-1]
    starts = np.flatnonzero(uniq_mask)

    arrays = dict(
        roots=roots,
        neuron_nt=neuron_nt,
        nt_score=nt_score,
        primary_type=np.asarray(primary_type),
        src=src[starts],
        dst=dst[starts],
        syn_count=np.add.reduceat(syn, starts).astype(np.int32),
        edge_nt=ent[starts],
    )
    for k in fields:
        arrays[k] = np.asarray(cls_data[k])
    np.savez_compressed(out_npz, **arrays)
    print(f"Saved {out_npz} ({out_npz.stat().st_size:,} bytes)", flush=True)
    return out_npz


def build_xyz_npz() -> Path:
    out_xyz = DATA_DIR / "flywire_783_xyz.npz"
    if out_xyz.exists():
        print(f"{out_xyz} already exists; skipping rebuild.", flush=True)
        return out_xyz

    fw = np.load(DATA_DIR / "flywire_783.npz", allow_pickle=False)
    roots = fw["roots"]
    n = len(roots)
    rid_to_idx = {int(r): i for i, r in enumerate(roots)}

    xyz = np.full((n, 3), np.nan, dtype=np.float32)
    found = 0
    print("Parsing coordinates.csv.gz ...", flush=True)
    with gzip.open(RAW_DIR / "coordinates.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            idx = rid_to_idx.get(int(row["root_id"]))
            if idx is None:
                continue
            pos = row.get("position", "")
            if pos:
                parts = pos.strip().strip("[]").replace(",", " ").split()
                if len(parts) == 3:
                    xyz[idx] = [float(parts[0]), float(parts[1]), float(parts[2])]
                    found += 1
            elif row.get("x") and row.get("y") and row.get("z"):
                xyz[idx] = [float(row["x"]), float(row["y"]), float(row["z"])]
                found += 1

    np.savez_compressed(out_xyz, xyz=xyz, valid=np.isfinite(xyz[:, 0]))
    print(f"Saved {out_xyz} ({found:,} / {n:,} neuron 3D coordinates mapped)", flush=True)
    return out_xyz


def build_blind_graph_only_npz() -> Path:
    """Export physically isolated graph-only archive (`n_nodes, src, dst, weight_mv`) with zero metadata."""
    out_blind = DATA_DIR / "blind_graph_only.npz"
    if out_blind.exists():
        print(f"{out_blind} already exists; skipping rebuild.", flush=True)
        return out_blind
    d = np.load(DATA_DIR / "flywire_783.npz", allow_pickle=False)
    n_nodes = np.int32(len(d["roots"]))
    src = d["src"].astype(np.int32)
    dst = d["dst"].astype(np.int32)
    syn = d["syn_count"].astype(np.float32)
    ent = d["edge_nt"].astype(np.int32)
    pol = np.array([+1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    w_mv = (syn * pol[np.clip(ent, 0, 6)] * 0.275).astype(np.float32)
    nz = w_mv != 0.0
    np.savez_compressed(out_blind, n_nodes=n_nodes, src=src[nz], dst=dst[nz], weight_mv=w_mv[nz])
    print(f"Saved {out_blind} ({int(nz.sum()):,} signed edges, 0 metadata columns)", flush=True)
    return out_blind


if __name__ == "__main__":
    download_all()
    build_npz()
    build_xyz_npz()
    build_blind_graph_only_npz()
