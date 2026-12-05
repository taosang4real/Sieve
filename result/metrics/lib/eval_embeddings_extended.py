#!/usr/bin/env python
"""Evaluate *saved baseline embeddings* with the v2 metric matrix.

``benchmark/metrics_extended.py`` works on a run directory that contains
``latent_only.h5ad``.  Baselines only save ``<method>_emb.npz``, so this bridge
rebuilds the same obs table from the per-modality inputs and calls the same
functions, guaranteeing one metric definition for scMOD and all baselines.

Usage
-----
python benchmark/eval_embeddings_extended.py --dataset cite --run-dir evaluation/.results/baselines_20261021/cite
python benchmark/eval_embeddings_extended.py --dataset all
"""
from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SCMOD_UPSTREAM", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT / "src"))

import metrics_extended as me  # noqa: E402

DATA = ROOT / "data_pre"
BASE = ROOT / "evaluation/.results/baselines_20261021"

DATASETS = {
    "cite": {
        "mods": {"rna": "gse305370_cite_rna_processed.h5ad",
                 "adt": "gse305370_cite_adt_processed.h5ad"},
        "order": ["rna", "adt"],
        "celltype_scope": "auto",
    },
    "multiome": {
        "mods": {"rna": "gse275562_rna_processed.h5ad",
                 "atac": "gse275562_atac_processed.h5ad"},
        "order": ["rna", "atac"],
        "celltype_scope": "auto",
    },
    "trimodal": {
        "mods": {"rna": "gse121708_rna_processed.h5ad",
                 "atac": "gse121708_atac_processed.h5ad",
                 "met": "gse121708_met_processed.h5ad"},
        "order": ["rna", "atac", "met"],
        "celltype_scope": "auto",
    },
}


_RNG = np.random.default_rng(0)


def build_obs(dataset: str, n_expected: int | None = None, subsample_k: int | None = None) -> pd.DataFrame:
    """Rebuild the obs table; if n_expected is given only the first modalities
    whose cell counts add up to it are used (baselines run pairwise, scMOD trimodal).
    ``subsample_k`` replays the deterministic per-modality subsampling that
    MOSCOT/SCOT used, so their metrics are computed on the same cells."""
    global _RNG
    _RNG = np.random.default_rng(0)
    cfg = DATASETS[dataset]
    frames = []
    total = 0
    for mod in cfg["order"]:
        a = ad.read_h5ad(DATA / cfg["mods"][mod], backed="r")
        obs = a.obs[["cell_type", "time_stage_merged", "batch_raw"]].copy() \
            if {"cell_type", "time_stage_merged", "batch_raw"} <= set(a.obs.columns) else a.obs.copy()
        if subsample_k and len(obs) > subsample_k:
            # same deterministic rule as run_baselines_v3._subm (rng seeded once,
            # drawn per modality in order)
            idx = np.sort(_RNG.choice(len(obs), subsample_k, replace=False))
            obs = obs.iloc[idx]
        if "time_stage_merged" not in obs.columns:
            for cand in ("time_stage_raw", "day", "Developmental_Stage"):
                if cand in obs.columns:
                    vals = obs[cand].astype(str)
                    uniq = sorted(vals.unique(), key=lambda x: (float(x) if x.replace(".", "").isdigit() else x))
                    obs["time_stage_merged"] = vals.map({u: str(i) for i, u in enumerate(uniq)}).astype(str)
                    break
        obs["modality"] = mod
        frames.append(obs)
        total += len(obs)
        if n_expected is not None and total >= n_expected:
            break
    obs = pd.concat(frames, axis=0)
    if n_expected is not None and len(obs) != n_expected:
        raise ValueError(f"{dataset}: obs {len(obs)} != embeddings {n_expected}")
    return obs.reset_index(drop=True)


def _stratified(obs: pd.DataFrame, n_max: int, seed: int = 0) -> np.ndarray:
    key = obs["modality"].astype(str) + "|" + obs[me.TIME_KEY].astype(str)
    rng = np.random.default_rng(seed)
    parts = []
    for _, ii in obs.groupby(key, observed=True).indices.items():
        q = max(1, int(round(n_max * len(ii) / len(obs))))
        q = min(q, len(ii))
        parts.append(rng.choice(ii, size=q, replace=False))
    return np.sort(np.concatenate(parts))


def evaluate(dataset: str, method: str, npz: Path, subsample_k: int | None = None,
             max_cells: int = 0) -> dict:
    z = np.load(npz, allow_pickle=True)
    parts = [z[k] for k in ("emb_src", "emb_tgt", "emb_tgt2") if k in z.files]
    emb = np.concatenate(parts, 0).astype(np.float32)
    obs = build_obs(dataset, n_expected=emb.shape[0], subsample_k=subsample_k)
    if emb.shape[0] != len(obs):
        print(f"  [skip] {method}: emb {emb.shape[0]} != obs {len(obs)}")
        return {}
    n_native = len(obs)
    if max_cells and n_native > max_cells:
        idx = _stratified(obs, max_cells)
        emb, obs = emb[idx], obs.iloc[idx].reset_index(drop=True)
        print(f"  [subsample] {method}: {n_native} -> {len(obs)} cells (stratified by modality x time)", flush=True)
    row = {"dataset": dataset, "method": method, "n_cells": int(len(obs)),
           "n_cells_native": int(n_native)}
    row.update(me.embedding_metrics(emb, obs, k=15, celltype_scope=DATASETS[dataset]["celltype_scope"]))
    row.update(me.temporal_metrics(emb, obs, k=15))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--run-dir", default=None, help="dir holding <method>_emb.npz (default: baselines_20261021/<ds>)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-cells", type=int, default=0,
                    help="stratified subsample for metric computation (0 = all cells)")
    args = ap.parse_args()

    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    # provenance: which methods had to be subsampled (see run_baselines_v3.py --scot-max-cells)
    notes = {}
    nf = BASE / "run_notes.json"
    if nf.exists():
        for n in __import__("json").loads(nf.read_text()):
            notes[(n["dataset"], n["method"])] = n

    rows = []
    for ds in datasets:
        run_dir = Path(args.run_dir) if args.run_dir else BASE / ds
        npzs = sorted(run_dir.glob("*_emb.npz"))
        if not npzs:
            print(f"[skip] {ds}: no embeddings in {run_dir}")
            continue
        print(f"=== {ds}: {[p.stem for p in npzs]}")
        for p in npzs:
            method = p.stem.replace("_emb", "")
            note = notes.get((ds, method), {})
            k = int(note["n_cells_used"]) if note.get("subsampled") else None
            r = evaluate(ds, method, p, subsample_k=k, max_cells=args.max_cells)
            if r:
                r["subsampled"] = bool(note and note.get("subsampled"))
                r["method_note"] = note.get("reason", "") if note else ""
                rows.append(r)
                print(f"  [ok] {method}", flush=True)
                # persist incrementally so a killed run keeps finished methods
                pd.DataFrame(rows).to_csv(run_dir / "metrics_extended.csv", index=False)
        df = pd.DataFrame(rows)
        out = Path(args.out) if args.out else run_dir / "metrics_extended.csv"
        df.to_csv(out, index=False)
        print(f"[ok] {out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
