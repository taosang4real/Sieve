#!/usr/bin/env python
"""Cell-type discrimination metrics (stage-conditioned).

Motivation
----------
Global ``celltype_knn_purity`` cannot separate two very different failures:

* an embedding where a *few* cell types collapse into one blob while the rest stay
  clean (the average barely moves), and
* an embedding where **every stage's neighbourhood is a mixture of all types**
  (e.g. CellStream's late-timepoint tail: the trajectory is beautiful but you
  cannot tell any cell type apart once you are there).

These metrics ask: *at a fixed developmental stage*, are cell types still
separable?  Four quantities, all computed on the joint embedding:

1. ``ct_purity_stage_mean`` / ``ct_purity_stage_min``
   kNN cell-type purity computed **within each timepoint** (neighbours restricted
   to the same stage), averaged over stages, and the worst stage.
2. ``ct_sil_stage_mean`` / ``ct_sil_stage_min``
   silhouette of the cell-type label computed **within each stage**.
3. ``ct_absorption_mean`` / ``ct_absorption_max``
   for every cell, the majority cell type among its k nearest neighbours in the
   *whole* embedding; ``absorption`` = fraction of cells of type c whose
   neighbourhood majority is **another** type.  Per-type rates are reported so
   you can name the types that get swallowed.
4. ``ct_entropy_norm``
   mean normalised entropy of the neighbour cell-type distribution
   (0 = every neighbourhood is pure, 1 = every neighbourhood mirrors the global
   type frequencies).

All are direction "higher is better" except ``ct_absorption_*`` and
``ct_entropy_norm`` (lower is better).

Usage
-----
python benchmark/metrics_celltype_discrimination.py \
    --latent <run>/latent_only.h5ad --out <run>/celltype_discrimination.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

TIME_KEY = "time_stage_merged"


def _knn(emb: np.ndarray, k: int) -> np.ndarray:
    k = min(k + 1, len(emb))
    nn = NearestNeighbors(n_neighbors=k).fit(emb)
    return nn.kneighbors(emb, return_distance=False)[:, 1:]


def _purity(nbr_labels: list[np.ndarray], labels: np.ndarray) -> np.ndarray:
    return np.array([(nbr_labels[i] == labels[i]).mean() for i in range(len(labels))])


def celltype_discrimination(emb: np.ndarray, celltype: np.ndarray, stage: np.ndarray,
                            k: int = 15, sil_subsample: int = 8000, seed: int = 0) -> dict:
    emb = np.asarray(emb, dtype=np.float64)
    celltype = np.asarray(celltype).astype(str)
    stage = np.asarray(stage).astype(str)
    out: dict = {"k": k, "n_cells": int(len(emb)), "n_types": int(len(np.unique(celltype)))}

    # ---------- 1/2. stage-conditioned purity + silhouette ----------
    per_stage = {}
    for s in sorted(pd.unique(stage)):
        m = stage == s
        if m.sum() < k + 2:
            continue
        z, ct = emb[m], celltype[m]
        idx = _knn(z, k)
        p = float(_purity([ct[i] for i in idx], ct).mean())
        sil = float("nan")
        if len(np.unique(ct)) > 1 and m.sum() >= 40:
            rng = np.random.default_rng(seed)
            ii = (rng.choice(m.sum(), sil_subsample, replace=False)
                  if m.sum() > sil_subsample else np.arange(m.sum()))
            try:
                sil = float(silhouette_score(z[ii], ct[ii], metric="euclidean"))
            except Exception:  # noqa: BLE001
                sil = float("nan")
        per_stage[str(s)] = {"n": int(m.sum()), "purity": p, "silhouette": sil}
    pur = [v["purity"] for v in per_stage.values()]
    sil = [v["silhouette"] for v in per_stage.values() if np.isfinite(v["silhouette"])]
    out["per_stage"] = per_stage
    out["ct_purity_stage_mean"] = float(np.mean(pur)) if pur else float("nan")
    out["ct_purity_stage_min"] = float(np.min(pur)) if pur else float("nan")
    out["ct_sil_stage_mean"] = float(np.mean(sil)) if sil else float("nan")
    out["ct_sil_stage_min"] = float(np.min(sil)) if sil else float("nan")

    # ---------- 3/4. absorption + neighbour entropy (global kNN) ----------
    idx = _knn(emb, k)
    types = np.array(sorted(pd.unique(celltype)))
    tix = {t: i for i, t in enumerate(types)}
    nbr_major = np.array([types[np.bincount([tix[t] for t in celltype[i]],
                                            minlength=len(types)).argmax()] for i in idx])
    absorbed = nbr_major != celltype
    per_type = {}
    for t in types:
        m = celltype == t
        per_type[t] = {"n": int(m.sum()), "absorption": float(absorbed[m].mean())}
    rates = [v["absorption"] for v in per_type.values() if v["n"] >= 10]
    out["per_type"] = per_type
    out["ct_absorption_mean"] = float(np.mean(rates)) if rates else float("nan")
    out["ct_absorption_max"] = float(np.max(rates)) if rates else float("nan")

    # neighbour type entropy, normalised by the global frequency entropy
    glob = np.array([ (celltype == t).mean() for t in types ])
    glob = glob[glob > 0]
    h_glob = float(-(glob * np.log(glob)).sum())
    ents = []
    for i in idx:
        c = np.bincount([tix[t] for t in celltype[i]], minlength=len(types)).astype(float)
        p = c / c.sum()
        p = p[p > 0]
        ents.append(float(-(p * np.log(p)).sum()))
    out["ct_entropy_norm"] = float(np.mean(ents) / h_glob) if h_glob > 0 else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--celltype-key", default="cell_type")
    ap.add_argument("--out", default=None)
    ap.add_argument("--k", type=int, default=15)
    args = ap.parse_args()

    a = ad.read_h5ad(args.latent)
    emb = np.asarray(a.obsm["latent_shared"], dtype=np.float64)
    ct = a.obs[args.celltype_key].astype(str).values
    st = a.obs[TIME_KEY].astype(str).values
    res = celltype_discrimination(emb, ct, st, k=args.k)

    keys = ["ct_purity_stage_mean", "ct_purity_stage_min", "ct_sil_stage_mean", "ct_sil_stage_min",
            "ct_absorption_mean", "ct_absorption_max", "ct_entropy_norm"]
    for k in keys:
        print(f"  {k:26s} {res[k]:+.4f}" if np.isfinite(res[k]) else f"  {k:26s} nan")
    print("  per-stage purity:", {s: round(v['purity'], 3) for s, v in res["per_stage"].items()})

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
