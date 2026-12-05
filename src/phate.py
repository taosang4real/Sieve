"""Precompute per-timepoint PHATE coordinates for the RNA modality.

For each dataset the RNA PCA (`obsm["X_pca"]`) is split by time point, PHATE is
fitted **within each time point independently**, and the 2-D output is z-scored
per dimension (StandardScaler), matching the reference pipeline:

    X_phate        = PHATE(n_components=k).fit_transform(X_pca[time == t])
    X_phate_scaled = StandardScaler().fit_transform(X_phate)
    phate_dist     = pairwise_distances(X_phate_scaled, metric="euclidean")

The scaled coordinates are stored, not the n x n distance matrix: the matrix is
recomputed per batch during training, which gives identical numbers on the
sampled subset without 900 MB-per-group files.

    python -m src.phate --dataset cite
    python -m src.phate --dataset multiome
    python -m src.phate --dataset trimodal

Writes data/phate/<dataset>.npy  (n_rna, k) float32, row order = RNA matrix,
and data/phate/<dataset>.json   (per-timepoint counts, params).
"""

import argparse
import json
import os
import time

import anndata as ad
import numpy as np
import phate
from sklearn.preprocessing import StandardScaler

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "phate")

DATASETS = {
    "cite": ("gse305370_cite_rna_processed.h5ad", "day"),
    "multiome": ("gse275562_rna_processed.h5ad", "time_stage_merged"),
    "trimodal": ("gse121708_rna_processed.h5ad", "time_stage_merged"),
    # tuning subset, same schema as the full CITE files
    "cite_20k": ("data/prep/cite_20k/rna.h5ad", "day"),
    "cite_k50": ("gse305370_cite_rna_processed.h5ad", "day"),
    "cite_k200": ("gse305370_cite_rna_processed.h5ad", "day"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--n_components", type=int, default=5)
    ap.add_argument("--knn", type=int, default=15)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    fname, time_key = DATASETS[args.dataset]
    os.makedirs(OUT_DIR, exist_ok=True)
    fout = os.path.join(OUT_DIR, f"{args.dataset}.npy")
    fmeta = os.path.join(OUT_DIR, f"{args.dataset}.json")
    if os.path.exists(fout) and not args.overwrite:
        print(f"{fout} exists, use --overwrite")
        return

    path = fname if os.path.isabs(fname) else (
        fname if fname.startswith("data/") else DATA + fname)
    a = ad.read_h5ad(path, backed="r")
    X = np.asarray(a.obsm["X_pca"], dtype=np.float32)
    times = a.obs[time_key].astype(str).to_numpy()
    print(f"[{args.dataset}] cells={len(X)} pca_dims={X.shape[1]} "
          f"timepoints={len(np.unique(times))}", flush=True)

    coords = np.zeros((len(X), args.n_components), dtype=np.float32)
    meta = {"dataset": args.dataset, "n_components": args.n_components,
            "knn": args.knn, "time_key": time_key, "cells": int(len(X)),
            "timepoints": {}}

    for t in sorted(np.unique(times)):
        m = times == t
        t0 = time.time()
        c = phate.PHATE(n_components=args.n_components, knn=args.knn,
                        n_jobs=-2, verbose=0).fit_transform(X[m])
        c = StandardScaler().fit_transform(c)          # per-dimension z-score
        coords[m] = c.astype(np.float32)
        meta["timepoints"][t] = {"n": int(m.sum()), "sec": round(time.time() - t0, 1)}
        print(f"  time={t:>3s} n={int(m.sum()):6d}  {time.time() - t0:6.1f}s", flush=True)

    np.save(fout, coords)
    with open(fmeta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {fout}  {coords.shape}", flush=True)


if __name__ == "__main__":
    main()
