import argparse
import os

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse
from sklearn.preprocessing import StandardScaler


def is_raw_counts(x):
    data = x.data if sparse.issparse(x) else np.asarray(x).ravel()
    if data.size == 0:
        return False
    sample = data if data.size <= 200000 else np.random.default_rng(0).choice(data, 200000, False)
    sample = np.asarray(sample, dtype=float)
    nonneg = (sample >= 0).mean() > 0.999
    integer = np.isclose(sample, np.round(sample), atol=1e-4).mean() > 0.98
    return bool(nonneg and integer)


def prepare_rna(path, out, pca_dim):
    a = ad.read_h5ad(path)
    raw = is_raw_counts(a.X)
    if raw:
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    if "X_pca" not in a.obsm:
        sc.pp.pca(a, n_comps=pca_dim)
    a.uns["prepared_from"] = str(path)
    a.uns["prepared_raw_counts"] = raw
    a.write_h5ad(out)
    return a


def prepare_adt(path, out, clr_input=True):
    a = ad.read_h5ad(path)
    if clr_input and is_raw_counts(a.X):
        x = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X, dtype=float)
        x = np.clip(x, 0, None)
        lg = np.log1p(x)
        mean = lg.mean(axis=1, keepdims=True)
        a.X = np.clip(lg - mean, -10, 10).astype(np.float32)
    a.uns["prepared_from"] = str(path)
    a.write_h5ad(out)
    return a


def prepare_plain(path, out):
    a = ad.read_h5ad(path)
    a.uns["prepared_from"] = str(path)
    a.write_h5ad(out)
    return a


def build_phate(a, time_key, out_npy, dims=5, knn=15):
    import phate

    times = a.obs[time_key].astype(str).to_numpy()
    x = np.asarray(a.obsm["X_pca"], dtype=np.float32)
    coords = np.zeros((len(x), dims), dtype=np.float32)
    for t in sorted(np.unique(times)):
        m = times == t
        if m.sum() < knn + 2:
            continue
        c = phate.PHATE(n_components=dims, knn=knn, n_jobs=-2, verbose=0).fit_transform(x[m])
        coords[m] = StandardScaler().fit_transform(c).astype(np.float32)
    np.save(out_npy, coords)
    return coords


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rna", required=True)
    ap.add_argument("--adt")
    ap.add_argument("--atac")
    ap.add_argument("--met")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--time-key", default=None)
    ap.add_argument("--pca-dim", type=int, default=50)
    ap.add_argument("--phate", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rna = prepare_rna(args.rna, os.path.join(args.out_dir, "rna.h5ad"), args.pca_dim)
    if args.adt:
        prepare_adt(args.adt, os.path.join(args.out_dir, "adt.h5ad"))
    if args.atac:
        prepare_plain(args.atac, os.path.join(args.out_dir, "atac.h5ad"))
    if args.met:
        prepare_plain(args.met, os.path.join(args.out_dir, "met.h5ad"))
    if args.phate:
        if args.time_key is None:
            raise SystemExit("--phate requires --time-key")
        os.makedirs("data/phate", exist_ok=True)
        build_phate(rna, args.time_key, os.path.join("data/phate", os.path.basename(args.out_dir) + ".npy"))
    print("written to", args.out_dir)


if __name__ == "__main__":
    main()
