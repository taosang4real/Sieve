"""
Benchmark runner for SCOT (v1 / v2).

Input:  two AnnData objects.
Output: dict with embeddings and coupling matrix ready for metrics.py
"""

import sys
import time
import numpy as np
import scipy.sparse
import anndata as ad

SCOT_PATH = "/root/autodl-tmp/proteinot/model/inter/ref_/SCOT/src"
if SCOT_PATH not in sys.path:
    sys.path.insert(0, SCOT_PATH)


def _to_dense(X):
    if scipy.sparse.issparse(X):
        return X.toarray()
    return np.array(X)


def run_scot(
    adata_src: ad.AnnData,
    adata_tgt: ad.AnnData,
    src_rep: str = None,
    tgt_rep: str = None,
    k: int = 20,
    e: float = 1e-3,
    normalize: bool = True,
    norm: str = "l2",
    mode: str = "connectivity",
    metric: str = "correlation",
    version: int = 1,
    self_tune: bool = False,
    verbose: bool = False,
) -> dict:
    """
    Run SCOT on two AnnData objects.

    Parameters
    ----------
    adata_src, adata_tgt : AnnData objects
    src_rep / tgt_rep : obsm key to use as features (None -> use .X)
    k      : kNN graph neighbours
    e      : entropic regularisation
    normalize : whether to normalize input
    norm   : normalization type ("l2", "l1", "max", "zscore")
    mode   : kNN graph mode ("connectivity" or "distance")
    metric : distance metric for kNN
    version: 1 (default) or 2
    self_tune : use self-tuning heuristic instead of k/e

    Returns
    -------
    dict with:
        emb_src  : (n_src, d) aligned src embedding
        emb_tgt  : (n_tgt, d) aligned tgt embedding
        coupling : (n_src, n_tgt) numpy transport matrix
        runtime  : seconds
    """
    if version == 1:
        from scotv1 import SCOT as SCOTv1
    else:
        from scotv2 import SCOTv2

    # Extract feature matrices
    if src_rep is not None:
        X1 = _to_dense(adata_src.obsm[src_rep])
    else:
        X1 = _to_dense(adata_src.X)

    if tgt_rep is not None:
        X2 = _to_dense(adata_tgt.obsm[tgt_rep])
    else:
        X2 = _to_dense(adata_tgt.X)

    t0 = time.time()

    if version == 1:
        scot = SCOTv1(X1, X2)
        if self_tune:
            aligned_src, aligned_tgt = scot.align(
                selfTune=True,
                normalize=normalize,
                norm=norm,
                mode=mode,
                metric=metric,
                verbose=verbose,
            )
        else:
            aligned_src, aligned_tgt = scot.align(
                k=k,
                e=e,
                normalize=normalize,
                norm=norm,
                mode=mode,
                metric=metric,
                verbose=verbose,
                XontoY=True,
            )
        coupling = np.array(scot.coupling)

    else:  # v2
        scot = SCOTv2([X1, X2])
        results = scot.align(k=k, e=e, normalize=normalize, norm=norm)
        # v2 returns list of aligned arrays
        aligned_src, aligned_tgt = results[0], results[1]
        coupling = np.array(scot.coupling)

    runtime = time.time() - t0

    return {
        "emb_src": np.array(aligned_src),
        "emb_tgt": np.array(aligned_tgt),
        "coupling": coupling,
        "runtime": runtime,
        "method": f"scot_v{version}",
    }


if __name__ == "__main__":
    import scanpy as sc
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--tgt", required=True)
    parser.add_argument("--src_rep", default=None)
    parser.add_argument("--tgt_rep", default=None)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--e", type=float, default=1e-3)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--self_tune", action="store_true")
    parser.add_argument("--out", default="scot_result.npz")
    args = parser.parse_args()

    adata_src = sc.read_h5ad(args.src)
    adata_tgt = sc.read_h5ad(args.tgt)

    res = run_scot(
        adata_src, adata_tgt,
        src_rep=args.src_rep,
        tgt_rep=args.tgt_rep,
        k=args.k, e=args.e,
        version=args.version,
        self_tune=args.self_tune,
    )
    np.savez(args.out,
             emb_src=res["emb_src"],
             emb_tgt=res["emb_tgt"],
             coupling=res["coupling"])
    print(f"[scot v{args.version}] Done in {res['runtime']:.1f}s  ->  {args.out}")
