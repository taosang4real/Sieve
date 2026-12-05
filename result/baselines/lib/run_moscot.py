"""
Benchmark runner for moscot TranslationProblem.

Input:  two AnnData objects (adata_src, adata_tgt) that have been preprocessed
        (PCA stored in obsm, cell-type labels, optionally timepoint labels).
Output: dict with embeddings and coupling matrix ready for metrics.py
"""

import sys
import time
import numpy as np
import anndata as ad

REF_PATH = "/root/autodl-tmp/proteinot/model/inter/ref_/moscot/src"
if REF_PATH not in sys.path:
    sys.path.insert(0, REF_PATH)


def run_moscot(
    adata_src: ad.AnnData,
    adata_tgt: ad.AnnData,
    src_rep: str = "X_pca",
    tgt_rep: str = "X_pca",
    joint_rep: str = None,
    alpha: float = 1.0,
    epsilon: float = 1e-2,
    tau_a: float = 1.0,
    tau_b: float = 1.0,
    batch_key: str = None,
    max_iterations: int = 100,
    device: str = "cpu",
) -> dict:
    """
    Run moscot TranslationProblem on two AnnData objects.

    Parameters
    ----------
    adata_src : source modality AnnData (must have obsm[src_rep])
    adata_tgt : target modality AnnData (must have obsm[tgt_rep])
    src_rep   : key in adata_src.obsm for source features
    tgt_rep   : key in adata_tgt.obsm for target features
    joint_rep : optional shared feature key in obsm for linear term (fused GW)
    alpha     : weight between GW (1.0) and linear (0.0) term
    epsilon   : entropic regularisation
    tau_a/b   : unbalancedness
    batch_key : optional batch key for multi-batch problems
    device    : "cpu" or "gpu"

    Returns
    -------
    dict with keys:
        emb_src  : (n_src, d) embedding (barycentric projection of src onto tgt)
        emb_tgt  : (n_tgt, d) embedding (tgt obsm[tgt_rep])
        coupling : (n_src, n_tgt) numpy transport matrix
        runtime  : seconds
    """
    from moscot.problems.cross_modality import TranslationProblem

    t0 = time.time()

    problem = TranslationProblem(adata_src=adata_src, adata_tgt=adata_tgt)

    # src_attr / tgt_attr: point to obsm representations
    src_attr = {"attr": "obsm", "key": src_rep}
    tgt_attr = {"attr": "obsm", "key": tgt_rep}

    if joint_rep is not None:
        joint_attr = {"attr": "obsm", "key": joint_rep}
    else:
        joint_attr = None

    problem.prepare(
        src_attr=src_attr,
        tgt_attr=tgt_attr,
        joint_attr=joint_attr,
        batch_key=batch_key,
    )

    problem.solve(
        alpha=alpha,
        epsilon=epsilon,
        tau_a=tau_a,
        tau_b=tau_b,
        max_iterations=max_iterations,
        device=device,
    )

    runtime = time.time() - t0

    # Build full coupling matrix (n_src, n_tgt).
    # When batch_key is set moscot produces one solution per (src_batch, tgt_batch)
    # pair; we assemble a block-diagonal matrix using the original cell order.
    n_src = adata_src.n_obs
    n_tgt = adata_tgt.n_obs
    T_full = np.zeros((n_src, n_tgt), dtype=np.float32)

    if batch_key is not None and batch_key in adata_src.obs.columns:
        src_batches = adata_src.obs[batch_key].to_numpy()
        tgt_batches = adata_tgt.obs[batch_key].to_numpy()
        for sol_key, solution in problem.solutions.items():
            src_batch_val, tgt_batch_val = sol_key
            src_idx = np.where(src_batches == str(src_batch_val))[0]
            tgt_idx = np.where(tgt_batches == str(tgt_batch_val))[0]
            T_block = np.array(solution.transport_matrix, dtype=np.float32)
            if T_block.shape == (len(src_idx), len(tgt_idx)):
                T_full[np.ix_(src_idx, tgt_idx)] = T_block
    else:
        sol_key = list(problem.solutions.keys())[0]
        T_full = np.array(problem.solutions[sol_key].transport_matrix, dtype=np.float32)

    # Barycentric projection: project src onto tgt space using coupling
    emb_tgt_arr = adata_tgt.obsm[tgt_rep]
    row_sums = T_full.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    emb_src_proj = (T_full / row_sums) @ emb_tgt_arr

    return {
        "emb_src": emb_src_proj,
        "emb_tgt": emb_tgt_arr,
        "coupling": T_full,
        "runtime": runtime,
        "method": "moscot",
    }


if __name__ == "__main__":
    import scanpy as sc
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Path to source AnnData (.h5ad)")
    parser.add_argument("--tgt", required=True, help="Path to target AnnData (.h5ad)")
    parser.add_argument("--src_rep", default="X_pca")
    parser.add_argument("--tgt_rep", default="X_pca")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=1e-2)
    parser.add_argument("--out", default="moscot_result.npz")
    args = parser.parse_args()

    adata_src = sc.read_h5ad(args.src)
    adata_tgt = sc.read_h5ad(args.tgt)

    res = run_moscot(
        adata_src, adata_tgt,
        src_rep=args.src_rep,
        tgt_rep=args.tgt_rep,
        alpha=args.alpha,
        epsilon=args.epsilon,
    )
    np.savez(args.out,
             emb_src=res["emb_src"],
             emb_tgt=res["emb_tgt"],
             coupling=res["coupling"])
    print(f"[moscot] Done in {res['runtime']:.1f}s  ->  {args.out}")
