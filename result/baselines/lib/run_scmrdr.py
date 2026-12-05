"""
Benchmark runner for scMRDR (reference implementation).

Uses the Integration class from the ref_ copy of scMRDR.
Input:  two AnnData objects (or one concatenated AnnData).
Output: dict with embeddings ready for metrics.py
"""

import sys
import time
import numpy as np
import anndata as ad

SCMRDR_PATH = "/root/autodl-tmp/proteinot/model/inter/ref_/scMRDR/src"
if SCMRDR_PATH not in sys.path:
    sys.path.insert(0, SCMRDR_PATH)


def run_scmrdr(
    adata_src: ad.AnnData,
    adata_tgt: ad.AnnData,
    src_modality: str = "rna",
    tgt_modality: str = "tgt",
    modality_key: str = "modality",
    batch_key: str = None,
    celltype_key: str = None,
    layer: str = None,
    distribution: str = "ZINB",
    hidden_layers: list = None,
    latent_dim_shared: int = 20,
    latent_dim_specific: int = 20,
    beta: float = 2.0,
    gamma: float = 5.0,
    lambda_adv: float = 5.0,
    dropout_rate: float = 0.2,
    epoch_num: int = 200,
    batch_size: int = 128,
    lr: float = 1e-3,
    early_stopping: bool = True,
    patience: int = 10,
    device: str = None,
) -> dict:
    """
    Run scMRDR reference model on two AnnData objects.

    Parameters
    ----------
    adata_src, adata_tgt : input AnnData (preprocessed, same features or outer-joined)
    src_modality, tgt_modality : modality name strings
    modality_key  : obs column for modality labels
    batch_key     : obs column for batch (optional)
    celltype_key  : obs column for cell types (optional)
    layer         : adata layer to use (None -> .X)
    distribution  : "ZINB", "NB", "Normal", "Normal_positive"
    hidden_layers : encoder/decoder hidden dims (default [512, 512])
    latent_dim_shared / latent_dim_specific : VAE dimensions
    beta, gamma, lambda_adv : loss weights
    epoch_num     : training epochs
    batch_size    : mini-batch size
    lr            : learning rate
    early_stopping, patience : early stopping settings

    Returns
    -------
    dict with:
        emb_src  : (n_src, latent_dim_shared) shared latent for src cells
        emb_tgt  : (n_tgt, latent_dim_shared) shared latent for tgt cells
        runtime  : seconds
    """
    import scipy.sparse as sp
    from scMRDR.module import Integration

    if hidden_layers is None:
        hidden_layers = [512, 512]

    # Auto-detect distribution: ZINB/NB require non-negative integer counts.
    # If the data matrix (or its layer) contains non-integer values, fall back
    # to Normal to avoid NaN loss during training.
    if distribution in ("ZINB", "NB"):
        _check = adata_src.layers[layer] if layer else adata_src.X
        _x = _check[:100].toarray() if sp.issparse(_check) else np.asarray(_check[:100])
        if not (np.all(_x >= 0) and np.allclose(_x, np.round(_x))):
            distribution = "Normal"

    # Tag modalities
    adata_src = adata_src.copy()
    adata_tgt = adata_tgt.copy()
    adata_src.obs[modality_key] = src_modality
    adata_tgt.obs[modality_key] = tgt_modality

    # Detect feature overlap to decide join strategy
    src_vars = set(adata_src.var_names)
    tgt_vars = set(adata_tgt.var_names)
    n_shared  = len(src_vars & tgt_vars)
    n_total   = len(src_vars | tgt_vars)

    if n_shared / max(n_total, 1) >= 0.5:
        # Modalities share most features (e.g., same-feature multi-batch) → inner join
        adata_joint = ad.concat(
            [adata_src, adata_tgt], axis=0, join="inner",
            label=modality_key, keys=[src_modality, tgt_modality],
        )
        adata_joint.obs[modality_key] = (
            [src_modality] * adata_src.n_obs + [tgt_modality] * adata_tgt.n_obs
        )
        feature_list = None   # all features accessible to all modalities
    else:
        # Heterogeneous modalities (RNA+ADT, RNA+ATAC) → outer join + feat_mask
        adata_joint = ad.concat(
            [adata_src, adata_tgt], axis=0, join="outer",
            label=modality_key, keys=[src_modality, tgt_modality],
            fill_value=0,
        )
        adata_joint.obs[modality_key] = (
            [src_modality] * adata_src.n_obs + [tgt_modality] * adata_tgt.n_obs
        )
        # Build feature index lists per modality (based on var_names order in joint)
        joint_vars  = list(adata_joint.var_names)
        src_feat_idx = [i for i, v in enumerate(joint_vars) if v in src_vars]
        tgt_feat_idx = [i for i, v in enumerate(joint_vars) if v in tgt_vars]
        feature_list = {src_modality: src_feat_idx, tgt_modality: tgt_feat_idx}

    # Replace NaN (from outer join of dense matrices) with 0
    import scipy.sparse as sp
    if sp.issparse(adata_joint.X):
        adata_joint.X = adata_joint.X.toarray()
    adata_joint.X = np.nan_to_num(adata_joint.X, nan=0.0)

    t0 = time.time()

    model = Integration(
        data=adata_joint,
        layer=layer,
        modality_key=modality_key,
        batch_key=batch_key,
        celltype_key=celltype_key,
        distribution=distribution,
        feature_list=feature_list,
    )

    model.setup(
        hidden_layers=hidden_layers,
        latent_dim_shared=latent_dim_shared,
        latent_dim_specific=latent_dim_specific,
        beta=beta,
        gamma=gamma,
        lambda_adv=lambda_adv,
        dropout_rate=dropout_rate,
        device=device,
    )

    model.train(
        epoch_num=epoch_num,
        batch_size=batch_size,
        lr=lr,
        early_stopping=early_stopping,
        patience=patience,
    )

    model.inference(n_samples=1, update=True, returns=False)
    adata_out = model.get_adata()

    runtime = time.time() - t0

    shared = adata_out.obsm["latent_shared"]
    mod_col = adata_out.obs[modality_key].values

    emb_src = shared[mod_col == src_modality]
    emb_tgt = shared[mod_col == tgt_modality]

    return {
        "emb_src": emb_src,
        "emb_tgt": emb_tgt,
        "adata_out": adata_out,
        "runtime": runtime,
        "method": "scmrdr",
    }


if __name__ == "__main__":
    import scanpy as sc
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--tgt", required=True)
    parser.add_argument("--src_modality", default="rna")
    parser.add_argument("--tgt_modality", default="tgt")
    parser.add_argument("--layer", default=None)
    parser.add_argument("--distribution", default="ZINB")
    parser.add_argument("--latent_dim", type=int, default=20)
    parser.add_argument("--epoch_num", type=int, default=200)
    parser.add_argument("--batch_key", default=None)
    parser.add_argument("--celltype_key", default=None)
    parser.add_argument("--out", default="scmrdr_result.npz")
    args = parser.parse_args()

    adata_src = sc.read_h5ad(args.src)
    adata_tgt = sc.read_h5ad(args.tgt)

    res = run_scmrdr(
        adata_src, adata_tgt,
        src_modality=args.src_modality,
        tgt_modality=args.tgt_modality,
        layer=args.layer,
        distribution=args.distribution,
        latent_dim_shared=args.latent_dim,
        epoch_num=args.epoch_num,
        batch_key=args.batch_key,
        celltype_key=args.celltype_key,
    )
    np.savez(args.out,
             emb_src=res["emb_src"],
             emb_tgt=res["emb_tgt"])
    print(f"[scmrdr] Done in {res['runtime']:.1f}s  ->  {args.out}")
