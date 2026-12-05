"""
Benchmark runner for GLUE (scglue).

GLUE requires a networkx guidance graph linking features across modalities.
For benchmarking purposes we build a minimal graph from gene name overlap
or accept a pre-built graph path.

Input:  two (or more) AnnData objects + guidance graph.
Output: dict with per-modality embeddings ready for metrics.py
"""

import sys
import time
import numpy as np
import anndata as ad

GLUE_PATH = "/root/autodl-tmp/proteinot/model/inter/ref_/GLUE-master"
if GLUE_PATH not in sys.path:
    sys.path.insert(0, GLUE_PATH)


def build_identity_graph(adata_src: ad.AnnData, adata_tgt: ad.AnnData):
    """
    Build a minimal networkx guidance graph by connecting shared feature names.
    Works for RNA-RNA or any pair sharing var_names (e.g. protein names
    that also appear in RNA).

    For RNA-ATAC: pass a real graph (gene-peak links).
    """
    import networkx as nx

    shared = set(adata_src.var_names) & set(adata_tgt.var_names)
    G = nx.DiGraph()
    for feat in adata_src.var_names:
        G.add_node(feat, name=feat, domain="src")
    for feat in adata_tgt.var_names:
        if feat not in G:
            G.add_node(feat, name=feat, domain="tgt")
    for feat in shared:
        # SCGLUE requires 'weight' and 'sign' on every edge
        G.add_edge(feat, feat, weight=1.0, sign=1)

    return G


def run_glue(
    adata_src: ad.AnnData,
    adata_tgt: ad.AnnData,
    src_key: str = "rna",
    tgt_key: str = "tgt",
    guidance_graph=None,
    prob_model_src: str = "ZINB",
    prob_model_tgt: str = "ZINB",
    use_highly_variable: bool = True,
    use_rep_src: str = None,
    use_rep_tgt: str = None,
    batch_key: str = None,
    celltype_key: str = None,
    latent_dim: int = 20,
    max_epochs: int = 300,
    patience: int = 10,
    lam_graph: float = 0.02,
    lam_align: float = 0.05,
    random_seed: int = 0,
    output_dir: str = "./glue_results",
) -> dict:
    """
    Run GLUE on two AnnData objects.

    Parameters
    ----------
    adata_src, adata_tgt : input AnnData (cells x features)
    src_key, tgt_key     : string keys identifying modalities in the GLUE API
    guidance_graph       : networkx.Graph; if None, builds identity graph from
                           shared var_names (suitable for matched features)
    prob_model_src/tgt   : "ZINB", "NB", "Normal", "Beta"
    use_highly_variable  : restrict to HVGs (must be pre-computed in .var)
    use_rep_src/tgt      : optional obsm key for pre-computed representation
    batch_key            : obs column for batch
    celltype_key         : obs column for cell type (enables supervision)
    latent_dim           : shared latent dimension
    max_epochs           : training epochs
    patience             : early stopping patience
    lam_graph            : graph regularisation weight
    lam_align            : adversarial alignment weight
    output_dir           : directory to save model checkpoint

    Returns
    -------
    dict with:
        emb_src  : (n_src, latent_dim) embedding
        emb_tgt  : (n_tgt, latent_dim) embedding
        runtime  : seconds
    """
    import os
    import numpy as np
    import scipy.sparse as sp
    import networkx as nx
    import scglue

    os.makedirs(output_dir, exist_ok=True)

    # Auto-detect prob_model: ZINB/NB require non-negative integer counts.
    # Switch to Normal when data is log-normalized or continuous.
    def _is_count(adata):
        _x = adata.X[:50]
        _x = _x.toarray() if sp.issparse(_x) else np.asarray(_x)
        return np.all(_x >= 0) and np.allclose(_x, np.round(_x))

    if prob_model_src in ("ZINB", "NB") and not _is_count(adata_src):
        prob_model_src = "Normal"
    if prob_model_tgt in ("ZINB", "NB") and not _is_count(adata_tgt):
        prob_model_tgt = "Normal"

    # Build graph if not provided
    if guidance_graph is None:
        guidance_graph = build_identity_graph(adata_src, adata_tgt)

    # Configure datasets
    configure_kws_src = dict(
        prob_model=prob_model_src,
        use_highly_variable=use_highly_variable and "highly_variable" in adata_src.var.columns,
    )
    configure_kws_tgt = dict(
        prob_model=prob_model_tgt,
        use_highly_variable=use_highly_variable and "highly_variable" in adata_tgt.var.columns,
    )
    if use_rep_src is not None:
        configure_kws_src["use_rep"] = use_rep_src
    if use_rep_tgt is not None:
        configure_kws_tgt["use_rep"] = use_rep_tgt
    if batch_key is not None:
        configure_kws_src["use_batch"] = batch_key
        configure_kws_tgt["use_batch"] = batch_key
    if celltype_key is not None:
        configure_kws_src["use_cell_type"] = celltype_key
        configure_kws_tgt["use_cell_type"] = celltype_key

    scglue.models.configure_dataset(adata_src, **configure_kws_src)
    scglue.models.configure_dataset(adata_tgt, **configure_kws_tgt)

    adatas = {src_key: adata_src, tgt_key: adata_tgt}

    t0 = time.time()

    model = scglue.models.fit_SCGLUE(
        adatas,
        guidance_graph,
        init_kws={"latent_dim": latent_dim},
        compile_kws={
            "lam_graph": lam_graph,
            "lam_align": lam_align,
        },
        fit_kws={
            "max_epochs": max_epochs,
            "patience": patience,
            "directory": output_dir,
        },
    )

    runtime = time.time() - t0

    # Extract embeddings
    emb_src = model.encode_data(src_key, adata_src)   # (n_src, latent_dim)
    emb_tgt = model.encode_data(tgt_key, adata_tgt)   # (n_tgt, latent_dim)

    return {
        "emb_src": emb_src,
        "emb_tgt": emb_tgt,
        "model": model,
        "runtime": runtime,
        "method": "glue",
    }


if __name__ == "__main__":
    import scanpy as sc
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--tgt", required=True)
    parser.add_argument("--src_key", default="rna")
    parser.add_argument("--tgt_key", default="tgt")
    parser.add_argument("--latent_dim", type=int, default=20)
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--batch_key", default=None)
    parser.add_argument("--celltype_key", default=None)
    parser.add_argument("--out", default="glue_result.npz")
    parser.add_argument("--output_dir", default="./glue_results")
    args = parser.parse_args()

    adata_src = sc.read_h5ad(args.src)
    adata_tgt = sc.read_h5ad(args.tgt)

    res = run_glue(
        adata_src, adata_tgt,
        src_key=args.src_key,
        tgt_key=args.tgt_key,
        latent_dim=args.latent_dim,
        max_epochs=args.max_epochs,
        batch_key=args.batch_key,
        celltype_key=args.celltype_key,
        output_dir=args.output_dir,
    )
    np.savez(args.out,
             emb_src=res["emb_src"],
             emb_tgt=res["emb_tgt"])
    print(f"[glue] Done in {res['runtime']:.1f}s  ->  {args.out}")
