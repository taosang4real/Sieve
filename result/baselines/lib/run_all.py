"""
Benchmark orchestrator for multi-omics integration methods.

Usage:
    python run_all.py --config config.yaml
    python run_all.py --src rna.h5ad --tgt protein.h5ad \
                      --celltype_key celltype --timepoint_key timepoint \
                      --methods all

Supports 2 or 3 input modalities.
All method-specific parameters can be overridden via --config (YAML).

Output:
    results/
        metrics_summary.csv    -- all methods x all metrics
        metrics_summary.xlsx   -- same, formatted
        <method>_emb.npz       -- embeddings per method
"""

import os
import sys
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ helpers --

def load_adata(path: str) -> ad.AnnData:
    adata = sc.read_h5ad(path)
    print(f"  Loaded {path}: {adata.shape[0]} cells x {adata.shape[1]} features")
    return adata


def ensure_pca(adata: ad.AnnData, rep_key: str = "X_pca", n_comps: int = 50):
    """Compute PCA if not already present."""
    if rep_key not in adata.obsm:
        print(f"  Computing PCA ({n_comps} PCs) ...")
        sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=min(2000, adata.n_vars))
        sc.pp.pca(adata, n_comps=min(n_comps, adata.n_obs - 1, adata.n_vars - 1))
    return adata


def get_labels(adata: ad.AnnData, key: str):
    if key is None or key not in adata.obs.columns:
        return None
    return adata.obs[key].astype(str).values


def get_timepoints(adata: ad.AnnData, key: str):
    if key is None or key not in adata.obs.columns:
        return None
    return adata.obs[key].values


# ----------------------------------------------------------- method runners --

def _run_moscot(adata_src, adata_tgt, cfg):
    sys.path.insert(0, "/root/autodl-tmp/proteinot/model/inter/benchmark")
    from run_moscot import run_moscot

    ensure_pca(adata_src)
    ensure_pca(adata_tgt)

    return run_moscot(
        adata_src, adata_tgt,
        src_rep=cfg.get("src_rep", "X_pca"),
        tgt_rep=cfg.get("tgt_rep", "X_pca"),
        alpha=cfg.get("alpha", 0.5),
        epsilon=cfg.get("epsilon", 1e-2),
        tau_a=cfg.get("tau_a", 1.0),
        tau_b=cfg.get("tau_b", 1.0),
        max_iterations=cfg.get("max_iterations", 100),
        device=cfg.get("device", "cpu"),
    )


def _run_scot(adata_src, adata_tgt, cfg):
    sys.path.insert(0, "/root/autodl-tmp/proteinot/model/inter/benchmark")
    from run_scot import run_scot

    return run_scot(
        adata_src, adata_tgt,
        src_rep=cfg.get("src_rep", None),
        tgt_rep=cfg.get("tgt_rep", None),
        k=cfg.get("k", 20),
        e=cfg.get("e", 1e-3),
        normalize=cfg.get("normalize", True),
        norm=cfg.get("norm", "l2"),
        mode=cfg.get("mode", "connectivity"),
        metric=cfg.get("metric", "correlation"),
        version=cfg.get("version", 1),
        self_tune=cfg.get("self_tune", False),
        verbose=False,
    )


def _run_glue(adata_src, adata_tgt, cfg):
    sys.path.insert(0, "/root/autodl-tmp/proteinot/model/inter/benchmark")
    from run_glue import run_glue

    return run_glue(
        adata_src, adata_tgt,
        src_key=cfg.get("src_key", "rna"),
        tgt_key=cfg.get("tgt_key", "tgt"),
        guidance_graph=cfg.get("guidance_graph", None),
        prob_model_src=cfg.get("prob_model_src", "ZINB"),
        prob_model_tgt=cfg.get("prob_model_tgt", "ZINB"),
        use_highly_variable=cfg.get("use_highly_variable", True),
        batch_key=cfg.get("batch_key", None),
        celltype_key=cfg.get("celltype_key", None),
        latent_dim=cfg.get("latent_dim", 20),
        max_epochs=cfg.get("max_epochs", 300),
        patience=cfg.get("patience", 10),
        lam_graph=cfg.get("lam_graph", 0.02),
        lam_align=cfg.get("lam_align", 0.05),
        random_seed=cfg.get("random_seed", 0),
        output_dir=cfg.get("output_dir", "./glue_results"),
    )


def _run_scmrdr(adata_src, adata_tgt, cfg):
    sys.path.insert(0, "/root/autodl-tmp/proteinot/model/inter/benchmark")
    from run_scmrdr import run_scmrdr

    return run_scmrdr(
        adata_src, adata_tgt,
        src_modality=cfg.get("src_modality", "rna"),
        tgt_modality=cfg.get("tgt_modality", "tgt"),
        batch_key=cfg.get("batch_key", None),
        celltype_key=cfg.get("celltype_key", None),
        layer=cfg.get("layer", None),
        distribution=cfg.get("distribution", "ZINB"),
        latent_dim_shared=cfg.get("latent_dim", 20),
        latent_dim_specific=cfg.get("latent_dim_specific", 20),
        beta=cfg.get("beta", 2.0),
        gamma=cfg.get("gamma", 5.0),
        lambda_adv=cfg.get("lambda_adv", 5.0),
        epoch_num=cfg.get("epoch_num", 200),
        batch_size=cfg.get("batch_size", 128),
        lr=cfg.get("lr", 1e-3),
        early_stopping=cfg.get("early_stopping", True),
        patience=cfg.get("patience", 10),
        device=cfg.get("device", None),
    )


def _run_joint(adatas, modality_names, cfg):
    sys.path.insert(0, "/root/autodl-tmp/proteinot/model/inter/benchmark")
    from run_joint import run_joint

    return run_joint(
        adatas=adatas,
        modality_names=modality_names,
        modality_key=cfg.get("modality_key", "modality"),
        timepoint_key=cfg.get("timepoint_key", "timepoint"),
        batch_key=cfg.get("batch_key", None),
        celltype_key=cfg.get("celltype_key", None),
        layer=cfg.get("layer", None),
        distribution=cfg.get("distribution", "ZINB"),
        latent_dim_shared=cfg.get("latent_dim", 20),
        latent_dim_specific=cfg.get("latent_dim_specific", 20),
        beta=cfg.get("beta", 2.0),
        gamma=cfg.get("gamma", 5.0),
        lambda_adv=cfg.get("lambda_adv", 5.0),
        lambda_supcon=cfg.get("lambda_supcon", 0.0),
        lambda_mmd=cfg.get("lambda_mmd", 0.0),
        f_hidden_dim=cfg.get("f_hidden_dim", 128),
        f_n_hiddens=cfg.get("f_n_hiddens", 3),
        sigma=cfg.get("sigma", 0.1),
        phase1_epochs=cfg.get("phase1_epochs", 200),
        phase2_epochs=cfg.get("phase2_epochs", 500),
        phase3_steps=cfg.get("phase3_steps", 3000),
        phase4_epochs=cfg.get("phase4_epochs", 300),
        batch_size=cfg.get("batch_size", 128),
        cells_per_tp=cfg.get("cells_per_tp", 64),
        lr_phase1=cfg.get("lr_phase1", 1e-3),
        lr_phase2=cfg.get("lr_phase2", 1e-3),
        lr_phase3=cfg.get("lr_phase3", 1e-3),
        lr_phase4_vae=cfg.get("lr_phase4_vae", 1e-4),
        lr_phase4_dyn=cfg.get("lr_phase4_dyn", 1e-5),
        lambda_ot_phase4=cfg.get("lambda_ot_phase4", 10.0),
        lambda_mass_phase4=cfg.get("lambda_mass_phase4", 1.0),
        lambda_energy_phase4=cfg.get("lambda_energy_phase4", 0.01),
        phase4_mode=cfg.get("phase4_mode", "pcgrad"),
        num_warmup=cfg.get("num_warmup", 20),
        early_stopping=cfg.get("early_stopping", True),
        patience=cfg.get("patience", 20),
        device=cfg.get("device", None),
        skip_dynamics=cfg.get("skip_dynamics", False),
        exp_name=cfg.get("exp_name", "benchmark_joint"),
        output_dir=cfg.get("output_dir", "./joint_results"),
    )


# --------------------------------------------------------------- evaluation --

def evaluate_result(
    res: dict,
    src_labels,
    tgt_labels,
    src_modality: str,
    tgt_modality: str,
    joint_tp_labels=None,
    k: int = 15,
    ot_based: bool = False,
) -> pd.Series:
    """
    Given a runner result dict, compute and return all metrics.

    ot_based : if True, use OT coupling for label transfer (moscot/scot);
               if False, use KNN (glue/scmrdr/joint).
    """
    from metrics import compute_all_metrics

    coupling = res.get("coupling", None)
    label_method = "ot" if (ot_based and coupling is not None) else "knn"

    metrics = compute_all_metrics(
        emb_src=res["emb_src"],
        emb_tgt=res["emb_tgt"],
        src_labels=src_labels,
        tgt_labels=tgt_labels,
        src_modality=src_modality,
        tgt_modality=tgt_modality,
        timepoint_labels=joint_tp_labels,
        coupling=coupling,
        label_transfer_method=label_method,
        k=k,
    )
    metrics["runtime_s"] = res.get("runtime", float("nan"))
    metrics["method"] = res.get("method", "unknown")
    return metrics


# ------------------------------------------------------------------- main ---

def parse_args():
    p = argparse.ArgumentParser(description="Multi-omics integration benchmark")
    p.add_argument("--src", required=True, help="Path to source/first modality .h5ad")
    p.add_argument("--tgt", required=True, help="Path to target/second modality .h5ad")
    p.add_argument("--third", default=None, help="Optional third modality .h5ad")
    p.add_argument("--celltype_key", default=None,
                   help="obs column for cell type labels (same in both files)")
    p.add_argument("--timepoint_key", default=None,
                   help="obs column for timepoint labels")
    p.add_argument("--src_modality", default="rna",
                   help="Name of source modality (default: rna)")
    p.add_argument("--tgt_modality", default="tgt",
                   help="Name of target modality (default: tgt)")
    p.add_argument("--third_modality", default="third",
                   help="Name of third modality if --third is given")
    p.add_argument("--methods", default="all",
                   help="Comma-separated list: moscot,scot,glue,scmrdr,joint  or 'all'")
    p.add_argument("--config", default=None,
                   help="Optional YAML config file for per-method parameters")
    p.add_argument("--out_dir", default="./results",
                   help="Output directory (default: ./results)")
    p.add_argument("--k", type=int, default=15, help="k for KNN metrics")
    p.add_argument("--device", default=None, help="torch/jax device (cpu/cuda)")
    return p.parse_args()


def load_config(path):
    if path is None:
        return {}
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Resolve methods list
    all_methods = ["moscot", "scot", "glue", "scmrdr", "joint"]
    if args.methods.strip().lower() == "all":
        methods = all_methods
    else:
        methods = [m.strip().lower() for m in args.methods.split(",")]
        unknown = set(methods) - set(all_methods)
        if unknown:
            raise ValueError(f"Unknown method(s): {unknown}. Choose from {all_methods}")

    # Load per-method config (YAML)
    cfg_all = load_config(args.config) or {}

    # Propagate global device and keys into per-method cfgs
    global_overrides = {
        "device": args.device,
        "batch_key": cfg_all.get("batch_key"),
        "celltype_key": args.celltype_key,
        "timepoint_key": args.timepoint_key,
    }
    for m in all_methods:
        if m not in cfg_all:
            cfg_all[m] = {}
        for k, v in global_overrides.items():
            if v is not None:
                cfg_all[m].setdefault(k, v)

    # Load data
    print("\n=== Loading data ===")
    adata_src = load_adata(args.src)
    adata_tgt = load_adata(args.tgt)
    adatas = [adata_src, adata_tgt]
    modality_names = [args.src_modality, args.tgt_modality]

    if args.third is not None:
        adata_third = load_adata(args.third)
        adatas.append(adata_third)
        modality_names.append(args.third_modality)

    # Extract labels
    src_labels = get_labels(adata_src, args.celltype_key)
    tgt_labels = get_labels(adata_tgt, args.celltype_key)
    src_tp = get_timepoints(adata_src, args.timepoint_key)
    tgt_tp = get_timepoints(adata_tgt, args.timepoint_key)

    if src_labels is None or tgt_labels is None:
        print("WARNING: No celltype_key found; label transfer metrics will be skipped.")

    # Joint timepoints for temporal evaluation (src + tgt concatenated)
    if src_tp is not None and tgt_tp is not None:
        joint_tp = np.concatenate([src_tp, tgt_tp])
    else:
        joint_tp = None

    # ---------------------------------------------------------------- run --
    all_metrics = []

    for method in methods:
        print(f"\n=== Running {method.upper()} ===")
        cfg = cfg_all.get(method, {})
        t_start = time.time()

        try:
            if method == "moscot":
                res = _run_moscot(adata_src.copy(), adata_tgt.copy(), cfg)
                ot_based = True

            elif method == "scot":
                res = _run_scot(adata_src.copy(), adata_tgt.copy(), cfg)
                ot_based = True

            elif method == "glue":
                res = _run_glue(adata_src.copy(), adata_tgt.copy(), cfg)
                ot_based = False

            elif method == "scmrdr":
                res = _run_scmrdr(adata_src.copy(), adata_tgt.copy(), cfg)
                ot_based = False

            elif method == "joint":
                res = _run_joint(
                    [a.copy() for a in adatas], modality_names, cfg
                )
                ot_based = False

            # Save embeddings
            emb_path = os.path.join(args.out_dir, f"{method}_emb.npz")
            save_dict = {"emb_src": res["emb_src"], "emb_tgt": res["emb_tgt"]}
            if "coupling" in res and res["coupling"] is not None:
                save_dict["coupling"] = res["coupling"]
            if "emb_all" in res:
                save_dict["emb_all"] = res["emb_all"]
            np.savez(emb_path, **save_dict)
            print(f"  Embeddings saved: {emb_path}")

            # Evaluate
            if src_labels is not None and tgt_labels is not None:
                metrics = evaluate_result(
                    res=res,
                    src_labels=src_labels,
                    tgt_labels=tgt_labels,
                    src_modality=args.src_modality,
                    tgt_modality=args.tgt_modality,
                    joint_tp_labels=joint_tp,
                    k=args.k,
                    ot_based=ot_based,
                )
            else:
                # Only modality mixing + temporal if no labels
                from metrics import modality_mixing, temporal_preservation  # noqa
                emb_joint = np.concatenate([res["emb_src"], res["emb_tgt"]])
                mod_labels = np.array(
                    [args.src_modality] * len(res["emb_src"]) +
                    [args.tgt_modality] * len(res["emb_tgt"])
                )
                mm = modality_mixing(emb_joint, mod_labels, k=args.k)
                metrics = pd.Series(mm)
                if joint_tp is not None:
                    tp = temporal_preservation(emb_joint, joint_tp, k=args.k)
                    metrics = pd.concat([metrics, pd.Series(tp)])
                metrics["runtime_s"] = res.get("runtime", float("nan"))
                metrics["method"] = method

            all_metrics.append(metrics)
            print(f"  [{method}] runtime: {res.get('runtime', 0):.1f}s")
            print(f"  Metrics:\n{metrics.to_string()}")

        except Exception as e:
            print(f"  ERROR running {method}: {e}")
            import traceback
            traceback.print_exc()
            all_metrics.append(pd.Series({"method": method, "error": str(e)}))

    # ----------------------------------------------------------- summary --
    if all_metrics:
        df = pd.DataFrame(all_metrics)
        if "method" in df.columns:
            df = df.set_index("method")

        csv_path = os.path.join(args.out_dir, "metrics_summary.csv")
        df.to_csv(csv_path)
        print(f"\n=== Results saved to {csv_path} ===")
        print(df.to_string())

        # Optional Excel output
        try:
            xlsx_path = os.path.join(args.out_dir, "metrics_summary.xlsx")
            df.to_excel(xlsx_path)
            print(f"Excel summary: {xlsx_path}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
