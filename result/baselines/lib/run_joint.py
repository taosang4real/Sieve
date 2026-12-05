"""
Benchmark runner for scMRDR-joint (user's model).

Uses JointIntegration with 4-phase training.
Input:  two (or three) AnnData objects with timepoint annotations.
Output: dict with embeddings ready for metrics.py
"""

import sys
import time
import numpy as np
import anndata as ad

JOINT_PATH = "/root/autodl-tmp/proteinot/model/inter/scMOD_V1/src"
if JOINT_PATH not in sys.path:
    sys.path.insert(0, JOINT_PATH)


def run_joint(
    adatas: list,
    modality_names: list,
    modality_key: str = "modality",
    timepoint_key: str = "timepoint",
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
    lambda_supcon: float = 0.0,
    lambda_mmd: float = 0.0,
    f_hidden_dim: int = 128,
    f_n_hiddens: int = 3,
    sigma: float = 0.1,
    phase1_epochs: int = 200,
    phase2_epochs: int = 500,
    phase3_steps: int = 3000,
    phase4_epochs: int = 300,
    batch_size: int = 128,
    cells_per_tp: int = 64,
    lr_phase1: float = 1e-3,
    lr_phase2: float = 1e-3,
    lr_phase3: float = 1e-3,
    lr_phase4_vae: float = 1e-4,
    lr_phase4_dyn: float = 1e-5,
    lambda_ot_phase4: float = 10.0,
    lambda_mass_phase4: float = 1.0,
    lambda_energy_phase4: float = 0.01,
    phase4_mode: str = "pcgrad",
    num_warmup: int = 20,
    early_stopping: bool = True,
    patience: int = 20,
    device: str = None,
    exp_name: str = "benchmark_joint",
    output_dir: str = "./joint_results",
    skip_dynamics: bool = False,
) -> dict:
    """
    Run scMRDR-joint on two or more AnnData objects.

    Parameters
    ----------
    adatas       : list of AnnData objects (2 or 3 modalities)
    modality_names : list of modality name strings (same length as adatas)
    modality_key : obs column for modality labels
    timepoint_key : obs column for timepoint labels (REQUIRED by JointIntegration)
    batch_key    : obs column for batch (optional)
    celltype_key : obs column for cell types (optional)
    layer        : adata layer to use (None -> .X)
    distribution : "ZINB", "NB", "Normal"
    hidden_layers: encoder/decoder hidden dims (default [512, 512])
    latent_dim_shared / latent_dim_specific : VAE dimensions
    beta, gamma, lambda_adv, lambda_supcon, lambda_mmd : loss weights
    f_hidden_dim, f_n_hiddens, sigma : DeepRUOT dynamics network params
    phase1_epochs .. phase4_epochs : training epochs per phase
    batch_size, cells_per_tp : batch configuration
    lr_phase1..lr_phase4_dyn : learning rates
    lambda_ot_phase4, lambda_mass_phase4, lambda_energy_phase4 : phase-4 loss weights
    phase4_mode  : "joint", "alternating", "pcgrad", "gradnorm"
    num_warmup   : warmup epochs in phase 1
    skip_dynamics: if True, only run phase 1 (VAE only, no OT dynamics)
                   useful for ablation or fast benchmarking
    device       : torch device
    exp_name, output_dir : experiment naming

    Returns
    -------
    dict with:
        emb_src  : (n_src, latent_dim_shared) shared latent for first modality
        emb_tgt  : (n_tgt, latent_dim_shared) shared latent for second modality
        emb_all  : (n_total, latent_dim_shared) all cells combined
        mod_labels : modality label for each cell in emb_all
        adata_out : integrated AnnData
        runtime  : seconds
    """
    from scMODv1.joint_module import JointIntegration

    if hidden_layers is None:
        hidden_layers = [512, 512]

    assert len(adatas) == len(modality_names), \
        "adatas and modality_names must have the same length"

    # Tag modalities and concatenate (inner join)
    tagged = []
    for adata, name in zip(adatas, modality_names):
        a = adata.copy()
        a.obs[modality_key] = name
        tagged.append(a)

    adata_joint = ad.concat(
        tagged, axis=0, join="inner",
        label=modality_key,
        keys=modality_names,
    )
    # Re-assign modality column (concat label= may prepend key)
    mod_col = []
    for adata, name in zip(tagged, modality_names):
        mod_col.extend([name] * adata.n_obs)
    adata_joint.obs[modality_key] = mod_col

    t0 = time.time()

    model = JointIntegration(
        data=adata_joint,
        layer=layer,
        modality_key=modality_key,
        batch_key=batch_key,
        celltype_key=celltype_key,
        timepoint_key=timepoint_key,
        distribution=distribution,
    )

    model.setup(
        hidden_layers=hidden_layers,
        latent_dim_shared=latent_dim_shared,
        latent_dim_specific=latent_dim_specific,
        beta=beta,
        gamma=gamma,
        lambda_adv=lambda_adv,
        lambda_supcon=lambda_supcon,
        lambda_mmd=lambda_mmd,
        f_hidden_dim=f_hidden_dim,
        f_n_hiddens=f_n_hiddens,
        sigma=sigma,
        dropout_rate=0.2,
        device=device,
        exp_name=exp_name,
        output_dir=output_dir,
    )

    if skip_dynamics:
        # Phase 1 only (scMRDR VAE without trajectory)
        model.train_phase1(
            phase1_epochs=phase1_epochs,
            batch_size=batch_size,
            lr_phase1=lr_phase1,
            num_warmup=num_warmup,
            early_stopping=early_stopping,
            patience=patience,
        )
    else:
        model.train_all_phases(
            phase1_epochs=phase1_epochs,
            phase2_epochs=phase2_epochs,
            phase3_steps=phase3_steps,
            phase4_epochs=phase4_epochs,
            batch_size=batch_size,
            cells_per_tp=cells_per_tp,
            lr_phase1=lr_phase1,
            lr_phase2=lr_phase2,
            lr_phase3=lr_phase3,
            lr_phase4_vae=lr_phase4_vae,
            lr_phase4_dyn=lr_phase4_dyn,
            lambda_ot_phase4=lambda_ot_phase4,
            lambda_mass_phase4=lambda_mass_phase4,
            lambda_energy_phase4=lambda_energy_phase4,
            phase4_mode=phase4_mode,
            num_warmup=num_warmup,
        )

    model.inference(n_samples=1, update=True, returns=False)
    adata_out = model.get_adata()

    runtime = time.time() - t0

    shared = adata_out.obsm["latent_shared"]
    mod_col_out = adata_out.obs[modality_key].values

    emb_src = shared[mod_col_out == modality_names[0]]
    emb_tgt = shared[mod_col_out == modality_names[1]]

    return {
        "emb_src": emb_src,
        "emb_tgt": emb_tgt,
        "emb_all": shared,
        "mod_labels": mod_col_out,
        "adata_out": adata_out,
        "runtime": runtime,
        "method": "scmrdr_joint" if not skip_dynamics else "scmrdr_joint_p1only",
    }


if __name__ == "__main__":
    import scanpy as sc
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--tgt", required=True)
    parser.add_argument("--third", default=None, help="Optional third modality .h5ad")
    parser.add_argument("--src_modality", default="rna")
    parser.add_argument("--tgt_modality", default="tgt")
    parser.add_argument("--third_modality", default="third")
    parser.add_argument("--timepoint_key", default="timepoint")
    parser.add_argument("--batch_key", default=None)
    parser.add_argument("--celltype_key", default=None)
    parser.add_argument("--layer", default=None)
    parser.add_argument("--distribution", default="ZINB")
    parser.add_argument("--latent_dim", type=int, default=20)
    parser.add_argument("--phase1_epochs", type=int, default=200)
    parser.add_argument("--phase2_epochs", type=int, default=500)
    parser.add_argument("--phase3_steps", type=int, default=3000)
    parser.add_argument("--phase4_epochs", type=int, default=300)
    parser.add_argument("--phase4_mode", default="pcgrad")
    parser.add_argument("--skip_dynamics", action="store_true")
    parser.add_argument("--out", default="joint_result.npz")
    parser.add_argument("--output_dir", default="./joint_results")
    args = parser.parse_args()

    adata_src = sc.read_h5ad(args.src)
    adata_tgt = sc.read_h5ad(args.tgt)

    adatas = [adata_src, adata_tgt]
    modality_names = [args.src_modality, args.tgt_modality]

    if args.third is not None:
        adata_third = sc.read_h5ad(args.third)
        adatas.append(adata_third)
        modality_names.append(args.third_modality)

    res = run_joint(
        adatas=adatas,
        modality_names=modality_names,
        timepoint_key=args.timepoint_key,
        batch_key=args.batch_key,
        celltype_key=args.celltype_key,
        layer=args.layer,
        distribution=args.distribution,
        latent_dim_shared=args.latent_dim,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        phase3_steps=args.phase3_steps,
        phase4_epochs=args.phase4_epochs,
        phase4_mode=args.phase4_mode,
        skip_dynamics=args.skip_dynamics,
        output_dir=args.output_dir,
    )
    np.savez(args.out,
             emb_src=res["emb_src"],
             emb_tgt=res["emb_tgt"],
             emb_all=res["emb_all"])
    print(f"[joint] Done in {res['runtime']:.1f}s  ->  {args.out}")
