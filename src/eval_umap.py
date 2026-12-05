"""UMAP of the shared and specific latent spaces.

    python -m src.eval_umap --ckpt result/ckpt/tri_detec3/tri_detec3_last.pt --dataset trimodal

Row 1 = z_shared, row 2 = z_specific; columns = omic / time / celltype / batch.
UMAP is computed with rapids_singlecell (GPU) when available, scanpy otherwise.
"""

import argparse
import os

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import torch
import torch.nn.functional as F

from .dataset import MultiOmicsDataset
from .model import Sieve

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATASETS = {
    "cite": (
        {"RNA": D + "gse305370_cite_rna_processed.h5ad",
         "ADT": D + "gse305370_cite_adt_processed.h5ad"},
        "day",
    ),
    "multiome": (
        {"RNA": D + "gse275562_rna_processed.h5ad",
         "ATAC": D + "gse275562_atac_processed.h5ad"},
        "time_stage_merged",
    ),
    "trimodal": (
        {"RNA": D + "gse121708_rna_processed.h5ad",
         "ATAC": D + "gse121708_atac_processed.h5ad",
         "MET": D + "gse121708_met_processed.h5ad"},
        "time_stage_merged",
    ),
}


@torch.no_grad()
def verify_shared_slice(model, ds, n=8):
    """Self-check: the slice taken here must equal what Sieve.forward calls z_shared."""
    dev = next(model.parameters()).device
    xs = [
        torch.cat([ds.X[o][:n], F.one_hot(ds.b[o][:n], num_classes=ds.n_batches).float()], dim=-1).to(dev)
        for o in ds.omics
    ]
    ts = [ds.t[o][:n].to(dev) for o in ds.omics]

    orig = [e.reparameterize for e in model.encoder]
    for e in model.encoder:
        e.reparameterize = lambda mu, log_var: mu
    try:
        out = model(xs, ts)
        z_full, _ = model.encoder[0](xs[0])
        ok = torch.allclose(out["z_shared"][0], z_full[:, : model.z_dim])
    finally:
        for e, f in zip(model.encoder, orig):
            e.reparameterize = f

    print(f"shared-slice check: {'PASS' if ok else 'FAIL'}  (z_dim={model.z_dim})")
    return ok


@torch.no_grad()
def embeddings(model, ds, batch_size=2048):
    """(Z_shared, Z_specific) concatenated over omics, in ds.omics order."""
    dev = next(model.parameters()).device
    shared, specific = [], []
    for i, o in enumerate(ds.omics):
        X = ds.X[o]
        b = F.one_hot(ds.b[o], num_classes=ds.n_batches).float()
        zs, zp = [], []
        for s in range(0, len(X), batch_size):
            xb = torch.cat([X[s:s + batch_size], b[s:s + batch_size]], dim=-1).to(dev)
            z, _ = model.encoder[i](xb)
            zs.append(z[:, : model.z_dim].cpu())
            zp.append(z[:, model.z_dim : 2 * model.z_dim].cpu())
        shared.append(torch.cat(zs).numpy())
        specific.append(torch.cat(zp).numpy())
    return np.concatenate(shared), np.concatenate(specific)


def umap_coords(Z):
    adata = ad.AnnData(X=Z.astype(np.float32))
    try:
        import rapids_singlecell as rsc

        rsc.get.anndata_to_GPU(adata)
        rsc.pp.neighbors(adata, n_neighbors=15)
        rsc.tl.umap(adata)
        rsc.get.anndata_to_CPU(adata)
    except Exception as e:
        print(f"[rsc unavailable: {e}] falling back to scanpy")
        sc.pp.neighbors(adata, n_neighbors=15)
        sc.tl.umap(adata)
    return adata.obsm["X_umap"]


def celltype_labels(paths, key="cell_type"):
    labels = []
    for p in paths.values():
        a = ad.read_h5ad(p if isinstance(p, str) else p[0], backed="r")
        labels.append(a.obs[key].astype(str).to_numpy())
    return np.concatenate(labels)


def plot_grid(coords, obs, out):
    cols = ["omic", "time", "celltype", "batch"]
    fig, axes = plt.subplots(len(coords), len(cols), figsize=(23, 10.5))
    for r, (name, U) in enumerate(coords.items()):
        for c, key in enumerate(cols):
            ax = axes[r][c]
            vals = obs[key]
            for cat in sorted(set(vals)):
                m = vals == cat
                ax.scatter(U[m, 0], U[m, 1], s=2.5, label=cat, linewidths=0)
            ax.set_title(f"{name} · {key}", fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.legend(markerscale=5, fontsize=7, frameon=False, loc="upper right")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", default="trimodal", choices=list(DATASETS))
    ap.add_argument("--time_key", default=None)
    ap.add_argument("--batch_key", default="batch_raw")
    ap.add_argument("--celltype_key", default="cell_type")
    ap.add_argument("--out_dir", default="result/figures")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    paths, time_key = DATASETS[args.dataset]
    time_key = args.time_key or time_key

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ds = MultiOmicsDataset(paths, time_key, args.batch_key)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Sieve(ckpt["all_dim_list"], n_batches=ckpt.get("n_batches", 0),
          n_times=ckpt.get("n_times", 0), lambda_adv=0.0)
    model.load_state_dict(ckpt["model"], strict=False)
    model.to(device).eval()
    verify_shared_slice(model, ds)

    Z_shared, Z_specific = embeddings(model, ds)
    coords = {"shared": umap_coords(Z_shared), "specific": umap_coords(Z_specific)}

    obs = {
        "omic": np.concatenate([[o] * len(ds.t[o]) for o in ds.omics]),
        "time": np.concatenate([np.asarray(ds.time_classes)[ds.t[o]] for o in ds.omics]),
        "batch": np.concatenate([np.asarray(ds.batch_classes)[ds.b[o]] for o in ds.omics]),
        "celltype": celltype_labels(paths, args.celltype_key),
    }

    tag = args.tag or f"{args.dataset}_umap"
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{tag}.png")
    plot_grid(coords, obs, out)
    print(f"saved {out}  ({len(Z_shared)} cells, {Z_shared.shape[1]}+{Z_specific.shape[1]} dims)")


if __name__ == "__main__":
    main()
