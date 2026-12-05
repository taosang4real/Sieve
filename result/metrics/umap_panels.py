import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    from cuml.manifold import UMAP as _GPUMAP
except Exception:  # noqa: BLE001
    _GPUMAP = None
import umap

plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.sans-serif"] = ["Arial", "Arimo", "DejaVu Sans"]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "result/metrics/lib"))

import build_p2_alignment as B  # noqa: E402
import build_p2_wtp as W  # noqa: E402
from src.dataset import MultiOmicsDataset  # noqa: E402
from src.model import Sieve  # noqa: E402

DATA = os.path.join(ROOT, "data")
FINAL = os.path.join(ROOT, "result/final")
CACHE = os.path.join(ROOT, "result/metrics/umap_cache")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(FINAL, exist_ok=True)

COLS4 = ["modality", "cell_type", "time", "batch"]
TITLE = {"modality": "modality", "cell_type": "cell type",
         "time": "time", "batch": "batch"}
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
           "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC", "#EDC948"]

MODALITY_COLOUR = {"rna": "#DD8452", "adt": "#4C72B0", "atac": "#4C72B0",
                   "acc": "#4C72B0", "met": "#55A868"}

DS_CFG = {
    "multiome": dict(
        paths={"RNA": os.path.join(DATA, "multiome", "rna.h5ad"),
               "ATAC": os.path.join(DATA, "multiome", "atac.h5ad")},
        time_key="time_stage_merged", batch_key="batch_raw",
        methods=["Sieve", "scMRDR", "scVI", "MOSCOT", "Seurat-CCA", "Seurat-RPCA"],
        n_sub=15000,
    ),
    "cite": dict(
        paths={"RNA": os.path.join(DATA, "cite", "rna.h5ad"),
               "ADT": os.path.join(DATA, "cite", "adt.h5ad")},
        time_key="day", batch_key="batch_raw",
        methods=["Sieve", "scMRDR", "scVI", "MOSCOT"],
        n_sub=15000,
    ),
    "trimodal": dict(
        paths={"RNA": os.path.join(DATA, "trimodal", "rna.h5ad"),
               "ATAC": os.path.join(DATA, "trimodal", "atac.h5ad"),
               "MET": os.path.join(DATA, "trimodal", "met.h5ad")},
        time_key="time_stage_merged", batch_key="batch_raw",
        methods=["Sieve", "scMRDR", "scVI", "Seurat-RPCA"],
        n_sub=0,
    ),
}
ORDER = ["multiome", "cite", "trimodal"]
DISPLAY = {"multiome": "multiome (RNA+ATAC)", "cite": "cite (RNA+ADT)",
           "trimodal": "trimodal (RNA+Acc+MET)"}
ABL_LABEL = {"full": "full", "w/o OT": "w/o OT",
             "w/o PHATE": "w/o neighborhood KL", "w/o detec": "w/o sieve",
             "w/o PHATE+detec": "w/o neighborhood KL+sieve"}
ABL_CKPT = {"full": "mfull_ph8_ot20_b002", "w/o OT": "abl_no_ot",
            "w/o PHATE": "abl_no_phate", "w/o detec": "abl_no_detec",
            "w/o PHATE+detec": "abl_no_ph_det"}


def find_ckpt(name, ds=None):
    pats = [f"result/checkpoints/*/{name}/{name}_last.pt",
            f"result/checkpoints/{name}/{name}_last.pt",
            f"result/checkpoints/{name}/*_last.pt",
            f"result/CITE/checkpoint/{name}/{name}_last.pt"]
    for pat in pats:
        hits = sorted(glob.glob(os.path.join(ROOT, pat)))
        if hits:
            return hits[-1]
    if ds is not None:
        hits = sorted(glob.glob(os.path.join(ROOT, f"result/checkpoints/{ds}/*/*_last.pt")))
        if hits:
            return hits[-1]
    raise FileNotFoundError(f"no checkpoint for {name}")


def our_embedding(ds, ckpt_name):
    cfg = DS_CFG[ds]
    dso = MultiOmicsDataset(cfg["paths"], cfg["time_key"], cfg["batch_key"])
    ck = torch.load(find_ckpt(ckpt_name, ds), map_location="cpu", weights_only=False)
    m = Sieve(ck["all_dim_list"], n_batches=ck["n_batches"],
              n_times=ck.get("n_times", 0), use_ot=False).eval()
    m.load_state_dict(ck["model"], strict=False)
    Zs = []
    with torch.no_grad():
        for i, o in enumerate(dso.omics):
            b = F.one_hot(dso.b[o], dso.n_batches).float()
            z, _ = m.encoder[i](torch.cat([dso.X[o], b], -1))
            Zs.append(z[:, :m.z_dim].numpy())
    emb = np.concatenate(Zs).astype(np.float32)
    return emb, B.load_full_obs(ds, len(emb))


def baseline_embedding(ds, method):
    for d2, meth, spec in W.arms():
        if d2 == ds and meth == method:
            return W.load(spec, ds)
    raise KeyError(f"{ds}/{method}")


def tidy_obs(obs, ds):
    o = obs.reset_index(drop=True).copy()
    cfg = DS_CFG[ds]
    if "modality" not in o.columns:
        half = len(o) // 2
        o["modality"] = ["RNA"] * half + ["ADT"] * (len(o) - half)
    o["time"] = o[cfg["time_key"]].astype(str)
    o["batch"] = o[cfg["batch_key"]].astype(str)
    if ds == "trimodal":
        o["modality"] = o["modality"].replace({"atac": "acc", "ATAC": "Acc"})
    return o


def build_umap(emb, n_sub, cache_key, seed=0):
    path = os.path.join(CACHE, cache_key + ".npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["xy"], z["idx"]
    idx = np.arange(len(emb))
    if n_sub and len(emb) > n_sub:
        idx = np.random.default_rng(seed).choice(len(emb), n_sub, replace=False)
    e = emb[idx]
    e = (e - e.mean(0)) / (e.std(0) + 1e-8)
    if _GPUMAP is not None:
        xy = np.asarray(_GPUMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(e))
    else:
        xy = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(e)
    np.savez(path, xy=xy, idx=idx)
    return xy, idx


def panels_for(ds):
    out = {}
    for meth in DS_CFG[ds]["methods"]:
        cache = f"{ds}_{meth}"
        try:
            if meth == "Sieve":
                emb, obs = our_embedding(ds, ds)
            else:
                emb, obs = baseline_embedding(ds, meth)
        except FileNotFoundError:
            print(f"[skip] {ds}/{meth}: no checkpoint", flush=True)
            continue
        xy, idx = build_umap(emb, DS_CFG[ds]["n_sub"], cache)
        out[meth] = (xy, tidy_obs(obs, ds).iloc[idx])
    return out


def colour_map(panels, cols):
    cmap = {}
    for c in cols:
        vals = sorted({str(v) for m in panels for v in pd.unique(panels[m][1][c])})
        if c == "modality":
            cmap[c] = {v: MODALITY_COLOUR.get(v.lower(), "#8C8C8C") for v in vals}
        else:
            cmap[c] = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(vals)}
    return cmap


def draw(ax, xy, o, c, cmap):
    lab = o[c].astype(str).values
    for v in pd.unique(lab):
        s = lab == v
        ax.scatter(xy[s, 0], xy[s, 1], s=1.8, lw=0, c=cmap[c][v], alpha=0.85, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("black"); sp.set_linewidth(1.0)


def legend_for(ax, cmap, c):
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, c=v) for v in cmap[c].values()]
    ax.legend(handles, list(cmap[c]), loc="upper center", bbox_to_anchor=(0.5, -0.03),
              ncol=1 if len(cmap[c]) <= 8 else 2, fontsize=12, frameon=False,
              handletextpad=0.3, labelspacing=0.3)


def save(fig, name):
    out = os.path.join(FINAL, name)
    fig.savefig(out, dpi=800)
    plt.close(fig)
    print("saved", out, flush=True)


def make_combined():
    blocks = [(ds, panels_for(ds)) for ds in ORDER]
    blocks = [(ds, p) for ds, p in blocks if p]
    cols = ["modality", "cell_type"]
    flat = {f"{ds}/{m}": v for ds, p in blocks for m, v in p.items()}
    cmap = colour_map(flat, cols)

    nrow = max(len(p) for _, p in blocks)
    fig = plt.figure(figsize=(2.9 * 2 * len(blocks) + 1.0, 2.9 * nrow + 2.6))
    subs = np.atleast_1d(fig.subfigures(1, len(blocks), wspace=0.06))
    for k, (ds, p) in enumerate(blocks):
        sfig = subs[k]
        axes = sfig.subplots(nrow, len(cols), squeeze=False)
        for i2, (meth, (xy, o)) in enumerate(p.items()):
            for j, c in enumerate(cols):
                ax = axes[i2, j]
                draw(ax, xy, o, c, cmap)
                ax.set_box_aspect(1)
                if j == 0:
                    ax.set_ylabel(meth, fontsize=14, labelpad=8)
                if i2 == 0:
                    ax.set_title(TITLE[c], fontsize=15, pad=8)
        for i2 in range(len(p), nrow):
            for j in range(len(cols)):
                axes[i2, j].axis("off")
        own = {c: sorted({str(v) for _m, (_xy, _o) in p.items()
                          for v in pd.unique(_o[c])}) for c in cols}
        h_mod = [plt.Line2D([], [], marker="o", ls="", ms=10, c=cmap["modality"][v])
                 for v in own["modality"]]
        h_ct = [plt.Line2D([], [], marker="o", ls="", ms=9, c=cmap["cell_type"][v])
                for v in own["cell_type"]]
        sfig.subplots_adjust(bottom=0.17, top=0.93)
        leg = sfig.legend(h_mod, own["modality"], loc="lower left",
                          bbox_to_anchor=(0.0, 0.0), ncol=5, fontsize=13,
                          frameon=False, title="modality", title_fontsize=13,
                          handletextpad=0.3, columnspacing=1.0)
        sfig.add_artist(leg)
        leg2 = sfig.legend(h_ct, own["cell_type"], loc="lower left",
                           bbox_to_anchor=(0.0, 0.06), ncol=3, fontsize=11,
                           frameon=False, title="cell type", title_fontsize=13,
                           handletextpad=0.3, columnspacing=0.8, labelspacing=0.2)
        sfig.add_artist(leg2)
        sfig.suptitle(DISPLAY[ds], fontsize=17, fontweight="bold")
    out = os.path.join(FINAL, "combined_umap.png")
    fig.savefig(out, dpi=800)
    plt.close(fig)
    print("saved", out, flush=True)


def make_ablation():
    panels = {}
    for label, ck in ABL_CKPT.items():
        try:
            emb, obs = our_embedding("multiome", ck)
        except FileNotFoundError:
            print(f"[skip] {label}: no checkpoint", flush=True)
            continue
        xy, idx = build_umap(emb, DS_CFG["multiome"]["n_sub"], f"abl2_{ck}")
        panels[ABL_LABEL.get(label, label)] = (xy, tidy_obs(obs, "multiome").iloc[idx])
    cols = COLS4
    cmap = colour_map(panels, cols)
    nrow = len(panels)
    fig, axes = plt.subplots(nrow, len(cols), figsize=(3.4 * 4 + 1.2, 2.6 * nrow + 1.8))
    axes = np.atleast_2d(axes)
    for i, (meth, (xy, o)) in enumerate(panels.items()):
        for j, c in enumerate(cols):
            draw(axes[i, j], xy, o, c, cmap)
            if i == 0:
                axes[0, j].set_title(TITLE[c], fontsize=14, pad=6)
            if j == 0:
                axes[i, 0].set_ylabel(meth, fontsize=13, labelpad=8)
    for j, c in enumerate(cols):
        legend_for(axes[-1, j], cmap, c)
    fig.suptitle("multiome — ablation", fontsize=17, y=0.997)
    plt.tight_layout(rect=[0, 0.02, 1, 0.975])
    save(fig, "ablation_umap.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["combined", "ablation"])
    args = ap.parse_args()
    make_combined() if args.which == "combined" else make_ablation()


if __name__ == "__main__":
    main()
