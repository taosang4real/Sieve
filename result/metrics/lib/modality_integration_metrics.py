#!/usr/bin/env python
"""Modality-integration block (the five columns of the paper table).

    Silhouette modality   modality ASW, ↓ (raw separation; ASW_mixing = (1-ASW)/2)
    iLISI                 kNN inverse-Simpson over modality labels, ↑
    KBET                  simplified kBET acceptance on modality labels, ↑
    Graph connectivity    largest connected component of the kNN graph, per modality
                          (also reported for cell type, ↑)
    PCR comparison        Σ var_expl_i · R²(modality ~ PC_i), ↓

Computed for every method on the **same cells** as the main matrix (cite uses the
30k modality×time stratified subsample, matching the baselines).

Embedding sources
  baselines : evaluation/.results/baselines_20261021/<ds>/<method>_emb.npz
  scMOD     : the Phase-1 latent of the chosen per-dataset configuration
              (see EXPERIMENT_LOG 2026-10-22 08:36)

Usage
-----
python benchmark/modality_integration_metrics.py [--max-cells 30000]
"""
from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SCMOD_UPSTREAM", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT / "src"))

import metrics_extended as me  # noqa: E402
from eval_embeddings_extended import _stratified, build_obs  # noqa: E402
from metrics import _kbet_acceptance  # noqa: E402

RES = ROOT / "evaluation/.results"
BASE = RES / "baselines_20261021"
SEURAT = RES / "benchmark_seurat_v5_20261021"
OUT = RES / "PHASE1_3DATASETS_20261022" / "tables"
NAME = {"scvi": "scVI", "glue": "GLUE", "scmrdr": "scMRDR", "moscot": "MOSCOT",
        "scot": "SCOT", "seurat-cca": "Seurat-CCA", "seurat-rpca": "Seurat-RPCA"}

# chosen Phase-1 configuration per dataset (EXPERIMENT_LOG 2026-10-22 08:36)
SCMOD = {
    "cite": (RES / "benchmark_v3_3stage_20261020/cite/seed0", "latent_phase1.h5ad",
             "4.0/0.05/8"),
    "multiome": (RES / "p1_sweep_20261022/l2t20/multiome/seed0", "latent_phase1.h5ad",
                 "2.0/0.20/8"),
    "trimodal": (RES / "p1_sweep_20261022/t_ot16_ctl/trimodal/seed0", "latent_only.h5ad",
                 "1.0/0.10/8"),
    "gas": (RES / "p1_sweep_20261022/gas_ctl/gas/seed0", "latent_only.h5ad",
            "4.0/0.05/8"),
}


def graph_connectivity(emb: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    """scIB graph connectivity: mean largest-component fraction over label groups."""
    import scipy.sparse as sp
    from sklearn.neighbors import NearestNeighbors

    labels = np.asarray(labels).astype(str)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(emb))).fit(emb)
    _, idx = nn.kneighbors(emb)
    n = len(emb)
    rows = np.repeat(np.arange(n), idx.shape[1] - 1)
    cols = idx[:, 1:].ravel()
    G = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    fracs = []
    for lab in np.unique(labels):
        sel = np.where(labels == lab)[0]
        if len(sel) < 5:
            continue
        sub = G[sel][:, sel]
        # connected components via BFS on the undirected symmetrised graph
        sub = (sub + sub.T).tocsr()
        seen = np.zeros(len(sel), bool)
        sizes = []
        for s in range(len(sel)):
            if seen[s]:
                continue
            stack, comp = [s], 0
            seen[s] = True
            while stack:
                v = stack.pop()
                comp += 1
                start, end = sub.indptr[v], sub.indptr[v + 1]
                for w in sub.indices[start:end]:
                    if not seen[w]:
                        seen[w] = True
                        stack.append(w)
            sizes.append(comp)
        fracs.append(max(sizes) / len(sel))
    return float(np.mean(fracs)) if fracs else float("nan")


def five(emb: np.ndarray, obs: pd.DataFrame) -> dict:
    mod = obs["modality"].astype(str).values
    ct = obs["cell_type"].astype(str).where(obs["cell_type"].notna(), "unknown").values
    asw = me._asw(emb, mod)
    return {
        "silhouette_modality": asw,
        "silhouette_modality_mixing": (1.0 - (asw + 1.0) / 2.0) if np.isfinite(asw) else float("nan"),
        "ilisi_modality": me._lisi(emb, mod),
        "kbet_modality": _kbet_acceptance(emb, pd.factorize(mod)[0], k=15),
        "graph_conn_modality": graph_connectivity(emb, mod),
        "graph_conn_celltype": graph_connectivity(emb, ct),
        "pcr_modality": me._pcr(emb, mod),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=30000,
                    help="match the baselines: cite is scored on 30k stratified cells")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="NAME:RUN_DIR[:MAX_CELLS] — score arbitrary runs instead of the defaults")
    ap.add_argument("--out", default=str(OUT / "modality_integration.csv"))
    args = ap.parse_args()

    rows = []
    custom = []
    if args.runs:
        for s in args.runs:
            parts = s.split(":")
            nm, d = parts[0], parts[1]
            mc = int(parts[2]) if len(parts) > 2 else args.max_cells
            custom.append((nm, Path(d), mc))
    for nm, run, mc in custom:
        lat = next((n for n in ("latent_phase1.h5ad", "latent_only.h5ad")
                    if (run / n).exists()), None)
        if lat is None:
            print(f"[skip] {nm}: no latent")
            continue
        a = ad.read_h5ad(run / lat)
        emb = np.asarray(a.obsm["latent_shared"], dtype=np.float32)
        obs = a.obs.reset_index(drop=True)
        if mc and len(emb) > mc:
            idx = _stratified(obs, mc)
            emb, obs = emb[idx], obs.iloc[idx].reset_index(drop=True)
        r = {"dataset": nm.split("_")[0] if "_" in nm else nm, "method": nm,
             "n_cells": int(len(emb))}
        r.update(five(emb, obs))
        rows.append(r)
        print(f"[custom] {nm} {len(emb)} cells")
    for ds, (run, lat, cfg) in ({} if args.runs else SCMOD).items():
        f = run / lat
        if not f.exists():
            print(f"[skip] scMOD {ds}: {f} missing")
            continue
        a = ad.read_h5ad(f)
        emb = np.asarray(a.obsm["latent_shared"], dtype=np.float32)
        obs = a.obs.reset_index(drop=True)
        if args.max_cells and len(emb) > args.max_cells:
            idx = _stratified(obs, args.max_cells)
            emb, obs = emb[idx], obs.iloc[idx].reset_index(drop=True)
        r = {"dataset": ds, "method": f"scMOD({cfg})", "n_cells": int(len(emb))}
        r.update(five(emb, obs))
        rows.append(r)
        print(f"[scMOD] {ds} {len(emb)} cells")

    notes = {}
    nf = BASE / "run_notes.json"
    if nf.exists():
        for n in json.loads(nf.read_text()):
            notes[(n["dataset"], n["method"])] = n
    for ds in ("cite", "multiome", "trimodal", "gas"):
        d = BASE / ds
        if not d.exists():
            continue
        for npz in sorted(d.glob("*_emb.npz")):
            m = npz.stem.replace("_emb", "")
            z = np.load(npz, allow_pickle=True)
            parts = [z[k] for k in ("emb_src", "emb_tgt", "emb_tgt2") if k in z.files]
            emb = np.concatenate(parts, 0).astype(np.float32)
            note = notes.get((ds, m), {})
            k = int(note["n_cells_used"]) if note.get("subsampled") else None
            try:
                obs = build_obs(ds, n_expected=emb.shape[0], subsample_k=k)
            except ValueError:
                # pairwise methods subsample per modality; infer k from the emb size
                n_mods = 2 if ds != "trimodal" else 2
                obs = build_obs(ds, n_expected=emb.shape[0],
                                subsample_k=max(1, emb.shape[0] // n_mods))
            if emb.shape[0] != len(obs):
                print(f"[skip] {ds}/{m}: emb {emb.shape[0]} != obs {len(obs)}")
                continue
            if args.max_cells and len(emb) > args.max_cells:
                idx = _stratified(obs, args.max_cells)
                emb, obs = emb[idx], obs.iloc[idx].reset_index(drop=True)
            r = {"dataset": ds, "method": NAME.get(m, m), "n_cells": int(len(emb))}
            r.update(five(emb, obs))
            rows.append(r)
            print(f"[base] {ds}/{m} {len(emb)} cells")

    # Seurat v5 embeddings live in their own tree (emb key, cell_id, modalities)
    for ds in ("cite", "multiome", "trimodal"):
        d = SEURAT / ds / "embeddings"
        if not d.exists():
            continue
        for npz in sorted(d.glob("seurat_*_emb.npz")):
            z = np.load(npz, allow_pickle=True)
            emb = np.asarray(z["emb"], dtype=np.float32)
            name = "Seurat-" + npz.stem.split("_")[1].upper()
            obs = build_obs(ds, n_expected=emb.shape[0])
            if emb.shape[0] != len(obs):
                print(f"[skip] {ds}/{name}: {emb.shape[0]} != {len(obs)}")
                continue
            if args.max_cells and len(emb) > args.max_cells:
                idx = _stratified(obs, args.max_cells)
                emb, obs = emb[idx], obs.iloc[idx].reset_index(drop=True)
            r = {"dataset": ds, "method": name, "n_cells": int(len(emb))}
            r.update(five(emb, obs))
            rows.append(r)
            print(f"[seurat] {ds}/{name} {len(emb)} cells")

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out, index=False)
    print(f"[ok] {out}")

    order = ["silhouette_modality", "silhouette_modality_mixing", "ilisi_modality",
             "kbet_modality", "graph_conn_modality", "graph_conn_celltype", "pcr_modality"]
    lines = ["# Modality integration block\n",
             "> `silhouette_modality` ↓（原始分离度，越低越好）；`silhouette_modality_mixing` ↑；"
             "`ilisi_modality` ↑；`kbet_modality` ↑；`graph_conn_modality` / `graph_conn_celltype` ↑；"
             "`pcr_modality` ↓。cite 为 30k 分层子样本，与主矩阵同口径。\n"]
    for ds in df.dataset.unique():
        sub = df[df.dataset == ds].set_index("method")
        methods = sorted(sub.index, key=lambda m: (not m.startswith("scMOD"), m))
        lines.append(f"\n## {ds}\n")
        lines.append("| 指标 | " + " | ".join(methods) + " |")
        lines.append("|" + "---|" * (len(methods) + 1))
        for k in order:
            if k not in sub.columns:
                continue
            vals = sub[k]
            better = vals.min() if k in ("silhouette_modality", "pcr_modality") else vals.max()
            cells = []
            for m in methods:
                v = vals[m]
                if pd.isna(v):
                    cells.append("—")
                    continue
                s = f"{v:.3f}"
                cells.append(f"**{s}**" if abs(v - better) < 5e-4 else s)
            lines.append(f"| `{k}` | " + " | ".join(cells) + " |")
    md = out.with_suffix(".md")
    md.write_text("\n".join(lines))
    print(f"[ok] {md}")


if __name__ == "__main__":
    main()
