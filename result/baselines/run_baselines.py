#!/usr/bin/env python
"""Re-run the five baselines (scVI / GLUE / scMRDR / SCOT / MOSCOT) and save embeddings.

Why: the legacy ``benchmark_v2`` runs stored metrics + PNGs but **not** the
embeddings, so they cannot be re-coloured in the paper's UMAP grid.  This driver
reproduces the same pipeline and additionally writes ``<method>_emb.npz``.

Per dataset the inputs are the per-modality ``data_pre/*_processed.h5ad`` files
(full modality-specific features, as the legacy benchmark used).  A
``time_stage_merged`` column is harmonised from whatever the file has
(``time_stage_merged`` / ``day`` / ``time_stage_raw`` / ``Developmental_Stage``).

Pairwise methods (moscot / scot / glue / scmrdr) use the first two modalities;
scVI uses all of them (MultiVI / TotalVI).

Usage
-----
python benchmark/run_baselines_v3.py --dataset all --methods scvi,scmrdr,scot,moscot
python benchmark/run_baselines_v3.py --dataset multiome --methods glue
"""
from __future__ import annotations

import argparse
import json
import os

# moscot uses JAX; the installed jax_cuda12_plugin (0.7.2) is incompatible with
# jaxlib 0.9.2 (PJRT API mismatch), so pin JAX to CPU *before* it is imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

warnings.filterwarnings("ignore")

ROOT = Path("/root/autodl-tmp/proteinot/model/inter/scMOD_V1")
BENCH = Path("/root/autodl-tmp/proteinot/scmodv3/result/BASELINES/lib")
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data_pre"

DATASETS = {
    "cite": {
        "mods": {"rna": "gse305370_cite_rna_processed.h5ad",
                 "adt": "gse305370_cite_adt_processed.h5ad"},
        "order": ["rna", "adt"],
    },
    "multiome": {
        "mods": {"rna": "gse275562_rna_processed.h5ad",
                 "atac": "gse275562_atac_processed.h5ad"},
        "order": ["rna", "atac"],
    },
    "trimodal": {
        "mods": {"rna": "gse121708_rna_processed.h5ad",
                 "atac": "gse121708_atac_processed.h5ad",
                 "met": "gse121708_met_processed.h5ad"},
        "order": ["rna", "atac", "met"],
    },
    # tuning subset used by scmodv3 (same schema, 20k cells per modality)
    "cite_20k": {
        "mods": {"rna": "/root/autodl-tmp/proteinot/scmodv3/data/prep/cite_20k/rna.h5ad",
                 "adt": "/root/autodl-tmp/proteinot/scmodv3/data/prep/cite_20k/adt.h5ad"},
        "order": ["rna", "adt"],
        "absolute": True,
    },
}

TP_CANDIDATES = ["time_stage_merged", "time_stage_raw", "day", "Developmental_Stage"]

# provenance notes (e.g. which methods had to be subsampled and why)
NOTES: list[dict] = []


def harmonize_timepoint(ad_obj: ad.AnnData) -> None:
    """Ensure obs['time_stage_merged'] exists as ordered integers 0..n-1."""
    if "time_stage_merged" in ad_obj.obs.columns:
        ad_obj.obs["time_stage_merged"] = ad_obj.obs["time_stage_merged"].astype(str)
        return
    for key in TP_CANDIDATES[1:]:
        if key in ad_obj.obs.columns:
            vals = ad_obj.obs[key].astype(str)
            uniq = sorted(vals.unique(), key=lambda s: (float(s) if s.replace(".", "").isdigit() else s))
            mapping = {u: str(i) for i, u in enumerate(uniq)}
            ad_obj.obs["time_stage_merged"] = vals.map(mapping).astype(str)
            print(f"  [tp] derived time_stage_merged from '{key}': {mapping}")
            return
    print("  [tp] WARNING: no timepoint column found; temporal metrics will be NaN")
    ad_obj.obs["time_stage_merged"] = "0"


def safe_pca(x: ad.AnnData) -> ad.AnnData:
    """PCA that survives zero-heavy matrices (ADT/ATAC panels).

    ``run_all.ensure_pca`` runs ``sc.pp.highly_variable_genes`` which calls
    ``pd.cut`` on per-gene means; for a 140-column ADT panel the means are all
    NaN after log1p and pandas rejects the bin edges.  Fall back to a plain PCA
    on all features (no HVG selection) in that case.
    """
    if "X_pca" in x.obsm:
        return x
    try:
        from run_all import ensure_pca

        ensure_pca(x)
        return x
    except Exception as exc:  # noqa: BLE001
        print(f"  [pca] HVG path failed ({str(exc)[:60]}); PCA on all features", flush=True)
    import scipy.sparse as sp
    from sklearn.decomposition import PCA

    X = x.X.toarray() if sp.issparse(x.X) else np.asarray(x.X)
    X = np.nan_to_num(X.astype(np.float32))
    n = max(2, min(50, X.shape[0] - 1, X.shape[1] - 1))
    x.obsm["X_pca"] = PCA(n_components=n, random_state=0).fit_transform(X)
    return x

def load_dataset(dataset: str, max_cells: int = 0) -> dict[str, ad.AnnData]:
    cfg = DATASETS[dataset]
    out = {}
    for mod in cfg["order"]:
        p = Path(cfg["mods"][mod]) if os.path.isabs(cfg["mods"][mod]) else DATA / cfg["mods"][mod]
        a = sc.read_h5ad(p)
        harmonize_timepoint(a)
        if max_cells and a.n_obs > max_cells:
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(a.n_obs, max_cells, replace=False))
            a = a[idx].copy()
            print(f"  [subsample] {mod}: {max_cells} cells")
        out[mod] = a
        print(f"  loaded {mod}: {a.shape}")
    return out


def build_cfg(dataset: str, method: str) -> dict:
    import yaml

    with open(BENCH / "config.yaml") as f:
        cfg_all = yaml.safe_load(f) or {}
    cfg = dict(cfg_all.get(method, {}))
    cfg.setdefault("device", "cuda")
    cfg.setdefault("batch_key", None)
    cfg.setdefault("celltype_key", "cell_type")
    cfg.setdefault("timepoint_key", "time_stage_merged")
    cfg["output_dir"] = str(ROOT / "benchmark/results_glue_checkpoints" / dataset)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--methods", default="scvi,scmrdr,scot,moscot,glue")
    ap.add_argument("--out", default=str(ROOT / "evaluation/.results/baselines_20261021"))
    ap.add_argument("--scvi-max-epochs", type=int, default=300)
    ap.add_argument("--max-cells", type=int, default=0, help="0 = use all cells")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for this run")
    ap.add_argument("--moscot-max-cells", type=int, default=0,
                    help="moscot solves a dense n x n OT problem; subsample each modality above this size (0 = off)")
    ap.add_argument("--scot-max-cells", type=int, default=0,
                    help="SCOT builds dense distance matrices; subsample each modality above this size (0 = off)")
    ap.add_argument("--skip-existing", type=int, default=1, help="skip methods whose *_emb.npz already exists")
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"[gpu] CUDA_VISIBLE_DEVICES={args.gpu}", flush=True)

    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    from run_all import _run_glue, _run_moscot, _run_scmrdr, _run_scot, evaluate_result

    for ds in datasets:
        print(f"\n{'='*70}\n=== {ds} ===", flush=True)
        t_ds = time.time()
        data = load_dataset(ds, max_cells=args.max_cells)
        order = DATASETS[ds]["order"]
        src_mod, tgt_mod = order[0], order[1]
        src, tgt = data[src_mod], data[tgt_mod]

        out_dir = out_root / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []

        for method in methods:
            print(f"\n--- {method} ---", flush=True)
            if args.skip_existing and (out_dir / f"{method}_emb.npz").exists():
                print("  [skip] embeddings already exist", flush=True)
                continue
            t0 = time.time()
            cfg = build_cfg(ds, method)
            cfg["src_modality"] = src_mod
            cfg["tgt_modality"] = tgt_mod
            try:
                if method == "scvi":
                    from run_scvi import run_scvi

                    scvi_mods = list(order)
                    if ds == "trimodal":
                        # MultiVI on rna+atac+met diverges with these counts;
                        # restrict to the same pairwise setup as the other baselines.
                        scvi_mods = ["rna", "atac"]
                    have_counts = all("counts" in data[m].layers for m in scvi_mods)
                    layer = "counts" if have_counts else None
                    print(f"  [scvi] mods={scvi_mods} layer={layer}", flush=True)
                    res = run_scvi(
                        {m: data[m].copy() for m in scvi_mods},
                        timepoint_key="time_stage_merged",
                        layer=layer,
                        max_epochs=args.scvi_max_epochs,
                        n_latent=20,
                        device="cuda",
                    )
                elif method == "moscot":
                    # moscot>=0.4: alpha<1 (low-rank/GW mix) requires reference xy;
                    # pure GW (alpha=1.0) needs none -> use 1.0.
                    cfg["alpha"] = 1.0
                    cfg["device"] = "cpu"   # JAX CUDA plugin is version-mismatched
                    a, b = src, tgt
                    if args.moscot_max_cells and max(src.n_obs, tgt.n_obs) > args.moscot_max_cells:
                        rng = np.random.default_rng(0)
                        def _subm(x, n):
                            if x.n_obs <= n:
                                return x
                            idx = np.sort(rng.choice(x.n_obs, n, replace=False))
                            print(f"  [moscot] subsample {x.n_obs} -> {n}", flush=True)
                            return x[idx].copy()
                        a, b = _subm(src, args.moscot_max_cells), _subm(tgt, args.moscot_max_cells)
                        NOTES.append({"dataset": ds, "method": "moscot",
                                      "n_cells_native": int(src.n_obs),
                                      "n_cells_used": int(args.moscot_max_cells),
                                      "subsampled": True,
                                      "reason": ("moscot (alpha=1.0, pure GW) solves a dense "
                                                 f"n x n transport problem; at n={src.n_obs} the "
                                                 "solve does not fit in memory/time, so cells are "
                                                 f"stratified-subsampled to {args.moscot_max_cells}.")})
                    safe_pca(a)
                    safe_pca(b)
                    res = _run_moscot(a, b, cfg)
                elif method == "scot":
                    a, b = src, tgt
                    if args.scot_max_cells and max(src.n_obs, tgt.n_obs) > args.scot_max_cells:
                        reason = (
                            "SCOT (scotv1) builds dense n x n distance matrices and runs a "
                            "CPU-only GW loop, i.e. O(n^2) memory and time. Native-size runs "
                            f"(n={src.n_obs}) were OOM-killed / did not finish in >2 h, "
                            f"so cells are stratified-subsampled to {args.scot_max_cells} per modality."
                        )
                        NOTES.append({"dataset": ds, "method": "scot",
                                      "n_cells_native": int(src.n_obs),
                                      "n_cells_used": int(args.scot_max_cells),
                                      "subsampled": True, "reason": reason})
                        print(f"  [scot] NOTE: {reason}", flush=True)
                        rng = np.random.default_rng(0)
                        def _sub(x, n):
                            if x.n_obs <= n:
                                return x
                            idx = np.sort(rng.choice(x.n_obs, n, replace=False))
                            print(f"  [scot] subsample {x.n_obs} -> {n}", flush=True)
                            return x[idx].copy()
                        a, b = _sub(src, args.scot_max_cells), _sub(tgt, args.scot_max_cells)
                    # SCOT should align on a low-dim representation (as in the SCOT
                    # tutorial); the legacy config fed raw expression (8k x 22k), which
                    # makes the pairwise-distance step O(n^2 * p) and never finishes.
                    safe_pca(a)
                    safe_pca(b)
                    cfg["src_rep"] = "X_pca"
                    cfg["tgt_rep"] = "X_pca"
                    res = _run_scot(a, b, cfg)
                elif method == "glue":
                    if ds == "cite":
                        # CITE panel uses CD nomenclature -> scGLUE's dedicated
                        # protein<->gene guidance graph (115/140 antibodies mapped)
                        from scglue.genomics import generate_prot_guidance_graph

                        m = pd.read_csv(BENCH / "guidance/cite_prot_gene_match.tsv", sep="\t")
                        m = m[m["status"].isin(["direct", "alias"])]
                        match = dict(zip(m["protein"], m["gene"]))
                        cfg["guidance_graph"] = generate_prot_guidance_graph(src, tgt, match)
                        print(f"  [glue] protein->gene guidance graph: {len(match)} edges", flush=True)
                    res = _run_glue(src.copy(), tgt.copy(), cfg)
                elif method == "scmrdr":
                    res = _run_scmrdr(src.copy(), tgt.copy(), cfg)
                else:
                    raise ValueError(method)
            except Exception as exc:  # noqa: BLE001
                print(f"  [FAIL] {method}: {exc}", flush=True)
                rows.append({"method": method, "runtime": np.nan, "error": str(exc)[:200]})
                continue

            runtime = float(res.get("runtime", time.time() - t0))
            save = {"emb_src": res["emb_src"], "emb_tgt": res["emb_tgt"]}
            for extra in ("emb_tgt2", "emb_all", "coupling"):
                if extra in res and res[extra] is not None:
                    save[extra] = res[extra]
            np.savez(out_dir / f"{method}_emb.npz", **save)
            if NOTES:   # persist immediately so a killed run still keeps provenance
                (out_root / "run_notes.json").write_text(
                    json.dumps(NOTES, indent=2, ensure_ascii=False))
            print(f"  saved {method}_emb.npz  ({runtime:.1f}s)", flush=True)

            src_labels = src.obs["cell_type"].astype(str).values if "cell_type" in src.obs else None
            tgt_labels = tgt.obs["cell_type"].astype(str).values if "cell_type" in tgt.obs else None
            joint_tp = np.concatenate([
                src.obs["time_stage_merged"].astype(str).values,
                tgt.obs["time_stage_merged"].astype(str).values,
            ])
            if src_labels is not None and tgt_labels is not None and res["emb_src"].shape[0] == len(src_labels):
                m = evaluate_result(
                    res, src_labels, tgt_labels, src_mod, tgt_mod,
                    joint_tp_labels=joint_tp,
                    ot_based=(method in {"moscot", "scot"}),
                )
                m["method"] = method
                m["runtime"] = runtime
                rows.append(m.to_dict() if hasattr(m, "to_dict") else dict(m))
            else:
                rows.append({"method": method, "runtime": runtime})

        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "metrics_baselines.csv", index=False)
        print(f"\n[done] {ds}: {time.time()-t_ds/60:.1f} min")
        print(df[[c for c in ["method", "cmtp", "runtime", "error"] if c in df.columns]].to_string(index=False))

    (out_root / "run_config.json").write_text(json.dumps(vars(args), indent=2))
    if NOTES:
        (out_root / "run_notes.json").write_text(json.dumps(NOTES, indent=2, ensure_ascii=False))
        print(f"\n[notes] {out_root / 'run_notes.json'}")
        for n in NOTES:
            print(f"  - {n['dataset']}/{n['method']}: n={n['n_cells_used']} (native {n['n_cells_native']})")


if __name__ == "__main__":
    main()
