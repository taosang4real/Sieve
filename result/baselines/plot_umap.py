#!/usr/bin/env python
"""UMAP grid with every available method for one dataset.

Rows = colouring (modality / cell type / time / batch), columns = method.
Each method gets its own UMAP of its own joint embedding.  scMOD is drawn on all
modalities it used; SCOT/MOSCOT are subsampled (documented in run_notes.json);
Seurat integrates on a shared feature space.

python benchmark/plot_grid_with_baselines.py --dataset multiome --max-cells 30000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path("/root/autodl-tmp/proteinot/model/inter/scMOD_V1")
RES = ROOT / "evaluation/.results"
DATA = ROOT / "data_pre"

DS_MODS = {
    "trimodal": {"rna": "gse121708_rna_processed.h5ad", "atac": "gse121708_atac_processed.h5ad",
                 "met": "gse121708_met_processed.h5ad"},
    "multiome": {"rna": "gse275562_rna_processed.h5ad", "atac": "gse275562_atac_processed.h5ad"},
    "cite": {"rna": "gse305370_cite_rna_processed.h5ad", "adt": "gse305370_cite_adt_processed.h5ad"},
}
ROWS = [("modality", "modality"), ("cell_type", "cell type"),
        ("time_stage_merged", "time"), ("batch_raw", "batch")]
MODALITY_LABEL = {"rna": "RNA", "atac": "ATAC", "adt": "ADT", "met": "MET", "protein": "Protein"}
ORDER = ["scMOD", "GLUE", "scVI", "Seurat-CCA", "Seurat-RPCA", "scMRDR", "SCOT", "MOSCOT"]
DISPLAY = {"scvi": "scVI", "glue": "GLUE", "scot": "SCOT", "moscot": "MOSCOT", "scmrdr": "scMRDR"}


def harmonize(obs: pd.DataFrame) -> pd.DataFrame:
    if "time_stage_merged" not in obs.columns:
        for cand in ("time_stage_raw", "day", "Developmental_Stage"):
            if cand in obs.columns:
                v = obs[cand].astype(str)
                uniq = sorted(v.unique(), key=lambda x: (float(x) if x.replace(".", "").isdigit() else x))
                obs["time_stage_merged"] = v.map({u: str(i) for i, u in enumerate(uniq)}).astype(str)
                break
    return obs


def obs_for(ds: str, n_expected: int) -> pd.DataFrame:
    if ds == "gas":
        # GAS is a single file (rna + protein), not per-modality files
        from zhou_protocol import load_obs as _zhou_obs

        o = _zhou_obs("gas").reset_index(drop=True)
        o["time_stage_merged"] = o["tp"].astype(str)
        if "batch_raw" not in o:
            o["batch_raw"] = "b0"
        return o
    frames, total = [], 0
    for mod, f in DS_MODS[ds].items():
        a = ad.read_h5ad(DATA / f, backed="r")
        o = harmonize(a.obs.copy())
        o["modality"] = mod
        frames.append(o)
        total += len(o)
        if total >= n_expected:
            break
    return pd.concat(frames).reset_index(drop=True)


def umap2d_cached(emb, ds: str, label: str, cache: Path | None, k=15, seed=0):
    if cache is not None:
        f = cache / f"umap_{ds}_{label.replace(' ', '_').replace('/', '-')}_{len(emb)}_{seed}.npy"
        if f.exists():
            print(f"    [cache] {f.name}", flush=True)
            return np.load(f)
        xy = umap2d(emb, k=k, seed=seed)
        cache.mkdir(parents=True, exist_ok=True)
        np.save(f, xy)
        return xy
    return umap2d(emb, k=k, seed=seed)


def umap2d(emb, k=15, seed=0):
    """GPU (rapids_singlecell) when available — CPU scanpy UMAP on 30-240k cells is minutes/pass."""
    a = ad.AnnData(X=np.asarray(emb, dtype=np.float32))
    a.obsm["X_emb"] = a.X
    try:
        import rapids_singlecell as rsc

        rsc.get.anndata_to_GPU(a)
        rsc.pp.neighbors(a, use_rep="X_emb", n_neighbors=k)
        rsc.tl.umap(a, random_state=seed)
        rsc.get.anndata_to_CPU(a)
    except Exception as exc:  # noqa: BLE001
        print(f"    [warn] rapids failed ({str(exc)[:60]}); scanpy fallback", flush=True)
        sc.pp.neighbors(a, use_rep="X_emb", n_neighbors=k)
        sc.tl.umap(a, random_state=seed)
    return np.asarray(a.obsm["X_umap"], dtype=np.float32)


def sub_idx(obs, n_max, seed=0):
    if not n_max or len(obs) <= n_max:
        return np.arange(len(obs))
    key = obs["modality"].astype(str) + "|" + obs["time_stage_merged"].astype(str)
    rng = np.random.default_rng(seed)
    parts = []
    for _, ii in obs.groupby(key, observed=True).indices.items():
        q = max(1, int(round(n_max * len(ii) / len(obs))))
        parts.append(rng.choice(ii, size=min(q, len(ii)), replace=False))
    return np.sort(np.concatenate(parts))


def collect(ds: str, scmod_seed: int, scmod_latent: str = "phase1",
            scmod_run: str | None = None, base_dir: str | None = None,
            extras: list[str] | None = None) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    # reuse the metric-side obs reconstruction (handles deterministic subsampling)
    import json
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "benchmark"))
    from eval_embeddings_extended import build_obs

    notes = {}
    nf = RES / "baselines_20261021" / "run_notes.json"
    if nf.exists():
        for n in json.loads(nf.read_text()):
            notes[(n["dataset"], n["method"])] = n

    def _obs(ds_, n, method_key):
        if ds_ == "gas":       # gas is one file; eval_embeddings_extended has no gas key
            return obs_for("gas", n).iloc[:n].reset_index(drop=True)
        note = notes.get((ds_, method_key), {})
        k = int(note["n_cells_used"]) if note.get("subsampled") else None
        return build_obs(ds_, n_expected=n, subsample_k=k)

    out = {}
    run = Path(scmod_run) if scmod_run else RES / "benchmark_v3_3stage_20261020" / ds / f"seed{scmod_seed}"
    # This task benchmarks scMOD's **Phase 1** only (no phase2 / no alt stage),
    # so the scMOD column uses latent_phase1.h5ad by default.
    lat = "latent_phase1.h5ad" if scmod_latent == "phase1" else "latent_only.h5ad"
    if not (run / lat).exists():          # phase1-only runs only have latent_only
        lat = "latent_only.h5ad"
    a = sc.read_h5ad(run / lat)
    out["scMOD"] = (np.asarray(a.obsm["latent_shared"], dtype=np.float32), a.obs.reset_index(drop=True))

    bdir = Path(base_dir) if base_dir else RES / "baselines_20261021"
    for npz in sorted((bdir / ds).glob("*_emb.npz")):
        name = DISPLAY.get(npz.stem.replace("_emb", ""), npz.stem)
        z = np.load(npz, allow_pickle=True)
        parts = [z[k] for k in ("emb_src", "emb_tgt", "emb_tgt2") if k in z.files]
        emb = np.concatenate(parts, 0).astype(np.float32)
        try:
            out[name] = (emb, _obs(ds, emb.shape[0], name.lower()))
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {name}: {exc}")

    for npz in sorted((RES / "benchmark_seurat_v5_20261021" / ds / "embeddings").glob("seurat_*_emb.npz")):
        name = "Seurat-" + npz.stem.split("_")[1].upper()
        z = np.load(npz, allow_pickle=True)
        emb = np.asarray(z["emb"], dtype=np.float32)
        try:
            out[name] = (emb, _obs(ds, emb.shape[0], "seurat"))
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {name}: {exc} (using prefix obs)")
            out[name] = (emb, obs_for(ds, emb.shape[0])[: emb.shape[0]].reset_index(drop=True))

    # extra columns, e.g. the final (post-dynamics) scMOD embedding next to the
    # Phase-1 one:  --extra "scMOD full=<run_dir>:latent_only.h5ad"
    for spec in extras or []:
        label, _sep, rest = spec.partition("=")
        path, _sep2, lat = rest.partition(":")
        path = Path(path)
        if path.is_dir():
            f = path / (lat or "latent_only.h5ad")
            b = sc.read_h5ad(f)
            out[label] = (np.asarray(b.obsm["latent_shared"], dtype=np.float32),
                          b.obs.reset_index(drop=True))
        else:
            z = np.load(path, allow_pickle=True)
            parts = [z[k] for k in ("emb", "emb_src", "emb_tgt", "emb_tgt2") if k in z.files]
            emb = parts[0] if len(parts) == 1 else np.concatenate(parts, 0)
            out[label] = (np.asarray(emb, dtype=np.float32), _obs(ds, emb.shape[0], label.lower()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="multiome")
    ap.add_argument("--scmod-seed", type=int, default=0)
    ap.add_argument("--scmod-run", default=None,
                    help="override the scMOD run dir (default: benchmark_v3_3stage_20261020/<ds>); "
                         "use the tuned per-dataset configuration")
    ap.add_argument("--scmod-latent", default="phase1", choices=["phase1", "final"],
                    help="scMOD column embedding: phase1 (default, this task's scope) "
                         "or final (after phase2/alt)")
    ap.add_argument("--max-cells", type=int, default=30000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=None,
                    help="directory for cached UMAP coordinates (title/order tweaks become free)")
    ap.add_argument("--base-dir", default=None,
                    help="directory holding <ds>/<method>_emb.npz (default: baselines_20261021); "
                         "use it to swap in e.g. the unpaired scVI embeddings")
    ap.add_argument("--scmod-label", default="scMOD (Phase 1)",
                    help="display name for the scMOD column")
    ap.add_argument("--extra", action="append", default=None,
                    help="extra column: LABEL=RUN_DIR[:latent.h5ad]  (or LABEL=emb.npz)")
    ap.add_argument("--order", nargs="*", default=None,
                    help="column order (display names); missing entries are skipped")
    args = ap.parse_args()
    args.cache = Path(args.cache) if args.cache else None

    raw = collect(args.dataset, args.scmod_seed, args.scmod_latent, args.scmod_run,
                  args.base_dir, args.extra)
    if args.scmod_label != "scMOD (Phase 1)" and "scMOD" in raw:
        raw[args.scmod_label] = raw.pop("scMOD")
    order = args.order or ([args.scmod_label] + ORDER[1:] if args.scmod_label in raw else ORDER)
    models = [m for m in order if m in raw]
    if args.order is None:      # no explicit order -> keep whatever else was collected
        models += [m for m in raw if m not in models]
    print(f"[{args.dataset}] methods: {models}", flush=True)

    panels, obs_by = {}, {}
    for m in models:
        emb, obs = raw[m]
        idx = sub_idx(obs, args.max_cells)
        print(f"  UMAP {m}: {emb.shape[0]} -> {len(idx)} cells", flush=True)
        panels[m] = umap2d_cached(emb[idx], args.dataset, m, args.cache)
        obs_by[m] = obs.iloc[idx].reset_index(drop=True)

    # global palette per colouring, taken from the full obs (scMOD panel), so that
    # pairwise baseline panels (fewer modalities) do not shrink the legend
    obs0 = obs_by[next(iter(panels))]
    pal_by_key = {}
    for _key, _label in ROWS:
        if _key not in obs0.columns:
            continue
        _v0 = obs0[_key].astype(str).replace({"nan": "unknown", "None": "unknown"})
        _cats0 = list(pd.Categorical(_v0).categories)
        _base0 = plt.get_cmap("tab20" if len(_cats0) > 10 else "tab10").colors
        pal_by_key[_key] = {k: _base0[i % len(_base0)] for i, k in enumerate(_cats0)}

    nrow, ncol = len(ROWS), len(models)
    fig = plt.figure(figsize=(3.0 * ncol + 1.6, 2.9 * nrow))
    gs = fig.add_gridspec(nrow, ncol + 1, width_ratios=[1] * ncol + [0.45], wspace=0.04, hspace=0.04)

    for r, (key, label) in enumerate(ROWS):
        for c, m in enumerate(models):
            ax = fig.add_subplot(gs[r, c])
            xy, obs = panels[m], obs_by[m]
            vals = obs[key].astype(str).replace({"nan": "unknown", "None": "unknown"}).values
            cats = list(pd.Categorical(pd.Series(vals)).categories)
            pal = pal_by_key.get(key) or {
                k: plt.get_cmap("tab10").colors[i % 10] for i, k in enumerate(cats)}
            for cat in sorted(pal, key=lambda k: -(vals == k).sum()):
                sel = vals == cat
                ax.scatter(xy[sel, 0], xy[sel, 1], s=1.3, c=[pal[cat]], alpha=0.75,
                           linewidths=0, rasterized=True)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"{m}\n(n={len(xy)})", fontsize=9.5, pad=4)
            if c == 0:
                ax.set_ylabel(label, fontsize=10)
        axl = fig.add_subplot(gs[r, ncol]); axl.set_axis_off()
        handles = [plt.Line2D([], [], marker="o", ls="", ms=4.5, color=v) for v in pal.values()]
        labels = [MODALITY_LABEL.get(k, k) if key == "modality" else k for k in pal.keys()]
        axl.legend(handles, labels, fontsize=6.2, frameon=False, loc="center left",
                   ncol=1 if len(pal) <= 12 else 2, title=label, title_fontsize=7,
                   handletextpad=0.3, labelspacing=0.3)

    phase1_only = not any(lbl in models for lbl in ("scMOD full",))
    scope = ("Phase-1 embeddings" if phase1_only
             else "Phase-1 vs final scMOD embedding")
    fig.suptitle(f"{args.dataset} — {len(models)} methods, {scope}   "
                 f"(rows: colouring, columns: method; each column is its own UMAP, so "
                 f"positions are not comparable across columns)", fontsize=10.5)
    out = Path(args.out) if args.out else RES / "BENCHMARK_3DATASETS_20261022/figures" / f"{args.dataset}_umap_grid_all.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
