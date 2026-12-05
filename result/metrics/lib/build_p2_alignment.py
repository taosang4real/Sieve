#!/usr/bin/env python
"""Fill the remaining cells of the p2 multi-omics alignment table.

The p2 alignment benchmark (`p2/3_omicpair_benchmark`) uses a fixed 22-metric
matrix in four blocks::

    A bio-conservation (6)   celltype_ASW_scaled, celltype_LISI, celltype_knn_purity,
                             kmeans_NMI, kmeans_ARI, rare_f1
    B modality integration (7)  silhouette_modality, silhouette_modality_mixing,
                             ilisi_modality, kbet_modality, graph_conn_modality,
                             graph_conn_celltype, pcr_modality
    C temporal / cross-modal (7)  cmtp, cmtp_src2tgt, cmtp_tgt2src,
                             temporal_knn_purity, temporal_dist_corr,
                             temporal_clf_acc, kbet_temporal
    D batch (2)              batch_LISI, batch_PCR

Missing cells that this script computes
---------------------------------------
1. **scMOD(full)** on cite / multiome / trimodal / gas.  The final embedding of the
   full run (`DYN_FULL_FINAL_20261024/<ds>_full/<ds>/seed0/latent_only.h5ad`) has
   never been scored with the 22-metric matrix; only the P2-task table exists, and
   that one omits the whole B block and (for gas) was computed on the RNA-only
   subset (2 113 of 2 958 cells).
2. **trimodal 3-modality baselines** (scVI, scMRDR).  The p2 table scored them on
   the pairwise 1 352-cell files; the 3-modality 2 028-cell versions were produced
   later and are the only way to compare against scMOD on the same cells.

Cell-count policy (matches what the existing table already does)
---------------------------------------------------------------
A / C / D  are computed on the full native cell set, subsampled only when the
dataset is huge (cite -> 30 k stratified).  B is computed on 30 k for multiome,
because that is what every baseline's B block in `modality_integration.csv` already
uses — keeping one block uniform matters more than matching the other blocks, and
the choice is stated in the table footnote.

Usage
-----
python benchmark/build_p2_alignment.py --self-test        # verify alignment on cite
python benchmark/build_p2_alignment.py --fill             # write fill_metrics.csv
python benchmark/build_p2_alignment.py --render           # three-line tables
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# The shell exports OMP/MKL_NUM_THREADS=48, which makes OpenBLAS spawn more threads
# than it was built for (warning spam, 1600 % CPU thrash, and one hard crash with
# "corrupted size vs. prev_size"). Cap the BLAS pool before numpy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = os.environ.get(_v, "8") if _v != "OPENBLAS_NUM_THREADS" else "8"

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SCMOD_UPSTREAM", Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

import metrics_extended as me  # noqa: E402
from eval_embeddings_extended import _stratified, build_obs  # noqa: E402
from metrics import _kbet_acceptance  # noqa: E402
from modality_integration_metrics import five  # noqa: E402

RES = ROOT / "evaluation/.results"
FULL = RES / "DYN_FULL_FINAL_20261024"
BASE = RES / "baselines_20261021"
OUT = RES / "p2_alignment_final"
TAB = OUT / "tables"

BLOCKS = [
    ("A  Bio-conservation", [
        ("celltype_ASW_scaled", +1, "cell-type silhouette, (ASW+1)/2"),
        ("celltype_LISI", -1, "kNN inverse-Simpson on cell type (low = pure)"),
        ("celltype_knn_purity", +1, "fraction of 15-NN sharing the cell type"),
        ("kmeans_NMI", +1, "KMeans(k) vs cell type, NMI"),
        ("kmeans_ARI", +1, "KMeans(k) vs cell type, ARI"),
        ("rare_f1", +1, "best F1 over labels < 5 %"),
    ]),
    ("B  Modality integration", [
        ("silhouette_modality", -1, "modality ASW, 0 = perfectly mixed"),
        ("silhouette_modality_mixing", +1, "1-(ASW+1)/2"),
        ("ilisi_modality", +1, "kNN iLISI on modality"),
        ("kbet_modality", +1, "kBET acceptance on modality"),
        ("graph_conn_modality", +1, "largest CC fraction, per modality"),
        ("graph_conn_celltype", +1, "largest CC fraction, per cell type"),
        ("pcr_modality", -1, "Sigma var_expl * R2(modality ~ PC)"),
    ]),
    ("C  Temporal / cross-modal", [
        ("cmtp", +1, "cross-modal temporal purity (k-NN from the other modality only)"),
        ("cmtp_src2tgt", +1, "cmtp, RNA -> other modality"),
        ("cmtp_tgt2src", +1, "cmtp, other modality -> RNA"),
        ("temporal_knn_purity", +1, "fraction of 15-NN sharing the timepoint"),
        ("temporal_dist_corr", +1, "Spearman(embedding distance, |dt|)"),
        ("temporal_clf_acc", +1, "kNN timepoint classification accuracy"),
        ("kbet_temporal", +1, "kBET on modality, within each timepoint"),
    ]),
    ("D  Batch", [
        ("batch_LISI", +1, "kNN iLISI on batch"),
        ("batch_PCR", -1, "Sigma var_expl * R2(batch ~ PC)"),
    ]),
]
METRICS = [(m, d) for _, rows in BLOCKS for m, _, d in rows]
assert len(METRICS) == 22

# dataset -> (n_cells for A/C/D, n_cells for B)
CELLS = {"cite": (30000, 30000), "multiome": (0, 30000),
         "trimodal": (0, 0), "gas": (0, 0)}
B_KEYS = [m for m, _, _ in BLOCKS[1][1]]

# 3-modality trimodal baselines (2 028 cells) that must replace the pairwise ones
TRI3 = {"scVI": "scvi_unpaired_20261024/trimodal/scvi_unpaired_emb.npz",
        "scMRDR": "baselines_20261021/trimodal_3way/scmrdr_emb.npz"}


def load_full(ds: str) -> tuple[np.ndarray, pd.DataFrame]:
    """scMOD(full): the final `latent_shared` of the full run, with the p2 obs table."""
    f = FULL / f"{ds}_full" / ds / "seed0" / "latent_only.h5ad"
    a = ad.read_h5ad(f)
    emb = np.asarray(a.obsm["latent_shared"], dtype=np.float32)
    obs = load_full_obs(ds, len(emb))
    if len(obs) != len(emb):
        raise SystemExit(f"{ds}: obs {len(obs)} != emb {len(emb)}")
    return emb, obs


def load_npz3(ds: str, path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    z = np.load(path, allow_pickle=True)
    parts = [z[k] for k in ("emb_src", "emb_tgt", "emb_tgt2") if k in z.files]
    emb = np.concatenate(parts, 0).astype(np.float32)
    obs = build_obs(ds, n_expected=len(emb))
    if len(obs) != len(emb):
        raise SystemExit(f"{path.name}: obs {len(obs)} != emb {len(emb)}")
    return emb, obs


def acd(emb, obs) -> dict:
    out = {}
    out.update(me.embedding_metrics(emb, obs, k=15, celltype_scope="auto"))
    out.update(me.temporal_metrics(emb, obs, k=15))
    cm = [k for k in out if k.startswith("cmtp_") and not k.endswith(("src2tgt", "tgt2src"))]
    if cm:
        out["cmtp"] = out[cm[0]]
        out["cmtp_src2tgt"] = out.get(cm[0] + "_src2tgt", out.get("cmtp_src2tgt"))
        out["cmtp_tgt2src"] = out.get(cm[0] + "_tgt2src", out.get("cmtp_tgt2src"))
    return out


def score(ds: str, emb, obs, n_acd: int, n_b: int) -> dict:
    """One row of the 22 metrics, with the per-block cell-count policy."""
    row = {}
    e, o = emb, obs
    if n_acd and len(e) > n_acd:
        idx = _stratified(o, n_acd)
        e, o = e[idx], o.iloc[idx].reset_index(drop=True)
    row["n_cells_acd"] = int(len(e))
    row.update(acd(e, o))

    if n_b and len(obs) > n_b and n_b != len(e):
        idx = _stratified(obs, n_b)
        eb, ob = emb[idx], obs.iloc[idx].reset_index(drop=True)
        row["n_cells_b"] = int(len(eb))
    else:
        eb, ob = e, o
        row["n_cells_b"] = int(len(eb))
    row.update(five(eb, ob))
    return row


def _local_obs(ds: str, n: int):
    """Build obs from <data>/<ds>/*.h5ad when the prepared files are present."""
    import os

    import anndata as ad

    base = os.path.join(os.environ.get("SCMOD_DATA", "data"), ds)
    mods = [("RNA", "rna.h5ad"), ("ADT", "adt.h5ad"), ("ATAC", "atac.h5ad"), ("MET", "met.h5ad")]
    files = [(m, os.path.join(base, f)) for m, f in mods if os.path.exists(os.path.join(base, f))]
    if not files:
        return None
    need = {me.CT_KEY, me.TIME_KEY, me.BATCH_KEY}
    ref = None
    for _, path in files:
        o = ad.read_h5ad(path, backed="r").obs
        if need.issubset(set(o.columns)):
            ref = o.reset_index(drop=True).copy()
            break
    if ref is None:
        return None
    parts = []
    for mod, path in files:
        o = ref.copy()
        o[me.MOD_KEY] = mod
        parts.append(o)
    import pandas as pd
    obs = pd.concat(parts, ignore_index=True)
    return obs if len(obs) == n else None


def load_full_obs(ds: str, n: int) -> pd.DataFrame:
    """obs aligned with an embedding of length `n`."""
    if ds == "gas":
        # gas is the proteomics application set and is not part of
        # eval_embeddings_extended.DATASETS -> reuse the Zhou protocol's obs builder,
        # which maps rna/protein cell types onto one `cell_type` column.
        from zhou_protocol import load_obs as _zhou_obs

        obs = _zhou_obs("gas").reset_index(drop=True)
        obs[me.TIME_KEY] = obs["tp"].astype(str)
        obs[me.MOD_KEY] = obs["modality"].astype(str)
        obs[me.CT_KEY] = obs["cell_type"].astype(str)
        if me.BATCH_KEY not in obs:
            obs[me.BATCH_KEY] = "b0"
    else:
        obs = _local_obs(ds, n)
        if obs is None:
            obs = build_obs(ds, n_expected=n)
    if len(obs) != n:
        raise SystemExit(f"{ds}: obs {len(obs)} != {n} cells")
    return obs


def _five_row(ds: str, emb, obs, n_b: int) -> dict:
    if n_b and len(obs) > n_b:
        idx = _stratified(obs, n_b)
        eb, ob = emb[idx], obs.iloc[idx].reset_index(drop=True)
    else:
        eb, ob = emb, obs
    r = {"dataset": ds, "n_cells_b": int(len(eb))}
    r.update(five(eb, ob))
    return r


def fill() -> pd.DataFrame:
    """Only the cells that are genuinely missing (see module docstring)."""
    TAB.mkdir(parents=True, exist_ok=True)
    rows = []
    # 1. scMOD(full): block B on all four datasets.  A/C/D already exist for
    #    cite/multiome/trimodal in the P2-task table, except gas, whose P2 row was
    #    computed on the RNA-only subset (2 113 of 2 958) and is therefore redone.
    for ds in ("cite", "multiome", "trimodal", "gas"):
        emb, obs = load_full(ds)
        r = _five_row(ds, emb, obs, CELLS[ds][1])
        r.update({"method": "scMOD(full)", "source": "latent_only.h5ad"})
        if ds == "gas":
            r["n_cells_acd"] = int(len(emb))
            r.update(acd(emb, obs))
        rows.append(r)
        print(f"[scMOD(full)] {ds}: B on {r['n_cells_b']} cells"
              + (f", A/C/D on {r['n_cells_acd']}" if ds == "gas" else ""), flush=True)
    # 2. trimodal 3-modality baselines: the whole 22 at 2 028 cells
    for m, rel in TRI3.items():
        emb, obs = load_npz3("trimodal", RES / rel)
        r = {"dataset": "trimodal", "method": m, "source": rel,
             "n_cells_b": int(len(emb)), "n_cells_acd": int(len(emb))}
        r.update(acd(emb, obs))
        r.update(five(emb, obs))
        rows.append(r)
        print(f"[3-mod] trimodal {m}: 22 metrics on {len(emb)} cells", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "fill_metrics.csv", index=False)
    print(f"[ok] {TAB / 'fill_metrics.csv'}  ({len(df)} rows)")
    return df


def self_test() -> None:
    """Re-score cite scMOD(full) and compare with the published P2-task row."""
    emb, obs = load_full("cite")
    r = score("cite", emb, obs, *CELLS["cite"])
    ref = pd.read_csv(RES / "p2_task_20261022/tables/scmod_cite_p2.csv").iloc[0]
    print(f"{'metric':24s} {'recomputed':>12s} {'published':>12s}  delta")
    for k in ("celltype_knn_purity", "kmeans_NMI", "kmeans_ARI", "graph_connectivity",
              "rare_f1", "temporal_knn_purity", "temporal_clf_acc", "kbet_temporal"):
        a, b = r.get(k), ref.get(k)
        if a is None or b is None or not np.isfinite(a):
            print(f"{k:24s} {str(a):>12s} {str(b):>12s}  n/a")
            continue
        print(f"{k:24s} {a:12.4f} {float(b):12.4f}  {a - float(b):+.4f}")


# ---------------------------------------------------------------------------
# assembly + render
# ---------------------------------------------------------------------------
MAIN_DS = ["cite", "multiome", "trimodal", "gas"]
PAIRWISE = {"trimodal": ["GLUE", "MOSCOT", "SCOT"]}   # 1 352 cells, 2 modalities


def _rename_cmtp(d: dict) -> dict:
    """cmtp_adt / cmtp_atac / cmtp_protein -> cmtp, and the directional variants."""
    out = {}
    for k, v in d.items():
        if k.startswith("cmtp_") and not k.endswith(("src2tgt", "tgt2src")):
            out["cmtp"] = v
        elif k.startswith("cmtp_") and k.endswith("_src2tgt"):
            out["cmtp_src2tgt"] = v
        elif k.startswith("cmtp_") and k.endswith("_tgt2src"):
            out["cmtp_tgt2src"] = v
        else:
            out[k] = v
    return out


def tidy() -> pd.DataFrame:
    """dataset x method x metric, sources merged, provenance kept."""
    keys = [k for k, _ in METRICS]
    m = pd.read_csv(RES / "PHASE1_3DATASETS_20261022/tables/MASTER_table.csv",
                    dtype={"value": str})
    m = m[m.metric.isin(keys)].copy()
    m["value"] = pd.to_numeric(m["value"], errors="coerce")

    recs = []
    for ds in MAIN_DS:
        drop = set(PAIRWISE.get(ds, []))
        # P1 + the baselines that stay in the main table
        for _, r in m[(m.dataset == ds) & (~m.method.isin(drop))].iterrows():
            if r.method in ("scVI", "scMOD(Phase1)"):
                continue        # scVI: paired -> unpaired;  P1: pre-tuning -> p1_tuned
            recs.append({"dataset": ds, "method": r.method, "metric": r.metric,
                         "value": float(r.value), "src": "MASTER_table"})
        g = TAB / "gas_seurat_22.csv"
        if ds == "gas" and g.exists():
            gg = pd.read_csv(g)
            for _, r in gg.iterrows():
                for k in keys:
                    if k in gg.columns and pd.notna(r[k]):
                        recs.append({"dataset": ds, "method": r.method, "metric": k,
                                     "value": float(r[k]), "src": "gas_seurat"})
        p1 = TAB / "p1_tuned_22.csv"
        if p1.exists():
            for _, r in pd.read_csv(p1)[lambda x: x.dataset == ds].iterrows():
                recs.append({"dataset": ds, "method": "scMOD(Phase1)", "metric": r.metric,
                             "value": float(r.value), "src": "p1_tuned"})
        u = TAB / "scvi_unpaired_22.csv"
        if u.exists():
            for _, r in pd.read_csv(u)[lambda x: x.dataset == ds].iterrows():
                recs.append({"dataset": ds, "method": "scVI", "metric": r.metric,
                             "value": float(r.value), "src": "unpaired"})
        # scMOD(full): A/C/D from the P2-task table, B (and gas) from fill_metrics
        f = pd.read_csv(TAB / "fill_metrics.csv")
        fr = f[(f.dataset == ds) & (f.method == "scMOD(full)")]
        if len(fr):
            fr = fr.iloc[0]
            base = {}
            p2p = RES / f"p2_task_20261022/tables/scmod_{ds}_p2.csv"
            if p2p.exists() and ds != "gas":
                base = _rename_cmtp(pd.read_csv(p2p).iloc[0].to_dict())
            for k in keys:
                v = None
                if k in ("silhouette_modality", "silhouette_modality_mixing",
                         "ilisi_modality", "kbet_modality", "graph_conn_modality",
                         "graph_conn_celltype", "pcr_modality"):
                    v = fr.get(k)                      # block B always from this run
                elif ds == "gas":
                    v = fr.get(k)                      # P2 gas row was RNA-only
                else:
                    v = base.get(k, (fr.get(k) if k in fr.index else None))
                if v is not None and pd.notna(v):
                    recs.append({"dataset": ds, "method": "scMOD(full)", "metric": k,
                                 "value": float(v), "src": "fill"})
        # trimodal 3-modality baselines replace the pairwise ones
        for meth in TRI3:
            g = f[(f.dataset == ds) & (f.method == meth)]
            if not len(g):
                continue
            g = g.iloc[0]
            for k in keys:
                if k in g.index and pd.notna(g[k]):
                    recs.append({"dataset": ds, "method": meth, "metric": k,
                                 "value": float(g[k]), "src": "fill(3-mod)"})
    out = pd.DataFrame(recs)
    out = out.drop_duplicates(subset=["dataset", "method", "metric"], keep="last")
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "p2_alignment_22.csv", index=False)
    print(f"[ok] {TAB / 'p2_alignment_22.csv'}  ({len(out)} rows, "
          f"{out.method.nunique()} methods)")
    return out


def render() -> None:
    import subprocess

    order = ["scMOD(Phase1)", "scMOD(full)", "scVI", "GLUE", "scMRDR", "MOSCOT",
             "Seurat-CCA", "Seurat-RPCA"]
    note = ("n_cells — cite 30 000 (stratified; MOSCOT 20 000 = its native size)   ·   "
            "multiome 45 208 for A/C/D, 30 000 for B   ·   trimodal 2 028 (3 modalities)   ·   "
            "gas 2 958\n"
            "Block B of multiome is a 30 k stratified subsample because every baseline already "
            "used it; A/C/D are on all 45 208 cells.\n"
            "scMOD-full = final embedding of the full run (phase 1 + dyn + alternating geo/dyn); "
            "scMOD-P1 = its phase-1 latent from the chosen per-dataset config.\n"
            "trimodal GLUE/MOSCOT/SCOT exist only as 2-modality (1 352-cell) embeddings and are "
            "reported in a separate table.")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    base = [sys.executable, str(ROOT / "benchmark/fig_three_line_table.py"),
            "--csv", str(TAB / "p2_alignment_22.csv"),
            "--title", "p2 multi-omics alignment — 22 metrics, scMOD-P1 / scMOD-full vs baselines"]
    subprocess.run(base + ["--datasets", "cite", "multiome", "trimodal",
                           "--methods", *order, "--note", note,
                           "--out", str(OUT / "figures/p2_alignment_three_line_table.png")],
                   check=True)
    subprocess.run(base + ["--datasets", "gas", "--methods", "scMOD(Phase1)", "scMOD(full)",
                           "--title", "GAS — application dataset, no baselines",
                           "--ds-title", "GAS (2 958 cells)",
                           "--note", "No joint-embedding baseline was ever trained on GAS; "
                                     "scMOD-P1 vs scMOD-full is the only available contrast.",
                           "--out", str(OUT / "figures/p2_alignment_three_line_table__gas.png")],
                   check=True)
    pw = TAB / "trimodal_pairwise_only.csv"
    m = pd.read_csv(RES / "PHASE1_3DATASETS_20261022/tables/MASTER_table.csv",
                    dtype={"value": str})
    keep = [k for k, _ in METRICS]
    m = m[(m.dataset == "trimodal") & (m.method.isin(PAIRWISE["trimodal"]))
          & (m.metric.isin(keep))].copy()
    m["value"] = pd.to_numeric(m["value"], errors="coerce")
    m[["dataset", "method", "metric", "value"]].to_csv(pw, index=False)
    print(f"[ok] {pw}")
    subprocess.run([sys.executable, str(ROOT / "benchmark/fig_three_line_table.py"),
                    "--csv", str(pw), "--datasets", "trimodal",
                    "--methods", "GLUE", "MOSCOT", "SCOT",
                    "--title", "trimodal — 2-modality-only baselines, reported separately",
                    "--ds-title", "trimodal (1 352 cells = 676 x 2 modalities)",
                    "--note", "GLUE diverges on 3 modalities, MOSCOT is pairwise by construction, and "
                              "SCOT only exists as a 676 x 2 embedding.\n"
                              "None of them can see the third modality, so they are not comparable "
                              "to the 2 028-cell rows above.",
                    "--out", str(OUT / "figures/p2_alignment_three_line_table__trimodal_pairwise.png")],
                   check=True)


SEURAT = RES / "benchmark_seurat_v5_20261021"
# authoritative Phase-1 runs — fig_final/p2/CONFIG.md + config_final.yaml (2026-10-24)
P1_RUNS = {
    "cite": "ot_sweep_20261023/cite_b2_sc4x/cite/seed0",
    "multiome": "ot_sweep_20261023/multiome_b2_sc2x/multiome/seed0",
    "trimodal": "ot_sweep_20261023/trimodal_b05_sc4x/trimodal/seed0",
    "gas": "ot_sweep_20261023/gas_b2_sc2x/gas/seed0",
}
SCVI_UNP = RES / "scvi_unpaired_20261024"
SCVI_DS = ("cite", "multiome", "trimodal")


def p1_tuned() -> pd.DataFrame:
    """scMOD(Phase1) from the **tuned** per-dataset configuration.

    `MASTER_table.csv` still carries the pre-tuning Phase-1 numbers (built from
    `benchmark_v3_3stage_20261020` / `p1_sweep_20261022`), which CONFIG.md explicitly
    superseded on 2026-10-24 (cite b2_sc4x = supcon 16 / ot 30 / blur 0.2, ...).
    A/C/D come from `metrics_extended.py --run` (the same tool that produced the
    historical CSVs, using the run's **own** obs); block B is computed here on a
    stratified 30 k subsample so it matches the baselines.
    """
    rows = []
    for ds, rel in P1_RUNS.items():
        f = TAB / "p1_tuned" / f"{ds}.csv"
        if not f.exists():
            print(f"[skip] P1 {ds}: {f} missing (run metrics_extended.py first)")
            continue
        d = _rename_cmtp(pd.read_csv(f).iloc[0].to_dict())
        run = RES / rel
        a = ad.read_h5ad(run / "latent_only.h5ad")
        emb = np.asarray(a.obsm["latent_shared"], dtype=np.float32)
        obs = a.obs.reset_index(drop=True)
        n_b = 30000 if ds in ("cite", "multiome") else 0
        if n_b and len(obs) > n_b:
            idx = _stratified(obs, n_b)
            eb, ob = emb[idx], obs.iloc[idx].reset_index(drop=True)
        else:
            eb, ob = emb, obs
        d.update(five(eb, ob))
        for k, _ in METRICS:
            if k in d and pd.notna(d[k]):
                rows.append({"dataset": ds, "method": "scMOD(Phase1)", "metric": k,
                             "value": float(d[k]), "src": f"p1_tuned:{rel}"})
        print(f"[P1 tuned] {ds}: {len(obs)} cells, B on {len(eb)}")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "p1_tuned_22.csv", index=False)
    print(f"[ok] {TAB / 'p1_tuned_22.csv'}  ({len(df)} rows)")
    return df


def gas_seurat() -> pd.DataFrame:
    """GAS has Seurat embeddings (2 958 cells, `emb` key) but no metric row.

    `eval_embeddings_extended.DATASETS` has no `gas` entry (it predates the proteomics
    application set), so the obs table is rebuilt with the Zhou protocol's loader — its
    `modality` order matches the embedding row order exactly (rna 2 113 + protein 845).
    """
    rows = []
    for meth, fn in (("Seurat-CCA", "seurat_cca_emb.npz"),
                     ("Seurat-RPCA", "seurat_rpca_emb.npz")):
        f = SEURAT / "gas/embeddings" / fn
        if not f.exists():
            print(f"[skip] gas {meth}: {f} missing")
            continue
        z = np.load(f, allow_pickle=True)
        emb = np.asarray(z["emb"], dtype=np.float32)
        obs = load_full_obs("gas", len(emb))
        r = {"dataset": "gas", "method": meth, "source": fn,
             "n_cells_acd": int(len(emb)), "n_cells_b": int(len(emb))}
        r.update(acd(emb, obs))
        r.update(five(emb, obs))
        rows.append(r)
        print(f"[gas] {meth}: 22 metrics on {len(emb)} cells", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "gas_seurat_22.csv", index=False)
    print(f"[ok] {TAB / 'gas_seurat_22.csv'}  ({len(df)} rows)")
    return df


def scvi_unpaired() -> pd.DataFrame:
    """The re-worked, **unpaired** scVI (scMRDR-style, 2026-10-24).

    `baselines_20261021/<ds>/scvi_emb.npz` is the paired TotalVI/MultiVI embedding
    (`emb_src == emb_tgt == emb_all`), which is not comparable to GLUE / scMRDR / scMOD
    — all of which are unpaired.  `build_final_matrix.py` drops it under the name
    `scVI(paired)` and substitutes the values below; this stage does the same, and keeps
    the dropped numbers in `scvi_paired_dropped.csv` for the record.
    """
    rows, dropped = [], []
    # what MASTER_table holds for scVI = the paired embedding
    m = pd.read_csv(RES / "PHASE1_3DATASETS_20261022/tables/MASTER_table.csv",
                    dtype={"value": str})
    keys = [k for k, _ in METRICS]
    old = m[(m.method == "scVI") & (m.metric.isin(keys)) & (m.dataset.isin(SCVI_DS))]
    for _, r in old.iterrows():
        dropped.append({"dataset": r.dataset, "metric": r.metric,
                        "value": pd.to_numeric(r.value, errors="coerce"),
                        "why": "paired TotalVI/MultiVI embedding (emb_src == emb_tgt)"})
    pd.DataFrame(dropped).to_csv(TAB / "scvi_paired_dropped.csv", index=False)

    override = TAB / "scvi_multiome_45208.csv"
    for ds in SCVI_DS:
        f = SCVI_UNP / f"{ds}_metrics.csv"
        if not f.exists():
            print(f"[skip] unpaired scVI {ds}: {f} missing")
            continue
        d = _rename_cmtp(pd.read_csv(f).iloc[0].to_dict())
        mf = SCVI_UNP / f"modality_{ds}_unpaired.csv"
        if not mf.exists():
            mf = SCVI_UNP / "modality_unpaired.csv"
        b = {}
        if mf.exists():
            t = pd.read_csv(mf)
            t = t[(t.dataset == ds) & t.method.str.contains("unpaired")]
            if len(t):
                b = t.iloc[0].to_dict()
        if ds == "multiome" and override.exists():
            # the 2026-10-24 file scored multiome on 30 k; A/C/D are redone on all 45 208
            # cells so that the column matches every other method of that block
            for k, v in pd.read_csv(override).iloc[0].to_dict().items():
                if k in keys:
                    d[k] = v
        for k in keys:
            v = b.get(k, d.get(k))
            if v is not None and pd.notna(v):
                rows.append({"dataset": ds, "method": "scVI", "metric": k,
                             "value": float(v), "src": "scvi_unpaired_20261024"})
        print(f"[scVI] {ds}: unpaired "
              f"{'A/C/D 45 208 + ' if (ds == 'multiome' and override.exists()) else ''}"
              f"B {'30 000' if ds != 'trimodal' else '2 028'}")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "scvi_unpaired_22.csv", index=False)
    print(f"[ok] {TAB / 'scvi_unpaired_22.csv'}  ({len(df)} rows)")
    return df


def md() -> None:
    """Markdown twin of the figure (bold = best in the row, direction aware)."""
    d = pd.read_csv(TAB / "p2_alignment_22.csv")
    order = ["scMOD(Phase1)", "scMOD(full)", "scVI", "GLUE", "scMRDR", "MOSCOT",
             "Seurat-CCA", "Seurat-RPCA"]
    out = ["# p2 multi-omics alignment — 22 metrics", ""]
    for ds in MAIN_DS:
        sub = d[d.dataset == ds]
        if sub.empty:
            continue
        methods = [m for m in order if m in set(sub.method)]
        out += [f"## {ds}", "",
                "| metric | " + " | ".join(methods) + " |",
                "|---|" + "---|" * len(methods)]
        for bname, items in BLOCKS:
            out.append(f"| **{bname}** |" + " |" * len(methods))
            for k, direction, _ in items:
                vals, cells = [], []
                for m in methods:
                    v = sub[(sub.metric == k) & (sub.method == m)].value
                    v = float(v.iloc[0]) if len(v) else float("nan")
                    vals.append(v)
                good = [v for v in vals if np.isfinite(v)]
                best = (min(good) if direction < 0 else max(good)) if good else None
                for v in vals:
                    if not np.isfinite(v):
                        cells.append("—")
                    elif best is not None and abs(v - best) < 5e-4:
                        cells.append(f"**{v:.3f}**")
                    else:
                        cells.append(f"{v:.3f}")
                label = k + (" ↓" if direction < 0 else "")
                out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    (TAB / "p2_alignment_22.md").write_text("\n".join(out) + "\n")
    print(f"[ok] {TAB / 'p2_alignment_22.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--md", action="store_true")
    ap.add_argument("--scvi", action="store_true")
    ap.add_argument("--gas-seurat", action="store_true")
    ap.add_argument("--p1", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    if args.fill:
        fill()
    if args.p1:
        p1_tuned()
    if args.gas_seurat:
        gas_seurat()
    if args.scvi:
        scvi_unpaired()
    if args.render:
        tidy()
        render()
    if args.md:
        md()


if __name__ == "__main__":
    main()
