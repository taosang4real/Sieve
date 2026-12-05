"""Build the timepoint-conditional alignment matrix (p2_1030).

Every arm is re-scored from its **own** embedding file, with the obs table that
belongs to it, so the matrix no longer borrows numbers from older CSVs:

* ``npz`` baselines -> ``build_obs(dataset)`` (their embeddings are concatenated
  modality blocks in exactly that order);
* ``cite`` scMOD h5ads -> the h5ad's **own** obs.  This matters: on cite the
  ``latent_only.h5ad`` row order is *not* the ``build_obs`` order (only 25 % of
  the ``time_stage_merged`` entries line up), and using the wrong one silently
  drops cell-type purity from 0.78 to 0.23.  multiome/trimodal were verified to
  be row-identical, but the loader always prefers the h5ad's own obs when it
  carries the four needed columns;
* ``gas`` -> the Zhou protocol's obs builder (the proteomics set predates
  ``eval_embeddings_extended.DATASETS``).

Two matrices come out of one pass:

* ``version="global"``  — the published 22 metrics, recomputed (used to *verify*
  that this script reproduces the delivered table, not to replace it);
* ``version="wtp"``     — the same 22 slots with the timepoint-conditional
  estimator (see ``metrics_wtp``); block C is carried over unchanged because
  those metrics are already defined against timepoints.

usage:  python benchmark/build_p2_wtp.py [--datasets cite,multiome,trimodal,gas]
                                        [--skip-global] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import metrics_extended as me                                   # noqa: E402
import metrics_wtp as wtp                                       # noqa: E402
from eval_embeddings_extended import _stratified, build_obs      # noqa: E402
from build_p2_alignment import _rename_cmtp                       # noqa: E402
from modality_integration_metrics import five                    # noqa: E402

RES = ROOT / "evaluation/.results"
FULL = RES / "DYN_FULL_FINAL_20261024"
BASE = RES / "baselines_20261021"
ZHOU = RES / "baselines_zhou_full_20261027"
SEURAT = RES / "benchmark_seurat_v5_20261021"
UNP = RES / "baselines_unpaired_20261024"
OUT = RES / "p2_wtp_20261030"
TAB = OUT / "tables"

# A/C/D cells, B cells — the same policy the published table used
CELLS = {"cite": (30000, 30000), "multiome": (0, 30000),
         "trimodal": (0, 0), "gas": (0, 0)}

P1 = {"cite": "ot_sweep_20261023/cite_b2_sc4x/cite/seed0",
      "multiome": "ot_sweep_20261023/multiome_b2_sc2x/multiome/seed0",
      "trimodal": "ot_sweep_20261023/trimodal_b05_sc4x/trimodal/seed0",
      "gas": "ot_sweep_20261023/gas_b2_sc2x/gas/seed0"}

C_METRICS = ["cmtp", "cmtp_src2tgt", "cmtp_tgt2src", "temporal_knn_purity",
             "temporal_dist_corr", "temporal_clf_acc", "kbet_temporal"]


# ---------------------------------------------------------------------------
# arms: (dataset, method, loader spec)
#   ("npz2"|"npz3", path)                concat modality blocks, obs = build_obs
#   ("npz", path, obs_mode)              single "emb" key
#   ("moscot", path)                     concat blocks, obs via row_index if present
#   ("h5ad", path)                       latent_shared + the h5ad's own obs
# ---------------------------------------------------------------------------
def arms() -> list[tuple[str, str, tuple]]:
    a: list[tuple[str, str, tuple]] = []
    # ---- cite (7)
    a += [("cite", "scVI", ("npz2", UNP / "cite/scvi_emb.npz")),
          ("cite", "GLUE", ("npz2", BASE / "cite/glue_emb.npz")),
          ("cite", "scMRDR", ("npz2", BASE / "cite/scmrdr_emb.npz")),
          ("cite", "MOSCOT", ("moscot", ZHOU / "moscot_cite_30k_pipeline.npz")),
          ("cite", "scMOD(Phase1)", ("h5ad", RES / P1["cite"] / "latent_only.h5ad")),
          ("cite", "scMOD(full)", ("h5ad", FULL / "cite_full/cite/seed0/latent_only.h5ad"))]
    # ---- multiome (8)
    a += [("multiome", "scVI", ("npz2", UNP / "multiome/scvi_emb.npz")),
          ("multiome", "GLUE", ("npz2", BASE / "multiome/glue_emb.npz")),
          ("multiome", "scMRDR", ("npz2", BASE / "multiome/scmrdr_emb.npz")),
          ("multiome", "Seurat-RPCA", ("npz", SEURAT / "multiome/embeddings/seurat_rpca_emb.npz", "build")),
          ("multiome", "Seurat-CCA", ("npz", SEURAT / "multiome/embeddings/seurat_cca_emb.npz", "build")),
          ("multiome", "MOSCOT", ("moscot", ZHOU / "moscot_multiome_full.npz")),
          ("multiome", "scMOD(Phase1)", ("h5ad", RES / P1["multiome"] / "latent_only.h5ad")),
          ("multiome", "scMOD(full)", ("h5ad", FULL / "multiome_full/multiome/seed0/latent_only.h5ad"))]
    # ---- trimodal (5), 3-modality versions
    a += [("trimodal", "scVI", ("npz3", RES / "scvi_unpaired_20261024/trimodal/scvi_unpaired_emb.npz")),
          ("trimodal", "scMRDR", ("npz3", BASE / "trimodal_3way/scmrdr_emb.npz")),
          ("trimodal", "Seurat-RPCA", ("npz", SEURAT / "trimodal/embeddings/seurat_rpca_emb.npz", "build")),
          ("trimodal", "scMOD(Phase1)", ("h5ad", RES / P1["trimodal"] / "latent_only.h5ad")),
          ("trimodal", "scMOD(full)", ("h5ad", FULL / "trimodal_full/trimodal/seed0/latent_only.h5ad"))]
    # ---- gas (4)
    a += [("gas", "Seurat-CCA", ("npz", SEURAT / "gas/embeddings/seurat_cca_emb.npz", "zhou_gas")),
          ("gas", "Seurat-RPCA", ("npz", SEURAT / "gas/embeddings/seurat_rpca_emb.npz", "zhou_gas")),
          ("gas", "scMOD(Phase1)", ("h5ad", RES / P1["gas"] / "latent_only.h5ad")),
          ("gas", "scMOD(full)", ("h5ad", FULL / "gas_full/gas/seed0/latent_only.h5ad"))]
    return a


def _fold_cmtp(d: dict) -> dict:
    """cmtp_<modality> -> cmtp, preferring a finite value.

    Parts produced at different times carry either ``cmtp`` or ``cmtp_protein`` /
    ``cmtp_atac``; when a merged row holds both, the empty one must not overwrite
    the measured one (column order is arbitrary across parts).
    """
    out: dict = {}
    for k, v in d.items():
        if k.startswith("cmtp_") and not k.endswith(("src2tgt", "tgt2src")):
            key = "cmtp"
        elif k.startswith("cmtp_") and k.endswith("_src2tgt"):
            key = "cmtp_src2tgt"
        elif k.startswith("cmtp_") and k.endswith("_tgt2src"):
            key = "cmtp_tgt2src"
        else:
            # a plain ``cmtp`` column can sit later in the frame than the folded
            # variant; never let an empty value win
            if k not in out or (pd.isna(out[k]) and pd.notna(v)):
                out[k] = v
            continue
        if key not in out or (pd.isna(out[key]) and pd.notna(v)):
            out[key] = v
    return out


def gas_obs(n: int) -> pd.DataFrame:
    """Zhou protocol obs for the proteomics set, normalised to the p2 schema."""
    from zhou_protocol import load_obs as zhou_obs

    o = zhou_obs("gas").reset_index(drop=True)
    o[me.TIME_KEY] = o["tp"].astype(str)
    o[me.MOD_KEY] = o["modality"].astype(str)
    o[me.CT_KEY] = o["cell_type"].astype(str)
    if me.BATCH_KEY not in o:
        o[me.BATCH_KEY] = "b0"
    return o


def load(spec: tuple, ds: str) -> tuple[np.ndarray, pd.DataFrame]:
    kind = spec[0]
    if kind in ("npz2", "npz3", "moscot"):
        z = np.load(spec[1], allow_pickle=True)
        keys = [k for k in ("emb_src", "emb_tgt", "emb_tgt2") if k in z.files]
        emb = np.concatenate([z[k] for k in keys], 0).astype(np.float32)
        obs = build_obs(ds).reset_index(drop=True)
        if kind == "moscot" and "row_index" in z.files:
            obs = obs.iloc[np.asarray(z["row_index"])].reset_index(drop=True)
        if len(obs) != len(emb):
            raise SystemExit(f"{ds}/{spec[1].name}: obs {len(obs)} != emb {len(emb)}")
        return emb, obs

    if kind == "npz":
        z = np.load(spec[1], allow_pickle=True)
        emb = np.asarray(z["emb"], np.float32)
        mode = spec[2]
        if mode == "zhou_gas":
            obs = gas_obs(len(emb))
        else:
            obs = build_obs(ds).reset_index(drop=True)
            if mode == "strat30k" and len(obs) > 30000:
                obs = obs.iloc[_stratified(obs, 30000)].reset_index(drop=True)
        if len(obs) != len(emb):
            raise SystemExit(f"{ds}/{spec[1].name}: obs {len(obs)} != emb {len(emb)}")
        return emb, obs

    a = ad.read_h5ad(spec[1])
    emb = np.asarray(a.obsm["latent_shared"], np.float32)
    cols = set(a.obs.columns)
    if {wtp.CT, wtp.TIME, wtp.MOD} <= cols:
        obs = a.obs.reset_index(drop=True)          # authoritative for these rows
    elif ds == "gas":
        obs = gas_obs(len(emb))
    else:
        obs = build_obs(ds, n_expected=len(emb)).reset_index(drop=True)
    if len(obs) != len(emb):
        raise SystemExit(f"{ds}/{spec[1].name}: obs {len(obs)} != emb {len(emb)}")
    return emb, obs


def _tak(emb, obs, n: int):
    if n and len(obs) > n:
        idx = _stratified(obs, n)
        return emb[idx], obs.iloc[idx].reset_index(drop=True)
    return emb, obs


def score_arm(ds: str, meth: str, emb, obs, do_global: bool) -> dict:
    e_acd, o_acd = _tak(emb, obs, CELLS[ds][0])
    e_b, o_b = _tak(emb, obs, CELLS[ds][1])
    row = {"dataset": ds, "method": meth,
           "n_cells": int(len(emb)), "n_cells_acd": int(len(e_acd)), "n_cells_b": int(len(e_b))}

    t0 = time.time()
    if do_global:
        g = {}
        g.update(me.embedding_metrics(e_acd, o_acd, k=15, celltype_scope="auto"))
        g.update(_rename_cmtp(me.temporal_metrics(e_acd, o_acd, k=15)))
        g.update(five(e_b, o_b))
        row.update({f"global::{k}": v for k, v in g.items() if not isinstance(v, (dict, list))})
    row["_t_global"] = round(time.time() - t0, 1)

    t0 = time.time()
    row.update(wtp.all_tp(e_acd, o_acd, k=15))   # A + D
    row.update({k: v for k, v in wtp.integration_tp(e_b, o_b, k=15).items()
                if k.endswith("@tp") or k.startswith(("n_tp", "modality_tp"))})
    row["_t_wtp"] = round(time.time() - t0, 1)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cite,multiome,trimodal,gas")
    ap.add_argument("--methods", default="", help="comma-separated filter")
    ap.add_argument("--skip-global", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--merge", nargs="*", default=None,
                    help="concat per-dataset p2_wtp_raw.csv parts and write the final tables")
    args = ap.parse_args()

    if args.merge:
        parts = [pd.read_csv(f) for f in args.merge]
        df = pd.concat(parts, ignore_index=True).drop_duplicates(["dataset", "method"])
        write_outputs(df, Path(args.out))
        return

    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    keep_ds = {d for d in args.datasets.split(",") if d}
    keep_m = {m for m in args.methods.split(",") if m}

    rows = []
    for ds, meth, spec in arms():
        if ds not in keep_ds or (keep_m and meth not in keep_m):
            continue
        t0 = time.time()
        try:
            emb, obs = load(spec, ds)
        except Exception as exc:                                  # noqa: BLE001
            print(f"[skip] {ds}/{meth}: {exc}", flush=True)
            continue
        r = score_arm(ds, meth, emb, obs, do_global=not args.skip_global)
        r["source"] = str(spec[1])
        rows.append(r)
        print(f"[{ds:9s}] {meth:14s} n={r['n_cells']:6d} "
              f"A@tp purity={r.get('celltype_knn_purity@tp', float('nan')):.3f} "
              f"B@tp kbet={r.get('kbet_modality@tp', float('nan')):.3f} "
              f"D@tp lisi={r.get('batch_LISI@tp', float('nan')):.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    write_outputs(df, out)


def write_outputs(df: pd.DataFrame, out: Path) -> None:
    out = Path(out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    raw = out / "tables" / "p2_wtp_raw.csv"
    df.to_csv(raw, index=False)
    print(f"[ok] {raw}  ({df.shape[0]} arms x {df.shape[1]} cols)")

    # ---- long / tidy ------------------------------------------------------
    long_rows = []
    for _, r in df.iterrows():
        # global metrics, with the modality-suffixed cmtp_<mod> folded onto cmtp
        g = {k.split("::", 1)[1]: v for k, v in r.items()
             if isinstance(k, str) and k.startswith("global::")}
        g = _fold_cmtp(g)
        for c, v in g.items():
            long_rows.append({"dataset": r.dataset, "method": r.method,
                              "metric": c, "value": v, "version": "global"})
        # wtp: @tp metrics + block C carried over (already time-defined)
        for c, v in r.items():
            if isinstance(c, str) and (c.endswith("@tp") or c in ("n_tp_batch", "n_tp_modality")):
                long_rows.append({"dataset": r.dataset, "method": r.method,
                                  "metric": c.replace("@tp", ""), "value": v, "version": "wtp"})
        for c in C_METRICS:
            if c in g and pd.notna(g[c]):
                long_rows.append({"dataset": r.dataset, "method": r.method, "metric": c,
                                  "value": g[c], "version": "wtp"})
        for c in ("batch_tp_status", "modality_tp_status"):
            if c in r and isinstance(r[c], str):
                long_rows.append({"dataset": r.dataset, "method": r.method,
                                  "metric": c, "value": np.nan, "version": "note",
                                  "note": r[c]})
    tidy = pd.DataFrame(long_rows)
    tidy.to_csv(out / "tables" / "p2_wtp_22.csv", index=False)
    print(f"[ok] {out / 'tables/p2_wtp_22.csv'}  ({len(tidy)} rows)")

    # ---- verification: recomputed global vs the delivered table -----------
    ref_path = RES / "fig_final/p2/5_alignment_22metrics/tables/p2_alignment_22.csv"
    if ref_path.exists() and (tidy.version == "global").any():
        ref = pd.read_csv(ref_path)
        glob = tidy[tidy.version == "global"]
        m = glob.merge(ref[["dataset", "method", "metric", "value"]],
                       on=["dataset", "method", "metric"], suffixes=("_new", "_old"))
        m["delta"] = m.value_new.astype(float) - m.value_old.astype(float)
        m["abs_delta"] = m.delta.abs()
        keep = ["dataset", "method", "metric", "value_new", "value_old", "delta"]
        m.sort_values("abs_delta", ascending=False)[keep].to_csv(
            out / "tables" / "verify_global.csv", index=False)
        worst = m.sort_values("abs_delta", ascending=False).head(8)
        print("\n[verify] recomputed global vs delivered (worst 8):")
        print(worst[["dataset", "method", "metric", "value_new", "value_old", "delta"]]
              .to_string(index=False, float_format=lambda x: f"{x:9.4f}"))
        print(f"[verify] rows compared {len(m)}, median |delta| {m.abs_delta.median():.4f}, "
              f"max |delta| {m.abs_delta.max():.4f}")

    meta = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": int(len(df)),
            "cells_policy": CELLS, "datasets": sorted(df.dataset.unique().tolist())}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
