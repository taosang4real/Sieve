"""Aggregate score for the p2 alignment matrix (block E).

Design, stated before looking at the numbers:

1. **Per-metric normalisation.** Each metric is min-max scaled *across the methods
   of that dataset* to [0, 1] with the metric's direction applied, so 1 = best.
   Min-max is what scIB does for its category scores; it is scale-free, which
   matters because W1-like and kBET-like metrics live on different ranges.
2. **Block score = mean over the block's identifiable metrics.**
3. **A block enters the aggregate only if it is estimable for at least half of
   the dataset's timepoints.** This is an identifiability rule, not a preference:
   on trimodal `batch_raw` is 1:1 with timepoint (0/4 estimable) and on multiome
   every batch sits inside one stage (1/3). Reporting those as batch scores would
   measure "how much did you erase the time axis". The D row is still printed as a
   diagnostic; it just does not enter the mean.
4. **Overall (equal)** = mean of the entering blocks, equal weight.
5. **Overall (dynamics-weighted)** = same blocks, block C counted twice. This is a
   *disclosed modelling choice*, not a neutral one: the benchmark's endpoint is
   whether a velocity field can reconstruct trajectories on the frozen embedding,
   and C is the only block that measures that; A/B are constraints. It is shipped
   as a separate, clearly labelled row so the neutral number stays visible.

Both overall rows are written; neither is used to pick a winner.

usage: python benchmark/p2_aggregate.py [--version wtp|global] [--out DIR]
"""
from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SCMOD_UPSTREAM", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "benchmark"))

RES = ROOT / "evaluation/.results"
OUT = RES / "p2_wtp_20261030"

# metric -> direction (+1 higher is better) per block
BLOCK_METRICS = {
    "A": {"celltype_ASW_scaled": +1, "celltype_LISI": -1, "celltype_knn_purity": +1,
          "kmeans_NMI": +1, "kmeans_ARI": +1, "rare_f1": +1, "graph_conn_celltype": +1},
    "B": {"silhouette_modality": -1, "silhouette_modality_mixing": +1, "ilisi_modality": +1,
          "kbet_modality": +1, "graph_conn_modality": +1, "pcr_modality": -1},
    "C": {"cmtp": +1, "cmtp_src2tgt": +1, "cmtp_tgt2src": +1, "temporal_knn_purity": +1,
          "temporal_dist_corr": +1, "temporal_clf_acc": +1},
    "D": {"batch_LISI": +1, "batch_PCR": -1},
}
DATASETS = ["cite", "multiome", "trimodal", "gas"]


def _scaled(series: pd.Series, direction: int) -> pd.Series:
    s = series.dropna()
    if s.empty:
        return s
    lo, hi = float(s.min()), float(s.max())
    v = (s - lo) / (hi - lo) if hi > lo else s * 0.0 + 1.0
    return 1.0 - v if direction < 0 else v


N_TP = {"cite": 4, "multiome": 3, "trimodal": 4, "gas": 4}


def coverage(tidy: pd.DataFrame, version: str) -> pd.DataFrame:
    """How many timepoints actually contribute to blocks B and D, per dataset.

    ``n_tp_modality`` / ``n_tp_batch`` are written by metrics_wtp: they count the
    timepoints that had >=2 modalities / >=2 batches and therefore entered the
    stratified estimate.  0 means the block is not identifiable at all.
    """
    sub = tidy[tidy.version == version]
    rows = []
    for ds in DATASETS:
        sd = sub[sub.dataset == ds]
        for b, key in (("B", "n_tp_modality"), ("D", "n_tp_batch")):
            v = sd[sd.metric == key].value
            rows.append({"dataset": ds, "block": b,
                         "max_tp": float(v.max()) if not v.dropna().empty else 0.0,
                         "n_timepoints": N_TP[ds]})
    return pd.DataFrame(rows)


def aggregate(tidy: pd.DataFrame, version: str, min_frac_tp: float = 0.5):
    sub = tidy[tidy.version == version]
    cov = coverage(tidy, version)
    scores = {}
    for ds in DATASETS:
        sd = sub[sub.dataset == ds]
        cols = {}
        for b, keys in BLOCK_METRICS.items():
            parts = {}
            for k, direction in keys.items():
                v = _scaled(sd[sd.metric == k].set_index("method").value, direction)
                if not v.empty:
                    parts[k] = v
            if parts:
                cols[b] = pd.concat(parts, axis=1).mean(axis=1)
        scores[ds] = pd.DataFrame(cols)

    rows = []
    for ds in DATASETS:
        sc = scores[ds]
        if sc.empty:
            continue
        estimable = {}
        for b in sc.columns:
            if b in ("B", "D"):
                m = float(cov[(cov.dataset == ds) & (cov.block == b)].max_tp.iloc[0])
                estimable[b] = m >= min_frac_tp * N_TP[ds]
            else:
                estimable[b] = True
        enter = [b for b in sc.columns if estimable[b]]
        if not enter:
            continue
        eq = sc[enter].mean(axis=1)
        wsum = sum(2.0 if b == "C" else 1.0 for b in enter)
        wtd = sum(sc[b] * (2.0 if b == "C" else 1.0) for b in enter) / wsum
        for m in sc.index:
            rows.append({"dataset": ds, "method": m,
                         "A": sc["A"].get(m), "B": sc["B"].get(m),
                         "C": sc["C"].get(m),
                         "D": (sc["D"].get(m) if "D" in sc.columns else np.nan),
                         "OVERALL_equal": eq.get(m), "OVERALL_dyn": wtd.get(m),
                         "blocks_entering": "+".join(enter),
                         "D_diagnostic_only": bool("D" in sc.columns and not estimable["D"])})
    return pd.DataFrame(rows), cov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(OUT / "tables/p2_wtp_22.csv"))
    ap.add_argument("--version", default="wtp", choices=["wtp", "global"])
    ap.add_argument("--out", default=str(OUT / "tables"))
    args = ap.parse_args()

    tidy = pd.read_csv(args.csv)
    df, cov = aggregate(tidy, args.version)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"p2_aggregate_{args.version}.csv"
    df.to_csv(f, index=False)
    print(f"[ok] {f}  ({len(df)} rows)")
    print(f"\ncoverage (max timepoints contributing):\n{cov.to_string(index=False)}")
    for ds in DATASETS:
        s = df[df.dataset == ds].sort_values("OVERALL_equal", ascending=False)
        if s.empty:
            continue
        print(f"\n--- {ds}  (blocks: {s.blocks_entering.iloc[0]})")
        print(s[["method", "A", "B", "C", "D", "OVERALL_equal", "OVERALL_dyn"]]
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
