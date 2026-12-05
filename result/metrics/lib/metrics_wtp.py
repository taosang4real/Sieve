"""Timepoint-conditional alignment metrics (p2_1030).

**Premise.** Developmental timepoints are real events: a cell observed at t_i has
no counterpart at t_j (i != j).  Two consequences for an alignment matrix:

* **preservation** metrics (block A) are computed against the *refined* label
  ``cell_type@timepoint``.  The same annotation at two stages is a different
  developmental state, so "HSC" alone over-credits a method that puts day-2 and
  day-7 HSC in one blob.
* **integration** metrics (blocks B modality, D batch) are computed *within each
  timepoint* and averaged over timepoints by cell count.  Mixing that is bought
  by smearing developmental stages together is not integration.

Both operations implement one rule — the unit of every metric is
``label@timepoint``, not ``label`` — applied in the direction that matches the
metric's polarity (refine the label when preserving, stratify the computation
when mixing).  Metrics are otherwise computed with **exactly** the helpers that
produced the published global table (``metrics_extended``), so the global and
timepoint-conditional variants differ only in the stratification, never in the
estimator.

A metric is reported as ``nan`` when it is not identifiable on a dataset; the
block is only ever empty for a structural reason, and the reason is written to
``*_status`` (see :func:`batch_tp`: on trimodal every timepoint holds a single
batch, so "batch mixing within timepoint" has no definition).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import metrics_extended as me
from metrics import _kbet_acceptance

CT, MOD, TIME, BATCH = "cell_type", "modality", "time_stage_merged", "batch_raw"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _lab(obs: pd.DataFrame, col: str) -> np.ndarray:
    """String labels with a stable placeholder for missing values."""
    return np.asarray(["-" if pd.isna(v) else str(v) for v in obs[col]])


def _sorted_tp(values) -> list:
    uniq = set(map(str, values))
    return sorted(uniq, key=lambda x: (float(x) if x.replace(".", "", 1).isdigit() else x))


def _wavg(vals, weights) -> float:
    vals = np.asarray(vals, dtype=float)
    ok = np.isfinite(vals)
    if not ok.any():
        return float("nan")
    w = np.asarray(weights, dtype=float)[ok]
    return float(np.dot(vals[ok], w) / w.sum())


def refined_labels(obs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(mask of annotated cells, ``cell_type@timepoint`` labels for those cells)."""
    known = ~pd.isna(obs[CT]).values
    ct, tp = _lab(obs, CT), _lab(obs, TIME)
    ref = np.char.add(np.char.add(ct[known], "@"), tp[known])
    return known, ref


# ---------------------------------------------------------------------------
# block A — preservation, label refined to cell_type@timepoint
# ---------------------------------------------------------------------------
def preservation_tp(emb: np.ndarray, obs: pd.DataFrame, k: int = 15) -> dict:
    known, lab = refined_labels(obs)
    out: dict[str, float] = {"n_cells_celltype@tp": int(known.sum())}
    if known.sum() <= 50:
        return out
    e = emb[known]
    n_lab = int(len(np.unique(lab)))
    out["n_labels@tp"] = n_lab

    asw = me._asw(e, lab)
    out["celltype_ASW@tp"] = asw
    out["celltype_ASW_scaled@tp"] = (asw + 1.0) / 2.0 if np.isfinite(asw) else float("nan")
    out["celltype_LISI@tp"] = me._lisi(e, lab, k=k)
    out["celltype_knn_purity@tp"] = me._knn_purity(e, lab, k=k)
    out["graph_conn_celltype@tp"] = me._graph_connectivity(e, lab, k=k)

    if n_lab > 1:
        km = KMeans(n_clusters=n_lab, n_init=10, random_state=0).fit_predict(e)
        out["kmeans_NMI@tp"] = float(normalized_mutual_info_score(lab, km))
        out["kmeans_ARI@tp"] = float(adjusted_rand_score(lab, km))
    else:
        out["kmeans_NMI@tp"] = out["kmeans_ARI@tp"] = float("nan")

    try:
        rf = me._rare_label_f1(e, lab, n_lab)
        out["rare_f1@tp"] = rf.get("rare_f1", float("nan"))
        out["n_rare_labels@tp"] = rf.get("n_rare_labels", 0)
    except Exception:                                        # noqa: BLE001
        out["rare_f1@tp"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# block B — modality integration, computed inside each timepoint
# ---------------------------------------------------------------------------
def integration_tp(emb: np.ndarray, obs: pd.DataFrame, k: int = 15) -> dict:
    mod, tp = _lab(obs, MOD), _lab(obs, TIME)
    keys = ("asw", "lisi", "kbet", "gc", "pcr")
    vals: dict[str, list] = {kk: [] for kk in keys}
    w: list[int] = []
    skipped: list[str] = []

    for t in _sorted_tp(tp):
        m = tp == t
        mo = mod[m]
        if m.sum() < k + 2 or len(np.unique(mo)) < 2:
            skipped.append(t)
            continue
        e = emb[m]
        vals["asw"].append(me._asw(e, mo))
        vals["lisi"].append(me._lisi(e, mo, k=k))
        vals["kbet"].append(_kbet_acceptance(e, pd.factorize(mo)[0], k=k))
        vals["gc"].append(me._graph_connectivity(e, mo, k=k))
        vals["pcr"].append(me._pcr(e, mo))
        w.append(int(m.sum()))

    out: dict[str, float] = {"n_tp_modality": len(w)}
    asw = _wavg(vals["asw"], w) if w else float("nan")
    out["silhouette_modality@tp"] = asw
    out["silhouette_modality_mixing@tp"] = (1.0 - (asw + 1.0) / 2.0) if np.isfinite(asw) else float("nan")
    out["ilisi_modality@tp"] = _wavg(vals["lisi"], w) if w else float("nan")
    out["kbet_modality@tp"] = _wavg(vals["kbet"], w) if w else float("nan")
    out["graph_conn_modality@tp"] = _wavg(vals["gc"], w) if w else float("nan")
    out["pcr_modality@tp"] = _wavg(vals["pcr"], w) if w else float("nan")
    out["modality_tp_status"] = "ok" if w else "non-identifiable: no timepoint has 2 modalities"
    if skipped:
        out["modality_tp_skipped"] = ",".join(skipped)
    return out


# ---------------------------------------------------------------------------
# block D — batch mixing, computed inside each timepoint
# ---------------------------------------------------------------------------
def batch_tp(emb: np.ndarray, obs: pd.DataFrame, k: int = 15) -> dict:
    tp = _lab(obs, TIME)
    if BATCH not in obs:
        return {"batch_LISI@tp": float("nan"), "batch_PCR@tp": float("nan"),
                "batch_tp_status": "no batch column"}
    bat = _lab(obs, BATCH)
    lisi, pcr, w, used = [], [], [], []

    for t in _sorted_tp(tp):
        m = tp == t
        b = bat[m]
        n_b = len(np.unique(b))
        # a timepoint with a single batch carries no mixing information at all
        if m.sum() < k + 2 or n_b < 2:
            continue
        e = emb[m]
        lisi.append(me._lisi(e, b, k=k))
        pcr.append(me._pcr(e, b))
        w.append(int(m.sum()))
        used.append(f"{t}({n_b}b)")

    if not w:
        n_per_tp = {t: int(len(np.unique(bat[tp == t]))) for t in _sorted_tp(tp)}
        return {"batch_LISI@tp": float("nan"), "batch_PCR@tp": float("nan"),
                "n_tp_batch": 0,
                "batch_tp_status": "non-identifiable: batches per timepoint "
                                   + ",".join(f"{t}:{n}" for t, n in n_per_tp.items())}
    return {"batch_LISI@tp": _wavg(lisi, w), "batch_PCR@tp": _wavg(pcr, w),
            "n_tp_batch": len(w),
            "batch_tp_status": "ok; timepoints used " + ",".join(used)}


# ---------------------------------------------------------------------------
def all_tp(emb: np.ndarray, obs: pd.DataFrame, k: int = 15) -> dict:
    out = {}
    out.update(preservation_tp(emb, obs, k=k))
    out.update(integration_tp(emb, obs, k=k))
    out.update(batch_tp(emb, obs, k=k))
    return out


# metric name -> direction (+1 higher is better, -1 lower is better)
DIRECTION = {
    "celltype_ASW_scaled@tp": +1, "celltype_LISI@tp": -1, "celltype_knn_purity@tp": +1,
    "kmeans_NMI@tp": +1, "kmeans_ARI@tp": +1, "rare_f1@tp": +1,
    "silhouette_modality@tp": -1, "silhouette_modality_mixing@tp": +1,
    "ilisi_modality@tp": +1, "kbet_modality@tp": +1, "graph_conn_modality@tp": +1,
    "graph_conn_celltype@tp": +1, "pcr_modality@tp": -1,
    "batch_LISI@tp": +1, "batch_PCR@tp": -1,
}
