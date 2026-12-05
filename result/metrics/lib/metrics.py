"""
Shared evaluation metrics for multi-omics integration benchmark.

Three evaluation axes:
1. Label transfer accuracy  - how well cell types are recovered after alignment
2. Modality mixing quality  - how well the latent space mixes modalities
3. Temporal preservation    - how well temporal/pseudotime order is preserved
"""

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import warnings


# ---------------------------------------------------------------------------
# 1. Label transfer
# ---------------------------------------------------------------------------

def label_transfer_knn(
    src_emb: np.ndarray,
    tgt_emb: np.ndarray,
    src_labels: np.ndarray,
    tgt_labels: np.ndarray,
    k: int = 15,
) -> dict:
    """
    KNN-based label transfer: train on src, predict on tgt.
    Used for manifold-alignment methods (GLUE, scMRDR, scMRDR-joint).

    Returns dict with accuracy, macro-F1, weighted-F1.
    """
    le = LabelEncoder()
    all_labels = np.concatenate([src_labels, tgt_labels])
    le.fit(all_labels)
    src_y = le.transform(src_labels)
    tgt_y = le.transform(tgt_labels)

    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean", n_jobs=-1)
    knn.fit(src_emb, src_y)
    pred = knn.predict(tgt_emb)

    acc = accuracy_score(tgt_y, pred)
    f1_macro = f1_score(tgt_y, pred, average="macro", zero_division=0)
    f1_weighted = f1_score(tgt_y, pred, average="weighted", zero_division=0)

    return {
        "label_transfer_acc": acc,
        "label_transfer_f1_macro": f1_macro,
        "label_transfer_f1_weighted": f1_weighted,
    }


def label_transfer_ot(
    coupling: np.ndarray,
    src_labels: np.ndarray,
    tgt_labels: np.ndarray,
) -> dict:
    """
    OT-based label transfer via barycentric projection of one-hot labels.
    Used for OT methods (moscot, SCOT).

    coupling: (n_src, n_tgt) transport matrix (rows sum to src marginals,
              or row-normalised to conditional P(tgt|src)).
    """
    le = LabelEncoder()
    all_labels = np.concatenate([src_labels, tgt_labels])
    le.fit(all_labels)
    n_classes = len(le.classes_)

    # One-hot encode src labels
    src_y = le.transform(src_labels)
    src_onehot = np.zeros((len(src_y), n_classes), dtype=float)
    src_onehot[np.arange(len(src_y)), src_y] = 1.0

    # Row-normalise coupling so each tgt cell gets a probability over classes
    T = np.array(coupling, dtype=float)
    row_sums = T.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    T_norm = T / row_sums  # (n_src, n_tgt) -> still (n_src, n_tgt)

    # Predicted class distribution for each tgt cell: (n_tgt, n_classes)
    tgt_pred_dist = T_norm.T @ src_onehot  # (n_tgt, n_classes)
    pred = np.argmax(tgt_pred_dist, axis=1)

    tgt_y = le.transform(tgt_labels)
    acc = accuracy_score(tgt_y, pred)
    f1_macro = f1_score(tgt_y, pred, average="macro", zero_division=0)
    f1_weighted = f1_score(tgt_y, pred, average="weighted", zero_division=0)

    return {
        "label_transfer_acc": acc,
        "label_transfer_f1_macro": f1_macro,
        "label_transfer_f1_weighted": f1_weighted,
    }


# ---------------------------------------------------------------------------
# 2. Modality mixing
# ---------------------------------------------------------------------------

def modality_mixing(
    emb: np.ndarray,
    modality_labels: np.ndarray,
    k: int = 15,
) -> dict:
    """
    Evaluate how well two modalities are mixed in a shared embedding.

    Metrics:
    - Modality ASW: silhouette score w.r.t. modality (lower = better mixing;
      we report 1 - |ASW| so higher = better mixing).
    - kBET-style acceptance rate: fraction of cells whose k-NN neighbourhood
      reflects the global modality ratio (simplified implementation).
    - iLISI (approximation): average LISI score w.r.t. modality.
    """
    from sklearn.metrics import silhouette_score

    le = LabelEncoder()
    mod_y = le.fit_transform(modality_labels)

    results = {}

    # ASW w.r.t. modality (lower absolute value -> better mixing)
    if len(np.unique(mod_y)) > 1:
        asw = silhouette_score(emb, mod_y, metric="euclidean")
        results["modality_asw_raw"] = float(asw)
        results["modality_mixing_asw"] = float(1.0 - abs(asw))  # higher = better
    else:
        results["modality_asw_raw"] = 0.0
        results["modality_mixing_asw"] = 1.0

    # kBET acceptance rate (simplified)
    results["modality_kbet_acceptance"] = _kbet_acceptance(emb, mod_y, k=k)

    # iLISI approximation
    results["modality_ilisi"] = _lisi(emb, mod_y, k=k)

    return results


def _kbet_acceptance(emb: np.ndarray, batch_labels: np.ndarray, k: int = 15) -> float:
    """
    Simplified kBET: chi-squared test per cell.
    Returns fraction of cells where local batch composition matches global.
    """
    n = emb.shape[0]
    global_freq = np.bincount(batch_labels) / n
    n_classes = len(global_freq)

    nbrs = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
    nbrs.fit(emb)
    _, indices = nbrs.kneighbors(emb)

    accept = 0
    for i in range(n):
        nb_labels = batch_labels[indices[i, 1:]]  # exclude self
        observed = np.bincount(nb_labels, minlength=n_classes)
        expected = global_freq * k
        # Chi-squared statistic
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chi2 = np.sum((observed - expected) ** 2 / (expected + 1e-10))
        # df = n_classes - 1, alpha=0.05, critical value ~= chi2.ppf(0.95, df)
        from scipy.stats import chi2 as chi2_dist
        critical = chi2_dist.ppf(0.95, df=max(n_classes - 1, 1))
        if chi2 <= critical:
            accept += 1

    return accept / n


def _lisi(emb: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    """
    Approximate LISI (Local Inverse Simpson Index) score.
    Returns mean LISI across all cells (higher = better mixing).
    """
    n = emb.shape[0]
    n_classes = len(np.unique(labels))

    nbrs = NearestNeighbors(n_neighbors=min(k, n - 1), metric="euclidean", n_jobs=-1)
    nbrs.fit(emb)
    distances, indices = nbrs.kneighbors(emb)

    lisi_scores = []
    for i in range(n):
        nb_labels = labels[indices[i]]  # includes self
        # Gaussian kernel weights
        sigma = np.median(distances[i]) + 1e-10
        weights = np.exp(-distances[i] ** 2 / (2 * sigma ** 2))
        weights /= weights.sum()
        # Weighted frequency per class
        inv_simpson = 0.0
        for c in range(n_classes):
            p_c = weights[nb_labels == c].sum()
            inv_simpson += p_c ** 2
        lisi_scores.append(1.0 / (inv_simpson + 1e-10))

    return float(np.mean(lisi_scores))


# ---------------------------------------------------------------------------
# 3. Temporal preservation
# ---------------------------------------------------------------------------

def temporal_preservation(
    emb: np.ndarray,
    timepoint_labels,
    k: int = 15,
) -> dict:
    """
    Evaluate how well temporal order is preserved in the shared embedding.

    timepoint_labels: array-like of integers or floats representing time order.

    Metrics:
    - Temporal KNN purity: fraction of each cell's k-NN that share its timepoint.
    - Temporal Spearman correlation: correlation between pairwise embedding
      distances and pairwise timepoint differences.
    - Timepoint classification accuracy: KNN classifier predicting timepoint.
    """
    from scipy.stats import spearmanr

    tp = np.array(timepoint_labels, dtype=float)
    results = {}

    # 1. KNN purity w.r.t. timepoint
    le = LabelEncoder()
    tp_int = le.fit_transform(tp)
    results["temporal_knn_purity"] = _knn_purity(emb, tp_int, k=k)

    # 2. Spearman correlation between embedding distances and time differences
    n = emb.shape[0]
    if n > 5000:
        # subsample for speed
        idx = np.random.choice(n, 2000, replace=False)
        emb_sub, tp_sub = emb[idx], tp[idx]
    else:
        emb_sub, tp_sub = emb, tp

    from sklearn.metrics import pairwise_distances
    emb_dist = pairwise_distances(emb_sub, metric="euclidean")
    tp_dist = np.abs(tp_sub[:, None] - tp_sub[None, :])

    # Upper triangle only
    triu = np.triu_indices(len(emb_sub), k=1)
    corr, pval = spearmanr(emb_dist[triu], tp_dist[triu])
    results["temporal_dist_corr"] = float(corr)
    results["temporal_dist_corr_pval"] = float(pval)

    # 3. Timepoint classification accuracy
    knn_cls = KNeighborsClassifier(n_neighbors=k, metric="euclidean", n_jobs=-1)
    knn_cls.fit(emb, tp_int)
    pred = knn_cls.predict(emb)
    results["temporal_clf_acc"] = float(accuracy_score(tp_int, pred))

    return results


def _knn_purity(emb: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    """Fraction of each cell's k-NN that share its label."""
    nbrs = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
    nbrs.fit(emb)
    _, indices = nbrs.kneighbors(emb)

    purity = []
    for i in range(len(emb)):
        nb_labels = labels[indices[i, 1:]]
        purity.append((nb_labels == labels[i]).mean())
    return float(np.mean(purity))


# ---------------------------------------------------------------------------
# 4. Joint modality-temporal metrics
# ---------------------------------------------------------------------------

def cross_modal_temporal_purity(
    emb_src: np.ndarray,
    emb_tgt: np.ndarray,
    tp_src: np.ndarray,
    tp_tgt: np.ndarray,
    k: int = 15,
) -> dict:
    """
    Cross-Modal Temporal Purity (CMTP).

    For each cell, find its k nearest neighbours from the *other* modality only,
    then compute the fraction that share the same timepoint.

    High CMTP => the two modalities mix AND the cells that land next to each
    other belong to the same developmental stage simultaneously.

    Returns:
    - cmtp          : mean over all cells (both directions)
    - cmtp_src2tgt  : mean over src cells (each looks into tgt neighbourhood)
    - cmtp_tgt2src  : mean over tgt cells (each looks into src neighbourhood)
    """
    le = LabelEncoder()
    le.fit(np.concatenate([tp_src, tp_tgt]))
    tp_src_enc = le.transform(np.asarray(tp_src))
    tp_tgt_enc = le.transform(np.asarray(tp_tgt))

    # src → tgt direction
    nbrs_tgt = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nbrs_tgt.fit(emb_tgt)
    _, idx_s2t = nbrs_tgt.kneighbors(emb_src)
    pur_s2t = [(tp_tgt_enc[idx_s2t[i]] == tp_src_enc[i]).mean()
               for i in range(len(emb_src))]

    # tgt → src direction
    nbrs_src = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nbrs_src.fit(emb_src)
    _, idx_t2s = nbrs_src.kneighbors(emb_tgt)
    pur_t2s = [(tp_src_enc[idx_t2s[j]] == tp_tgt_enc[j]).mean()
               for j in range(len(emb_tgt))]

    return {
        "cmtp":         float(np.mean(pur_s2t + pur_t2s)),
        "cmtp_src2tgt": float(np.mean(pur_s2t)),
        "cmtp_tgt2src": float(np.mean(pur_t2s)),
    }


def within_timepoint_modality_mixing(
    emb: np.ndarray,
    modality_labels: np.ndarray,
    timepoint_labels: np.ndarray,
    k: int = 15,
) -> dict:
    """
    Within-timepoint kBET (kBET_temporal).

    Compute kBET acceptance rate *within each timepoint group* separately,
    then take a cell-count-weighted average across timepoints.

    Stricter than global kBET: requires modality mixing at every developmental
    stage, not just on average across the whole dataset.
    """
    le_mod = LabelEncoder()
    mod_enc = le_mod.fit_transform(modality_labels)

    le_tp = LabelEncoder()
    tp_enc = le_tp.fit_transform(timepoint_labels)

    kbet_vals, weights = [], []
    for t in np.unique(tp_enc):
        mask = tp_enc == t
        n_t = int(mask.sum())
        emb_t = emb[mask]
        mod_t = mod_enc[mask]
        if len(np.unique(mod_t)) < 2 or n_t < k + 2:
            continue
        kbet_t = _kbet_acceptance(emb_t, mod_t, k=min(k, n_t - 1))
        kbet_vals.append(kbet_t)
        weights.append(n_t)

    if not kbet_vals:
        return {"kbet_temporal": float("nan")}

    w = np.array(weights, dtype=float) / sum(weights)
    return {"kbet_temporal": float(np.dot(kbet_vals, w))}


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

def compute_all_metrics(
    emb_src: np.ndarray,
    emb_tgt: np.ndarray,
    src_labels: np.ndarray,
    tgt_labels: np.ndarray,
    src_modality: str,
    tgt_modality: str,
    timepoint_labels=None,
    tp_src=None,
    tp_tgt=None,
    coupling: np.ndarray = None,
    label_transfer_method: str = "knn",  # "knn" or "ot"
    k: int = 15,
) -> pd.Series:
    """
    Compute all benchmark metrics and return as a pandas Series.

    Parameters
    ----------
    emb_src, emb_tgt : embeddings for source and target modalities (n_cells, d)
    src_labels, tgt_labels : cell type labels
    src_modality, tgt_modality : modality names (e.g. "rna", "protein")
    timepoint_labels : (n_cells_total,) timepoint array for joint embedding (src then tgt)
    tp_src, tp_tgt : per-modality timepoint arrays for cross-modal metrics;
                     inferred from timepoint_labels if not provided
    coupling : optional (n_src, n_tgt) transport matrix for OT-based label transfer
    label_transfer_method : "knn" or "ot"
    k : number of neighbours
    """
    results = {}

    # 1. Label transfer
    if label_transfer_method == "ot" and coupling is not None:
        lt = label_transfer_ot(coupling, src_labels, tgt_labels)
    else:
        lt = label_transfer_knn(emb_src, emb_tgt, src_labels, tgt_labels, k=k)
    results.update(lt)

    # 2. Modality mixing (joint embedding)
    emb_joint = np.concatenate([emb_src, emb_tgt], axis=0)
    mod_labels = np.array(
        [src_modality] * len(emb_src) + [tgt_modality] * len(emb_tgt)
    )
    mm = modality_mixing(emb_joint, mod_labels, k=k)
    results.update(mm)

    # 3. Temporal preservation (optional)
    if timepoint_labels is not None:
        tp = temporal_preservation(emb_joint, timepoint_labels, k=k)
        results.update(tp)

    # 4. Joint modality-temporal metrics (optional)
    if timepoint_labels is not None:
        n_src = len(emb_src)
        _tp_src = np.asarray(tp_src) if tp_src is not None else np.asarray(timepoint_labels)[:n_src]
        _tp_tgt = np.asarray(tp_tgt) if tp_tgt is not None else np.asarray(timepoint_labels)[n_src:]

        cmtp = cross_modal_temporal_purity(emb_src, emb_tgt, _tp_src, _tp_tgt, k=k)
        results.update(cmtp)

        wt_kbet = within_timepoint_modality_mixing(emb_joint, mod_labels, timepoint_labels, k=k)
        results.update(wt_kbet)

    return pd.Series(results)
