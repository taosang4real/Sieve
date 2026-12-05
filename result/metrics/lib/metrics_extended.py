#!/usr/bin/env python
"""Extended benchmark metrics (v2 matrix) — see evaluation/.results/benchmark_matrics.md.

Groups
------
A  bio-conservation (cell type) : ASW, LISI(c), NMI, ARI, rare-label F1, graph connectivity
B  integration (modality/batch) : ASW(1-), LISI(i), kBET acceptance, PCR
C  temporal                     : re-uses benchmark/metrics.py (cmtp, purity, dist corr, clf, kbet_temporal)
D  dynamics                     : OT forecast W2 (+ identity/shuffle nulls), flow forward-coherence,
                                  tree-distance Spearman, pseudotime–stage Spearman

Usage
-----
python benchmark/metrics_extended.py --run <run_dir> [--model-dir <dir>]
python benchmark/metrics_extended.py --run evaluation/.results/gas_v3_20261020/gas/seed0 \
    --model-dir evaluation/.results/gas_v3_20261020/gas/seed0/gas_v3_seed0 \
    --prior-h5ad ... --tree-edges ...

Writes ``metrics_extended.csv`` into the run dir (or --out).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("SCMOD_UPSTREAM", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT / "src"))

TIME_KEY = "time_stage_merged"
MOD_KEY = "modality"
BATCH_KEY = "batch_raw"
CT_KEY = "cell_type"


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────
def _subsample(n: int, cap: int, seed: int = 0) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, cap, replace=False))


def _asw(emb: np.ndarray, labels: np.ndarray, cap: int = 20000) -> float:
    """Raw silhouette width in [-1, 1] (NaN if a single label)."""
    labels = np.asarray(labels).astype(str)
    if len(np.unique(labels)) < 2:
        return float("nan")
    idx = _subsample(len(emb), cap)
    try:
        return float(silhouette_score(emb[idx], labels[idx], metric="euclidean"))
    except Exception:
        return float("nan")


def _lisi(emb: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    """kNN-LISI (inverse Simpson over k neighbours); higher = better mixing."""
    labels = np.asarray(labels).astype(str)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(emb)
    _, idx = nn.kneighbors(emb)
    scores = []
    for row in idx[:, 1:]:
        lab = labels[row]
        _, counts = np.unique(lab, return_counts=True)
        p = counts / counts.sum()
        scores.append(1.0 / float((p ** 2).sum()))
    return float(np.mean(scores))


def _knn_purity(emb: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    labels = np.asarray(labels).astype(str)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(emb)
    _, idx = nn.kneighbors(emb)
    return float((labels[idx[:, 1:]] == labels[:, None]).mean())


def _graph_connectivity(emb: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    """Mean fraction of a label's cells in the largest connected component."""
    import scipy.sparse as sp

    labels = np.asarray(labels).astype(str)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(emb)
    _, idx = nn.kneighbors(emb)
    n = len(emb)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].ravel()
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    vals, weights = [], []
    for lab in np.unique(labels):
        sel = np.where(labels == lab)[0]
        if len(sel) < 3:
            continue
        sub = A[sel][:, sel]
        ncomp, comp = _connected_components(sub)
        if ncomp == 0:
            continue
        vals.append(comp.max() / len(sel))
        weights.append(len(sel))
    return float(np.average(vals, weights=weights)) if vals else float("nan")


def _connected_components(A) -> tuple[int, np.ndarray]:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n, comp = connected_components(A, directed=False)
    return int(n), np.bincount(comp)[comp]


def _pcr(emb: np.ndarray, batch: np.ndarray) -> float:
    """Principal component regression: sum_i var_explained_i * R2(batch ~ PC_i)."""
    batch = np.asarray(batch).astype(str)
    X = emb - emb.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = (S ** 2) / (S ** 2).sum()
    PCs = U * S
    uniq = np.unique(batch)
    if len(uniq) < 2:
        return float("nan")
    # design matrix: one-hot (drop first)
    D = np.stack([(batch == u).astype(float) for u in uniq[1:]], axis=1)
    total = 0.0
    for i in range(PCs.shape[1]):
        y = PCs[:, i]
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        resid = y - D @ beta
        ss_res = float((resid ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        total += float(var[i]) * max(r2, 0.0)
    return total


def _rare_label_f1(emb: np.ndarray, labels: np.ndarray, n_types: int, rare_frac: float = 0.05) -> dict:
    """Best-F1 of rare labels over a small KMeans cluster sweep (Leiden proxy)."""
    labels = np.asarray(labels).astype(str)
    freq = pd.Series(labels).value_counts(normalize=True)
    rare = set(freq[freq <= rare_frac].index)
    if not rare:
        return {"rare_f1": float("nan"), "rare_f1_all_labels": float("nan"), "n_rare_labels": 0}
    best = {lab: 0.0 for lab in np.unique(labels)}
    for k in sorted({max(2, n_types), max(2, int(n_types * 1.3)), max(2, int(n_types * 0.7))}):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(emb)
        for lab in np.unique(labels):
            y_true = labels == lab
            best_f1 = max(float(f1_score(y_true, km == c, average="binary")) for c in range(k))
            best[lab] = max(best[lab], best_f1)
    rare_scores = [best[l] for l in rare]
    return {
        "rare_f1": float(np.mean(rare_scores)),
        "rare_f1_all_labels": float(np.mean(list(best.values()))),
        "n_rare_labels": len(rare),
    }


# ─────────────────────────────────────────────────────────────────────────────
# groups A–C
# ─────────────────────────────────────────────────────────────────────────────
def embedding_metrics(emb, obs, k: int = 15, celltype_scope: str = "auto") -> dict:
    out = {}
    labels = obs[CT_KEY].astype(str).values if CT_KEY in obs else None
    modality = obs[MOD_KEY].astype(str).values if MOD_KEY in obs else None
    batch = obs[BATCH_KEY].astype(str).values if BATCH_KEY in obs else None
    tp = obs[TIME_KEY].astype(str).values if TIME_KEY in obs else None

    # ---- A: bio-conservation (only on cells with real annotation) ----
    if labels is not None:
        known = ~pd.isna(obs[CT_KEY]).values if CT_KEY in obs else np.ones(len(emb), bool)
        if celltype_scope == "rna" and modality is not None:
            known &= modality == "rna"
        if known.sum() > 50:
            e, lab = emb[known], labels[known]
            out["n_cells_celltype"] = int(known.sum())
            out["celltype_ASW"] = _asw(e, lab)
            out["celltype_ASW_scaled"] = (out["celltype_ASW"] + 1) / 2
            out["celltype_LISI"] = _lisi(e, lab, k=k)
            out["celltype_knn_purity"] = _knn_purity(e, lab, k=k)
            n_types = len(np.unique(lab))
            km = KMeans(n_clusters=n_types, n_init=10, random_state=0).fit_predict(e)
            out["kmeans_NMI"] = float(normalized_mutual_info_score(lab, km))
            out["kmeans_ARI"] = float(adjusted_rand_score(lab, km))
            out["graph_connectivity"] = _graph_connectivity(e, lab, k=k)
            out.update(_rare_label_f1(e, lab, n_types))
            # stage-conditioned cell-type discrimination (see
            # benchmark/metrics_celltype_discrimination.py): separates "a few
            # types collapsed" from "every stage is a mixture".
            if tp is not None:
                try:
                    from metrics_celltype_discrimination import celltype_discrimination

                    cd = celltype_discrimination(e, lab, tp[known], k=k, sil_subsample=4000)
                    for _k in ("ct_purity_stage_mean", "ct_purity_stage_min",
                               "ct_sil_stage_mean", "ct_sil_stage_min",
                               "ct_absorption_mean", "ct_entropy_norm"):
                        out[_k] = cd[_k]
                except Exception as exc:  # noqa: BLE001
                    out["ct_disc_error"] = str(exc)[:120]

    # ---- C0: time separation vs within-timepoint spread ----
    if tp is not None:
        from itertools import combinations
        uniq = sorted(set(tp.tolist()), key=lambda x: (float(x) if x.replace(".", "").isdigit() else x))
        if len(uniq) > 1:
            cent = {t: emb[tp == t].mean(0) for t in uniq}
            between = np.mean([np.linalg.norm(cent[a] - cent[b]) for a, b in combinations(uniq, 2)])
            within = np.mean([np.linalg.norm(emb[tp == t] - cent[t], axis=1).mean() for t in uniq])
            out["tp_separation_ratio"] = float(between / within) if within > 0 else float("nan")

    # ---- B: integration ----
    if modality is not None and len(np.unique(modality)) > 1:
        a = _asw(emb, modality)
        out["modality_ASW"] = a
        out["modality_ASW_mixing"] = 1 - (a + 1) / 2
        out["modality_LISI"] = _lisi(emb, modality, k=k)
    if batch is not None and len(np.unique(batch)) > 1:
        a = _asw(emb, batch)
        out["batch_ASW"] = a
        out["batch_ASW_mixing"] = 1 - (a + 1) / 2
        out["batch_LISI"] = _lisi(emb, batch, k=k)
        out["batch_PCR"] = _pcr(emb, batch)
    return out


def temporal_metrics(emb, obs, k: int = 15) -> dict:
    """Re-use the existing suite for temporal + cmtp metrics."""
    from metrics import cross_modal_temporal_purity, temporal_preservation, within_timepoint_modality_mixing

    out = {}
    if TIME_KEY not in obs:
        return out
    tp = obs[TIME_KEY].astype(str).values
    modality = obs[MOD_KEY].astype(str).values
    out.update(temporal_preservation(emb, tp, k=k))
    if len(np.unique(modality)) > 1:
        src = modality == "rna"
        for m in np.unique(modality):
            if m == "rna":
                continue
            tgt = modality == m
            cm = cross_modal_temporal_purity(emb[src], emb[tgt], tp[src], tp[tgt], k=k)
            out.update({f"cmtp_{m}": cm["cmtp"], f"cmtp_{m}_src2tgt": cm["cmtp_src2tgt"],
                        f"cmtp_{m}_tgt2src": cm["cmtp_tgt2src"]})
            break
        out.update(within_timepoint_modality_mixing(emb, modality, tp, k=k))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# group D: dynamics
# ─────────────────────────────────────────────────────────────────────────────
def _load_fnet(model_dir: Path, latent_dim=20, hidden=128, device="cuda"):
    import torch
    from DeepRUOT.models import FNet

    f = FNet(in_out_dim=latent_dim, hidden_dim=hidden, n_hiddens=3, activation="Tanh").to(device)
    f.load_state_dict(torch.load(model_dir / "f_net_final.pt", map_location=device))
    f.eval()
    return f


def _drift(f_net, z, tp, device="cuda"):
    import torch

    with torch.no_grad():
        zb = torch.tensor(z, dtype=torch.float32, device=device)
        tb = torch.tensor(np.asarray(tp, dtype=np.float32), device=device).view(-1, 1)
        return f_net.v_net(tb, zb).float().cpu().numpy()


def _push(f_net, z, t0, t1, device="cuda", steps=4):
    """RK4 integration of dz/dt = v(t, z) from t0 to t1."""
    zz = z.astype(np.float32).copy()
    dt = (t1 - t0) / steps
    for _ in range(steps):
        k1 = _drift(f_net, zz, np.full(len(zz), t0), device)
        k2 = _drift(f_net, zz + 0.5 * dt * k1, np.full(len(zz), t0 + 0.5 * dt), device)
        k3 = _drift(f_net, zz + 0.5 * dt * k2, np.full(len(zz), t0 + 0.5 * dt), device)
        k4 = _drift(f_net, zz + dt * k3, np.full(len(zz), t0 + dt), device)
        zz = zz + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t0 += dt
    return zz


def _push_time(f_net, z, t_start, t_end, device="cuda", steps=4):
    """Push with a per-cell start time (used for the time-conditioning null)."""
    zz = z.astype(np.float32).copy()
    t = np.asarray(t_start, dtype=np.float32).copy()
    dt = (float(t_end) - t) / steps
    for _ in range(steps):
        k1 = _drift(f_net, zz, t, device)
        k2 = _drift(f_net, zz + 0.5 * dt[:, None] * k1, t + 0.5 * dt, device)
        k3 = _drift(f_net, zz + 0.5 * dt[:, None] * k2, t + 0.5 * dt, device)
        k4 = _drift(f_net, zz + dt[:, None] * k3, t + dt, device)
        zz = zz + dt[:, None] / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + dt
    return zz


def _w2(X, Y, cap=500, seed=0, p=None):
    """Canonical W2 (2026-10-22 固化): exact EMD on squared Euclidean costs, no cap.

    Delegates to ``benchmark/w2_exact.wdist``.  The previous entropic Sinkhorn +
    500-cell cap + per-pair cost normalisation is retired — it changed the units
    and made absolute values incomparable.
    """
    from w2_exact import wdist

    return float(wdist(X, Y, p=2 if p is None else p))


def dynamics_metrics(emb, obs, model_dir: Path, prior_h5ad: Path | None, tree_edges: Path | None,
                     device="cuda", seed=0) -> dict:
    out = {}
    tp = obs[TIME_KEY].astype(str).values
    stages = sorted(pd.unique(tp), key=lambda s: (float(s) if s.replace(".", "").isdigit() else s))
    f_net = _load_fnet(model_dir, device=device)

    rows = []
    for i in range(len(stages) - 1):
        s0, s1 = stages[i], stages[i + 1]
        z0, z1 = emb[tp == s0], emb[tp == s1]
        if len(z0) < 20 or len(z1) < 20:
            continue
        zhat = _push(f_net, z0, float(s0), float(s1), device=device)
        w2_fc = _w2(zhat, z1, seed=seed)
        w2_id = _w2(z0, z1, seed=seed)
        # null: same field, but time labels scrambled -> tests whether the
        # *time conditioner* matters (a point permutation would be a no-op)
        rng = np.random.default_rng(seed)
        t_rand = rng.uniform(float(s0), float(s1), size=len(z0)).astype(np.float32)
        z_rand = _push_time(f_net, z0, t_rand, float(s1), device=device)
        w2_null = _w2(z_rand, z1, seed=seed)
        rows.append({"pair": f"{s0}->{s1}", "w2_forecast": w2_fc, "w2_identity": w2_id,
                     "w2_time_scrambled": w2_null, "gain_vs_identity": w2_id - w2_fc,
                     "rel_gain": (w2_id - w2_fc) / w2_id if w2_id > 0 else np.nan})
    if rows:
        df = pd.DataFrame(rows)
        out["ot_w2_forecast_mean"] = float(df.w2_forecast.mean())
        out["ot_w2_identity_mean"] = float(df.w2_identity.mean())
        out["ot_w2_time_scrambled_mean"] = float(df.w2_time_scrambled.mean())
        out["ot_w2_gain_mean"] = float(df.gain_vs_identity.mean())
        out["ot_w2_rel_gain_mean"] = float(df.rel_gain.mean())
        out["_ot_pairs"] = df.to_dict("records")

    # flow forward-coherence
    v = _drift(f_net, emb, tp.astype(float), device)
    nn = NearestNeighbors(n_neighbors=min(100, len(emb))).fit(emb)
    _, nbr = nn.kneighbors(emb)
    cos = []
    for i in range(len(emb)):
        ns = tp[nbr[i]]
        if not ((ns > tp[i]).any() and (ns < tp[i]).any()):
            continue
        d = emb[nbr[i][ns > tp[i]]].mean(0) - emb[nbr[i][ns < tp[i]]].mean(0)
        denom = np.linalg.norm(d) * np.linalg.norm(v[i])
        if denom > 0:
            cos.append(float(d @ v[i] / denom))
    if cos:
        cos = np.array(cos)
        out["flow_cos_median"] = float(np.median(cos))
        out["flow_forward_frac"] = float((cos > 0).mean())
        out["flow_n_cells"] = int(len(cos))

    # tree-distance Spearman (needs prior clusters + tree)
    if prior_h5ad and tree_edges:
        try:
            import networkx as nx
            from scipy.spatial.distance import pdist, squareform
            from scipy.stats import spearmanr

            cl = obs.get("model_prior_cluster")
            if cl is not None:
                cl = pd.Series(np.asarray(cl).astype(str))
                e = pd.read_csv(tree_edges, sep="\t")
                G = nx.Graph()
                for _, r in e.iterrows():
                    G.add_edge(r.source, r.target)
                nodes = [n for n in G.nodes if (cl == n).sum() >= 15]
                if len(nodes) > 4:
                    C = np.vstack([emb[(cl == n).values].mean(0) for n in nodes])
                    D = squareform(pdist(C))
                    sp = dict(nx.all_pairs_shortest_path_length(G))
                    td = np.array([[sp[a].get(b, np.nan) for b in nodes] for a in nodes])
                    iu = np.triu_indices(len(nodes), 1)
                    ok = ~np.isnan(td[iu])
                    out["tree_spearman"] = float(spearmanr(td[iu][ok], D[iu][ok])[0])
                    out["tree_n_nodes"] = len(nodes)

                    # Stage-controlled readout.  ``tree_spearman`` compares tree
                    # path length with *Euclidean* centroid distance, but the
                    # latent's dominant axis is radial (pseudotime) — here
                    # r(latent distance, |Δstage|) = 0.835, so clusters adjacent in
                    # the tree yet far apart in stage get pushed apart.  Partialling
                    # |Δstage| out removes that axis and isolates the branch
                    # geometry the tree prior shapes.  On GAS this flips the sign in
                    # all 7 ablated arms (baseline raw −0.234 → partial +0.098); see
                    # ``benchmark/tree_geometry_probe.py``.
                    # NOTE: the partial must be r(T, D | stage), i.e.
                    #   (rTD − rTs·rDs) / sqrt((1 − rTs²)(1 − rDs²)).
                    # An earlier version wrote (rTs − rDs·rTD)/sqrt((1−rDs²)(1−rTD²)),
                    # which is r(T, stage | D) and gave −0.272 instead of +0.098.
                    tp_num = pd.to_numeric(obs[TIME_KEY], errors="coerce").values.astype(float)
                    stage = np.array([np.nanmean(tp_num[(cl == n).values]) for n in nodes])
                    dstage = np.abs(stage[:, None] - stage[None, :])[iu][ok]
                    T, Dp = td[iu][ok], D[iu][ok]
                    if np.nanstd(dstage) > 0 and len(T) > 5:
                        rTD = float(spearmanr(T, Dp)[0])
                        rTs = float(spearmanr(T, dstage)[0])
                        rDs = float(spearmanr(Dp, dstage)[0])
                        # rank-residual form (numerically stable, identical to the
                        # closed form here: +0.0996 vs +0.0976)
                        rk = lambda v: pd.Series(np.asarray(v, float)).rank().values  # noqa: E731
                        A = np.column_stack([np.ones_like(dstage), rk(dstage)])
                        res_t = rk(T) - A @ np.linalg.lstsq(A, rk(T), rcond=None)[0]
                        res_d = rk(Dp) - A @ np.linalg.lstsq(A, rk(Dp), rcond=None)[0]
                        out["tree_spearman_partial"] = float(spearmanr(res_t, res_d)[0])
                        out["tree_partial_closed_form"] = float(
                            (rTD - rTs * rDs) / np.sqrt((1 - rTs ** 2) * (1 - rDs ** 2))
                        )
                        out["tree_dist_dstage_rho"] = rDs
                        out["tree_dstage_rho"] = rTs
        except Exception as exc:  # noqa: BLE001
            out["tree_spearman_error"] = str(exc)[:120]
    return out


# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir containing latent_only.h5ad")
    ap.add_argument("--max-cells", type=int, default=0,
                    help="stratified (modality x time) subsample for metric computation; "
                         "0 = all cells.  cite must use 30000 to match the baselines.")
    ap.add_argument("--latent", default="only", choices=["only", "phase1"],
                    help="'only' = latent_only.h5ad (after phase2/alt); "
                         "'phase1' = latent_phase1.h5ad (= end of Phase 1, i.e. the "
                         "scMOD Phase-1 representation this task benchmarks)")
    ap.add_argument("--model-dir", default=None, help="dir with f_net_final.pt (enables dynamics metrics)")
    ap.add_argument("--prior-h5ad", default=None)
    ap.add_argument("--tree-edges", default=None)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--celltype-scope", default="auto", choices=["auto", "rna"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    run = Path(args.run)
    lat_name = "latent_phase1.h5ad" if args.latent == "phase1" else "latent_only.h5ad"
    adata = ad.read_h5ad(run / lat_name)
    emb = np.asarray(adata.obsm["latent_shared"], dtype=np.float32)
    obs = adata.obs.reset_index(drop=True)
    if args.max_cells and len(emb) > args.max_cells:
        n_max, rng = args.max_cells, np.random.default_rng(0)
        key = obs["modality"].astype(str) + "|" + obs[TIME_KEY].astype(str)
        parts = []
        for _, ii in obs.groupby(key, observed=True).indices.items():
            q = min(max(1, int(round(n_max * len(ii) / len(obs)))), len(ii))
            parts.append(rng.choice(ii, size=q, replace=False))
        idx = np.sort(np.concatenate(parts))
        emb, obs = emb[idx], obs.iloc[idx].reset_index(drop=True)
        print(f"[subsample] {len(adata)} -> {len(emb)} cells (stratified by modality x time)")
    print(f"{run.name}: {emb.shape[0]} cells, latent {emb.shape[1]}")

    res = {"run": str(run.name)}
    res.update(embedding_metrics(emb, obs, k=args.k, celltype_scope=args.celltype_scope))
    res.update(temporal_metrics(emb, obs, k=args.k))
    if args.model_dir:
        mdir = Path(args.model_dir)
        if mdir.is_dir() and (mdir / "f_net_final.pt").exists():
            dyn = dynamics_metrics(
                emb, obs, mdir,
                Path(args.prior_h5ad) if args.prior_h5ad else None,
                Path(args.tree_edges) if args.tree_edges else None,
                device=args.device,
            )
            pairs = dyn.pop("_ot_pairs", [])
            res.update(dyn)
            if pairs:
                pd.DataFrame(pairs).to_csv(run / "ot_forecast_pairs.csv", index=False)
        else:
            print(f"[warn] no f_net_final.pt under {mdir}")

    out = Path(args.out) if args.out else run / "metrics_extended.csv"
    pd.DataFrame([res]).to_csv(out, index=False)
    print(f"[ok] {out}  ({time.time()-t0:.1f}s, {len(res)} fields)")
    for k, v in res.items():
        if isinstance(v, float):
            print(f"  {k:28s} {v:.4f}")


if __name__ == "__main__":
    main()
