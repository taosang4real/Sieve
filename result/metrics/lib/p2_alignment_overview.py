#!/usr/bin/env python
"""p2 对齐全景 · 22 指标 × 8 模型的排名总览（ALIGN-32）.

版式（作者给的参考图）:
  * 列 = 21 个指标（A/B/C/D 四块，块有底色带 + 加粗块名）+ 末尾 5 列汇总分；
  * 行 = 大行 = 数据集（cite / multiome / trimodal），小行 = 模型；
  * 格 = 气泡：**大小与颜色深浅都编码名次**（1 最大最深），1/2 名把数字写进气泡；
  * 汇总格 = 浅灰底槽 + 深蓝条（条长 ∝ 0–1 分值）+ 右端名次；
  * 无定义（trimodal 的 batch，与 timepoint 1:1）= 一条灰斜杠 + 列头 `no batch`；
  * 跑不出来的模型**留行**、沉到该数据集最后，写 `Failed — 原因`。

数据 = `p2_wtp_20261030/tables/p2_wtp_22.csv` 的 wtp 口径（与三线表 ALIGN-17/21/23 同一份数），
汇总分用 `p2_aggregate.aggregate(..., "wtp")`。

用法::

    python benchmark/p2_alignment_overview.py            # 写进图库并登记
    python benchmark/p2_alignment_overview.py --dest /tmp/x  # 只出图（调版式）
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from build_p2_alignment import BLOCKS  # noqa: E402
import p2_aggregate as AGG  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RES = Path(os.environ.get("SCMOD_UPSTREAM", str(Path(__file__).resolve().parent)))
CSV = RES / "p2_wtp_20261030/tables/p2_wtp_22.csv"

DATASETS = [("cite", "cite (RNA+ADT)"), ("multiome", "multiome (RNA+ATAC)"),
            ("trimodal", "trimodal (RNA+ATAC+MET)")]
ORDER = ["scMODv3", "scMOD(Phase1)", "scMOD(full)", "GLUE", "scMRDR", "scVI", "MOSCOT",
         "Seurat-CCA", "Seurat-RPCA"]
LABEL = {"scMODv3": "Sieve",
         "scMOD(Phase1)": "scMOD P1", "scMOD(full)": "scMOD full",
         "Seurat-CCA": "Seurat CCA", "Seurat-RPCA": "Seurat RPCA"}
SHORT = {
    "celltype_ASW_scaled": "ASW", "celltype_LISI": "LISI\u2193",
    "celltype_knn_purity": "kNN", "kmeans_NMI": "NMI", "kmeans_ARI": "ARI",
    "rare_f1": "rareF1", "graph_conn_celltype": "graphCT",
    "silhouette_modality": "sil\u2193", "silhouette_modality_mixing": "silMix",
    "ilisi_modality": "iLISI", "kbet_modality": "kBET",
    "graph_conn_modality": "graphMod", "pcr_modality": "PCR\u2193",
    "cmtp": "cmtp", "cmtp_src2tgt": "cmtpS\u2192T", "cmtp_tgt2src": "cmtpT\u2192S",
    "temporal_knn_purity": "tPurity", "temporal_dist_corr": "tCorr",
    "temporal_clf_acc": "tAcc", "batch_LISI": "bLISI", "batch_PCR": "bPCR\u2193",
}
DROP = {"kbet_temporal"}
FAIL_COL = "#c0392b"
SLASH_COL = "0.42"          # 无定义斜杠：与表内灰字同调，不用红
BASE = {"A": "#2f5c8f", "B": "#b4613c", "C": "#3f7a52", "D": "#6b5f96"}
TINT = {"A": "#eaeff6", "B": "#f9eee7", "C": "#eaf2ec", "D": "#f0edf7", "E": "#ededed"}
REASON = {
    ("cite", "Seurat-CCA"): "Failed \u2014 not supported (75 shared features, irlba non-convergent)",
    ("cite", "Seurat-RPCA"): "Failed \u2014 not scored (30k gene-mapped run, subsample unrecoverable)",
    ("trimodal", "GLUE"): "Failed \u2014 unstable at 3 modalities",
    ("trimodal", "MOSCOT"): "Failed \u2014 not supported (2-modality method)",
    ("trimodal", "Seurat-CCA"): "Failed \u2014 not converged (no reduction produced)",
}
#: 只在某个数据集上被降采样过的方法（数字不可与同列其它方法逐位比）
DOWNSAMPLED = {("cite", "MOSCOT"): "MOSCOT (20k)"}
SKIP_FAILED = set()
AGG_COLS = [("A", "Bio"), ("B", "Modality"), ("C", "Temporal"), ("D", "Batch"),
            ("OVERALL_dyn", "Total")]

P = dict(label_w=1.52, col_w=0.188, pad=0.07, right=0.14,
         band_y=0.11, band_h=0.20, gap_band=0.055, gap_agg=0.10,
         group_row=0.215, row=0.158, group_gap=0.065,
         fs_label=5.9, fs_col=5.1, fs_group=6.5, fs_block=6.1, fs_leg=5.4,
         fs_why=4.9, fs_box=4.8, dmin=3.1, dmax=7.0, shade_max=0.62)


def shade(hex_col, t):
    c = np.array([int(hex_col[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(c + (1 - c) * t)


def load():
    d = pd.read_csv(CSV)
    d = d[d.version == "wtp"]
    cols = []
    for bname, items in BLOCKS:
        for k, direc, _desc in items:
            if k in DROP:
                continue
            cols.append((k, direc, bname[0]))
    gc = [c for c in cols if c[0] == "graph_conn_celltype"][0]
    cols = [c for c in cols if c[0] != "graph_conn_celltype"]
    a_end = max(i for i, c in enumerate(cols) if c[2] == "A")
    cols.insert(a_end + 1, gc)
    agg, _cov = AGG.aggregate(pd.read_csv(CSV), "wtp")
    return d, cols, agg


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=None, help="只出图到该目录，不登记")
    ap.add_argument("--csv", default=None, help="override the source tidy csv")
    args = ap.parse_args()
    if args.csv:
        global CSV
        CSV = Path(args.csv)
    style.apply()
    d, cols, agg = load()
    metrics = [c[0] for c in cols]
    direction = {c[0]: c[1] for c in cols}
    block_of = {c[0]: c[2] for c in cols}
    n_metric = len(metrics)
    n_col = n_metric + len(AGG_COLS)

    table = {}
    for ds, _ in DATASETS:
        s = d[d.dataset == ds]
        table[ds] = {m: dict(zip(g.metric, g.value)) for m, g in s.groupby("method")}
    aggt = {ds: agg[agg.dataset == ds].set_index("method") for ds, _ in DATASETS}

    lab_in = max(len(SHORT[k]) for k in metrics) * 0.56 * P["fs_col"] / 72 * 0.72 + 0.04
    rule_y = P["band_y"] + P["band_h"] + P["gap_band"] + lab_in
    fig_w = (P["label_w"] + P["col_w"] * n_metric + P["col_w"] * 1.55 * len(AGG_COLS)
             + P["pad"] + P["right"])
    body = sum(P["group_row"] + len(ORDER) * P["row"] + P["group_gap"] for _ in DATASETS)
    fig_h = rule_y + 0.10 + body + 0.36

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    x_lab = P["pad"] / fig_w
    x0 = (P["label_w"] + P["pad"]) / fig_w
    gap = P["gap_agg"] / fig_w
    pitch_m = P["col_w"] / fig_w
    pitch_a = P["col_w"] * 1.55 / fig_w       # 汇总列要放得下"条 + 名次"
    xs = [x0 + pitch_m * (i + 0.5) for i in range(n_metric)]
    xa0 = x0 + pitch_m * n_metric + gap
    xa = [xa0 + pitch_a * (i + 0.5) for i in range(len(AGG_COLS))]

    def F(y_in):
        return 1 - y_in / fig_h

    # ---------- 列头：4 个指标块 + 1 个汇总块
    start = 0
    for i in range(1, n_metric + 1):
        if i == n_metric or block_of[metrics[i]] != block_of[metrics[start]]:
            b = block_of[metrics[start]]
            xl = xs[start] - pitch_m / 2 - 0.002
            xr = xs[i - 1] + pitch_m / 2 + 0.002
            ax.add_patch(Rectangle((xl, F(P["band_y"] + P["band_h"])), xr - xl,
                                   P["band_h"] / fig_h, transform=ax.transAxes,
                                   facecolor=TINT[b], edgecolor="none"))
            name = {bb[0][0]: bb[0].split("  ")[-1] for bb in BLOCKS}[b]
            ax.text((xl + xr) / 2, F(P["band_y"] + 0.145), name, ha="center",
                    va="baseline", fontsize=P["fs_block"], fontweight="bold")
            start = i
    xl = xa[0] - pitch_a / 2 - 0.002
    xr = xa[-1] + pitch_a / 2 + 0.002
    ax.add_patch(Rectangle((xl, F(P["band_y"] + P["band_h"])), xr - xl,
                           P["band_h"] / fig_h, transform=ax.transAxes,
                           facecolor=TINT["E"], edgecolor="none"))
    ax.text((xl + xr) / 2, F(P["band_y"] + 0.145), "Aggregate score", ha="center",
            va="baseline", fontsize=P["fs_block"], fontweight="bold")

    for j, k in enumerate(metrics):
        ax.text(xs[j] - 0.004, F(rule_y - 0.030), SHORT[k], rotation=45, ha="left",
                va="bottom", rotation_mode="anchor", fontsize=P["fs_col"], color="0.12")
    for j, (_key, lab) in enumerate(AGG_COLS):
        ax.text(xa[j] - 0.004, F(rule_y - 0.030), lab, rotation=45, ha="left",
                va="bottom", rotation_mode="anchor", fontsize=P["fs_col"],
                color="0.12", fontweight="bold" if lab == "Total" else "normal")
    ax.plot([0.004, 0.996], [F(rule_y)] * 2, color="black", lw=1.0, clip_on=False,
            solid_capstyle="butt")

    # ---------- 行
    cmap = plt.get_cmap("Blues")
    y = rule_y + 0.10
    for gi, (ds, dlabel) in enumerate(DATASETS):
        blk_h = P["group_row"] + P["row"] * len(ORDER)
        ax.add_patch(Rectangle((0.004, F(y + blk_h)), 0.992, blk_h / fig_h,
                               transform=ax.transAxes,
                               facecolor="0.960" if gi % 2 == 0 else "0.978",
                               edgecolor="none"))
        y += P["group_row"] * 0.60
        ax.text(x_lab, F(y), dlabel, fontsize=P["fs_group"], fontweight="bold",
                va="baseline")
        if ds == "trimodal":                  # batch 与 timepoint 1:1，整块无定义
            ax.text((xs[n_metric - 2] + xs[n_metric - 1]) / 2, F(y), "no batch",
                    ha="center", fontsize=5.2, color=SLASH_COL, style="italic",
                    va="baseline")
        y += P["group_row"] * 0.40
        present = [m for m in ORDER if m in table[ds]]
        failed = [] if ds in SKIP_FAILED else [m for m in ORDER if m not in table[ds]]
        for m in present + failed:
            y += P["row"]
            ok = m in table[ds]
            label = DOWNSAMPLED.get((ds, m), LABEL.get(m, m))
            ax.text(x_lab + 0.012, F(y - 0.046), label, fontsize=P["fs_label"],
                    fontweight="bold" if (ok and m.startswith("scMOD")) else "normal",
                    color="0.10" if ok else "0.45", va="baseline")
            if not ok:
                why = REASON.get((ds, m), "Failed \u2014 not run")
                head, _, tail = why.partition(" \u2014 ")
                ax.text(x0 + 0.004, F(y - 0.052), head, fontsize=P["fs_why"],
                        color=FAIL_COL, fontweight="bold", style="italic", va="center")
                ax.text(x0 + 0.004 + len(head) * 0.0042 + 0.012, F(y - 0.052), tail,
                        fontsize=P["fs_why"], color="0.42", style="italic", va="center")
                continue
            for j, k in enumerate(metrics):
                v = table[ds][m].get(k, np.nan)
                if not np.isfinite(v):
                    continue
                vals = [table[ds][mm].get(k, np.nan) for mm in present]
                fin = [x for x in vals if np.isfinite(x)]
                rank = 1 + sum(1 for x in fin
                               if (x > v if direction[k] > 0 else x < v))
                n = len(fin)
                frac = (n - rank) / max(n - 1, 1)
                dia = P["dmin"] + (P["dmax"] - P["dmin"]) * frac
                col = shade(BASE[block_of[k]], (1 - frac) * P["shade_max"])
                ax.scatter([xs[j]], [F(y - 0.052)], s=dia ** 2, color=col,
                           linewidths=0.35, edgecolors="white" if rank == 1 else "none",
                           zorder=3)
                if rank <= 2:
                    ax.text(xs[j], F(y - 0.052), str(rank), ha="center", va="center",
                            fontsize=4.4, color="white", zorder=4)
            # trimodal 的 batch 列：整块无定义 → 红斜杠（不是缺数据）
            if ds == "trimodal":
                for j in (n_metric - 2, n_metric - 1):
                    cw = pitch_m * 0.80
                    xl = xs[j] - cw / 2
                    hh = P["row"] * 0.30 / fig_h
                    yc = F(y - 0.052)
                    ax.plot([xl + cw * 0.10, xl + cw * 0.90], [yc - hh, yc + hh],
                            color=SLASH_COL, lw=1.1, clip_on=False,
                            solid_capstyle="round", zorder=4)
            if m in aggt[ds].index:
                a_row = aggt[ds].loc[m]
                for j, (key, _lab) in enumerate(AGG_COLS):
                    if key not in aggt[ds].columns:
                        continue
                    val = a_row[key]
                    if not np.isfinite(val):
                        if ds == "trimodal" and key == "D":
                            cw = pitch_a * 0.62
                            xl = xa[j] - cw / 2
                            hh = P["row"] * 0.30 / fig_h
                            yc = F(y - 0.052)
                            ax.plot([xl + cw * 0.08, xl + cw * 0.92], [yc - hh, yc + hh],
                                    color=SLASH_COL, lw=1.1, clip_on=False,
                                    solid_capstyle="round", zorder=4)
                        continue
                    peers = [aggt[ds].loc[mm, key] for mm in present
                             if mm in aggt[ds].index and np.isfinite(aggt[ds].loc[mm, key])]
                    rk = 1 + sum(1 for x in peers if x > val)
                    # 条长 ∝ 分值（0–1），名次写在条的右端
                    xl = xa[j] - pitch_a * 0.46
                    wmax = pitch_a * 0.66
                    h = P["row"] * 0.46
                    y0 = F(y - 0.052) - h / 2 / fig_h
                    ax.add_patch(Rectangle((xl, y0), wmax, h / fig_h,
                                           transform=ax.transAxes, facecolor="0.93",
                                           edgecolor="none"))
                    ax.add_patch(Rectangle((xl, y0), wmax * float(val), h / fig_h,
                                           transform=ax.transAxes,
                                           facecolor=cmap(0.35 + 0.55 * float(val)),
                                           edgecolor="none"))
                    ax.text(xa[j] + pitch_a * 0.47, F(y - 0.052), str(rk), ha="right",
                            va="center", fontsize=4.7,
                            color="0.10" if rk == 1 else "0.45",
                            fontweight="bold" if rk == 1 else "normal")
        y += P["group_gap"]

    # ---------- 图例
    ly = y + 0.13
    ax.text(x_lab, F(ly + 0.075), "rank", fontsize=P["fs_block"], va="baseline")
    cx = x_lab + 0.085
    nmax = max(len(table[ds]) for ds, _ in DATASETS)
    for r in range(1, nmax + 1):
        frac = (nmax - r) / (nmax - 1)
        dia = P["dmin"] + (P["dmax"] - P["dmin"]) * frac
        ax.scatter([cx], [F(ly + 0.055)], s=dia ** 2,
                   color=shade("#4a4a4a", (1 - frac) * 0.55), linewidths=0)
        ax.text(cx + 0.020, F(ly + 0.055), str(r), fontsize=P["fs_leg"],
                va="center", ha="left", color="0.25")
        cx += 0.058
    ax.text(cx + 0.03, F(ly + 0.055), "darker = better", fontsize=P["fs_leg"],
            va="center", ha="left", color="0.35")

    kw = dict(prefix="ALIGN", number=32, audit_first=False,
              title="多组学对齐 · 22 指标排名气泡总览（per-timepoint）",
              note="气泡大小/深浅=名次；末尾汇总=条长与名次；斜杠=无定义；Failed 行写原因")
    if args.dest:
        out = Path(args.dest)
        out.mkdir(parents=True, exist_ok=True)
        print("ok ->", style.save(fig, "alignment_rank_overview", dest=out,
                                  register=False, **kw))
    else:
        print("ok ->", style.save(fig, "alignment_rank_overview", **kw))


if __name__ == "__main__":
    main()
