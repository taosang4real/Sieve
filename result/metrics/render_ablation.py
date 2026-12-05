import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))

import p2_aggregate as AGG
import p2_alignment_overview as OV

DATASETS = ["multiome"]
BLOCKS = {k: v for k, v in AGG.BLOCK_METRICS.items() if k != "C"}


def agg_ab_d(tidy: pd.DataFrame, version: str, **_):
    sub = tidy[tidy.version == version]
    rows = []
    for ds in DATASETS:
        sd = sub[sub.dataset == ds]
        cols = {}
        for b, keys in BLOCKS.items():
            parts = {}
            for k, direction in keys.items():
                v = AGG._scaled(sd[sd.metric == k].set_index("method").value, direction)
                if not v.empty:
                    parts[k] = v
            if parts:
                cols[b] = pd.concat(parts, axis=1).mean(axis=1)
        if not cols:
            continue
        sc = pd.DataFrame(cols)
        total = sc.mean(axis=1)
        for m in sc.index:
            rows.append({"dataset": ds, "method": m,
                         "A": sc["A"].get(m) if "A" in sc else np.nan,
                         "B": sc["B"].get(m) if "B" in sc else np.nan,
                         "D": sc["D"].get(m) if "D" in sc else np.nan,
                         "C": np.nan, "OVERALL_dyn": total.get(m)})
    return pd.DataFrame(rows), None


NAMES = ["full", "w/o OT", "w/o PHATE", "w/o detec", "w/o PHATE+detec"]

AGG.aggregate = agg_ab_d
OV.AGG.aggregate = agg_ab_d
OV.DATASETS = [("multiome", "multiome (RNA+ATAC) — ablation")]
OV.ORDER = list(NAMES)
OV.LABEL = dict(OV.LABEL); OV.LABEL.update({n: n for n in NAMES})
OV.BLOCKS = [b for b in OV.BLOCKS if not b[0].startswith("C")]
OV.AGG_COLS = [("A", "Bio"), ("B", "Modality"), ("D", "Batch"), ("OVERALL_dyn", "Total")]

sys.argv = ["render", "--csv", str(HERE / ".." / "final" / "ablation_metrics.csv"),
            "--dest", str(HERE.parent / "final")]
OV.main()