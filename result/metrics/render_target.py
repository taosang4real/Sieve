import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))

import p2_aggregate as AGG
import p2_alignment_overview as OV

DATASETS = ["cite", "multiome", "trimodal"]
BLOCKS = {k: v for k, v in AGG.BLOCK_METRICS.items() if k != "C"}


def agg_ab_d(tidy: pd.DataFrame, version: str, **_):
    sub = tidy[tidy.version == version]
    rows = []
    for ds in DATASETS:
        sd = sub[sub.dataset == ds]
        cols = {}
        for b, keys in BLOCKS.items():
            if ds == "trimodal" and b == "D":
                continue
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
                         "C": np.nan,
                         "OVERALL_dyn": total.get(m)})
    return pd.DataFrame(rows), None


AGG.aggregate = agg_ab_d
OV.AGG.aggregate = agg_ab_d
OV.BLOCKS = [b for b in OV.BLOCKS if not b[0].startswith("C")]
OV.ORDER = ["Sieve"] + [m for m in OV.ORDER
            if m not in ("scMOD(Phase1)", "scMOD(full)", "GLUE", "scMODv3")]
OV.AGG_COLS = [("A", "Bio"), ("B", "Modality"), ("D", "Batch"), ("OVERALL_dyn", "Total")]

sys.argv = ["render", "--csv", str(HERE / ".." / "final" / "metrics.csv"),
            "--dest", str(HERE.parent / "final")]
OV.main()