import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "lib"))

import p2_aggregate as AGG
import p2_alignment_overview as OV

DATASETS = ["cite", "multiome", "trimodal", "ablation"]
SKIP_D = {"trimodal"}


def agg(tidy, version, **_):
    sub = tidy[tidy.version == version]
    rows = []
    for ds in DATASETS:
        sd = sub[sub.dataset == ds]
        cols = {}
        for b, keys in AGG.BLOCK_METRICS.items():
            if b == "C" or (b == "D" and ds in SKIP_D):
                continue
            parts = {}
            for k, d in keys.items():
                v = AGG._scaled(sd[sd.metric == k].set_index("method").value, d)
                if not v.empty:
                    parts[k] = v
            if parts:
                cols[b] = pd.concat(parts, axis=1).mean(axis=1)
        if not cols:
            continue
        sc = pd.DataFrame(cols)
        for m in sc.index:
            rows.append({"dataset": ds, "method": m,
                         "A": sc["A"].get(m) if "A" in sc else float("nan"),
                         "B": sc["B"].get(m) if "B" in sc else float("nan"),
                         "D": sc["D"].get(m) if "D" in sc else float("nan"),
                         "C": float("nan"),
                         "OVERALL_dyn": sc.mean(axis=1).get(m)})
    return pd.DataFrame(rows), None


import pandas as pd

AGG.aggregate = agg
OV.AGG.aggregate = agg
OV.DATASETS = [("cite", "cite (RNA+ADT)"), ("multiome", "multiome (RNA+ATAC)"),
               ("trimodal", "trimodal (RNA+ATAC+MET)"), ("ablation", "ablation (multiome)")]
OV.ORDER = ["Sieve", "GLUE", "scMOD(Phase1)", "scMOD(full)", "scMRDR", "scVI",
            "MOSCOT", "Seurat-CCA", "Seurat-RPCA"]
OV.LABEL = dict(OV.LABEL)
OV.LABEL.update({"Sieve": "Sieve"})
OV.BLOCKS = [b for b in OV.BLOCKS if not b[0].startswith("C")]
OV.AGG_COLS = [("A", "Bio"), ("B", "Modality"), ("D", "Batch"), ("OVERALL_dyn", "Total")]
OV.SKIP_FAILED = {"ablation"}

sys.argv = ["render", "--csv", str(HERE if False else os.path.join(ROOT, "result", "final", "metrics_all.csv")),
            "--dest", os.path.join(ROOT, "result", "final")]
OV.main()
