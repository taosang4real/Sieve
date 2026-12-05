import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "lib"))
sys.path.insert(0, ROOT)

import build_p2_alignment as B
import build_p2_wtp as W
from src.dataset import MultiOmicsDataset
from src.model import Sieve

DATA = os.path.join(ROOT, "data")
PATHS = {"RNA": os.path.join(DATA, "multiome", "rna.h5ad"),
         "ATAC": os.path.join(DATA, "multiome", "atac.h5ad")}
TIME_KEY = "time_stage_merged"
CKPT = os.path.join(ROOT, "result", "checkpoints", "ablation")

RUNS = {
    "full": "mfull_ph8_ot20_b002",
    "w/o OT": "abl_no_ot",
    "w/o PHATE": "abl_no_phate",
    "w/o detec": "abl_no_detec",
    "w/o PHATE+detec": "abl_no_ph_det",
}


@torch.no_grad()
def embed(ckpt):
    ds = MultiOmicsDataset(PATHS, TIME_KEY, "batch_raw")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = Sieve(ck["all_dim_list"], n_batches=ck["n_batches"],
              n_times=ck.get("n_times", 0), use_ot=False).eval()
    m.load_state_dict(ck["model"], strict=False)
    zs = []
    for i, o in enumerate(ds.omics):
        b = F.one_hot(ds.b[o], ds.n_batches).float()
        z, _ = m.encoder[i](torch.cat([ds.X[o], b], -1))
        zs.append(z[:, : m.z_dim].numpy())
    return np.concatenate(zs).astype(np.float32)


def main():
    rows = []
    for label, exp in RUNS.items():
        emb = embed(os.path.join(CKPT, exp, f"{exp}_last.pt"))
        obs = B.load_full_obs("multiome", len(emb))
        r = W.score_arm("multiome", label, emb, obs, do_global=True)
        g = {k.split("::", 1)[1]: v for k, v in r.items()
             if isinstance(k, str) and k.startswith("global::")}
        g = W._fold_cmtp(g)
        for c, v in g.items():
            rows.append({"dataset": "multiome", "method": label, "metric": c,
                         "value": v, "version": "global", "note": ""})
        for c, v in r.items():
            if isinstance(c, str) and (c.endswith("@tp") or c in ("n_tp_batch", "n_tp_modality")):
                rows.append({"dataset": "multiome", "method": label, "metric": c.replace("@tp", ""),
                             "value": v, "version": "wtp", "note": ""})
        for c in W.C_METRICS:
            if c in g and pd.notna(g[c]):
                rows.append({"dataset": "multiome", "method": label, "metric": c,
                             "value": g[c], "version": "wtp", "note": ""})
        print(f"[{label}] ok", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "result", "final", "ablation_metrics.csv"), index=False)
    print("saved", len(out))


if __name__ == "__main__":
    main()
