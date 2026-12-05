import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "lib"))
sys.path.insert(0, ROOT)

import build_p2_alignment as B
from src.dataset import MultiOmicsDataset
from src.model import Sieve

DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "result", "checkpoints")

RUNS = {
    "cite": (
        {"RNA": os.path.join(DATA, "cite", "rna.h5ad"),
         "ADT": os.path.join(DATA, "cite", "adt.h5ad")},
        "day", os.path.join(CKPT, "cite", "cite", "cite_last.pt"),
    ),
    "multiome": (
        {"RNA": os.path.join(DATA, "multiome", "rna.h5ad"),
         "ATAC": os.path.join(DATA, "multiome", "atac.h5ad")},
        "time_stage_merged", os.path.join(CKPT, "multiome", "multiome", "multiome_last.pt"),
    ),
    "trimodal": (
        {"RNA": os.path.join(DATA, "trimodal", "rna.h5ad"),
         "ATAC": os.path.join(DATA, "trimodal", "atac.h5ad"),
         "MET": os.path.join(DATA, "trimodal", "met.h5ad")},
        "time_stage_merged", os.path.join(CKPT, "trimodal", "trimodal", "trimodal_last.pt"),
    ),
}
METHOD = "Sieve"


@torch.no_grad()
def embed(paths, time_key, ckpt_path):
    ds = MultiOmicsDataset(paths, time_key, "batch_raw")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Sieve(ck["all_dim_list"], n_batches=ck["n_batches"],
                  n_times=ck.get("n_times", 0), use_ot=False).eval()
    model.load_state_dict(ck["model"], strict=False)
    Z = []
    for i, o in enumerate(ds.omics):
        b = F.one_hot(ds.b[o], ds.n_batches).float()
        z, _ = model.encoder[i](torch.cat([ds.X[o], b], dim=-1))
        Z.append(z[:, : model.z_dim].numpy())
    return np.concatenate(Z).astype(np.float32)


def main():
    out = []
    for ds, (paths, tk, ck) in RUNS.items():
        emb = embed(paths, tk, ck)
        obs = B.load_full_obs(ds, len(emb))
        row = B.score(ds, emb, obs, *B.CELLS[ds])
        n = 0
        for metric, _ in B.METRICS:
            v = row.get(metric)
            if v is None or not np.isfinite(v):
                continue
            out.append({"dataset": ds, "method": METHOD, "metric": metric,
                        "value": float(v), "version": "wtp", "note": ""})
            n += 1
        print(f"[{ds}] cells={len(emb)} metrics={n} "
              f"ARI={row.get('kmeans_ARI', float('nan')):.3f} "
              f"ilisi={row.get('ilisi_modality', float('nan')):.3f} "
              f"cmtp={row.get('cmtp', float('nan')):.3f}", flush=True)

    import pandas as pd
    df = pd.DataFrame(out)
    path = os.path.join(HERE, "p2_wtp_22_scmodv3.csv")
    df.to_csv(path, index=False)
    print(f"saved {path}  ({len(df)} rows)")


if __name__ == "__main__":
    main()