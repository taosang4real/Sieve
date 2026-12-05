"""Build the single ranking table: cite / multiome / trimodal / ablation,
with GLUE and the scMOD variants included."""

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ORIG = os.environ.get("SCMOD_BASELINE_TABLE", "")
FINAL = os.path.join(ROOT, "result", "final")


def main():
    if not ORIG or not os.path.exists(ORIG):
        raise SystemExit("set SCMOD_BASELINE_TABLE to the published baseline csv")
    orig = pd.read_csv(ORIG)
    orig = orig[["dataset", "method", "metric", "value"]]

    ours = pd.read_csv(os.path.join(FINAL, "metrics.csv"))
    ours = ours[["dataset", "method", "metric", "value"]]

    abl = pd.read_csv(os.path.join(FINAL, "ablation_metrics.csv"))
    abl = abl[["dataset", "method", "metric", "value"]].copy()
    abl["dataset"] = "ablation"

    keep_orig = ["GLUE", "scMOD(Phase1)", "scMOD(full)", "scMRDR", "scVI",
                 "MOSCOT", "Seurat-CCA", "Seurat-RPCA"]
    orig = orig[orig.method.isin(keep_orig)]
    ours = ours[ours.method == "Sieve"]

    out = pd.concat([orig, ours, abl], ignore_index=True)
    out = out[out.dataset.isin(["cite", "multiome", "trimodal", "ablation"])]
    out = out.drop_duplicates(["dataset", "method", "metric"], keep="last")
    out["version"] = "wtp"
    path = os.path.join(FINAL, "metrics_all.csv")
    out.to_csv(path, index=False)
    print("saved", path, len(out), "rows")
    print(out.groupby(["dataset", "method"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
