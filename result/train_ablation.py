import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.train import train_pipeline

DATA = os.path.join(ROOT, "data")
PATHS = {
    "RNA": os.path.join(DATA, "multiome", "rna.h5ad"),
    "ATAC": os.path.join(DATA, "multiome", "atac.h5ad"),
}
TIME_KEY = "time_stage_merged"
BATCH_KEY = "batch_raw"
DIMS = [[512, 128, 64], [512, 128, 64]]
PHATE = os.path.join(ROOT, "data/phate/multiome.npy")
BASE = dict(dropout_rate=0.1, w_mse=1.0, w_kl=1e-3, w_phate=8.0,
            w_ot=0.2, ot_blur=0.02, phate_path=PHATE, device="cuda")
FIT = dict(batch_size=512, epochs=100, lr_all=1e-3)

RUNS = {
    "mfull_ph8_ot20_b002": dict(w_detec=1.0),
    "abl_no_ot": dict(w_detec=1.0, w_ot=0.0),
    "abl_no_phate": dict(w_detec=1.0, w_phate=0.0),
    "abl_no_detec": dict(w_detec=0.0),
    "abl_no_ph_det": dict(w_detec=0.0, w_phate=0.0),
}


def main(names=None):
    for exp, over in RUNS.items():
        if names and exp not in names:
            continue
        cfg = dict(BASE)
        cfg.update(over)
        tp = train_pipeline(PATHS, TIME_KEY, BATCH_KEY, all_dim_list=DIMS,
                            exp_name=exp, save_dir=os.path.join(ROOT, "result/checkpoints/ablation"),
                            **cfg)
        tp.train(**FIT)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
