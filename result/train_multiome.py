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

CFG = dict(
    dropout_rate=0.1,
    w_mse=1.0,
    w_kl=1e-3,
    w_detec=1.0,
    w_phate=5.0,
    w_ot=0.1,
    ot_blur=0.05,
    phate_path=os.path.join(ROOT, "data/phate/multiome.npy"),
    device="cuda",
)
FIT = dict(batch_size=512, epochs=100, lr_all=1e-3)


def main():
    tp = train_pipeline(
        PATHS,
        TIME_KEY,
        BATCH_KEY,
        all_dim_list=DIMS,
        exp_name="multiome",
        save_dir=os.path.join(ROOT, "result/checkpoints/multiome"),
        **CFG,
    )
    tp.train(**FIT)


if __name__ == "__main__":
    main()