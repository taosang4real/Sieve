import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.train import train_pipeline

DATA = os.path.join(ROOT, "data")
PATHS = {
    "RNA": os.path.join(DATA, "cite", "rna.h5ad"),
    "ADT": os.path.join(DATA, "cite", "adt.h5ad"),
}
TIME_KEY = "day"
BATCH_KEY = "batch_raw"
DIMS = [[512, 128, 64], [512, 128, 64]]

CFG = dict(
    dropout_rate=0.1,
    w_mse=1.0,
    w_kl=1e-3,
    w_detec=1.0,
    w_phate=1.0,
    w_ot=1.0,
    ot_blur=0.02,
    phate_path=os.path.join(ROOT, "data/phate/cite_k200.npy"),
    device="cuda",
)
FIT = dict(batch_size=1024, epochs=100, lr_all=1e-3)


def main():
    tp = train_pipeline(
        PATHS,
        TIME_KEY,
        BATCH_KEY,
        all_dim_list=DIMS,
        exp_name="cite",
        save_dir=os.path.join(ROOT, "result/checkpoints/cite"),
        **CFG,
    )
    tp.train(**FIT)


if __name__ == "__main__":
    main()