import os

import numpy as np
import torch

from .dataset import *
from .model import *


class train_pipeline:
    def __init__(
        self,
        paths,
        time_key,
        batch_key,
        all_dim_list,
        exp_name="default",
        save_dir="result/ckpt",
        dropout_rate=0.1,
        w_mse=1.0,
        w_kl=1.0,
        w_detec=1.0,
        w_phate=0.0,
        w_ot=0.0,
        ot_blur=0.05,
        phate_path=None,
        device="auto",
    ):
        super().__init__()
        ## all_dim_list:[omic1_dim_list[],omic2_dim_list[],omic3_dim_list[]......
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dataset = MultiOmicsDataset(paths, time_key, batch_key)
        all_dim_list = [
            [self.dataset.input_dim[o] + self.dataset.n_batches, *tail]
            for o, tail in zip(self.dataset.omics, all_dim_list)
        ]
        self.all_dim_list = all_dim_list
        self.sieve = Sieve(
            all_dim_list,
            dropout_rate,
            n_batches=self.dataset.n_batches,
            n_times=len(self.dataset.time_classes),
            use_ot=(w_ot > 0),
            ot_blur=ot_blur,
        ).to(self.device)

        ## checkpoint
        self.exp_name = exp_name
        self.save_dir = os.path.join(save_dir, exp_name)
        os.makedirs(self.save_dir, exist_ok=True)
        self.best_loss = float("inf")
        self.best_epoch = -1
        ## loss weights
        self.w_mse = w_mse
        self.w_kl = w_kl
        self.w_detec = w_detec
        self.w_phate = w_phate
        self.w_ot = w_ot
        self.phate = None
        if w_phate > 0:
            if phate_path is None:
                raise ValueError("w_phate > 0 requires phate_path")
            self.phate = torch.from_numpy(np.load(phate_path)).float().to(self.device)

    def train(self, batch_size=256, epochs=100, lr_all=1e-3):
        opt = torch.optim.Adam(self.sieve.parameters(), lr=lr_all)
        log_path = os.path.join(self.save_dir, "train.log")
        open(log_path, "w").close()
        rng = np.random.default_rng(0)
        for epoch in range(epochs):
            for xs, ts, bs, idxs in iter_omic(
                self.dataset, batch_size=batch_size, rng=rng
            ):
                xs = [torch.cat([x, b], dim=-1).to(self.device) for x, b in zip(xs, bs)]
                ts = [t.to(self.device) for t in ts]
                p = (
                    self.phate[idxs[0].to(self.device)]
                    if self.phate is not None
                    else None
                )
                out = self.sieve(xs, ts, p)
                raw = {
                    k: out[f"{k}_loss"]
                    for k in ("mse", "kl", "detec", "phate", "ot")
                }
                loss = (
                    self.w_mse * raw["mse"]
                    + self.w_kl * raw["kl"]
                    + self.w_detec * raw["detec"]
                    + self.w_phate * raw["phate"]
                    + self.w_ot * raw["ot"]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()

            ckpt = {
                "epoch": epoch,
                "model": self.sieve.state_dict(),
                "all_dim_list": self.all_dim_list,
                "omics": self.dataset.omics,
                "time_classes": self.dataset.time_classes,
                "batch_classes": self.dataset.batch_classes,
                "n_batches": self.dataset.n_batches,
                "n_times": len(self.dataset.time_classes),
                "loss": loss.item(),
            }
            # best (by loss), only when improved
            tag = ""
            if loss.item() < self.best_loss:
                self.best_loss = loss.item()
                self.best_epoch = epoch
                torch.save(
                    ckpt, os.path.join(self.save_dir, f"{self.exp_name}_best.pt")
                )
                tag = "  *best"
            parts = "  ".join(f"{k}={v.item():.4f}" for k, v in raw.items())
            line = f"epoch {epoch}  loss {loss.item():.4f}  |  {parts}{tag}"
            print(line)
            with open(log_path, "a") as fh:
                fh.write(line + "\n")

        # final state, saved once
        torch.save(ckpt, os.path.join(self.save_dir, f"{self.exp_name}_last.pt"))
