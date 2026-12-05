"""
ds = MultiOmicsDataset(
    {"RNA": ["rna_a.h5ad"], "ADT": "adt.h5ad"},
    time_key="day", batch_key="batch_raw",
)
for omic, x, t, b in iter_batches(ds, batch_size=256):
    x  # (B, ds.input_dim[omic])  float32
    t  # (B,) long, index into ds.time_classes
    b  # (B, ds.n_batches) float32 one-hot, columns follow ds.batch_classes

ds.input_dim    # {"RNA": 7591, "ATAC": 6992, ...}  original feature dimensions
ds.n_batches    # number of batch classes, == len(ds.batch_classes)

dataset path = <repo>/data/<dataset>/
eg: RNA : x(256, 7591)  t(256,)  b(256, 4)
"""

from typing import Union

import hashlib
import os

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

OmicKey = Union[str, dict[str, str]]

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")


def _cache_key(paths, time_key: str, batch_key: str) -> str:
    parts = [f"{os.path.abspath(p)}:{os.path.getmtime(p)}" for p in paths]
    parts += [time_key, batch_key]
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


def _col(obs, key: str, path: str) -> np.ndarray:
    if key not in obs:
        raise KeyError(f"obs['{key}'] not in {path}; available: {list(obs.columns)}")
    return obs[key].astype(str).to_numpy()


def _read(paths, time_key: str, batch_key: str, cache: bool = True):
    """Load one omic (one or more h5ad files) -> X, times, batches, var_names.

    Cached as .npy under data/cache/, keyed by source paths + mtimes + obs keys.
    Single-file omics skip the column reindex entirely (no extra copy).
    """
    if isinstance(paths, str):
        paths = [paths]

    if cache:
        key = _cache_key(paths, time_key, batch_key)
        os.makedirs(CACHE_DIR, exist_ok=True)
        f_x, f_t, f_b, f_v = (os.path.join(CACHE_DIR, f"{key}.{s}.npy")
                              for s in ("X", "t", "b", "var"))
        if all(os.path.exists(f) for f in (f_x, f_t, f_b, f_v)):
            return (np.load(f_x), np.load(f_t), np.load(f_b), np.load(f_v))

    xs, ts, bs = [], [], []
    if len(paths) == 1:
        a = ad.read_h5ad(paths[0])
        X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
        xs.append(np.ascontiguousarray(X, dtype=np.float32))
        ts.append(_col(a.obs, time_key, paths[0]))
        bs.append(_col(a.obs, batch_key, paths[0]))
        common = a.var_names
        del a
    else:
        adatas = [(p, ad.read_h5ad(p)) for p in paths]
        common = adatas[0][1].var_names
        for _, a in adatas[1:]:
            common = common.intersection(a.var_names)
        for p, a in adatas:
            X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
            X = X[:, a.var_names.get_indexer(common)]
            xs.append(np.ascontiguousarray(X, dtype=np.float32))
            ts.append(_col(a.obs, time_key, p))
            bs.append(_col(a.obs, batch_key, p))
            del a
        del adatas

    X_out = xs[0] if len(xs) == 1 else np.concatenate(xs, dtype=np.float32)
    t_out = np.asarray(np.concatenate(ts), dtype=str)
    b_out = np.asarray(np.concatenate(bs), dtype=str)
    var_out = np.asarray([str(v) for v in common], dtype=str)
    del xs

    if cache:
        np.save(f_x, X_out)
        np.save(f_t, t_out)
        np.save(f_b, b_out)
        np.save(f_v, var_out)
    return X_out, t_out, b_out, var_out


def _indexer(values: np.ndarray):
    classes = sorted(set(values.tolist()))
    lookup = {v: i for i, v in enumerate(classes)}
    return classes, torch.tensor([lookup[v] for v in values], dtype=torch.long)


class MultiOmicsDataset:
    def __init__(
        self,
        paths: dict[str, str | list[str]],
        time_key: OmicKey = "time",
        batch_key: OmicKey = "batch",
        cache: bool = True,
    ):
        self.omics = list(paths)
        self.X: dict[str, torch.Tensor] = {}
        self.t: dict[str, torch.Tensor] = {}
        self.b: dict[str, torch.Tensor] = {}
        self.var_names: dict[str, list] = {}
        self.time_classes: list[str] = []
        self.batch_classes: list[str] = []

        raw = {}
        for o in self.omics:
            tk = time_key if isinstance(time_key, str) else time_key.get(o, "time")
            bk = batch_key if isinstance(batch_key, str) else batch_key.get(o, "batch")
            raw[o] = _read(paths[o], tk, bk, cache=cache)

        self.time_classes = sorted({v for o in self.omics for v in raw[o][1]})
        self.batch_classes = sorted({v for o in self.omics for v in raw[o][2]})

        for o in self.omics:
            X, ts, bs, var = raw[o]
            self.X[o] = torch.from_numpy(X)
            _, self.t[o] = _indexer(ts)
            _, self.b[o] = _indexer(bs)
            self.var_names[o] = list(var)
            del raw[o]

        self.input_dim: dict[str, int] = {o: self.X[o].shape[1] for o in self.omics}
        self.n_batches: int = len(self.batch_classes)

    def __len__(self) -> int:
        return len(self.omics)

    def __getitem__(self, key: int | str):
        """ds["RNA"] or ds[0] -> (X, t, b_onehot); index order follows ds.omics."""
        omic = self.omics[key] if isinstance(key, int) else key
        b = F.one_hot(self.b[omic], num_classes=self.n_batches).float()
        return self.X[omic], self.t[omic], b

    @property
    def n_features(self) -> dict[str, int]:
        return self.input_dim

    def summary(self) -> str:
        lines = [
            f"time classes ({len(self.time_classes)}): {self.time_classes}",
            f"batch classes ({len(self.batch_classes)}): {self.batch_classes}",
        ]
        for o in self.omics:
            lines.append(
                f"  {o:6s} cells={len(self.t[o]):7d}  features={self.X[o].shape[1]:6d}  "
                f"times={len(torch.unique(self.t[o]))}  batches={len(torch.unique(self.b[o]))}"
            )
        return "\n".join(lines)


def iter_batches(
    ds: MultiOmicsDataset, batch_size: int = 256, shuffle: bool = True, seed: int = 0
):
    """Round-robin over omics; yields (omic, x, time, batch)."""
    rng = np.random.default_rng(seed)
    queues = {}
    for o in ds.omics:
        n = len(ds.t[o])
        order = rng.permutation(n) if shuffle else np.arange(n)
        queues[o] = [order[i : i + batch_size] for i in range(0, n, batch_size)]

    active = list(ds.omics)
    while active:
        for o in list(active):
            if not queues[o]:
                active.remove(o)
                continue
            idx = queues[o].pop(0)
            b = F.one_hot(ds.b[o][idx], num_classes=ds.n_batches).float()
            yield o, ds.X[o][idx], ds.t[o][idx], b


def iter_omic(ds: MultiOmicsDataset, batch_size: int = 256, shuffle: bool = True, seed: int = 0,
              rng=None):
    """Sample batch_size cells from every omic each step; returns lists, no padding.

        xs   list[Tensor]  i-th is (B, input_dim[i])  float32
        ts   list[Tensor]  i-th is (B,)               int64
        bs   list[Tensor]  i-th is (B, n_batches)     one-hot
        idxs list[Tensor]  i-th is (B,)               row indices into ds.X
    """
    # one Generator must be shared across epochs, otherwise every epoch replays
    # exactly the same batches in the same order
    rng = np.random.default_rng(seed) if rng is None else rng
    n_steps = max(len(ds.t[o]) for o in ds.omics) // batch_size
    for _ in range(n_steps):
        xs, ts, bs, idxs = [], [], [], []
        for o in ds.omics:
            idx = rng.integers(0, len(ds.t[o]), batch_size)
            xs.append(ds.X[o][idx])
            ts.append(ds.t[o][idx])
            bs.append(F.one_hot(ds.b[o][idx], num_classes=ds.n_batches).float())
            idxs.append(torch.from_numpy(idx).long())
        yield xs, ts, bs, idxs
