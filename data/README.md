# Data

| dataset | GEO | modalities |
|---|---|---|
| cite | GSE305370 | RNA + ADT |
| multiome | GSE275562 | RNA + ATAC |
| trimodal | GSE121708 | RNA + ATAC + MET |

Download the count matrices from the GEO supplementary files and convert them to
AnnData with counts in `X`, keeping `day` (or `time_stage_merged`), `batch_raw`
and `cell_type` in `obs`.

```
python data/prepare.py --rna data/raw/cite_rna.h5ad --adt data/raw/cite_adt.h5ad \
    --out-dir data/cite --time-key day --phate

python data/prepare.py --rna data/raw/multiome_rna.h5ad --atac data/raw/multiome_atac.h5ad \
    --out-dir data/multiome --time-key time_stage_merged --phate

python data/prepare.py --rna data/raw/trimodal_rna.h5ad --atac data/raw/trimodal_atac.h5ad \
    --met data/raw/trimodal_met.h5ad --out-dir data/trimodal --time-key time_stage_merged --phate
```

Output: `data/<dataset>/*.h5ad` and `data/phate/<dataset>.npy`.

The published files came from an in-house pipeline, so a fresh run is not
bit-identical; metrics move slightly.
