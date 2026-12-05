# scmodv3

```
pip install torch anndata scanpy phate geomloss scikit-learn umap-learn matplotlib

python data/prepare.py --help        # fetch + prepare, see data/README.md
python result/train_cite.py
python result/train_multiome.py
python result/train_trimodal.py
python result/train_ablation.py

python result/metrics/score.py
python result/metrics/render_target.py
python result/metrics/render_ablation.py
```

Datasets: GEO GSE305370, GSE275562, GSE121708 — `data/README.md`.
Weights go to `result/checkpoints/`, figures and tables to `result/final/`.
