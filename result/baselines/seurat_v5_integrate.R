#!/usr/bin/env Rscript
# Seurat v5 integration baseline for the scMOD benchmark.
#
# Reads a Matrix Market matrix (cells x features) + metadata written by
# run_seurat_v5_baseline.py, integrates the modalities with the v5 idiom
# (split layers -> FindVariableFeatures -> ScaleData -> RunPCA -> IntegrateLayers),
# and writes the integrated embedding as CSV (cell_id, d1..dN).
#
# The benchmark matrices are already preprocessed (log-normalised or z-scored),
# so NormalizeData is deliberately skipped: the matrix is installed as the
# "data" layer as-is.  If it contains negative values it is treated as
# pre-scaled and installed as "scale.data" directly (GAS / trimodal).
#
# Usage:
#   Rscript seurat_v5_integrate.R <mat.mtx> <features.txt> <cells.csv> <outdir> \
#           <method: rpca|cca> [n_features] [dims] [threads]

suppressPackageStartupMessages({
  library(Matrix)
  library(Seurat)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("usage: seurat_v5_integrate.R <mat.mtx> <features.txt> <cells.csv> <outdir> [method] [nfeat] [dims] [threads]")
}
mtx_path  <- args[[1]]
feat_path <- args[[2]]
cell_path <- args[[3]]
outdir    <- args[[4]]
method    <- if (length(args) >= 5) tolower(args[[5]]) else "rpca"
n_features <- if (length(args) >= 6) as.integer(args[[6]]) else 2000L
dims       <- if (length(args) >= 7) as.integer(args[[7]]) else 20L
n_threads  <- if (length(args) >= 8) as.integer(args[[8]]) else 8L
k_weight   <- if (length(args) >= 9) as.integer(args[[9]]) else 100L

dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
set.seed(42)
# IntegrateLayers dispatches over future workers; the default 500 MiB cap is
# too small for a 20k-cell / 2k-feature object.
options(future.globals.maxSize = 48 * 1024^3)   # 239k cells: 22 GiB of globals

t0 <- Sys.time()

# ---- load ----------------------------------------------------------------
X <- readMM(mtx_path)                 # cells x features
X <- as(t(X), "CsparseMatrix")        # features x cells (Seurat convention)
rownames(X) <- readLines(feat_path)
cells <- read.csv(cell_path, stringsAsFactors = FALSE)
stopifnot(nrow(cells) == ncol(X))
colnames(X) <- as.character(cells$cell_id)

pre_scaled <- min(X@x) < 0
message(sprintf("[seurat] %d cells x %d features | pre_scaled=%s | modalities: %s",
                ncol(X), nrow(X), pre_scaled,
                paste(sort(unique(cells$modality)), collapse = ",")))

# counts layer only has to exist; it is immediately replaced by the real matrix
Xc <- X
Xc@x <- abs(Xc@x)
obj <- CreateSeuratObject(counts = Xc, min.cells = 0, min.features = 0,
                          project = "scmod_benchmark")
LayerData(obj, layer = "data") <- X
if (pre_scaled) {
  LayerData(obj, layer = "scale.data") <- as.matrix(X)
}
obj$modality  <- cells$modality
obj$timepoint <- cells$timepoint
obj$cell_type <- cells$cell_type

# ---- feature selection + scaling ----------------------------------------
obj <- FindVariableFeatures(obj, selection.method = "vst",
                            nfeatures = n_features, verbose = FALSE)
hvgs <- VariableFeatures(obj)
message(sprintf("[seurat] HVG: %d", length(hvgs)))

if (!pre_scaled) {
  obj <- ScaleData(obj, verbose = FALSE)
}
# irlba can fail on a very sparse block matrix ("starting vector near the
# null space"); retry with the exact solver before giving up
obj <- tryCatch(
  RunPCA(obj, npcs = 30, verbose = FALSE),
  error = function(e) {
    message("[warn] RunPCA(irlba) failed: ", conditionMessage(e), " -> approx=FALSE")
    RunPCA(obj, npcs = 30, verbose = FALSE, approx = FALSE)
  }
)

# ---- v5: split layers by modality, then integrate ------------------------
obj[["RNA"]] <- split(obj[["RNA"]], f = obj$modality)
integ_fn <- if (method == "cca") CCAIntegration else RPCAIntegration
fallback_used <- FALSE

emb <- tryCatch({
  obj_int <- IntegrateLayers(object = obj,
                             method = integ_fn,
                             orig.reduction = "pca",
                             new.reduction = "integrated",
                             dims = 1:dims,
                             k.weight = k_weight,
                             verbose = FALSE)
  Embeddings(obj_int, "integrated")[, 1:dims, drop = FALSE]
}, error = function(e) {
  message("[warn] IntegrateLayers failed: ", conditionMessage(e))
  message("[warn] falling back to FindIntegrationAnchors + IntegrateData")
  fallback_used <<- TRUE

  mods <- sort(unique(cells$modality))
  objs <- lapply(mods, function(m) {
    ids <- as.character(cells$cell_id[cells$modality == m])
    s <- CreateSeuratObject(counts = Xc[, ids, drop = FALSE],
                            min.cells = 0, min.features = 0, project = m)
    LayerData(s, layer = "data") <- X[, ids, drop = FALSE]
    if (pre_scaled) LayerData(s, layer = "scale.data") <-
      as.matrix(X[, ids, drop = FALSE])
    s <- FindVariableFeatures(s, selection.method = "vst",
                              nfeatures = n_features, verbose = FALSE)
    if (!pre_scaled) s <- ScaleData(s, verbose = FALSE)
    s <- tryCatch(
      RunPCA(s, npcs = dims, verbose = FALSE),
      error = function(e) {
        message("[warn] per-block RunPCA(irlba) failed -> approx=FALSE")
        RunPCA(s, npcs = dims, verbose = FALSE, approx = FALSE)
      }
    )
    s
  })
  names(objs) <- mods
  shared <- Reduce(intersect, lapply(objs, VariableFeatures))
  if (length(shared) < 100) shared <- Reduce(intersect, lapply(objs, rownames))
  message(sprintf("[seurat] anchor features: %d", length(shared)))

  anchors <- FindIntegrationAnchors(
    object.list = objs,
    anchor.features = shared,
    reduction = if (method == "cca") "cca" else "rpca",
    dims = 1:dims,
    verbose = FALSE
  )
  int_obj <- IntegrateData(anchorset = anchors, dims = 1:dims,
                           k.weight = k_weight, verbose = FALSE)
  e <- tryCatch(Embeddings(int_obj, "integrated"),
                error = function(e2) Embeddings(int_obj, "pca"))
  e <- e[, 1:dims, drop = FALSE]
  e[as.character(cells$cell_id), , drop = FALSE]
})

emb <- emb[as.character(cells$cell_id), , drop = FALSE]   # restore input order

out_csv <- file.path(outdir, sprintf("emb_%s.csv", method))
df <- data.frame(cell_id = rownames(emb), emb, check.names = FALSE)
write.csv(df, out_csv, row.names = FALSE, quote = FALSE)

qc <- list(
  method        = method,
  n_cells       = ncol(X),
  n_features    = nrow(X),
  pre_scaled    = pre_scaled,
  n_hvg         = length(hvgs),
  dims          = dims,
  k_weight      = k_weight,
  modalities    = as.list(sort(unique(cells$modality))),
  seurat_version = as.character(packageVersion("Seurat")),
  fallback_v4_anchors = fallback_used,
  runtime_sec   = as.numeric(difftime(Sys.time(), t0, units = "secs")),
  embedding_csv = out_csv
)
jsonlite::write_json(qc, file.path(outdir, sprintf("qc_%s.json", method)),
                 auto_unbox = TRUE, pretty = TRUE)
message(sprintf("[seurat] %s done in %.1f s -> %s",
                method, qc$runtime_sec, out_csv))
