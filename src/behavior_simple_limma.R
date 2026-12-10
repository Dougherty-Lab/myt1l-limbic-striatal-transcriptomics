#!/usr/bin/env Rscript
# =============================================================================
# behavior_simple_limma.R
#
# The simplest version of the behavior x transcriptome question:
#   "Across mice, does X go up or down with this behavior?"
#
#   expression   voom + limma, one fit per subclass x behavior:   expression ~ behavior
#   proportions  logit(subclass proportion) + limma, per behavior: proportion ~ behavior
#
# By default the model knows NOTHING about genotype, batch, sex, slide or sample quality.
# covariates=batch,sex (etc.) adds those terms to every model:  ~ behavior + batch + sex.
# No technical adjustment, no signatures, no interaction terms.
# Each behavior is z-scored across all mice in the behavior table, so every effect
# is "per 1 SD of behavior" and means the same thing in snRNA-seq and Xenium.
#
# Inputs : export_for_limma.py output (manifest.csv, *_counts.csv.gz, *_meta.csv,
#          cell_counts.csv) + a behavior CSV with one row per mouse.
# Outputs: genes.csv.gz, proportions.csv, proportions_per_mouse_pct.csv, fit_log.csv,
#          behavior_key.csv
#
# Usage  : Rscript behavior_simple_limma.R in_dir=... behavior_csv=... out_dir=... [key=value ...]
# =============================================================================

suppressPackageStartupMessages({ library(limma); library(edgeR); library(data.table) })

CFG <- list(
  in_dir       = "limma_inputs/snrna",
  behavior_csv = "MYT1L_metrics_12-10-2026.csv",
  out_dir      = "behavior_simple_out/snrna",
  beh_id_col   = "Mouse_ID",
  metrics      = c("PR1_Demand_alpha_FR", "BANDIT100_PeakAccuracy", "BANDIT80_PeakAccuracy",
                   "BEAM_Mean_activity", "FR1_%GrazingPellets"),
  # Per-mouse covariates added to every model, e.g. batch,sex (snRNA) or slide_id,sex (Xenium).
  # NULL = behavior only. Looked up in the exported meta, then mouse_meta_csv, then the
  # behavior table. One that is constant among the mice in a fit drops out of that fit.
  covariates   = NULL,
  mouse_meta_csv = NULL,       # optional per-mouse table: a `mouse` column + covariate columns
  mouse_col    = "sample",     # mouse ID column in the exported meta / cell_counts
  exclude_regions = NULL,      # e.g. HY,sAMY
  min_cells    = 20,           # nuclei per mouse x subclass for that pseudobulk to be used
  min_mice     = 12,           # mice needed to fit a subclass x behavior
  min_genes    = 20,           # genes left after filterByExpr, else the subclass is skipped
  prop_min_mean_cells = 20,    # proportions: test subclasses averaging >= this many cells ...
  prop_min_frac_mice  = 0.8,   # ... and present in >= this fraction of mice
  # Spatial only: a section with a damaged region has no cells there, which distorts its
  # proportions. "drop_regions" keeps all mice and uses only regions every mouse has;
  # "drop_mice" keeps all regions and drops the incomplete mice.
  prop_incomplete = "drop_regions"
)

norm_id <- function(x) toupper(trimws(as.character(x)))   # IDs differ in case across sheets

# ---- inputs ------------------------------------------------------------------
read_behavior <- function(cfg) {
  beh <- fread(cfg$behavior_csv)
  miss <- setdiff(c(cfg$beh_id_col, cfg$metrics), names(beh))
  if (length(miss)) stop("behavior table is missing: ", paste(miss, collapse = ", "))
  Z <- data.table(mouse = norm_id(beh[[cfg$beh_id_col]]))
  if (anyDuplicated(Z$mouse)) stop("duplicate mouse IDs in behavior table")
  key <- list()
  for (m in cfg$metrics) {
    x <- suppressWarnings(as.numeric(beh[[m]]))
    Z[[m]] <- as.numeric(scale(x))                          # z-score across ALL behavior mice
    key[[m]] <- data.table(behavior = m, n = sum(!is.na(x)), mean_raw = mean(x, na.rm = TRUE),
                           sd_raw = sd(x, na.rm = TRUE))
  }
  list(Z = Z, key = rbindlist(key), raw = copy(beh)[, mouse := Z$mouse])
}

# One row per mouse with the requested covariates.
mouse_covariates <- function(cfg, pb_cov, beh_raw, mice) {
  out <- data.table(mouse = mice)
  extra <- if (!is.null(cfg$mouse_meta_csv)) fread(cfg$mouse_meta_csv)[, mouse := norm_id(mouse)] else NULL
  for (cv in cfg$covariates) {
    src <- NULL
    if (cv %in% names(pb_cov)) src <- pb_cov[, .(mouse, v = get(cv))]
    else if (!is.null(extra) && cv %in% names(extra)) src <- extra[, .(mouse, v = get(cv))]
    else if (tolower(cv) %in% tolower(names(beh_raw)))
      src <- beh_raw[, .(mouse, v = get(names(beh_raw)[match(tolower(cv), tolower(names(beh_raw)))]))]
    if (is.null(src)) stop("covariate '", cv, "' not found in the exported meta, mouse_meta_csv or behavior table")
    src <- unique(src[mouse %in% mice & !is.na(v)])
    if (anyDuplicated(src$mouse)) stop("covariate '", cv, "' has more than one value for a mouse")
    out[[cv]] <- src$v[match(out$mouse, src$mouse)]
    if (anyNA(out[[cv]])) stop("covariate '", cv, "' is missing for: ", paste(out$mouse[is.na(out[[cv]])], collapse = ", "))
    cat(sprintf("\ncovariate %s (mice per level):\n", cv)); print(table(out[[cv]]))
  }
  out
}

# Design = intercept + behavior (+ covariates). Covariates that are constant among these mice
# are left out; if the design is still not estimable, covariates are dropped last-first.
build_design <- function(df, covariates) {
  d <- data.frame(x = df$x); used <- character(0)
  for (cv in covariates) {
    v <- df[[cv]]
    if (length(unique(v)) < 2) next
    d[[cv]] <- if (is.numeric(v) && length(unique(v)) > 6) as.numeric(scale(v)) else factor(v)
    used <- c(used, cv)
  }
  repeat {
    X <- model.matrix(as.formula(paste("~", paste(c("x", sprintf("`%s`", used)), collapse = " + "))), d)
    if (is.fullrank(X) || !length(used)) break
    used <- head(used, -1)
  }
  list(X = X, used = paste(used, collapse = "+"), resid_df = nrow(X) - ncol(X))
}

# Correlation of each feature with behavior after removing the covariates from both.
# With no covariates this is the plain Pearson r.
partial_r <- function(E, X) {
  q <- qr(X[, colnames(X) != "x", drop = FALSE])
  as.numeric(cor(qr.resid(q, t(E)), qr.resid(q, X[, "x"])))
}

# Pseudobulk counts as genes x (mouse || subclass), summed over regions, behavior mice only.
read_pseudobulk <- function(cfg, man, mice) {
  mats <- list(); metas <- list(); covs <- list()
  for (i in seq_len(nrow(man))) {
    meta <- fread(file.path(cfg$in_dir, man$meta[i]))
    need <- c("pseudosample", cfg$mouse_col, "cell_type", "n_cells")
    if (length(setdiff(need, names(meta)))) stop(man$meta[i], " is missing: ",
                                                 paste(setdiff(need, names(meta)), collapse = ", "))
    meta[, mouse := norm_id(get(cfg$mouse_col))]
    meta <- meta[mouse %in% mice]
    if (!nrow(meta)) next
    cv <- intersect(cfg$covariates, names(meta))
    if (length(cv)) covs[[length(covs) + 1]] <- unique(meta[, c("mouse", cv), with = FALSE])
    meta <- meta[, .(pseudosample, mouse, cell_type, n_cells)]
    f <- file.path(cfg$in_dir, man$counts[i])
    con <- gzfile(f); line <- readLines(con, n = 1); close(con)        # header only; sep fixed because IDs contain "||"
    hdr <- as.character(unlist(fread(text = paste0(line, "\n"), sep = ",", header = FALSE, colClasses = "character")))
    idx <- match(meta$pseudosample, hdr)
    if (anyNA(idx)) stop(man$counts[i], ": ", sum(is.na(idx)), " pseudosamples in meta have no counts column")
    x <- fread(f, sep = ",", header = TRUE, select = c(1L, idx))       # behavior mice only
    m <- as.matrix(x[, -1, with = FALSE]); rownames(m) <- x[[1]]
    mats[[i]] <- m; metas[[i]] <- meta
  }
  mats <- Filter(Negate(is.null), mats); metas <- Filter(Negate(is.null), metas)
  if (!length(mats)) stop("no pseudobulk samples match the behavior mice — check IDs")
  genes <- Reduce(intersect, lapply(mats, rownames))
  if (any(lengths(lapply(mats, rownames)) != length(genes)))
    message("gene sets differ between regions; using the ", length(genes), " shared genes")
  counts <- do.call(cbind, lapply(mats, function(m) m[genes, , drop = FALSE]))
  meta <- rbindlist(metas)[, key := paste(mouse, cell_type, sep = "||")]
  if (anyDuplicated(meta$key)) {                            # same mouse x subclass in >1 region: sum
    counts <- t(rowsum(t(counts), meta$key[match(colnames(counts), meta$pseudosample)]))
    meta <- meta[, .(n_cells = sum(n_cells)), by = .(key, mouse, cell_type)]
  } else colnames(counts) <- meta$key[match(colnames(counts), meta$pseudosample)]
  list(counts = counts, meta = meta,
       cov = if (length(covs)) unique(rbindlist(covs, fill = TRUE)) else data.table(mouse = character(0)))
}

# ---- expression ~ behavior -----------------------------------------------------
run_expression <- function(pb, Z, cfg) {
  res <- list(); log <- list()
  cts <- sort(unique(pb$meta$cell_type))
  for (ct in cts) {
    base <- pb$meta[cell_type == ct & n_cells >= cfg$min_cells]
    for (b in cfg$metrics) {
      df <- merge(base, setnames(Z[, c("mouse", b, cfg$covariates), with = FALSE], b, "x"), by = "mouse")[!is.na(x)]
      lg <- data.table(cell_type = ct, behavior = b, n_mice = nrow(df), status = "ok")
      if (nrow(df) < cfg$min_mice) { log[[length(log) + 1]] <- lg[, status := "too_few_mice"]; next }
      des <- build_design(df, cfg$covariates); X <- des$X   # intercept + behavior (+ covariates)
      lg[, `:=`(covariates = des$used, resid_df = des$resid_df)]
      if (des$resid_df < 3) { log[[length(log) + 1]] <- lg[, status := "too_few_df"]; next }
      y <- DGEList(pb$counts[, df$key, drop = FALSE])
      keep <- suppressWarnings(suppressMessages(filterByExpr(y)))   # expressed in most mice; no grouping
      if (sum(keep) < cfg$min_genes) { log[[length(log) + 1]] <- lg[, status := "too_few_genes"]; next }
      y <- calcNormFactors(y[keep, , keep.lib.sizes = FALSE])
      v <- voom(y, X)
      tt <- topTable(eBayes(lmFit(v, X)), coef = "x", number = Inf, sort.by = "none")
      res[[length(res) + 1]] <- data.table(cell_type = ct, behavior = b, gene = rownames(tt),
        n_mice = nrow(df), logFC_perSD = tt$logFC, AveExpr = tt$AveExpr, t = tt$t,
        P.Value = tt$P.Value, FDR = tt$adj.P.Val,           # BH within this subclass x behavior
        r = partial_r(v$E, X))                              # Pearson r, log2 CPM vs behavior, covariates removed
      lg[, `:=`(n_genes = nrow(tt), n_fdr10 = sum(tt$adj.P.Val < 0.10))]
      log[[length(log) + 1]] <- lg
    }
    message(sprintf("  %-40s done", ct))
  }
  list(genes = rbindlist(res), log = rbindlist(log, fill = TRUE))
}

# ---- subclass proportion ~ behavior ----------------------------------------------
run_proportions <- function(cfg, man, Z) {
  cc <- fread(file.path(cfg$in_dir, "cell_counts.csv"))
  setnames(cc, cfg$mouse_col, "mouse"); cc[, mouse := norm_id(mouse)]
  cc <- cc[region %in% man$region & mouse %in% Z$mouse]
  # region completeness (spatial): every mouse should contribute cells from every region
  tab <- dcast(cc, mouse ~ region, value.var = "n_cells", fun.aggregate = sum, fill = 0)
  R <- as.matrix(tab[, -1, with = FALSE]); rownames(R) <- tab$mouse
  bad_reg <- colnames(R)[colSums(R == 0) > 0]; bad_mice <- rownames(R)[rowSums(R == 0) > 0]
  if (length(bad_reg)) {
    message("proportions: mice with no cells in a region -> ", paste(bad_mice, collapse = ", "),
            " (regions: ", paste(bad_reg, collapse = ", "), "); rule = ", cfg$prop_incomplete)
    cc <- if (cfg$prop_incomplete == "drop_mice") cc[!mouse %in% bad_mice] else cc[!region %in% bad_reg]
  }
  W <- dcast(cc, mouse ~ cell_type, value.var = "n_cells", fun.aggregate = sum, fill = 0)
  M <- as.matrix(W[, -1, with = FALSE]); rownames(M) <- W$mouse
  P <- (M + 0.5) / rowSums(M + 0.5)                         # share of ALL cells, every subclass in the denominator
  keep <- colMeans(M) >= cfg$prop_min_mean_cells & colMeans(M > 0) >= cfg$prop_min_frac_mice
  Y <- t(qlogis(P[, keep, drop = FALSE]))
  res <- list()
  for (b in cfg$metrics) {
    df <- setnames(Z[match(colnames(Y), mouse), c("mouse", b, cfg$covariates), with = FALSE], b, "x")
    ok <- !is.na(df$x)
    if (sum(ok) < cfg$min_mice) next
    des <- build_design(df[ok], cfg$covariates); X <- des$X
    if (des$resid_df < 3) next
    tt <- topTable(eBayes(lmFit(Y[, ok, drop = FALSE], X)), coef = "x", number = Inf, sort.by = "none")
    res[[b]] <- data.table(cell_type = rownames(tt), behavior = b, n_mice = sum(ok), covariates = des$used,
      logit_perSD = tt$logFC, t = tt$t, P.Value = tt$P.Value,
      FDR = tt$adj.P.Val,                                   # BH across subclasses, within behavior
      r = partial_r(Y[, ok, drop = FALSE], X),
      mean_pct = 100 * colMeans(P[ok, rownames(tt), drop = FALSE]))
  }
  pct <- data.table(mouse = rownames(P), 100 * P[, keep, drop = FALSE], check.names = FALSE)   # for plotting
  list(props = rbindlist(res), pct = pct,
       dropped_regions = if (cfg$prop_incomplete == "drop_mice") character(0) else bad_reg,
       dropped_mice    = if (cfg$prop_incomplete == "drop_mice") bad_mice else character(0))
}

# ---- main ------------------------------------------------------------------------
main <- function(cfg) {
  dir.create(cfg$out_dir, showWarnings = FALSE, recursive = TRUE)
  man <- fread(file.path(cfg$in_dir, "manifest.csv"), colClasses = "character")
  if (length(cfg$exclude_regions)) man <- man[!region %in% cfg$exclude_regions]
  B <- read_behavior(cfg)
  fwrite(B$key, file.path(cfg$out_dir, "behavior_key.csv"))

  pb <- read_pseudobulk(cfg, man, B$Z$mouse)
  mice <- unique(pb$meta$mouse)
  cat(sprintf("%d behavior mice, %d with transcriptomes here; %d subclasses, %d genes, %d region(s)\n",
              nrow(B$Z), length(mice), uniqueN(pb$meta$cell_type), nrow(pb$counts), nrow(man)))
  cat("mice per behavior:\n")
  print(sapply(cfg$metrics, function(m) sum(!is.na(B$Z[mouse %in% mice][[m]]))))

  Z <- B$Z[mouse %in% mice]
  if (length(cfg$covariates)) Z <- merge(Z, mouse_covariates(cfg, pb$cov, B$raw, mice), by = "mouse")
  cat("\nmodel: ~ behavior", if (length(cfg$covariates)) paste("+", paste(cfg$covariates, collapse = " + ")), "\n")

  ex <- run_expression(pb, Z, cfg)
  fwrite(ex$genes, file.path(cfg$out_dir, "genes.csv.gz"))
  fwrite(ex$log,   file.path(cfg$out_dir, "fit_log.csv"))

  pr <- run_proportions(cfg, man, Z)
  fwrite(pr$props, file.path(cfg$out_dir, "proportions.csv"))
  fwrite(pr$pct,   file.path(cfg$out_dir, "proportions_per_mouse_pct.csv"))

  cat("\nfits:\n"); print(table(ex$log$status))
  if (length(cfg$covariates)) { cat("\ncovariates actually in the fitted models:\n"); print(table(ex$log[status == "ok", covariates])) }
  cat("\ngenes at FDR < 0.10 (per subclass x behavior), by behavior:\n")
  print(ex$genes[, .(tests = .N, fdr10 = sum(FDR < 0.10)), by = behavior])
  cat("\nsubclass proportions at FDR < 0.10, by behavior:\n")
  print(pr$props[, .(subclasses = .N, fdr10 = sum(FDR < 0.10)), by = behavior])
  cat("\nDone ->", cfg$out_dir, "\n")
}

if (sys.nframe() == 0) {
  cfg <- CFG
  for (a in commandArgs(trailingOnly = TRUE)) {
    kv <- regmatches(a, regexpr("=", a), invert = TRUE)[[1]]
    if (length(kv) != 2 || !kv[1] %in% names(CFG)) stop("bad argument: ", a)
    v <- if (kv[2] == "NULL") NULL else strsplit(kv[2], ",", fixed = TRUE)[[1]]
    if (!is.null(v) && is.numeric(CFG[[kv[1]]])) v <- as.numeric(v)
    cfg[kv[1]] <- list(v)
  }
  main(cfg)
}
