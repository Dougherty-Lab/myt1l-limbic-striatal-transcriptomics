#!/usr/bin/env Rscript
# =============================================================================
# behavior_posthoc_limma.R
#
# Two follow-ups on the replicated hits from 06-behavior-simple.ipynb.
# Must sit next to behavior_simple_limma.R (it reuses that script's input functions).
#
# mode=within   For each replicated gene x subclass x behavior, in snRNA-seq and Xenium:
#                 (1) the same model with genotype added:  ~ behavior + covariates + genotype
#                     -> does the association hold once WT-vs-HET differences are removed?
#                 (2) one slope per genotype:               ~ covariates + genotype + behavior-in-WT + behavior-in-HET
#               Models are fit on all genes of the subclass (so limma's variance estimate is the
#               same as in the main analysis); only the replicated rows are kept and FDR is BH
#               across those rows.                                -> within_genotype.csv
#
# mode=perm     Is the NUMBER of replicated hits more than chance? Each permutation gives every
#               mouse another mouse's whole behavior profile (the same reassignment in snRNA-seq
#               and Xenium, shuffled within perm_strata), then repeats discovery (FDR < fdr in
#               snRNA-seq) and replication (same direction + BH FDR < fdr in Xenium) and counts.
#               Covariates stay with the mouse.     -> permutation_null.csv, permutation_observed_hits.csv
#               To make hundreds of reruns feasible, voom weights are computed once per subclass
#               from the covariate-only model. The observed count is recomputed the same way
#               (row perm = 0), so it can differ by a few from the notebook's count.
#
# Usage: Rscript behavior_posthoc_limma.R mode=within|perm sn_dir=... sp_dir=... behavior_csv=...
#                out_dir=... hits_csv=.../replication_genes.csv [key=value ...]
# =============================================================================

suppressPackageStartupMessages({ library(limma); library(edgeR); library(data.table) })
.this <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
source(file.path(if (length(.this)) dirname(.this) else ".", "behavior_simple_limma.R"))

PCFG <- list(
  mode = "within",
  sn_dir = "limma_inputs/snrna", sp_dir = "limma_inputs/spatial",
  behavior_csv = "MYT1L_metrics_12-10-2026.csv", out_dir = "behavior_simple_out/posthoc",
  hits_csv = "replication_genes.csv",
  metrics = CFG$metrics,
  sn_covariates = c("batch", "sex"), sp_covariates = c("slide_id", "sex"),
  sp_mouse_meta_csv = NULL, sp_exclude_regions = NULL,
  sn_min_cells = 20, sn_min_mice = 12, sp_min_cells = 50, sp_min_mice = 10,
  genotype_col = "genotype", fdr = 0.10,
  n_perm = 200, perm_strata = "batch", seed = 1    # perm_strata: snRNA-seq mouse columns, or NULL
)

ct_key <- function(x) sub("^\\d+\\s+", "", as.character(x))   # '016 CA1-ProS Glut' -> 'CA1-ProS Glut'

# One modality: pseudobulk + per-mouse covariates (extra = columns needed beyond the model's)
load_mod <- function(p, mod, B, extra = NULL) {
  cfg <- modifyList(CFG, list(in_dir = p[[paste0(mod, "_dir")]], behavior_csv = p$behavior_csv,
                              min_cells = p[[paste0(mod, "_min_cells")]], min_mice = p[[paste0(mod, "_min_mice")]]))
  cfg$covariates <- p[[paste0(mod, "_covariates")]]
  cfg["mouse_meta_csv"] <- list(if (mod == "sp") p$sp_mouse_meta_csv else NULL)
  man <- fread(file.path(cfg$in_dir, "manifest.csv"), colClasses = "character")
  if (mod == "sp" && length(p$sp_exclude_regions)) man <- man[!region %in% p$sp_exclude_regions]
  look <- cfg; look$covariates <- unique(c(cfg$covariates, extra))
  pb <- read_pseudobulk(look, man, B$Z$mouse)
  mice <- unique(pb$meta$mouse)
  cat(sprintf("\n== %s: %d mice, %d subclasses, %d genes ==", mod, length(mice), uniqueN(pb$meta$cell_type), nrow(pb$counts)))
  cov <- if (length(look$covariates)) mouse_covariates(look, pb$cov, B$raw, mice) else data.table(mouse = mice)
  pb$meta[, ct := ct_key(cell_type)]
  list(pb = pb, mice = mice, cov = cov, cfg = cfg)
}

dge <- function(M, keys) {                                   # same filter + normalisation as the main script
  y <- DGEList(M$pb$counts[, keys, drop = FALSE])
  keep <- suppressWarnings(suppressMessages(filterByExpr(y)))
  if (sum(keep) < M$cfg$min_genes) return(NULL)
  calcNormFactors(y[keep, , keep.lib.sizes = FALSE])
}

# ---- mode = within -------------------------------------------------------------------
within_one <- function(M, B, ctk, b, genes, gcol) {
  na <- function(why) data.table(gene = genes, note = why)
  df <- merge(M$pb$meta[ct == ctk & n_cells >= M$cfg$min_cells],
              merge(setnames(B$Z[, c("mouse", b), with = FALSE], b, "x"), M$cov, by = "mouse"), by = "mouse")[!is.na(x)]
  if (nrow(df) < M$cfg$min_mice) return(na("too few mice"))
  df[, geno := toupper(as.character(get(gcol)))]
  y <- dge(M, df$key); if (is.null(y)) return(na("too few genes"))
  d1 <- build_design(df, c(gcol, M$cfg$covariates))          # genotype first: it is the last term to be dropped
  gcols <- grep(gcol, colnames(d1$X), fixed = TRUE, value = TRUE)
  if (!length(gcols)) return(na("genotype not separable from the covariates in these mice"))
  if (d1$resid_df < 3) return(na("too few mice for this model"))
  g <- intersect(genes, rownames(y))
  v <- voom(y, d1$X)
  t1 <- topTable(eBayes(lmFit(v, d1$X)), coef = "x", number = Inf, sort.by = "none")[g, ]
  out <- data.table(gene = g, n_WT = sum(df$geno == "WT"), n_HET = sum(df$geno == "HET"),
                    logFC_adj = t1$logFC, t_adj = t1$t, P_adj = t1$P.Value, r_adj = partial_r(v$E[g, , drop = FALSE], d1$X))
  # one slope per genotype (covariates and the genotype main effect shared)
  X2 <- cbind(d1$X[, colnames(d1$X) != "x", drop = FALSE], xWT = df$x * (df$geno == "WT"), xHET = df$x * (df$geno == "HET"))
  if (is.fullrank(X2) && nrow(X2) - ncol(X2) >= 3) {
    cm <- matrix(0, ncol(X2), 3, dimnames = list(colnames(X2), c("WT", "HET", "diff")))
    cm["xWT", "WT"] <- 1; cm["xHET", "HET"] <- 1; cm["xHET", "diff"] <- 1; cm["xWT", "diff"] <- -1
    f2 <- eBayes(contrasts.fit(lmFit(voom(y, X2), X2), cm))
    out[, `:=`(slope_WT = f2$coefficients[g, "WT"], P_WT = f2$p.value[g, "WT"],
               slope_HET = f2$coefficients[g, "HET"], P_HET = f2$p.value[g, "HET"], P_diff = f2$p.value[g, "diff"])]
  }
  merge(data.table(gene = genes), out, by = "gene", all.x = TRUE)[is.na(logFC_adj), note := "gene not tested"]
}

run_within <- function(p) {
  B <- read_behavior(list(behavior_csv = p$behavior_csv, beh_id_col = CFG$beh_id_col, metrics = p$metrics))
  hits <- fread(p$hits_csv)
  hits <- hits[toupper(as.character(replicated)) == "TRUE"]
  cat(sprintf("%d replicated hits: %d subclasses, %d behaviors\n", nrow(hits), uniqueN(hits$ct), uniqueN(hits$behavior)))
  res <- hits[, .(cell_type, ct, behavior, gene, logFC_sn = logFC_perSD_sn, P_sn = P.Value_sn,
                  logFC_sp = logFC_perSD_sp, P_sp = P.Value_sp)]
  for (mod in c("sn", "sp")) {
    M <- load_mod(p, mod, B, extra = p$genotype_col)
    part <- rbindlist(lapply(split(hits, by = c("ct", "behavior")), function(h)
      data.table(ct = h$ct[1], behavior = h$behavior[1], within_one(M, B, h$ct[1], h$behavior[1], h$gene, p$genotype_col))), fill = TRUE)
    for (cc in c("n_WT", "n_HET", "logFC_adj", "t_adj", "P_adj", "r_adj", "slope_WT", "P_WT", "slope_HET", "P_HET", "P_diff"))
      if (!cc %in% names(part)) set(part, j = cc, value = NA_real_)
    if (!"note" %in% names(part)) set(part, j = "note", value = NA_character_)
    if (anyNA(part$logFC_adj)) { cat("\nnot fit:\n"); print(part[is.na(logFC_adj), .N, by = .(ct, behavior, note)]) }
    part[, FDR_adj := p.adjust(P_adj, "BH")]                 # BH across the replicated rows only
    setnames(part, setdiff(names(part), c("ct", "behavior", "gene")), paste0(setdiff(names(part), c("ct", "behavior", "gene")), "_", mod))
    res <- merge(res, part, by = c("ct", "behavior", "gene"), all.x = TRUE, sort = FALSE)
  }
  res[, `:=`(same_dir_sn = sign(logFC_adj_sn) == sign(logFC_sn), same_dir_sp = sign(logFC_adj_sp) == sign(logFC_sp))]
  fwrite(res[order(P_adj_sn)], file.path(p$out_dir, "within_genotype.csv"))
  cat(sprintf("\n\nAfter adding genotype (of %d hits):\n", nrow(res)))
  cat(sprintf("  snRNA-seq: same direction %d, FDR < %.2g %d\n", sum(res$same_dir_sn, na.rm = TRUE), p$fdr, sum(res$same_dir_sn & res$FDR_adj_sn < p$fdr, na.rm = TRUE)))
  cat(sprintf("  Xenium   : same direction %d, FDR < %.2g %d\n", sum(res$same_dir_sp, na.rm = TRUE), p$fdr, sum(res$same_dir_sp & res$FDR_adj_sp < p$fdr, na.rm = TRUE)))
  cat("Done ->", file.path(p$out_dir, "within_genotype.csv"), "\n")
}

# ---- mode = perm ---------------------------------------------------------------------
# Weighted least squares for every gene at once, given fixed voom weights. Gives exactly what
# lmFit(weights) + eBayes() gives for the behavior coefficient.
prep_subset <- function(E, W, C) {
  Q <- list(); D <- list()
  for (j in seq_len(ncol(C))) {                              # orthogonalise the covariate columns, per gene
    q <- matrix(C[, j], nrow(E), ncol(E), byrow = TRUE)
    for (k in seq_along(Q)) q <- q - Q[[k]] * (rowSums(W * Q[[k]] * q) / D[[k]])
    Q[[j]] <- q; D[[j]] <- rowSums(W * q * q)
  }
  yr <- E
  for (k in seq_along(Q)) yr <- yr - Q[[k]] * (rowSums(W * Q[[k]] * yr) / D[[k]])
  list(W = W, Q = Q, WQ = lapply(seq_along(Q), function(k) W * Q[[k]] / D[[k]]),
       Wyr = W * yr, rss0 = rowSums(W * yr * yr), df = ncol(E) - ncol(C) - 1)
}
fast_fit <- function(P, x) {
  xr <- matrix(x, nrow(P$W), length(x), byrow = TRUE)
  for (k in seq_along(P$Q)) xr <- xr - P$Q[[k]] * as.numeric(P$WQ[[k]] %*% x)
  sxx <- rowSums(P$W * xr * xr); beta <- rowSums(P$Wyr * xr) / sxx
  s2 <- pmax(P$rss0 - beta^2 * sxx, 0) / P$df
  sv <- squeezeVar(s2, P$df)
  t <- beta * sqrt(sxx) / sqrt(sv$var.post)
  list(t = t, p = 2 * pt(-abs(t), df = pmin(P$df + sv$df.prior, P$df * length(t))))
}

# For one subclass: fits for every permutation x behavior. `fun` receives the fit.
perm_subclass <- function(M, ctk, Zp_list, metrics, fun) {
  base <- merge(M$pb$meta[ct == ctk & n_cells >= M$cfg$min_cells], M$cov, by = "mouse")
  if (nrow(base) < M$cfg$min_mice) return(invisible())
  y <- dge(M, base$key); if (is.null(y)) return(invisible())
  covs <- M$cfg$covariates
  X0 <- build_design(data.table(base, x = rnorm(nrow(base))), covs)$X
  v <- voom(y, X0[, colnames(X0) != "x", drop = FALSE])      # weights from the covariate-only model
  cache <- new.env()
  for (r in seq_along(Zp_list)) for (b in metrics) {
    x <- Zp_list[[r]][[b]][match(base$mouse, Zp_list[[r]]$mouse)]
    ok <- !is.na(x); if (sum(ok) < M$cfg$min_mice) next
    key <- paste0("drop:", paste(which(!ok), collapse = ","))
    if (is.null(cache[[key]])) {
      if (length(ls(cache)) > 20) rm(list = setdiff(ls(cache), "drop:"), envir = cache)   # bound memory
      des <- build_design(data.table(base[ok], x = x[ok]), covs)
      cache[[key]] <- if (des$resid_df < 3) NA else
        prep_subset(v$E[, ok, drop = FALSE], v$weights[, ok, drop = FALSE], des$X[, colnames(des$X) != "x", drop = FALSE])
    }
    if (!is.list(cache[[key]])) next
    f <- fast_fit(cache[[key]], x[ok])
    fun(r, b, rownames(v$E), f)
  }
}

run_perm <- function(p) {
  set.seed(p$seed)
  B <- read_behavior(list(behavior_csv = p$behavior_csv, beh_id_col = CFG$beh_id_col, metrics = p$metrics))
  SN <- load_mod(p, "sn", B, extra = p$perm_strata); SP <- load_mod(p, "sp", B)
  mice <- union(SN$mice, SP$mice)
  strata <- rep("all", length(mice))
  if (length(p$perm_strata)) {
    i <- match(mice, SN$cov$mouse)
    strata <- ifelse(is.na(i), "not in snRNA-seq", do.call(paste, c(SN$cov[i, p$perm_strata, with = FALSE], sep = "|")))
  }
  cat("\n\nmice per shuffling stratum:\n"); print(table(strata))
  Z <- B$Z[match(mice, mouse)]
  shuffle <- function() { i <- seq_along(mice); for (s in unique(strata)) { k <- which(strata == s); if (length(k) > 1) i[k] <- sample(k) }; i }
  Zp <- c(list(Z), lapply(seq_len(p$n_perm), function(r) data.table(mouse = mice, Z[shuffle(), p$metrics, with = FALSE])))   # [[1]] = observed
  cts <- intersect(unique(SN$pb$meta$ct), unique(SP$pb$meta$ct))
  sp_genes <- rownames(SP$pb$counts)
  cat(sprintf("\n%d subclasses in both assays; %d permutations + observed\n", length(cts), p$n_perm))

  n_disc <- numeric(length(Zp)); hits <- list()
  for (ctk in cts) {                                           # discovery
    perm_subclass(SN, ctk, Zp, p$metrics, function(r, b, genes, f) {
      h <- which(p.adjust(f$p, "BH") < p$fdr)
      n_disc[r] <<- n_disc[r] + length(h)
      h <- h[genes[h] %in% sp_genes]
      if (length(h)) hits[[length(hits) + 1]] <<- data.table(perm = r - 1L, ct = ctk, behavior = b, gene = genes[h], t_sn = f$t[h])
    })
    message("  discovery   ", ctk)
  }
  hits <- if (length(hits)) rbindlist(hits) else data.table(perm = integer(0), ct = character(0), behavior = character(0), gene = character(0), t_sn = numeric(0))
  rep <- list()
  for (ctk in unique(hits$ct)) {                               # replication
    hk <- hits[ct == ctk]
    perm_subclass(SP, ctk, Zp, p$metrics, function(r, b, genes, f) {
      h <- hk[perm == r - 1L & behavior == b & gene %in% genes]
      if (nrow(h)) rep[[length(rep) + 1]] <<- h[, `:=`(t_sp = f$t[match(gene, genes)], P_sp = f$p[match(gene, genes)])]
    })
    message("  replication ", ctk)
  }
  rep <- if (length(rep)) rbindlist(rep) else data.table(hits[0], t_sp = numeric(0), P_sp = numeric(0))
  rep[, FDR_rep := p.adjust(P_sp, "BH"), by = perm]            # BH across the testable hits of that run
  rep[, replicated := sign(t_sn) == sign(t_sp) & FDR_rep < p$fdr]
  out <- data.table(perm = seq_along(Zp) - 1L, discovery_hits = n_disc)
  out <- merge(out, rep[, .(testable = .N, replicated = sum(replicated)), by = perm], by = "perm", all.x = TRUE)
  for (b in p$metrics) {
    nb <- rep[replicated == TRUE & behavior == b, .N, by = perm]
    out[[paste0("replicated_", b)]] <- nb$N[match(out$perm, nb$perm)]
  }
  for (j in names(out)) set(out, which(is.na(out[[j]])), j, 0)
  fwrite(out, file.path(p$out_dir, "permutation_null.csv"))
  fwrite(rep[perm == 0 & replicated == TRUE], file.path(p$out_dir, "permutation_observed_hits.csv"))
  obs <- out[perm == 0]; nul <- out[perm > 0]
  cat(sprintf("\nreplicated hits: observed %d | shuffled: median %g, 95th percentile %g, max %g | empirical P = %.3g\n",
              obs$replicated, median(nul$replicated), quantile(nul$replicated, 0.95), max(nul$replicated),
              (1 + sum(nul$replicated >= obs$replicated)) / (1 + nrow(nul))))
  cat("Done ->", file.path(p$out_dir, "permutation_null.csv"), "\n")
}

if (sys.nframe() == 0) {
  p <- PCFG
  for (a in commandArgs(trailingOnly = TRUE)) {
    kv <- regmatches(a, regexpr("=", a), invert = TRUE)[[1]]
    if (length(kv) != 2 || !kv[1] %in% names(PCFG)) stop("bad argument: ", a)
    v <- if (kv[2] == "NULL") NULL else strsplit(kv[2], ",", fixed = TRUE)[[1]]
    if (!is.null(v) && is.numeric(PCFG[[kv[1]]])) v <- as.numeric(v)
    p[kv[1]] <- list(v)
  }
  dir.create(p$out_dir, showWarnings = FALSE, recursive = TRUE)
  if (p$mode == "within") run_within(p) else if (p$mode == "perm") run_perm(p) else stop("mode must be within or perm")
}
