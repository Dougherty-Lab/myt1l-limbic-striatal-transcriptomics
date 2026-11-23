#!/usr/bin/env Rscript
# =============================================================================
# behavior_transcriptome_limma.R
#
# Per-mouse association of behavior (L3 table: FED3 bandit 100-0 / 80-20,
# FR, PR, BEAM, individual behaviors, social) with
#   (1) subclass proportions per region     logit(prop) + limma   (propeller-style)
#   (2) pseudobulk expression per subclass  voom + limma
#   (3) MYT1L genotype-DEG signatures       fry (gene-set test, same design)
#
# Models (per behavior variable `beh`, z-scored):
#   within      ~ covariates + genotype + beh     -> coef "beh"
#               "does expression track behavior BEYOND genotype?"  PRIMARY.
#   interaction ~ covariates + genotype * beh     -> coef "genotypeHET:beh"
#               "is the brain-behavior slope different in HET?"
#   marginal    ~ covariates + beh                -> coef "beh"
#               descriptive only: genotype drives both sides, so hits here are
#               mostly genotype DEGs re-discovered through a behavioral proxy.
#
# Inputs: export_for_limma.py output (manifest.csv, *_counts.csv.gz, *_nexpr.csv.gz,
#         *_meta.csv, cell_counts.csv) + a behavior CSV with one row per mouse.
# Headless: every plot is written to file (PDF + PNG).
# =============================================================================

suppressPackageStartupMessages({
  library(limma); library(edgeR); library(data.table); library(ggplot2)
})

# ---- 0. Config ---------------------------------------------------------------
CFG <- list(
  in_dir          = "../res/behavior_limma/inputs/spatial",
  behavior_csv    = "MYT1L_metricsin.csv",
  beh_id_col      = "Mouse_ID",        # mouse ID column in the behavior table
  beh_genotype_col= "Genotype",        # cross-checked against the transcriptomic sheet
  beh_sex_col     = "Sex",
  mouse_col       = "sample",          # mouse ID column in the exported meta
  # extra per-mouse metadata (e.g. Xenium slide), merged onto the mouse table
  sample_meta_csv = NULL,              # e.g. "Myt1l_pilotProd_sample_meta.csv"
  sample_meta_id_col = NULL,           # NULL = auto-detect the column holding the mouse IDs
  sample_meta_cols = "slide_id",
  out_dir         = "../res/behavior_limma/out",
  # batch drops out automatically when constant (all behavior mice may be one cohort)
  covariates      = c("batch", "sex"), # may include behavior-table columns, e.g. "fed3_cohort"
  models          = c("within", "interaction"),
  test_vars       = "metrics",         # "composites" only if the panel has multi-metric domains
  regions         = NULL,              # NULL = everything in the manifest
  exclude_regions = NULL,
  focus_subclasses= NULL,              # NULL = every subclass passing filters
  # expression filters (match pseudobulk_de / PANEL_DEFAULTS)
  min_cells       = 50,                # per mouse x subclass (snRNA: 20)
  min_mice        = 10,
  min_per_geno    = 3,
  min_detect_frac = 0.05,
  min_detect_prop = 0.5,
  min_genes       = 50,
  exclude_gene_pattern = NULL,         # regex of genes never tested, e.g. "^mt-"
  # proportions
  prop_min_mean_cells = 20,
  prop_min_frac_mice  = 0.8,
  # signatures from snRNA-seq genotype DE (columns gene_symbol, cell_type, logFC, FDR)
  signature_csv   = NULL,              # e.g. "sn_de_all.csv"; NULL = skip fry
  sig_fdr         = 0.10,
  min_set_size    = 5,
  # reporting
  hit_fdr         = 0.10,
  sig_col         = "FDR",             # "FDR" (per subclass) or "FDR_global" for the summary plots
  n_plot_hits     = 24,                # max scatter pages (significant hits only)
  # calibration: permute behavior within genotype x sex, re-fit
  loo_top         = 0,                 # leave-one-mouse-out on the top N within-model families
  loo_behaviors   = NULL,              # restrict LOO family choice to these behaviors
  loo_fdr_col     = "FDR",             # which FDR defines a family's hits for LOO
  loo_only        = FALSE,             # TRUE: reuse out_dir's expression results, run LOO only
  perm_targets    = NULL,              # list(list(region="HPF", cell_type="CA1-ProS Glut", beh="BANDIT100_PeakAccuracy"))
  n_perm          = 200,
  seed            = 1
)

# Presets — pick one on the command line: Rscript behavior_transcriptome_limma.R snrna|spatial
PRESETS <- list(
  # 20 of 32 snRNA mice have behavior. Proportions here reflect dissection as much as
  # biology, so read the snRNA proportion results as secondary to scCODA/spatial.
  snrna = list(in_dir = "../res/behavior_limma/inputs/snrna",
               out_dir = "../res/behavior_limma/snrna",
               min_cells = 20, min_mice = 12, min_per_geno = 5,
               signature_csv = "../res/edgepy_HET_vs_WT_pseudobulk.csv"),
  # 12 of 24 spatial mice have behavior = the whole production cohort (6 WT / 6 HET,
  # 3F+3M each). Pilot (29110-*) has none. Residual df ~8: exploratory.
  # HY and sAMY are "not assessable" (coronal sampling/damage) and are excluded.
  spatial = list(in_dir = "../res/behavior_limma/inputs/spatial",
                 out_dir = "../res/behavior_limma/spatial",
                 min_cells = 50, min_mice = 10, min_per_geno = 4,
                 exclude_regions = c("HY", "sAMY"),
                 # slide replaces pilot/production batch (slide is nested in cohort, so it
                 # absorbs the cohort effect too). Falls back to sex-only if rank-deficient.
                 covariates = c("slide_id", "sex"),
                 sample_meta_csv = "Myt1l_pilotProd_sample_meta.csv",
                 signature_csv = "../res/edgepy_HET_vs_WT_pseudobulk.csv")
)

# ---- Behavior panel (columns of MYT1L_metricsin.csv) -------------------------
# One interpretable outcome per task. Each is z-scored across the 40 behavior mice, so
# every effect is "per 1 SD" — behavior_key.csv and the plot labels give 1 SD in raw units.
# transform: none | log (log1p) | logit (proportions; values >1 treated as %) | rint
# All "none" so the scatter x-axes and slopes read in the units you measured.
# Direction (higher value = ...):
#   PR1_Demand_alpha_FR    in exponential demand models higher alpha = more elastic demand
#                          = LOWER motivation — confirm your alpha follows that convention
#   BANDIT*_PeakAccuracy   better choice performance (HET lower)
#   BEAM_Mean_activity     more home-cage activity (HET higher)
#   FR1_%GrazingPellets    more pellets outside meals (HET higher); within genotype it
#                          correlates r = -0.59 with Bandit-100 accuracy — see notebook
BEHAVIOR_PANEL <- fread(text = "
metric,domain,label,transform
PR1_Demand_alpha_FR,demand,PR demand alpha,none
BANDIT100_PeakAccuracy,bandit100,Bandit 100-0 peak accuracy,none
BANDIT80_PeakAccuracy,bandit80,Bandit 80-20 peak accuracy,none
BEAM_Mean_activity,beam,BEAM mean activity,none
FR1_%GrazingPellets,grazing,FR1 % grazing pellets,none
")

# IDs are matched case-insensitively: rsd.DAMAGE spells production mice "Myt1l_001_*"
# while the sample sheet uses "MYT1L_001_*".
norm_id <- function(x) toupper(trimws(as.character(x)))

# Per-mouse metadata from a sample sheet (one row per section is fine). The ID column may
# carry suffixes ("MYT1L_001_5_25_Het_M", ".../MYT1L_001_5_25_Het_M.h5ad"), so a mouse ID
# matches when it appears as a whole token (bounded by start/_/ and end/_/.).
# Sections are summed to the mouse, so a mouse on >1 slide gets a combined label ("A+B").
match_ids <- function(vals, ids) {
  v <- norm_id(vals); out <- ifelse(v %in% ids, v, NA_character_)
  for (id in ids[order(-nchar(ids))]) {       # longest first, never overwrite
    pat <- paste0("(^|[_/])", gsub("([][{}()+*^$|\\\\?.-])", "\\\\\\1", id), "($|[_.])")
    hit <- is.na(out) & grepl(pat, v, perl = TRUE)
    out[hit] <- id
  }
  out
}

read_sample_meta <- function(path, id_col, cols, known_ids) {
  sm <- fread(path, colClasses = "character")
  if (is.null(id_col)) {                      # pick the column that matches the most mice
    hits <- sapply(names(sm), function(c) sum(!is.na(match_ids(sm[[c]], known_ids))))
    id_col <- names(which.max(hits))
    if (max(hits) == 0) stop(path, ": no column matches the transcriptomic mouse IDs")
  }
  miss <- setdiff(c(id_col, cols), names(sm)); if (length(miss)) stop(path, ": missing ", paste(miss, collapse = ", "))
  sm[, mouse := match_ids(get(id_col), known_ids)]
  message(sprintf("sample meta: '%s' -> %d/%d mice matched (%d rows unmatched, e.g. other cohort)",
                  id_col, uniqueN(sm$mouse[!is.na(sm$mouse)]), length(known_ids), sum(is.na(sm$mouse))))
  sm <- sm[!is.na(mouse), c("mouse", cols), with = FALSE]
  out <- sm[, lapply(.SD, function(v) paste(sort(unique(v)), collapse = "+")), by = mouse]
  # numeric columns (e.g. per-mouse contamination scores) back to numeric
  for (cc in cols) {
    num <- suppressWarnings(as.numeric(out[[cc]]))
    if (!anyNA(num[!is.na(out[[cc]]) & out[[cc]] != ""])) set(out, j = cc, value = num)
  }
  for (cc in cols) {
    multi <- out[grepl("+", get(cc), fixed = TRUE), mouse]
    if (length(multi)) warning(cc, ": mice with sections on >1 level (combined label used): ",
                               paste(multi, collapse = ", "))
  }
  out
}

# How each categorical covariate lines up with genotype among the mice actually used.
# With 12 mice, a slide that is mostly one genotype costs df and soaks up genotype signal.
cramers_v <- function(a, b) {
  tab <- table(a, b); if (min(dim(tab)) < 2) return(0)
  chi <- suppressWarnings(chisq.test(tab, correct = FALSE)$statistic)
  as.numeric(sqrt(chi / sum(tab) / (min(dim(tab)) - 1)))
}
covariate_report <- function(mice, covariates) {
  rows <- list()
  for (cv in intersect(covariates, names(mice))) {
    v <- mice[[cv]]
    if (is.numeric(v) && length(unique(v)) > 6) next
    cat(sprintf("\n[%s] vs genotype (Cramer's V = %.2f)\n", cv, cramers_v(v, mice$genotype)))
    print(table(level = v, genotype = mice$genotype))
    rows[[cv]] <- data.table(covariate = cv, n_levels = length(unique(v)),
                             cramers_v_genotype = cramers_v(v, mice$genotype))
  }
  rbindlist(rows)
}

# ---- 1. Behavior preparation -------------------------------------------------
transform_metric <- function(x, how, name) {
  x <- suppressWarnings(as.numeric(x))
  switch(how,
    none  = x,
    log   = { if (any(x < 0, na.rm = TRUE)) stop(name, ": negative values, can't log1p"); log1p(x) },
    logit = { if (max(x, na.rm = TRUE) > 1) x <- x / 100
              eps <- 1e-3; qlogis(pmin(pmax(x, eps), 1 - eps)) },
    rint  = { n <- sum(!is.na(x)); qnorm((rank(x, na.last = "keep") - 0.5) / n) },
    stop(name, ": unknown transform '", how, "'"))
}

prep_behavior <- function(beh, panel, id_col) {
  beh <- copy(as.data.table(beh))
  if (!id_col %in% names(beh)) stop("Behavior table has no '", id_col, "' column")
  setnames(beh, id_col, "mouse")
  beh[, mouse := norm_id(mouse)]
  if (anyDuplicated(beh$mouse)) stop("Duplicate mouse IDs in behavior table: ",
                                     paste(unique(beh$mouse[duplicated(beh$mouse)]), collapse = ", "))
  miss <- setdiff(panel$metric, names(beh))
  if (length(miss)) stop("Panel metrics not in behavior table: ", paste(miss, collapse = ", "))

  Z <- data.table(mouse = beh$mouse)
  for (i in seq_len(nrow(panel))) {
    m <- panel$metric[i]
    Z[[m]] <- as.numeric(scale(transform_metric(beh[[m]], panel$transform[i], m)))
  }

  # PC1 composite per domain. PC1 pools genotypes, so it will often BE the genotype
  # axis; that's expected — the within-genotype model asks about residual variation.
  loads <- list()
  for (dom in unique(panel$domain)) {
    ms <- panel[domain == dom, metric]
    if (length(ms) < 2) next
    X <- as.matrix(Z[, ..ms]); cc <- complete.cases(X)
    if (sum(cc) < 8) { warning(dom, ": <8 complete mice, no composite"); next }
    pc <- prcomp(X[cc, , drop = FALSE], center = TRUE, scale. = TRUE)
    s <- pc$x[, 1]; r <- pc$rotation[, 1]
    if (cor(s, X[cc, 1]) < 0) { s <- -s; r <- -r }       # sign: follows first metric listed
    v <- rep(NA_real_, nrow(Z)); v[cc] <- as.numeric(scale(s))
    Z[[paste0("PC1_", dom)]] <- v
    loads[[dom]] <- data.table(domain = dom, metric = ms, loading = r,
                               pc1_var_explained = summary(pc)$importance[2, 1])
  }
  # key: what 1 SD means in raw units, for reading logFC_perSD
  key <- rbindlist(lapply(seq_len(nrow(panel)), function(i) {
    m <- panel$metric[i]; x <- suppressWarnings(as.numeric(beh[[m]]))
    data.table(behavior = m, label = if ("label" %in% names(panel)) panel$label[i] else m,
               transform = panel$transform[i], n = sum(!is.na(x)),
               mean_raw = mean(x, na.rm = TRUE), sd_raw = sd(x, na.rm = TRUE),
               min_raw = min(x, na.rm = TRUE), max_raw = max(x, na.rm = TRUE))
  }))
  list(Z = Z, loadings = rbindlist(loads), raw = beh, key = key)
}

# Labels used on every plot. .BEH_KEY is filled in main().
.BEH_KEY <- NULL
beh_label <- function(b, sd = TRUE) {
  k <- .BEH_KEY; i <- if (is.null(k)) NA else match(b, k$behavior)
  ifelse(is.na(i), b, if (sd) sprintf("%s\n(1 SD = %s)", k$label[i], signif(k$sd_raw[i], 2)) else k$label[i])
}

# ---- 2. Design ---------------------------------------------------------------
bt <- function(x) if (length(x)) paste0("`", x, "`") else character(0)   # names like "FR1_%GrazingPellets"
collapse_rare <- function(x, min_n = 2) {
  x <- as.character(x); tab <- table(x)
  x[x %in% names(tab)[tab < min_n]] <- "_rare"; x
}

covariate_frame <- function(df, covariates) {
  d <- data.frame(row.names = seq_len(nrow(df)))
  used <- character(0)
  for (cv in covariates) {
    v <- df[[cv]]
    if (is.null(v) || anyNA(v) || length(unique(v)) < 2) next
    if (is.numeric(v) && length(unique(v)) > 6) {
      d[[cv]] <- as.numeric(scale(v))
    } else {
      v <- collapse_rare(v)
      if (length(unique(v)) < 2) next
      d[[cv]] <- factor(v)
    }
    used <- c(used, cv)
  }
  list(d = d, used = used)
}

build_design <- function(df, beh, covariates, model) {
  cf <- covariate_frame(df, covariates)
  d <- cf$d; used <- cf$used
  d$genotype <- factor(df$genotype, levels = c("WT", "HET"))
  d$beh <- df[[beh]]
  rhs <- switch(model, within = "genotype + beh", interaction = "genotype * beh",
                marginal = "beh", stop("unknown model ", model))
  coef <- if (model == "interaction") "genotypeHET:beh" else "beh"
  repeat {
    X <- model.matrix(as.formula(paste("~", paste(c(bt(used), rhs), collapse = " + "))), d)
    if (is.fullrank(X)) break
    if (!length(used)) return(NULL)
    used <- head(used, -1)                    # drop covariates last-first, as in pbde
  }
  # VIF of the tested column: how much of it is already explained by genotype/covariates.
  # High VIF (>5) = behavior is nearly a genotype label in this subset; little power left.
  j <- which(colnames(X) == coef)
  r2 <- summary(lm(X[, j] ~ X[, -c(1, j), drop = FALSE]))$r.squared
  list(X = X, coef = coef, covariates_used = paste(used, collapse = "+"),
       resid_df = nrow(X) - ncol(X), vif = 1 / max(1 - r2, 1e-8))
}

# Genotype effect on each behavior (SD units). Sanity check that the RL deficit
# reproduces in the mice that actually have transcriptomic data.
behavior_genotype_effects <- function(mice, beh_vars, covariates, drop = NULL) {
  # behavior covariates (e.g. grazing in the sensitivity run) are left out here: adjusting
  # grazing's genotype effect for grazing itself zeroes it and flips het_like at random
  # sample-meta columns (tech_pc1, slide_id) describe the tissue, not the behavior test
  covariates <- setdiff(covariates, c(beh_vars, BEHAVIOR_PANEL$metric, drop))
  rbindlist(lapply(beh_vars, function(b) {
    df <- mice[!is.na(mice[[b]])]
    cf <- covariate_frame(df, covariates)
    d <- cf$d; d$genotype <- factor(df$genotype, c("WT", "HET")); d$y <- df[[b]]
    fit <- lm(as.formula(paste("y ~", paste(c(bt(cf$used), "genotype"), collapse = " + "))), d)
    co <- summary(fit)$coefficients["genotypeHET", ]
    data.table(behavior = b, n_WT = sum(d$genotype == "WT"), n_HET = sum(d$genotype == "HET"),
               HET_minus_WT_SD = co[1], P = co[4],
               R2_genotype_only = summary(lm(y ~ genotype, d))$r.squared)
  }))[, FDR := p.adjust(P, "BH")][]
}

# Interaction model: report the WT and HET slopes themselves, not just their difference.
# beh = WT slope (WT is the reference level); beh + genotypeHET:beh = HET slope.
genotype_slopes <- function(fit0, X, robust) {
  cm <- matrix(0, ncol(X), 2, dimnames = list(colnames(X), c("WT", "HET")))
  cm["beh", ] <- 1; cm["genotypeHET:beh", "HET"] <- 1
  f <- eBayes(contrasts.fit(fit0, cm), robust = robust)
  data.table(slope_WT = f$coefficients[, "WT"], P_WT = f$p.value[, "WT"],
             slope_HET = f$coefficients[, "HET"], P_HET = f$p.value[, "HET"])
}
# Plain-language pattern for an interaction hit (nominal per-genotype P, descriptive only).
slope_pattern <- function(sW, pW, sH, pH, alpha = 0.05) {
  w <- pW < alpha; h <- pH < alpha
  fifelse(w & h & sign(sW) != sign(sH), "opposite slopes",
  fifelse(w & !h, "WT only (lost in HET)",
  fifelse(h & !w, "HET only (gained in HET)",
  fifelse(w & h, "both, different strength", "neither alone (difference only)"))))
}

# ---- 3. Proportions ----------------------------------------------------------
run_proportions <- function(cell_counts, mice, beh_vars, cfg) {
  res <- list()
  for (reg in unique(cell_counts$region)) {
    cc <- cell_counts[region == reg]
    W <- dcast(cc, mouse ~ cell_type, value.var = "n_cells", fill = 0, fun.aggregate = sum)
    M <- as.matrix(W[, -1, with = FALSE]); rownames(M) <- W$mouse
    M <- M[rownames(M) %in% mice$mouse, , drop = FALSE]
    if (nrow(M) < cfg$min_mice) next
    # proportions over ALL subclasses in the region; test only the abundant ones
    P <- (M + 0.5) / rowSums(M + 0.5)
    keep <- colMeans(M) >= cfg$prop_min_mean_cells & colMeans(M > 0) >= cfg$prop_min_frac_mice
    Y <- t(qlogis(P[, keep, drop = FALSE]))
    for (b in beh_vars) for (mdl in cfg$models) {
      df <- mice[match(colnames(Y), mouse)]
      ok <- !is.na(df[[b]])
      df <- df[ok]
      if (nrow(df) < cfg$min_mice || min(table(factor(df$genotype, c("WT", "HET")))) < cfg$min_per_geno) next
      des <- build_design(df, b, cfg$covariates, mdl)
      if (is.null(des) || des$resid_df < 3) next
      rob <- nrow(Y) >= 10
      fit0 <- lmFit(Y[, ok, drop = FALSE], des$X); fit <- eBayes(fit0, robust = rob)
      tt <- topTable(fit, coef = des$coef, number = Inf, sort.by = "none")
      r <- data.table(region = reg, cell_type = rownames(tt), behavior = b,
        model = mdl, logFC = tt$logFC, t = tt$t, P.Value = tt$P.Value, FDR = tt$adj.P.Val,
        mean_prop = colMeans(P[ok, rownames(tt), drop = FALSE]), n = nrow(df),
        vif_beh = des$vif, covariates_used = des$covariates_used)
      if (mdl == "interaction") r <- cbind(r, genotype_slopes(fit0, des$X, rob))
      res[[length(res) + 1]] <- r
    }
  }
  out <- rbindlist(res, fill = TRUE)
  if ("slope_WT" %in% names(out))
    out[model == "interaction", pattern := slope_pattern(slope_WT, P_WT, slope_HET, P_HET)]
  out
}

# ---- 4. Expression -----------------------------------------------------------
read_region <- function(cfg, row) {
  rd <- function(f) { x <- fread(file.path(cfg$in_dir, f)); m <- as.matrix(x[, -1, with = FALSE])
                      rownames(m) <- x[[1]]; m }
  meta <- fread(file.path(cfg$in_dir, row$meta))
  setnames(meta, cfg$mouse_col, "mouse"); meta[, mouse := norm_id(mouse)]
  if (anyDuplicated(meta[, .(mouse, cell_type)]))
    stop(row$region, ": >1 pseudosample per mouse x subclass. Sum sections to the mouse first.")
  list(counts = rd(row$counts),
       nexpr  = if (nzchar(row$nexpr)) rd(row$nexpr) else NULL,
       meta   = meta)
}

prep_voom <- function(R, df, X, cfg) {
  y <- DGEList(R$counts[, df$pseudosample, drop = FALSE])
  keep <- filterByExpr(y, group = df$genotype)
  if (length(cfg$exclude_gene_pattern) && nzchar(cfg$exclude_gene_pattern))
    keep <- keep & !grepl(cfg$exclude_gene_pattern, rownames(y), perl = TRUE)
  if (!is.null(R$nexpr)) {
    frac <- sweep(R$nexpr[rownames(y), df$pseudosample, drop = FALSE], 2, df$n_cells, "/")
    keep <- keep & rowMeans(frac >= cfg$min_detect_frac) >= cfg$min_detect_prop
  }
  if (sum(keep) < cfg$min_genes) return(NULL)
  y <- (if (exists("normLibSizes")) normLibSizes else calcNormFactors)(y[keep, , keep.lib.sizes = FALSE])
  voom(y, X)
}

build_signatures <- function(sn_de, cfg) {
  if (is.null(sn_de)) return(NULL)
  sig <- sn_de[FDR < cfg$sig_fdr]
  sets <- list()
  for (ct in unique(sig$cell_type)) {
    s <- sig[cell_type == ct]
    sets[[ct]] <- list(up = unique(s[logFC > 0, gene_symbol]), down = unique(s[logFC < 0, gene_symbol]))
  }
  # pooled signature across all subclasses (genes with a consistent sign only)
  agg <- sig[, .(dir = unique(sign(logFC))), by = gene_symbol][, if (.N == 1) .SD, by = gene_symbol]
  sets[["ALL_DEG"]] <- list(up = agg[dir > 0, gene_symbol], down = agg[dir < 0, gene_symbol])
  sets
}

run_expression <- function(man, mice, beh_vars, sigs, geno_eff, cfg) {
  gene_res <- list(); fry_res <- list(); log <- list()
  for (i in seq_len(nrow(man))) {
    row <- man[i]; R <- read_region(cfg, row)
    message("== ", row$region)
    cts <- unique(R$meta$cell_type)
    if (!is.null(cfg$focus_subclasses)) cts <- intersect(cts, cfg$focus_subclasses)
    for (ct in cts) {
      base <- merge(R$meta[cell_type == ct & n_cells >= cfg$min_cells,
                           .(pseudosample, mouse, n_cells)], mice, by = "mouse")
      for (b in beh_vars) for (mdl in cfg$models) {
        df <- base[!is.na(base[[b]])]
        ng <- table(factor(df$genotype, c("WT", "HET")))
        lg <- data.table(region = row$region, cell_type = ct, behavior = b, model = mdl,
                         n = nrow(df), n_WT = ng[["WT"]], n_HET = ng[["HET"]], status = "ok")
        if (nrow(df) < cfg$min_mice || min(ng) < cfg$min_per_geno) {
          log[[length(log) + 1]] <- lg[, status := "too_few_mice"]; next }
        des <- build_design(df, b, cfg$covariates, mdl)
        if (is.null(des) || des$resid_df < 3) {
          log[[length(log) + 1]] <- lg[, status := "design"]; next }
        v <- prep_voom(R, df, des$X, cfg)
        if (is.null(v)) { log[[length(log) + 1]] <- lg[, status := "too_few_genes"]; next }
        fit0 <- lmFit(v, des$X); fit <- eBayes(fit0, robust = TRUE)
        tt <- topTable(fit, coef = des$coef, number = Inf, sort.by = "none")
        gr <- data.table(region = row$region, cell_type = ct,
          behavior = b, model = mdl, gene = rownames(tt), logFC_perSD = tt$logFC,
          AveExpr = tt$AveExpr, t = tt$t, P.Value = tt$P.Value, FDR = tt$adj.P.Val)
        if (mdl == "interaction") gr <- cbind(gr, genotype_slopes(fit0, des$X, TRUE))
        gene_res[[length(gene_res) + 1]] <- gr
        lg[, `:=`(covariates_used = des$covariates_used, resid_df = des$resid_df,
                  vif_beh = des$vif, n_genes = nrow(v), n_hits = sum(tt$adj.P.Val < cfg$hit_fdr))]
        log[[length(log) + 1]] <- lg

        # fry on genotype-DEG signatures: own subclass + pooled
        if (!is.null(sigs)) {
          idx <- list()
          for (s in intersect(c(ct, "ALL_DEG"), names(sigs))) for (d in c("up", "down")) {
            g <- which(rownames(v) %in% sigs[[s]][[d]])
            if (length(g) >= cfg$min_set_size) idx[[paste0(ifelse(s == ct, "own", s), "_HET", d)]] <- g
          }
          if (length(idx)) {
            fr <- fry(v, index = idx, design = des$X, contrast = des$coef, sort = "none")
            fry_res[[length(fry_res) + 1]] <- data.table(region = row$region, cell_type = ct,
              behavior = b, model = mdl, set = rownames(fr), NGenes = fr$NGenes,
              Direction = fr$Direction, PValue = fr$PValue, PValue.Mixed = fr$PValue.Mixed)
          }
        }
      }
    }
  }
  genes <- rbindlist(gene_res, fill = TRUE)
  if ("slope_WT" %in% names(genes))
    genes[model == "interaction", pattern := slope_pattern(slope_WT, P_WT, slope_HET, P_HET)]
  # FDR: per region x subclass x behavior x model (field-standard per-cell-type BH),
  # plus a global BH within each behavior x model across all subclasses/regions.
  if (nrow(genes)) genes[, FDR_global := p.adjust(P.Value, "BH"), by = .(behavior, model)]
  fr <- rbindlist(fry_res)
  if (nrow(fr)) {
    fr[, FDR := p.adjust(PValue, "BH"), by = .(behavior, model)]
    # "HET-like": within genotype, mice whose signature looks more HET also look more
    # HET behaviorally (sign of genotype effect on that behavior).
    ge <- setNames(sign(geno_eff$HET_minus_WT_SD), geno_eff$behavior)
    fr[, het_like := ifelse(model == "within",
          (ifelse(Direction == "Up", 1, -1) * ifelse(grepl("HETup$", set), 1, -1)) == ge[behavior],
          NA)]
  }
  list(genes = genes, fry = fr, log = rbindlist(log, fill = TRUE))
}

# ---- 5. Calibration: permute behavior within genotype x sex -------------------
perm_null <- function(man, mice, target, cfg) {
  set.seed(cfg$seed)
  R <- read_region(cfg, man[region == target$region])
  df0 <- merge(R$meta[cell_type == target$cell_type & n_cells >= cfg$min_cells,
                      .(pseudosample, mouse, n_cells)], mice, by = "mouse")
  df0 <- df0[!is.na(df0[[target$beh]])]
  strata <- interaction(df0$genotype, if ("sex" %in% names(df0)) df0$sex else 1, drop = TRUE)
  one <- function(df) {
    des <- build_design(df, target$beh, cfg$covariates, "within")
    v <- prep_voom(R, df, des$X, cfg)
    tt <- topTable(eBayes(lmFit(v, des$X), robust = TRUE), coef = "beh", number = Inf)
    c(n_hits = sum(tt$adj.P.Val < cfg$hit_fdr), min_p = min(tt$P.Value))
  }
  real <- one(df0)
  null <- t(replicate(cfg$n_perm, {
    df <- copy(df0)
    for (s in levels(strata)) { k <- which(strata == s); df[[target$beh]][k] <- df0[[target$beh]][sample(k)] }
    one(df) }))
  data.table(region = target$region, cell_type = target$cell_type, behavior = target$beh,
             real_hits = real[["n_hits"]], null_median = median(null[, 1]),
             null_p90 = quantile(null[, 1], 0.9), empirical_p = mean(null[, 1] >= real[["n_hits"]]),
             real_min_p = real[["min_p"]], empirical_p_minp = mean(null[, 2] <= real[["min_p"]]))
}

# ---- 5b. Leave-one-mouse-out: are the biggest families carried by a few animals? ----
loo_check <- function(man, mice, genes, cfg) {
  fc <- cfg$loo_fdr_col
  g0 <- genes[model == "within" & get(fc) < cfg$hit_fdr]
  if (length(cfg$loo_behaviors)) g0 <- g0[behavior %in% cfg$loo_behaviors]
  top <- g0[, .N, by = .(region, cell_type, behavior)][order(-N)]
  top <- top[seq_len(min(nrow(top), cfg$loo_top))]
  out <- list(); per_gene <- list()
  for (i in seq_len(nrow(top))) {
    tg <- top[i]; R <- read_region(cfg, man[region == tg$region])
    full <- g0[region == tg$region & cell_type == tg$cell_type & behavior == tg$behavior, gene]
    df0 <- merge(R$meta[cell_type == tg$cell_type & n_cells >= cfg$min_cells,
                        .(pseudosample, mouse, n_cells)], mice, by = "mouse")
    df0 <- df0[!is.na(df0[[tg$behavior]])]
    message(sprintf("LOO %s | %s | %s: %d mice", tg$region, tg$cell_type, tg$behavior, nrow(df0)))
    for (m in df0$mouse) {
      df <- df0[mouse != m]
      des <- build_design(df, tg$behavior, cfg$covariates, "within")
      if (is.null(des) || des$resid_df < 3) next
      v <- prep_voom(R, df, des$X, cfg); if (is.null(v)) next
      tt <- topTable(eBayes(lmFit(v, des$X), robust = TRUE), coef = "beh", number = Inf)
      sig <- rownames(tt)[tt$adj.P.Val < cfg$hit_fdr]   # per-subclass BH within the refit
      # per-gene jackknife: the full-data hits' effect and P with this mouse left out
      kg <- intersect(full, rownames(tt))
      per_gene[[length(per_gene) + 1]] <- data.table(cell_type = tg$cell_type,
        behavior = tg$behavior, dropped = m, gene = kg, logFC_loo = tt[kg, "logFC"],
        t_loo = tt[kg, "t"], P_loo = tt[kg, "P.Value"])
      out[[length(out) + 1]] <- data.table(region = tg$region, cell_type = tg$cell_type,
        behavior = tg$behavior, dropped = m, genotype = df0[mouse == m, genotype],
        beh_z = df0[mouse == m][[tg$behavior]], n_cells = df0[mouse == m, n_cells],
        n_hits_full = length(full), n_hits = length(sig), frac_full_retained = mean(full %in% sig))
    }
  }
  pg <- rbindlist(per_gene)
  if (nrow(pg)) {
    full_tab <- g0[, .(cell_type, behavior, gene, logFC_full = logFC_perSD, P_full = P.Value)]
    pg <- merge(pg, full_tab, by = c("cell_type", "behavior", "gene"))
    fwrite(pg, file.path(cfg$out_dir, "loo_genes.csv"))
    gs <- pg[, .(n_drops = .N,
                 same_sign_all = all(sign(logFC_loo) == sign(logFC_full)),
                 max_P_loo = max(P_loo), median_P_loo = median(P_loo),
                 worst_drop = dropped[which.max(P_loo)]),
             by = .(cell_type, behavior, gene, logFC_full, P_full)]
    gs[, jackknife_stable := same_sign_all & max_P_loo < 0.01]
    fwrite(gs, file.path(cfg$out_dir, "loo_gene_summary.csv"))
    cat("\nPer-gene jackknife (stable = same sign in every drop and max P < 0.01):\n")
    print(gs[, .(genes = .N, same_sign = sum(same_sign_all), stable = sum(jackknife_stable)),
             by = .(cell_type, behavior)])
  }
  rbindlist(out)
}

plot_loo <- function(loo, cfg) {
  loo <- copy(loo)[, fam := sprintf("%s\n%s", cell_type, beh_label(behavior, sd = FALSE))]
  p <- ggplot(loo, aes(beh_z, n_hits, colour = genotype)) +
    geom_hline(aes(yintercept = n_hits_full), linetype = 2, colour = "grey50") +
    geom_point(size = 1.8) +
    geom_text(data = loo[, .SD[which.min(n_hits)], by = fam],
              aes(label = sub("^MYT1L_001_", "", dropped)), vjust = -0.8, size = 2.3, colour = "black") +
    scale_colour_manual(values = GENO_COLS) + facet_wrap(~ fam, scales = "free_y") + expand_limits(y = 0) +
    labs(x = "behavior of the dropped mouse (z)", y = sprintf("genes at FDR < %.2g", cfg$hit_fdr),
         title = "Leave-one-mouse-out: hits remaining (dashed = all mice)") +
    theme_bw(base_size = 8) + theme(legend.position = "top")
  save_plot(p, "loo_check", 9, 2.2 * ceiling(uniqueN(loo$fam) / 3) + 1, cfg)
}

# ---- 6. Plots (files only) ----------------------------------------------------
GENO_COLS <- c(WT = "#2A788E", HET = "#7AD151")
save_plot <- function(p, stem, w, h, cfg) {
  ggsave(file.path(cfg$out_dir, paste0(stem, ".pdf")), p, width = w, height = h)
  ggsave(file.path(cfg$out_dir, paste0(stem, ".png")), p, width = w, height = h, dpi = 200)
}

plot_heatmap <- function(dt, fill, star, title, stem, cfg) {
  if (!nrow(dt)) return(invisible())
  p <- ggplot(dt, aes(behavior, cell_type, fill = .data[[fill]])) + geom_tile(colour = "white") +
    geom_text(aes(label = ifelse(.data[[star]], "*", "")), size = 4, vjust = 0.75) +
    scale_fill_gradient2(low = "#2166ac", mid = "white", high = "#b2182b") +
    facet_grid(region ~ model, scales = "free_y", space = "free_y") +
    labs(title = title, x = NULL, y = NULL) + theme_minimal(base_size = 8) +
    theme(axis.text.x = element_text(angle = 50, hjust = 1), panel.grid = element_blank())
  n_y <- uniqueN(dt[, .(region, cell_type)]); n_x <- uniqueN(dt$behavior) * uniqueN(dt$model)
  save_plot(p, stem, max(6, 0.3 * n_x + 3), max(4, 0.18 * n_y + 2), cfg)
}

# ---- 6b. Summary plots: significant results only ------------------------------
empty_plot <- function(stem, msg, cfg) {
  save_plot(ggplot() + annotate("text", x = 0, y = 0, label = msg, size = 4) + theme_void(),
            stem, 5, 1.5, cfg)
}
is_sig <- function(dt, cfg) {
  col <- if (cfg$sig_col %in% names(dt)) cfg$sig_col else "FDR"
  !is.na(dt[[col]]) & dt[[col]] < cfg$hit_fdr
}
# order rows within each facet (ggplot has no reorder-within)
within_order <- function(lab, grp, val) {
  key <- paste(lab, grp, sep = "___"); factor(key, levels = unique(key[order(grp, val)]))
}
strip_key <- function(x) sub("___.*$", "", x)
reg_sfx <- function(r) if (uniqueN(r) > 1) paste0(" (", r, ")") else rep("", length(r))

plot_summaries <- function(props, ex, beh_vars, cfg) {
  thr <- sprintf("%s < %.2g", cfg$sig_col, cfg$hit_fdr)
  blev <- beh_label(beh_vars)                      # facet order = panel order
  bfac <- function(b) factor(beh_label(b), levels = blev)
  g  <- if (nrow(ex$genes)) ex$genes[is_sig(ex$genes, cfg)] else data.table()
  fr <- if (nrow(ex$fry))   ex$fry[is_sig(ex$fry, cfg)]     else data.table()
  pr <- if (nrow(props))    props[is_sig(props, cfg)]       else data.table()
  fwrite(g,  file.path(cfg$out_dir, "significant_genes.csv"))
  fwrite(fr, file.path(cfg$out_dir, "significant_signatures.csv"))
  fwrite(pr, file.path(cfg$out_dir, "significant_proportions.csv"))

  # 1. one-page overview: how many significant results per behavior, zeros included
  types <- c("genes (gene x subclass)", "MYT1L signatures", "subclass proportions")
  cnt <- rbind(
    if (nrow(g))  g[,  .(n = .N), by = .(behavior, model)][, type := types[1]],
    if (nrow(fr)) fr[, .(n = .N), by = .(behavior, model)][, type := types[2]],
    if (nrow(pr)) pr[, .(n = .N), by = .(behavior, model)][, type := types[3]])
  grid <- CJ(behavior = beh_vars, model = cfg$models, type = types)
  cnt <- if (is.null(cnt)) grid[, n := 0L] else merge(grid, cnt, all.x = TRUE)[is.na(n), n := 0L]
  cnt[, `:=`(lab = factor(beh_label(behavior, sd = FALSE), levels = rev(beh_label(beh_vars, sd = FALSE))),
             type = factor(type, levels = types))]
  p <- ggplot(cnt, aes(n, lab, fill = model)) +
    geom_col(position = position_dodge(0.8), width = 0.75) +
    geom_text(aes(label = n), position = position_dodge(0.8), hjust = -0.2, size = 2.6) +
    facet_wrap(~ type, scales = "free_x") +
    scale_fill_manual(values = c(within = "grey30", interaction = "#E69F00")) +
    scale_x_continuous(expand = expansion(mult = c(0, 0.25))) +
    labs(x = sprintf("significant results (%s)", thr), y = NULL,
         title = "Behavior x transcriptome: significant results") +
    theme_classic(base_size = 9) + theme(legend.position = "top", panel.spacing.x = unit(1.2, "lines"))
  save_plot(p, "summary_overview", 9, 3.2, cfg)

  # 2. which subclasses carry gene hits (only rows with >=1 hit)
  if (nrow(g)) {
    d <- g[, .(n = .N, frac_up = mean(logFC_perSD > 0)), by = .(region, cell_type, behavior, model)]
    d[, lab := factor(beh_label(behavior, sd = FALSE), levels = beh_label(beh_vars, sd = FALSE))]
    if (uniqueN(d$region) == 1) d[, region := ""]
    p <- ggplot(d, aes(lab, cell_type, size = n, colour = frac_up)) + geom_point() +
      scale_colour_gradient2(low = "#2166ac", mid = "grey65", high = "#b2182b", midpoint = 0.5,
                             limits = c(0, 1), name = "fraction of hits\nhigher when\nbehavior higher") +
      scale_size_area(max_size = 7, name = "n genes") +
      facet_grid(region ~ model, scales = "free_y", space = "free_y") +
      labs(x = NULL, y = NULL, title = sprintf("Subclasses with behavior-associated genes (%s)", thr)) +
      theme_bw(base_size = 8) + theme(axis.text.x = element_text(angle = 40, hjust = 1))
    save_plot(p, "summary_gene_hits_by_subclass", 8, max(3, 0.22 * uniqueN(d[, .(region, cell_type)]) + 1.8), cfg)
  } else empty_plot("summary_gene_hits_by_subclass", sprintf("No gene hits at %s", thr), cfg)

  # 3. top within-genotype genes per behavior: effect size per SD
  gw <- if (nrow(g)) g[model == "within"][order(P.Value)][, head(.SD, 12), by = behavior] else g
  if (nrow(gw)) {
    gw[, `:=`(lab = paste0(gene, "  ", cell_type, reg_sfx(region)), blab = bfac(behavior))]
    gw[, y := within_order(lab, as.integer(blab), logFC_perSD)]
    p <- ggplot(gw, aes(logFC_perSD, y, colour = logFC_perSD > 0)) +
      geom_vline(xintercept = 0, colour = "grey60") +
      geom_segment(aes(x = 0, xend = logFC_perSD, yend = y)) + geom_point(size = 2) +
      scale_colour_manual(values = c(`TRUE` = "#b2182b", `FALSE` = "#2166ac"), guide = "none") +
      scale_y_discrete(labels = strip_key) + facet_wrap(~ blab, scales = "free_y", ncol = 2) +
      labs(x = "log2 expression change per 1 SD of behavior (genotype held fixed)", y = NULL,
           title = sprintf("Top within-genotype gene associations (%s)", thr)) +
      theme_bw(base_size = 8)
    save_plot(p, "summary_top_genes_within", 10, max(3, 0.17 * nrow(gw) / 2 + 2), cfg)
  } else empty_plot("summary_top_genes_within", sprintf("No within-genotype gene hits at %s", thr), cfg)

  # 4. interaction hits: the WT and HET slopes side by side (genes + proportions)
  gi <- rbind(
    if (nrow(g) && "slope_WT" %in% names(g))  g[model == "interaction"][order(P.Value)][, head(.SD, 15), by = behavior][,
                    .(behavior, lab = paste0(gene, "  ", cell_type, reg_sfx(region)),
                      slope_WT, slope_HET, pattern, P.Value)],
    if (nrow(pr) && "slope_WT" %in% names(pr)) pr[model == "interaction"][,
                    .(behavior, lab = paste0("[proportion] ", cell_type, reg_sfx(region)),
                      slope_WT, slope_HET, pattern, P.Value)])
  if (!is.null(gi) && nrow(gi)) {
    gi[, `:=`(blab = bfac(behavior), y = within_order(paste0(lab, "  — ", pattern),
                                                      as.integer(bfac(behavior)), slope_HET - slope_WT))]
    long <- melt(gi, id.vars = c("y", "blab"), measure.vars = c("slope_WT", "slope_HET"),
                 variable.name = "genotype", value.name = "slope")
    long[, genotype := factor(sub("slope_", "", genotype), c("WT", "HET"))]
    p <- ggplot(long, aes(slope, y)) + geom_vline(xintercept = 0, colour = "grey60") +
      geom_line(aes(group = y), colour = "grey70") +
      geom_point(aes(colour = genotype), size = 2.2) +
      scale_colour_manual(values = GENO_COLS) + scale_y_discrete(labels = strip_key) +
      facet_wrap(~ blab, scales = "free_y", ncol = 1) +
      labs(x = "slope per 1 SD of behavior (log2 expression or logit proportion)", y = NULL,
           title = sprintf("Interaction hits: WT vs HET slope (%s)", thr)) +
      theme_bw(base_size = 8) + theme(legend.position = "top")
    save_plot(p, "summary_interaction_slopes", 9, max(3, 0.2 * nrow(gi) + 1.5 * uniqueN(gi$behavior)), cfg)
  } else empty_plot("summary_interaction_slopes", sprintf("No interaction hits at %s", thr), cfg)

  # 5. within-genotype proportion hits, with 95% CI
  pw <- if (nrow(pr)) pr[model == "within"] else pr
  if (nrow(pw)) {
    pw[, `:=`(se = abs(logFC / t), blab = bfac(behavior))]
    pw[, y := within_order(paste0(cell_type, reg_sfx(region)), as.integer(blab), logFC)]
    p <- ggplot(pw, aes(logFC, y)) + geom_vline(xintercept = 0, colour = "grey60") +
      geom_errorbarh(aes(xmin = logFC - 1.96 * se, xmax = logFC + 1.96 * se), height = 0.2) +
      geom_point(size = 2) + scale_y_discrete(labels = strip_key) +
      facet_wrap(~ blab, scales = "free_y", ncol = 2) +
      labs(x = "change in logit(subclass proportion) per 1 SD of behavior", y = NULL,
           title = sprintf("Within-genotype proportion associations (%s)", thr)) + theme_bw(base_size = 8)
    save_plot(p, "summary_proportions_within", 9, max(3, 0.22 * nrow(pw) + 1.5), cfg)
  } else empty_plot("summary_proportions_within", sprintf("No within-genotype proportion hits at %s", thr), cfg)

  # 6. MYT1L signatures
  if (nrow(fr)) {
    fr2 <- copy(fr)[, `:=`(signed = -log10(PValue) * ifelse(Direction == "Up", 1, -1),
      reading = fifelse(model == "interaction", "slope differs by genotype",
                fifelse(het_like, "HET-like (consistent with deficit)", "opposite to HET (compensatory?)")),
      blab = bfac(behavior))]
    fr2[, y := within_order(paste0(cell_type, " · ", set, reg_sfx(region)), as.integer(blab), signed)]
    p <- ggplot(fr2, aes(signed, y, fill = reading)) + geom_col(width = 0.7) +
      geom_vline(xintercept = 0) + scale_y_discrete(labels = strip_key) +
      scale_fill_manual(values = c("HET-like (consistent with deficit)" = "#7AD151",
                                   "opposite to HET (compensatory?)" = "#2A788E",
                                   "slope differs by genotype" = "#E69F00"), name = NULL) +
      facet_wrap(~ blab, scales = "free_y", ncol = 1) +
      labs(x = "signed -log10 P (positive = set higher when behavior higher)", y = NULL,
           title = sprintf("MYT1L DEG signatures tracking behavior (%s)", thr)) +
      theme_bw(base_size = 8) + theme(legend.position = "top")
    save_plot(p, "summary_signatures", 9, max(3, 0.22 * nrow(fr2) + 1.5 * uniqueN(fr2$behavior)), cfg)
  } else empty_plot("summary_signatures", sprintf("No signature hits at %s", thr), cfg)
}

# Expression adjusted for covariates (genotype + behavior kept), WT/HET slopes drawn.
plot_hits <- function(hits, man, mice, sigs, cfg) {
  if (!nrow(hits)) return(invisible())
  pdf(file.path(cfg$out_dir, "summary_significant_scatter.pdf"), width = 4.4, height = 3.6)
  on.exit(dev.off())
  for (i in seq_len(nrow(hits))) {
    h <- hits[i]; R <- read_region(cfg, man[region == h$region])
    df <- merge(R$meta[cell_type == h$cell_type & n_cells >= cfg$min_cells,
                       .(pseudosample, mouse, n_cells)], mice, by = "mouse")
    df <- df[!is.na(df[[h$behavior]])]
    des <- build_design(df, h$behavior, cfg$covariates, "within")
    v <- prep_voom(R, df, des$X, cfg)
    keep_cols <- c("(Intercept)", grep("^genotype|^beh", colnames(des$X), value = TRUE))
    E <- removeBatchEffect(v$E, covariates = des$X[, !colnames(des$X) %in% keep_cols, drop = FALSE],
                           design = des$X[, keep_cols, drop = FALSE])
    if (h$type == "gene") {
      yv <- E[h$feature, ]; ylab <- paste(h$feature, "(adj. logCPM)")
    } else {                                    # signature score: mean z(up) - mean z(down)
      s <- sigs[[sub("_HET(up|down)$", "", sub("^own", h$cell_type, h$feature))]]
      Zs <- t(scale(t(E)))
      up <- intersect(s$up, rownames(Zs)); dn <- intersect(s$down, rownames(Zs))
      yv <- (if (length(up)) colMeans(Zs[up, , drop = FALSE]) else 0) -
            (if (length(dn)) colMeans(Zs[dn, , drop = FALSE]) else 0)
      ylab <- "MYT1L signature score (HET-up − HET-down)"
    }
    rawcol <- paste0(h$behavior, "__raw")
    xv <- if (rawcol %in% names(df)) df[[rawcol]] else df[[h$behavior]]
    pd <- data.frame(beh = xv, y = yv, genotype = factor(df$genotype, c("WT", "HET")))
    print(ggplot(pd, aes(beh, y, colour = genotype)) + geom_point(size = 2) +
      geom_smooth(method = "lm", se = FALSE, formula = y ~ x, linewidth = 0.7) +
      scale_colour_manual(values = GENO_COLS) + theme_classic(base_size = 9) +
      labs(x = beh_label(h$behavior, sd = FALSE), y = ylab,
           title = sprintf("%s | %s", h$region, h$cell_type),
           subtitle = sprintf("%s model: P = %.2g, FDR = %.2g%s", h$model, h$P, h$FDR,
                              if (!is.null(h$pattern) && !is.na(h$pattern)) paste0("\n", h$pattern) else "")))
  }
}

# ---- 7. Main -------------------------------------------------------------------
main <- function(cfg = CFG) {
  dir.create(cfg$out_dir, showWarnings = FALSE, recursive = TRUE)
  man <- fread(file.path(cfg$in_dir, "manifest.csv"), colClasses = "character")
  if (!is.null(cfg$regions)) man <- man[region %in% cfg$regions]
  if (!is.null(cfg$exclude_regions)) man <- man[!region %in% cfg$exclude_regions]

  B <- prep_behavior(fread(cfg$behavior_csv), BEHAVIOR_PANEL, cfg$beh_id_col)
  if (nrow(B$loadings)) fwrite(B$loadings, file.path(cfg$out_dir, "behavior_pc1_loadings.csv"))
  .BEH_KEY <<- B$key
  beh_vars <- c(if ("composites" %in% cfg$test_vars) grep("^PC1_", names(B$Z), value = TRUE),
                if ("metrics" %in% cfg$test_vars) BEHAVIOR_PANEL$metric)

  # mouse table: transcriptomic meta (genotype/sex/batch) + behavior (+ behavior-only covariates)
  metas <- rbindlist(lapply(man$meta, function(f) fread(file.path(cfg$in_dir, f))), fill = TRUE)
  setnames(metas, cfg$mouse_col, "mouse"); metas[, mouse := norm_id(mouse)]
  mcols <- intersect(c("mouse", "genotype", cfg$covariates), names(metas))
  tx <- unique(metas[, ..mcols])
  if (anyDuplicated(tx$mouse)) stop("genotype/covariates differ across rows for the same mouse")
  if (!is.null(cfg$sample_meta_csv)) {
    sm <- read_sample_meta(cfg$sample_meta_csv, cfg$sample_meta_id_col, cfg$sample_meta_cols, tx$mouse)
    tx <- merge(tx[, !intersect(cfg$sample_meta_cols, names(tx)), with = FALSE], sm,
                by = "mouse", all.x = TRUE)
    # only mice that also have behavior enter the model; check those after the merge below
  }
  extra <- setdiff(intersect(cfg$covariates, names(B$raw)), c(names(tx), names(B$Z)))
  raw <- B$raw[, c("mouse", extra, BEHAVIOR_PANEL$metric), with = FALSE]
  setnames(raw, BEHAVIOR_PANEL$metric, paste0(BEHAVIOR_PANEL$metric, "__raw"))   # for scatter x-axes
  mice <- merge(tx, merge(B$Z, raw, by = "mouse"), by = "mouse")

  cat(sprintf("Mice: %d transcriptomic, %d behavior, %d matched\n",
              nrow(tx), nrow(B$Z), nrow(mice)))
  only_tx <- setdiff(tx$mouse, B$Z$mouse); only_b <- setdiff(B$Z$mouse, tx$mouse)
  if (length(only_tx)) cat("  no behavior: ", paste(only_tx, collapse = ", "), "\n")
  if (length(only_b))  cat("  no transcriptome: ", paste(only_b, collapse = ", "), "\n")
  # join check, like sex_gene_control: genotype/sex must agree between the two sheets
  for (pr in list(c("genotype", cfg$beh_genotype_col), c("sex", cfg$beh_sex_col))) {
    if (is.null(pr[2]) || !pr[2] %in% names(B$raw) || !pr[1] %in% names(tx)) next
    g <- merge(tx[, c("mouse", pr[1]), with = FALSE],
               B$raw[, c("mouse", pr[2]), with = FALSE][, setnames(.SD, pr[2], "b")], by = "mouse")
    bad <- g[toupper(trimws(get(pr[1]))) != toupper(trimws(b))]
    if (nrow(bad)) stop(pr[1], " disagrees between tables for: ", paste(bad$mouse, collapse = ", "))
  }
  for (cc in intersect(cfg$sample_meta_cols, names(mice))) {
    na <- mice[is.na(get(cc)), mouse]
    if (length(na)) stop(cc, " missing for mice WITH behavior: ", paste(na, collapse = ", "),
                         " — check IDs in ", cfg$sample_meta_csv)
  }
  absent <- setdiff(cfg$covariates, names(mice))
  if (length(absent)) stop("covariate(s) not found in meta, sample meta or behavior table: ",
                           paste(absent, collapse = ", "))
  print(table(mice$genotype, mice$sex))
  cr <- covariate_report(mice, setdiff(cfg$covariates, "sex"))
  if (nrow(cr)) fwrite(cr, file.path(cfg$out_dir, "covariate_vs_genotype.csv"))

  ge <- behavior_genotype_effects(mice, beh_vars, cfg$covariates, drop = cfg$sample_meta_cols)
  fwrite(ge, file.path(cfg$out_dir, "behavior_genotype_effects.csv"))
  fwrite(merge(B$key, ge[, .(behavior, HET_minus_WT_SD_in_these_mice = HET_minus_WT_SD, P_genotype = P)],
               by = "behavior", all.x = TRUE), file.path(cfg$out_dir, "behavior_key.csv"))
  cat("\nGenotype effect on behavior (HET - WT, SD units):\n"); print(ge[, .(behavior, HET_minus_WT_SD, P, R2_genotype_only)], digits = 2)

  if (isTRUE(cfg$loo_only)) {
    f <- file.path(cfg$out_dir, "expression_behavior_assoc.csv.gz")
    if (!file.exists(f)) stop("loo_only=TRUE needs an existing ", f)
    genes <- fread(f)
    loo <- loo_check(man, mice, genes, cfg)
    fwrite(loo, file.path(cfg$out_dir, "loo_check.csv")); plot_loo(loo, cfg)
    print(loo[, .(n_hits_full = n_hits_full[1], min_hits = min(n_hits),
                  worst_drop = dropped[which.min(n_hits)],
                  median_retained = round(median(frac_full_retained), 2)), by = .(cell_type, behavior)])
    cat("\nDone (LOO only) ->", cfg$out_dir, "\n")
    return(invisible(loo))
  }

  # (1) proportions
  cell_counts <- fread(file.path(cfg$in_dir, "cell_counts.csv"))
  setnames(cell_counts, "sample", "mouse"); cell_counts[, mouse := norm_id(mouse)]
  cell_counts <- cell_counts[region %in% man$region]
  props <- run_proportions(cell_counts, mice, beh_vars, cfg)
  fwrite(props, file.path(cfg$out_dir, "proportion_behavior_assoc.csv"))
  plot_heatmap(copy(props)[, sig := FDR < cfg$hit_fdr], "t", "sig",
               "Subclass proportion ~ behavior (limma t; * FDR<0.1 within region)", "heatmap_proportions", cfg)

  # (2) + (3) expression and signatures
  sigs <- if (!is.null(cfg$signature_csv)) build_signatures(fread(cfg$signature_csv), cfg) else NULL
  ex <- run_expression(man, mice, beh_vars, sigs, ge, cfg)
  fwrite(ex$genes, file.path(cfg$out_dir, "expression_behavior_assoc.csv.gz"))
  fwrite(ex$log, file.path(cfg$out_dir, "expression_fit_log.csv"))
  plot_heatmap(copy(ex$log[status == "ok"])[, `:=`(hits = n_hits, any = n_hits > 0)], "hits", "any",
               sprintf("Genes associated with behavior (n at FDR<%.2g per subclass)", cfg$hit_fdr),
               "heatmap_expression_hits", cfg)
  if (nrow(ex$fry)) {
    fwrite(ex$fry, file.path(cfg$out_dir, "signature_fry.csv"))
    plot_heatmap(copy(ex$fry)[, `:=`(signed = -log10(PValue) * ifelse(Direction == "Up", 1, -1),
                               sig = FDR < cfg$hit_fdr, cell_type = paste(cell_type, set, sep = " · "))],
                 "signed", "sig", "MYT1L DEG signature ~ behavior (fry; signed -log10 P)",
                 "heatmap_signature_fry", cfg)
  }

  plot_summaries(props, ex, beh_vars, cfg)

  # scatter pages: SIGNIFICANT hits only — signatures first, then genes (within, then interaction)
  sigf <- if (nrow(ex$fry)) ex$fry[is_sig(ex$fry, cfg)] else data.table()
  sigg <- if (nrow(ex$genes)) ex$genes[is_sig(ex$genes, cfg)] else data.table()
  hits <- rbind(
    if (nrow(sigf)) sigf[order(PValue), .(type = "signature", region, cell_type, behavior, model,
                                          feature = set, P = PValue, FDR, pattern = NA_character_)],
    if (nrow(sigg)) sigg[order(model != "within", P.Value),
                         .(type = "gene", region, cell_type, behavior, model, feature = gene,
                           P = P.Value, FDR = get(if (cfg$sig_col %in% names(sigg)) cfg$sig_col else "FDR"),
                           pattern = if ("pattern" %in% names(sigg)) pattern else NA_character_)])
  if (!is.null(hits) && nrow(hits)) plot_hits(head(hits, cfg$n_plot_hits), man, mice, sigs, cfg)

  if (cfg$loo_top > 0 && nrow(ex$genes)) {
    loo <- loo_check(man, mice, ex$genes, cfg)
    if (nrow(loo)) {
      fwrite(loo, file.path(cfg$out_dir, "loo_check.csv")); plot_loo(loo, cfg)
      cat("\nLeave-one-mouse-out (worst case per family):\n")
      print(loo[, .(n_hits_full = n_hits_full[1], min_hits = min(n_hits),
                    worst_drop = dropped[which.min(n_hits)],
                    median_retained = round(median(frac_full_retained), 2)),
                by = .(cell_type, behavior)])
    }
  }

  if (length(cfg$perm_targets)) {
    pn <- rbindlist(lapply(cfg$perm_targets, function(t) perm_null(man, mice, t, cfg)))
    fwrite(pn, file.path(cfg$out_dir, "permutation_null.csv")); print(pn)
  }
  cat("\nDone ->", cfg$out_dir, "\n")
  invisible(list(behavior = B, genotype_effects = ge, props = props, expr = ex))
}

if (sys.nframe() == 0) {
  # Rscript behavior_transcriptome_limma.R <preset> [key=value ...]
  # e.g.  spatial in_dir=/x/limma_inputs/spatial behavior_csv=/x/MYT1L_metricsin.csv
  #       covariates=slide_id,sex   (comma = vector; NULL = unset)
  args <- commandArgs(trailingOnly = TRUE)
  cfg <- CFG
  if (length(args) && args[1] %in% names(PRESETS)) { cfg <- modifyList(cfg, PRESETS[[args[1]]]); args <- args[-1] }
  for (a in args) {
    kv <- regmatches(a, regexpr("=", a), invert = TRUE)[[1]]
    if (length(kv) != 2 || !kv[1] %in% names(CFG)) stop("bad argument: ", a)
    v <- if (kv[2] == "NULL") NULL else strsplit(kv[2], ",", fixed = TRUE)[[1]]
    if (!is.null(v) && is.numeric(CFG[[kv[1]]])) v <- as.numeric(v)
    if (!is.null(v) && is.logical(CFG[[kv[1]]])) v <- as.logical(toupper(v))
    cfg[kv[1]] <- list(v)
  }
  main(cfg)
}
