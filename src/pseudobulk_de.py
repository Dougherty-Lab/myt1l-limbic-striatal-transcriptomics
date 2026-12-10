"""
pseudobulk_de.py — pseudobulk differential expression for snRNA-seq (edgeR/edgePython).

Settled configuration for the MYT1L FLEX dataset (see notebook 01 for the evidence):

    covariates       = ('batch', 'sex', 'tech_pc1')
                       # batch = 4-level protocol batch, NOT flex_chemistry.
                       # tech_pc1 = per-mouse ambient/prep-quality axis, built WITHIN
                       # batch (behavior_qc.tech_axis(center_by='batch')) and added to
                       # `meta` in notebook 01 step 4c. Listed last on purpose: the
                       # rank-deficiency fallback drops later covariates first.
    cap_cells        = None
    min_detect_frac  = 0.10                 # depth-independent detection filter; passed by
                                            # notebook 01 (the function default is 0.05)
    FDR              = per-cell-type BH (edgeR default; field standard)

Exploratory sweep machinery (cap_sweep, stability_grid, compare_models,
detect_threshold_scan) has been removed — those questions are answered and the
sweeps cost hours per run. `permutation_null` is kept because it is the one
calibration check worth repeating whenever a filter or model term changes.
"""

from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix, issparse

try:
    import edgepython as ep
except ImportError:
    ep = None


# ─────────────────────────────────────────────────────────────────────────────
# 1. Covariates and confounding
# ─────────────────────────────────────────────────────────────────────────────

def derive_covariates(
    obs: pd.DataFrame,
    batch_col: str = "batch",
    section_col: str = "Section_Date",
    prep_col: str = "Nuclei_Prep_Date",
    long_storage_days: float = 60,
) -> pd.DataFrame:
    """Derive technical covariates from the sample sheet.

    Adds
    ----
    storage_days : days between sectioning and nuclei prep.
    proc_group   : batch, split into short-/long-storage arms only where a batch
                   genuinely contains both. 1 extra df per split batch.
    """
    out = obs.copy()

    def _d(x):
        # format="mixed" requires pandas >= 2.0. On older pandas it is treated as a
        # literal strptime pattern, every value fails, and errors="coerce" turns the
        # column into NaT *silently* — storage_days becomes all-NaN and proc_group
        # collapses back to batch with no warning. Hence the explicit check below.
        try:
            parsed = pd.to_datetime(x, format="mixed", errors="coerce")
        except (ValueError, TypeError):
            parsed = pd.Series([pd.NaT] * len(x), index=pd.Series(x).index)
        if parsed.notna().sum() == 0:
            parsed = pd.to_datetime(x, errors="coerce", dayfirst=False)
        if parsed.notna().sum() == 0:
            for fmt in ("%m/%d/%Y", "%m/%d/%y", "%d-%b-%Y"):
                cand = pd.to_datetime(x, format=fmt, errors="coerce")
                if cand.notna().sum() > parsed.notna().sum():
                    parsed = cand
        return parsed

    if section_col in out.columns and prep_col in out.columns:
        sec, prep = _d(out[section_col]), _d(out[prep_col])
        out["storage_days"] = (prep - sec).dt.days
        n_ok = int(out["storage_days"].notna().sum())
        print(f"derive_covariates: storage_days parsed for {n_ok}/{len(out)} rows")
        if n_ok == 0:
            warnings.warn(
                "storage_days is entirely NaN — date parsing failed. proc_group will "
                "be identical to batch. Check pandas version (>=2.0) and date formats.")
    else:
        out["storage_days"] = np.nan
        warnings.warn(f"'{section_col}' or '{prep_col}' missing; storage_days = NaN.")

    arm = np.where(out["storage_days"].isna(), "",
                   np.where(out["storage_days"] >= long_storage_days, "_long", "_short"))
    proc = out[batch_col].astype(str) + pd.Series(arm, index=out.index)
    for b, grp in proc.groupby(out[batch_col].astype(str)):
        if grp.nunique() < 2:
            proc.loc[grp.index] = b
    out["proc_group"] = proc.values
    return out


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Cramer's V between two categoricals. 0 = independent, 1 = fully aliased.
    Preferred over eyeballing a crosstab: sparse tables with singleton levels look
    alarming while carrying almost no actual confounding."""
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    ok = a.notna() & b.notna() & (a.astype(str) != "nan") & (b.astype(str) != "nan")
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return 0.0
    tab = pd.crosstab(a, b).values.astype(float)
    n = tab.sum()
    if n == 0 or min(tab.shape) < 2:
        return 0.0
    exp = np.outer(tab.sum(1), tab.sum(0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum(np.where(exp > 0, (tab - exp) ** 2 / exp, 0.0))
    return float(np.sqrt((chi2 / n) / (min(tab.shape) - 1)))


def bin_by_gap(values: Sequence[float], labels: Optional[Sequence[str]] = None
               ) -> Tuple[pd.Series, float]:
    """Split a numeric covariate at its largest gap.

    Ages of 60/63/74/96/97/98 days are two collection waves, not a continuous
    range. A linear term across the gap is determined by wave membership, with
    singletons at the extremes carrying huge leverage; a binary cohort factor says
    the same thing with 1 df. Returns (cohort, gap_size).
    """
    v = pd.Series(values).astype(float)
    u = np.sort(v.dropna().unique())
    if len(u) < 2:
        return pd.Series(["all"] * len(v), index=v.index), 0.0
    gaps = np.diff(u)
    i = int(np.argmax(gaps))
    cut = (u[i] + u[i + 1]) / 2.0
    lab = list(labels) if labels else ["low", "high"]
    binned = pd.Series(np.where(v <= cut, lab[0], lab[1]), index=v.index, dtype=object)
    binned[v.isna()] = np.nan
    return binned, float(gaps[i])


def check_confounding(
    obs: pd.DataFrame,
    sample_col: str = "mouse_id",
    genotype_col: str = "genotype",
    covariates: Sequence[str] = ("batch", "sex", "proc_group"),
    cramers_v_warn: float = 0.5,
    min_level_n: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Measure how confounded genotype is with each covariate, at SAMPLE level."""
    samp = obs.drop_duplicates(subset=sample_col).set_index(sample_col)
    out = {}
    print(f"Sample-level table: {len(samp)} samples\n")

    for cov in covariates:
        if cov not in samp.columns:
            print(f"  [{cov}] not present — skipped\n")
            continue
        s = samp[cov]

        if pd.api.types.is_numeric_dtype(s):
            u = np.sort(s.dropna().unique())
            n_na = int(s.isna().sum())
            if len(u) < 2:
                print(f"  [{cov}] numeric, <2 distinct values — will be dropped.\n")
                out[cov] = pd.DataFrame()
                continue
            print(f"  [{cov}] numeric, {len(u)} distinct values "
                  f"({u.min():.4g} to {u.max():.4g})"
                  + (f", {n_na}/{len(s)} missing" if n_na else ""))
            if n_na:
                print("      NOTE: build_design drops any covariate containing NaN, "
                      "so this term will silently vanish for cell types retaining "
                      "those samples. Impute, or use a factor covering all samples.")
            cohort, gap = bin_by_gap(s)
            ctab = pd.crosstab(samp[genotype_col], cohort)
            v_coh = cramers_v(samp[genotype_col], cohort)
            print(f"      largest gap = {gap:.4g}; Cramer's V (binned) = {v_coh:.2f}")
            print("      " + ctab.to_string().replace("\n", "\n      "))
            if gap > 2 * max(1e-9, np.median(np.diff(u))):
                print("      -> bimodal. Prefer a 2-level cohort factor over a "
                      "linear term.")
            if v_coh > cramers_v_warn:
                print(f"      WARNING: confounded with genotype (V={v_coh:.2f}).")
            out[cov] = ctab
        else:
            n_na = int(s.isna().sum())
            if s.dropna().empty:
                print(f"  [{cov}] entirely missing — skipped.\n")
                out[cov] = pd.DataFrame()
                continue
            tab = pd.crosstab(samp[genotype_col], s)
            v = cramers_v(samp[genotype_col], s.astype(str))
            print(f"  [{cov}] categorical, {s.nunique()} levels; "
                  f"Cramer's V vs genotype = {v:.2f}"
                  + (f"  ({n_na} missing)" if n_na else ""))
            print("      " + tab.to_string().replace("\n", "\n      "))
            big_single = [c for c in tab.columns
                          if tab[c].sum() >= min_level_n and (tab[c] > 0).sum() < 2]
            if big_single:
                print(f"      WARNING: levels with >={min_level_n} samples in only "
                      f"one genotype: {big_single}")
            if v > cramers_v_warn:
                print("      WARNING: substantially confounded with genotype.")
            out[cov] = tab
        print()

    # Redundancy between covariates — if one is nested in another, do not add both.
    cats = [c for c in covariates if c in samp.columns and not samp[c].dropna().empty
            and samp[c].nunique(dropna=True) > 1]
    if len(cats) > 1:
        print("Pairwise Cramer's V between covariates "
              "(>=0.8 means redundant — including both costs df for nothing):")
        vs = pd.DataFrame(index=cats, columns=cats, dtype=float)

        def _prep(x):
            if pd.api.types.is_numeric_dtype(x) and x.nunique() > 6:
                return bin_by_gap(x)[0]
            return x.astype(str)

        for a in cats:
            for b in cats:
                vs.loc[a, b] = cramers_v(_prep(samp[a]), _prep(samp[b]))
        print(vs.round(2).to_string())
        out["_covariate_redundancy"] = vs
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. Aggregation
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_pseudobulk(
    adata,
    sample_col: str = "mouse_id",
    celltype_col: str = "subclass_name",
    layer: str = "counts",
    obs_cols: Sequence[str] = ("genotype", "sex", "batch", "proc_group"),
    cap_cells: Optional[int] = None, # Downsampling doesn't seem to do enough to change the results meaningfully
    cap_seed: int = 0,
    check_integer: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sum raw counts within (sample x cell type).

    Returns
    -------
    counts_gxs : genes x pseudosamples, int64
    n_expr_gxs : genes x pseudosamples, number of CELLS with a nonzero count.
                 This is what makes the depth-independent detection filter possible.
    meta       : one row per pseudosample; adds n_cells, lib_size, n_cells_log,
                 umi_per_cell.
    """
    if layer not in adata.layers:
        raise ValueError(f"No layer '{layer}'. Supply raw counts.")
    M = adata.layers[layer]
    if not issparse(M):
        M = csr_matrix(M)

    if check_integer:
        probe = M.data[:200_000] if M.data.size > 200_000 else M.data
        if probe.size and not np.allclose(probe, np.rint(probe)):
            raise ValueError(
                f"layers['{layer}'] is not integer-like. If this is SoupX output, "
                "round it before aggregating.")

    gid_full = (adata.obs[sample_col].astype(str) + "||" +
                adata.obs[celltype_col].astype(str))

    if cap_cells is not None:
        rng = np.random.default_rng(cap_seed)
        pos = pd.Series(np.arange(adata.n_obs), index=gid_full.values)
        keep_pos = []
        for _, idx in pos.groupby(level=0):
            v = idx.values
            keep_pos.append(v if len(v) <= cap_cells
                            else rng.choice(v, cap_cells, replace=False))
        keep_pos = np.sort(np.concatenate(keep_pos))
        print(f"cap_cells={cap_cells}: {adata.n_obs:,} -> {len(keep_pos):,} cells")
    else:
        keep_pos = np.arange(adata.n_obs)

    M = M[keep_pos]
    gid = gid_full.iloc[keep_pos]
    obs = adata.obs.iloc[keep_pos]

    cat = pd.Categorical(gid)
    groups, codes = list(cat.categories), cat.codes
    G = coo_matrix((np.ones(M.shape[0]), (codes, np.arange(M.shape[0]))),
                   shape=(len(groups), M.shape[0])).tocsr()

    P = G @ M                             # summed counts
    B = G @ (M > 0).astype(np.float32)    # cells expressing, per gene per group

    def _to_df(X):
        return pd.DataFrame(np.asarray(X.todense() if issparse(X) else X),
                            index=groups, columns=adata.var_names).T

    counts_gxs = _to_df(P).round().astype(np.int64)
    n_expr_gxs = _to_df(B).round().astype(np.int32)

    keep_obs = [c for c in obs_cols if c in obs.columns]
    missing = [c for c in obs_cols if c not in obs.columns]
    if missing:
        warnings.warn(f"obs_cols not found in adata.obs and dropped: {missing}")

    meta = (obs[[sample_col, celltype_col] + keep_obs]
            .assign(_gid=gid.values)
            .drop_duplicates(subset="_gid")
            .set_index("_gid")
            .reindex(counts_gxs.columns))
    meta.index.name = "pseudosample"
    meta = meta.rename(columns={sample_col: "sample", celltype_col: "cell_type"})
    meta["n_cells"] = pd.Series(np.bincount(codes[codes >= 0], minlength=len(groups)),
                                index=groups).reindex(counts_gxs.columns)
    meta["lib_size"] = counts_gxs.sum(axis=0).reindex(counts_gxs.columns)
    meta["n_cells_log"] = np.log10(meta["n_cells"].astype(float))
    meta["umi_per_cell"] = meta["lib_size"] / meta["n_cells"]

    n_bad = meta.isnull().any(axis=1).sum()
    if n_bad:
        warnings.warn(f"{n_bad} pseudosamples have NaN metadata — check group IDs.")

    print(f"Aggregated -> {counts_gxs.shape[1]:,} pseudosamples x "
          f"{counts_gxs.shape[0]:,} genes")
    print(f"Cells/pseudosample: median {meta['n_cells'].median():.0f} "
          f"(range {meta['n_cells'].min():.0f}-{meta['n_cells'].max():.0f})")
    print(f"UMI/cell: median {meta['umi_per_cell'].median():.0f}")
    return counts_gxs, n_expr_gxs, meta


def cell_yield_report(meta: pd.DataFrame, genotype_col: str = "genotype") -> pd.DataFrame:
    """Mouse-to-mouse variability in cell yield, and whether it tracks genotype."""
    per_sample = (meta.groupby(["sample", genotype_col], observed=True)["n_cells"]
                  .sum().reset_index())
    per_sample = per_sample[per_sample["n_cells"] > 0]
    g = (per_sample[genotype_col] == "HET").astype(float)
    y = np.log10(per_sample["n_cells"].astype(float))
    r = np.corrcoef(g, y)[0, 1] if g.nunique() > 1 else np.nan
    cv = per_sample["n_cells"].std() / per_sample["n_cells"].mean()
    print(f"Total cells per mouse: median {per_sample['n_cells'].median():.0f}, "
          f"CV = {cv:.2f}")
    print(f"corr(log10 total cells, genotype==HET) = {r:+.3f}")
    if abs(r) > 0.4:
        print("  WARNING: yield tracks genotype. n_cells_log would absorb genotype "
              "signal — check genotype_vif if you enable it.")
    return per_sample.sort_values("n_cells")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Gene filtering
# ─────────────────────────────────────────────────────────────────────────────

def filter_by_expr(
    counts: np.ndarray,
    group: Optional[Sequence] = None,
    lib_size: Optional[np.ndarray] = None,
    min_count: float = 10,
    min_total_count: float = 15,
    large_n: int = 10,
    min_prop: float = 0.7,
) -> np.ndarray:
    """Boolean gene mask matching edgeR::filterByExpr defaults. genes x samples."""
    counts = np.asarray(counts, dtype=float)
    if lib_size is None:
        lib_size = counts.sum(axis=0)
    lib_size = np.asarray(lib_size, dtype=float).copy()
    lib_size[lib_size == 0] = 1.0

    cpm_cutoff = min_count / np.median(lib_size) * 1e6
    cpm = counts / lib_size[None, :] * 1e6

    min_n = counts.shape[1] if group is None else pd.Series(list(group)).value_counts().min()
    if min_n > large_n:
        min_n = large_n + (min_n - large_n) * min_prop

    tol = 1e-14
    keep_cpm = (cpm >= cpm_cutoff).sum(axis=1) >= (min_n - tol)
    keep_total = counts.sum(axis=1) >= (min_total_count - tol)
    return keep_cpm & keep_total


def filter_genes(
    counts: np.ndarray,
    n_expr: Optional[np.ndarray] = None,
    n_cells: Optional[np.ndarray] = None,
    group: Optional[Sequence] = None,
    min_detect_frac: float = 0.05,
    min_detect_prop_samples: float = 0.5,
    **fbe_kwargs,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """filterByExpr AND a depth-independent detection-rate filter.

    filterByExpr's CPM floor is `min_count / median_lib_size`, so a cell type with
    5,000 cells per mouse gets a ~50x lower effective floor than one with 100 —
    it admits thousands more marginal genes, inflating the FDR burden exactly where
    large cell types were failing to reach significance. `min_detect_frac` requires
    a gene to be detected in >=5% of that cell type's CELLS in >=50% of
    pseudosamples, which does not move with depth. 0.15 was too aggressive for
    snRNA-seq nuclear dropout; 0.05 is the validated setting.
    """
    keep_fbe = filter_by_expr(counts, group=group, **fbe_kwargs)
    stats = {"filterByExpr": int(keep_fbe.sum())}

    if min_detect_frac > 0 and n_expr is not None and n_cells is not None:
        frac = np.asarray(n_expr, dtype=float) / np.asarray(n_cells, dtype=float)[None, :]
        keep_det = (frac >= min_detect_frac).mean(axis=1) >= min_detect_prop_samples
        stats["detection_rate"] = int(keep_det.sum())
        keep = keep_fbe & keep_det
    else:
        keep = keep_fbe
    stats["both"] = int(keep.sum())
    return keep, stats


# ─────────────────────────────────────────────────────────────────────────────
# 4. Design
# ─────────────────────────────────────────────────────────────────────────────

def collapse_rare_levels(s: pd.Series, min_level_n: int = 2,
                         other_label: str = "_rare") -> pd.Series:
    """Merge categorical levels with fewer than `min_level_n` samples.

    After the min-cell filter a small batch can be left with one surviving
    pseudosample; its dummy column then has a single 1, fits that sample perfectly,
    burns a residual df, and leaves genotype resting on the remainder.
    """
    s = s.astype(str)
    vc = s.value_counts()
    rare = set(vc.index[vc < min_level_n])
    if not rare:
        return s
    return s.where(~s.isin(rare), other_label)


def build_design(
    meta_ct: pd.DataFrame,
    covariates: Sequence[str] = ("batch", "sex"),
    genotype_col: str = "genotype",
    het_level: str = "HET",
    max_continuous_levels: int = 6,
    min_level_n: int = 2,
) -> Tuple[np.ndarray, int, List[str], List[str]]:
    """[intercept | covariates | genotype]. Genotype is ALWAYS the last column, so
    coef_idx = design.shape[1] - 1 (0-based). Continuous covariates are z-scored;
    categorical levels with < min_level_n surviving samples are collapsed."""
    n = len(meta_ct)
    parts, names, dropped = [np.ones((n, 1))], ["(Intercept)"], []

    for cov in covariates:
        if cov not in meta_ct.columns:
            dropped.append(f"{cov}:absent"); continue
        s = meta_ct[cov]
        if s.isna().any():
            dropped.append(f"{cov}:has_NaN"); continue
        if s.nunique() < 2:
            dropped.append(f"{cov}:constant"); continue
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > max_continuous_levels:
            v = s.astype(float).values
            sd = v.std(ddof=1)
            if sd == 0:
                dropped.append(f"{cov}:zero_variance"); continue
            parts.append(((v - v.mean()) / sd).reshape(-1, 1))
            names.append(f"{cov}_z")
        else:
            s_cat = collapse_rare_levels(s, min_level_n=min_level_n)
            if s_cat.nunique() < 2:
                dropped.append(f"{cov}:constant_after_collapse"); continue
            if s_cat.nunique() < s.nunique():
                dropped.append(f"{cov}:collapsed_{s.nunique()}->{s_cat.nunique()}")
            d = pd.get_dummies(s_cat, prefix=cov, drop_first=True).astype(float)
            if pd.api.types.is_numeric_dtype(s) and d.shape[1] > 1:
                warnings.warn(
                    f"'{cov}' is numeric with {s.nunique()} distinct values and was "
                    f"dummy-coded into {d.shape[1]} columns. If it is bimodal, bin it "
                    f"with bin_by_gap() first.")
            parts.append(d.values)
            names.extend(d.columns.tolist())

    parts.append((meta_ct[genotype_col] == het_level).astype(float).values.reshape(-1, 1))
    names.append(f"genotype_{het_level}")
    design = np.hstack(parts)
    return design, design.shape[1] - 1, names, dropped


def _get_full_rank_design(
    meta_ct: pd.DataFrame,
    covariates: Sequence[str],
    genotype_col: str = "genotype",
    verbose: bool = True,
    **kwargs,
) -> Tuple[Optional[np.ndarray], int, List[str], List[str], List[str]]:
    """Build a design, dropping covariates until it is full rank.

    Rank deficiency is usually one small cell type losing a batch level, not a
    reason to discard the cell type. At each round every remaining covariate is
    tried as the one to remove, last-first, and the first removal that restores
    full rank wins — so the term actually causing the deficiency is dropped rather
    than whichever happens to be last. If no single removal helps, the last
    covariate is dropped and the search repeats. Genotype is never dropped, and
    the ordering of `covariates` acts as a priority ordering (earlier = keep).

    Every drop is printed and recorded in qc['covariates_used'], because a silent
    fallback that quietly changes the model for a handful of cell types is exactly
    the kind of thing that produces wrong results with no visible symptom.

    Returns (design, coef_idx, colnames, dropped_terms, used_covariates). design is
    None only if even the genotype-only model is rank deficient.
    """
    def _build(cs):
        d, ci, nm, dr = build_design(meta_ct, covariates=cs,
                                     genotype_col=genotype_col, **kwargs)
        return d, ci, nm, dr, np.linalg.matrix_rank(d) == d.shape[1]

    covs = list(covariates)
    while True:
        design, coef_idx, names, dropped, full = _build(covs)
        if full:
            return design, coef_idx, names, dropped, covs
        if not covs:
            return None, -1, names, dropped, covs

        # Try removing one covariate at a time, preferring to lose later ones.
        for cand in reversed(covs):
            trial = [c for c in covs if c != cand]
            d, ci, nm, dr, ok = _build(trial)
            if ok:
                if verbose:
                    print(f"      design rank-deficient — dropped '{cand}' "
                          f"(kept: {trial or 'genotype only'})")
                return d, ci, nm, dr, trial

        lost = covs.pop()
        if verbose:
            print(f"      design rank-deficient — dropped '{lost}'; still deficient, "
                  f"continuing (remaining: {covs or 'genotype only'})")


def genotype_vif(design: np.ndarray, coef_idx: int) -> float:
    """VIF for the genotype column. >5 means the genotype effect is estimated from
    very little independent information and will be threshold-sensitive."""
    X = np.delete(design, coef_idx, axis=1)
    y = design[:, coef_idx]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_tot = ((y - y.mean()) ** 2).sum()
    if ss_tot <= 0:
        return np.inf
    r2 = 1.0 - (resid ** 2).sum() / ss_tot
    return np.inf if r2 >= 1 - 1e-10 else 1.0 / (1.0 - r2)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Per-cell-type QC
# ─────────────────────────────────────────────────────────────────────────────

def celltype_qc(
    meta_ct_all: pd.DataFrame,
    min_cells: int,
    min_samples_per_genotype: int,
    genotype_col: str = "genotype",
    dropout_ratio_warn: float = 1.5,
) -> Dict:
    """Assess one cell type's pseudosamples at a given min_cells threshold.

    The retention check is a technical flag: if the min-cell filter removes a much
    larger share of one genotype's samples, the set entering the model is
    unbalanced, which destabilises the fit — whatever the reason for the difference
    in yield (dissection, capture, or biology).
    """
    kept = meta_ct_all[meta_ct_all["n_cells"] >= min_cells]
    n_all = meta_ct_all[genotype_col].value_counts()
    n_kept = kept[genotype_col].value_counts()
    wt_all, het_all = int(n_all.get("WT", 0)), int(n_all.get("HET", 0))
    wt_kept, het_kept = int(n_kept.get("WT", 0)), int(n_kept.get("HET", 0))

    ret_wt = wt_kept / wt_all if wt_all else 0.0
    ret_het = het_kept / het_all if het_all else 0.0
    ratio = (max(ret_wt, ret_het) + 1e-12) / (min(ret_wt, ret_het) + 1e-12)

    med = meta_ct_all.groupby(genotype_col, observed=True)["n_cells"].median()
    flags = []
    if wt_kept < min_samples_per_genotype or het_kept < min_samples_per_genotype:
        flags.append("insufficient_samples")
    if ratio > dropout_ratio_warn and min(wt_kept, het_kept) > 0:
        flags.append("unbalanced_sample_retention")

    return dict(
        kept_index=kept.index, n_wt=wt_kept, n_het=het_kept,
        n_wt_total=wt_all, n_het_total=het_all,
        retention_wt=ret_wt, retention_het=ret_het, retention_ratio=ratio,
        median_cells_wt=float(med.get("WT", np.nan)),
        median_cells_het=float(med.get("HET", np.nan)),
        median_cells=float(meta_ct_all["n_cells"].median()),
        flags=flags, passed="insufficient_samples" not in flags,
    )


def _get_disp(y, key: str) -> float:
    for k in (key, key.replace("_", ".")):
        try:
            if isinstance(y, dict) and k in y:
                return float(np.asarray(y[k]).ravel()[0])
            if hasattr(y, k):
                return float(np.asarray(getattr(y, k)).ravel()[0])
        except Exception:
            pass
    return np.nan


# ─────────────────────────────────────────────────────────────────────────────
# 6. DE for one cell type
# ─────────────────────────────────────────────────────────────────────────────

def run_de_celltype(
    ct: str,
    counts_gxs: pd.DataFrame,
    meta: pd.DataFrame,
    n_expr_gxs: Optional[pd.DataFrame] = None,
    min_cells: int = 20,
    min_samples_per_genotype: int = 6,
    covariates: Sequence[str] = ("batch", "sex"),
    min_detect_frac: float = 0.05,
    min_detect_prop_samples: float = 0.5,
    genotype_col: str = "genotype",
    robust: bool = True,
    min_genes_tested: int = 200,  
    norm_method: str = "TMM", 
    lfc: float = 0.0,
    vif_warn: float = 5.0,
    allow_design_fallback: bool = True,
    verbose: bool = True,
) -> Tuple[Optional[pd.DataFrame], Dict]:
    """Returns (result_df or None, qc_dict). FDR in the result is per-cell-type BH."""
    if ep is None:
        raise ImportError("edgepython is not importable in this environment.")

    meta_ct_all = meta[meta["cell_type"] == ct]
    if meta_ct_all.empty:
        return None, dict(cell_type=ct, status="absent")

    qc = celltype_qc(meta_ct_all, min_cells, min_samples_per_genotype,
                     genotype_col=genotype_col)
    qc["cell_type"] = ct

    if not qc["passed"]:
        if verbose:
            print(f"  SKIP {ct}: WT={qc['n_wt']}/{qc['n_wt_total']}, "
                  f"HET={qc['n_het']}/{qc['n_het_total']} at >={min_cells} cells")
        qc["status"] = "insufficient_samples"
        return None, qc

    ids = list(qc["kept_index"])
    meta_ct = meta.loc[ids].copy()
    sub = counts_gxs[ids]

    if allow_design_fallback:
        design, coef_idx, colnames, dropped, used = _get_full_rank_design(
            meta_ct, covariates=covariates, genotype_col=genotype_col, verbose=verbose)
    else:
        design, coef_idx, colnames, dropped = build_design(
            meta_ct, covariates=covariates, genotype_col=genotype_col)
        used = list(covariates)
        if design is not None and np.linalg.matrix_rank(design) < design.shape[1]:
            design = None

    qc.update(design_terms=colnames, dropped_terms=dropped,
              covariates_used="+".join(used) if used else "none")

    if design is None:
        if verbose:
            print(f"  SKIP {ct}: design rank-deficient even after fallback")
        qc["status"] = "rank_deficient"
        return None, qc

    resid_df = len(meta_ct) - design.shape[1]
    if resid_df < 3:
        if verbose:
            print(f"  SKIP {ct}: only {resid_df} residual df")
        qc["status"] = "insufficient_df"
        return None, qc

    vif = genotype_vif(design, coef_idx)
    qc.update(residual_df=resid_df, genotype_vif=float(vif))
    if vif > vif_warn and verbose:
        print(f"  WARN {ct}: genotype VIF={vif:.1f} — genotype poorly separated "
              f"from {colnames[1:-1]}")

    # --- gene filtering BEFORE dispersion estimation ---
    # Non-negotiable: the empirical-Bayes mean-dispersion trend and QL prior df are
    # fit across genes, so thousands of near-zero genes corrupt the prior for every
    # well-expressed gene.
    mat = sub.values.astype(np.int64)
    nexp = n_expr_gxs[ids].values if n_expr_gxs is not None else None
    keep, fstats = filter_genes(
        mat, n_expr=nexp, n_cells=meta_ct["n_cells"].values,
        group=meta_ct[genotype_col].values,
        min_detect_frac=min_detect_frac,
        min_detect_prop_samples=min_detect_prop_samples,
    )
    qc.update(n_genes_tested=int(keep.sum()), n_genes_total=int(mat.shape[0]),
              n_genes_fbe=fstats.get("filterByExpr"),
              n_genes_detect=fstats.get("detection_rate"))
    if keep.sum() < min_genes_tested:
        if verbose:
            print(f"  SKIP {ct}: only {keep.sum()} genes pass filters")
        qc["status"] = "too_few_genes"
        return None, qc

    mat = mat[keep]
    gene_names = list(sub.index[keep])

    if verbose:
        print(f"  {ct}: WT={qc['n_wt']} HET={qc['n_het']} | "
              f"{keep.sum():,}/{keep.size:,} genes "
              f"(fbe {fstats.get('filterByExpr')}) | resid_df={resid_df} | "
              f"med cells={qc['median_cells']:.0f}")
    y = ep.make_dgelist(counts=mat, group=meta_ct[genotype_col].values)
    y = ep.calc_norm_factors(y, method=norm_method)
    qc["norm_method"] = norm_method
    y = ep.estimate_disp(y, design=design)
    qc["common_bcv"] = float(np.sqrt(_get_disp(y, "common_dispersion")))

    try:
        fit = ep.glm_ql_fit(y, design, robust=robust)
    except TypeError:
        fit = ep.glm_ql_fit(y, design)
        if robust and verbose:
            print("      note: glm_ql_fit has no robust= argument")

    treat = getattr(ep, "glm_treat", None)
    if lfc > 0 and treat is not None:
        res = treat(fit, coef=coef_idx, lfc=lfc)
        qc["test"] = f"glmTreat(lfc={lfc})"
    else:
        res = ep.glm_ql_ftest(fit, coef=coef_idx)
        qc["test"] = "glmQLFTest"
        if lfc > 0 and verbose:
            print("      note: glm_treat unavailable; using QLF")

    top = ep.top_tags(res, n=mat.shape[0])
    out = top["table"].copy()
    out.index = [gene_names[i] for i in out.index]
    out.index.name = "gene_symbol"
    out["cell_type"] = ct
    out["n_wt"], out["n_het"] = qc["n_wt"], qc["n_het"]
    out["n_genes_tested"] = qc["n_genes_tested"]
    out["median_cells"] = qc["median_cells"]
    out["design"] = "+".join(colnames[1:])
    qc["status"] = "ok"
    qc["n_sig_fdr05"] = int((out["FDR"] < 0.05).sum())
    qc["min_p"] = float(out["PValue"].min())
    return out, qc


# ─────────────────────────────────────────────────────────────────────────────
# 7. Loop
# ─────────────────────────────────────────────────────────────────────────────

def run_de_all(
    counts_gxs: pd.DataFrame,
    meta: pd.DataFrame,
    n_expr_gxs: Optional[pd.DataFrame] = None,
    cell_types: Optional[Iterable[str]] = None,
    verbose: bool = True,
    **kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run DE across cell types. FDR is per-cell-type BH (edgeR default)."""
    cts = list(cell_types) if cell_types is not None else sorted(meta["cell_type"].unique())
    results, qcs = [], []
    for ct in cts:
        res, qc = run_de_celltype(ct, counts_gxs, meta, n_expr_gxs=n_expr_gxs,
                                  verbose=verbose, **kwargs)
        qcs.append({k: v for k, v in qc.items() if k != "kept_index"})
        if res is not None:
            results.append(res)

    qc_table = pd.DataFrame(qcs)
    if not results:
        warnings.warn("No cell type passed QC.")
        return pd.DataFrame(), qc_table

    de_all = pd.concat(results).reset_index()
    if verbose:
        print(f"\nTested {(qc_table['status'] == 'ok').sum()}/{len(cts)} cell types, "
              f"{len(de_all):,} gene x cell-type rows")
        print(qc_table["status"].value_counts().to_string())
    return de_all, qc_table


def compare_de_runs(
    de_a: pd.DataFrame, qc_a: pd.DataFrame,
    de_b: pd.DataFrame, qc_b: pd.DataFrame,
    labels: Tuple[str, str] = ("a", "b"),
    fdr: float = 0.10,
    lfc: float = 0.25,
    verbose: bool = True,
) -> pd.DataFrame:
    """What did a model change do? One row per cell type tested in both runs.

    Read it in this order. `common_bcv` is the direct readout of whether an added
    covariate explains mouse-to-mouse variance: it should fall, or stay flat where
    there was nothing to explain. `r_logFC` says whether the genotype estimates moved
    (they should not if the covariate is unrelated to genotype). DEG counts come last
    and are the weakest evidence: they go up for an anticonservative model too, which
    is what `permutation_null` is for.
    """
    la, lb = labels
    k = ["cell_type", "gene_symbol"]
    m = de_a[k + ["logFC", "PValue", "FDR"]].merge(
        de_b[k + ["logFC", "PValue", "FDR"]], on=k, suffixes=("_a", "_b"))
    m["hit_a"] = (m["FDR_a"] < fdr) & (m["logFC_a"].abs() >= lfc)
    m["hit_b"] = (m["FDR_b"] < fdr) & (m["logFC_b"].abs() >= lfc)

    rows = []
    for ct, d in m.groupby("cell_type", sort=True):
        either = d["hit_a"] | d["hit_b"]
        rows.append({
            "cell_type": ct, "n_genes": len(d),
            f"n_deg_{la}": int(d["hit_a"].sum()), f"n_deg_{lb}": int(d["hit_b"].sum()),
            "n_deg_both": int((d["hit_a"] & d["hit_b"]).sum()),
            "r_logFC": float(np.corrcoef(d["logFC_a"], d["logFC_b"])[0, 1]),
            "sign_agree_hits": float((np.sign(d.loc[either, "logFC_a"])
                                      == np.sign(d.loc[either, "logFC_b"])).mean())
                               if either.any() else np.nan,
        })
    out = pd.DataFrame(rows)

    qcols = ["cell_type", "common_bcv", "residual_df", "genotype_vif", "covariates_used"]
    qa = qc_a.loc[qc_a["status"] == "ok", [c for c in qcols if c in qc_a.columns]]
    qb = qc_b.loc[qc_b["status"] == "ok", [c for c in qcols if c in qc_b.columns]]
    out = (out.merge(qa.rename(columns={c: f"{c}_{la}" for c in qcols[1:]}), on="cell_type")
              .merge(qb.rename(columns={c: f"{c}_{lb}" for c in qcols[1:]}), on="cell_type"))
    out["bcv_change"] = out[f"common_bcv_{lb}"] / out[f"common_bcv_{la}"] - 1

    if verbose and len(out):
        only_a = set(qa["cell_type"]) - set(qb["cell_type"])
        only_b = set(qb["cell_type"]) - set(qa["cell_type"])
        print(f"{len(out)} cell types tested in both runs"
              + (f"; only in {la}: {sorted(only_a)}" if only_a else "")
              + (f"; only in {lb}: {sorted(only_b)}" if only_b else ""))
        print(f"median common BCV : {out[f'common_bcv_{la}'].median():.3f} ({la}) -> "
              f"{out[f'common_bcv_{lb}'].median():.3f} ({lb}); lower in "
              f"{int((out['bcv_change'] < 0).sum())}/{len(out)} cell types, "
              f"median change {out['bcv_change'].median():+.1%}")
        print(f"genotype logFC    : median r = {out['r_logFC'].median():.3f} "
              f"(min {out['r_logFC'].min():.3f})")
        print(f"genotype VIF      : max {out[f'genotype_vif_{la}'].max():.2f} ({la}) -> "
              f"{out[f'genotype_vif_{lb}'].max():.2f} ({lb})")
        na, nb, nboth = (int(out[c].sum()) for c in
                         (f"n_deg_{la}", f"n_deg_{lb}", "n_deg_both"))
        print(f"DEGs (FDR<{fdr}, |logFC|>={lfc}): {na} ({la}) -> {nb} ({lb}); {nboth} in both, "
              f"{na - nboth} lost, {nb - nboth} gained")
        full = qb["covariates_used"].mode().iloc[0]
        red = qb[qb["covariates_used"] != full]
        if len(red):
            print(f"{len(red)} cell types in {lb} did not use '{full}': "
                  + ", ".join(f"{r.cell_type} ({r.covariates_used})" for r in red.itertuples()))
    return out


def get_tested_genes(de_all: pd.DataFrame, cell_type: str) -> List[str]:
    """Genes that survived filtering for one cell type — the correct custom
    background for enrichment in that cell type."""
    return de_all.loc[de_all["cell_type"] == cell_type, "gene_symbol"].unique().tolist()


# ─────────────────────────────────────────────────────────────────────────────
# 8. Diagnostics and plots
# ─────────────────────────────────────────────────────────────────────────────

def bcv_vs_size(qc_table: pd.DataFrame):
    """Why do large cell types have few DEGs? Three distinguishable causes:

    * n_genes_tested rises with cell number -> multiple-testing burden.
    * common_bcv rises with cell number     -> real biological variance, usually
      mouse-to-mouse variation in subtype composition *within* the subclass.
      Random downsampling does not fix this; finer cell typing does.
    * neither rises, n_sig_fdr05 still 0    -> the effect is genuinely small there.
    """
    import matplotlib.pyplot as plt
    ok = qc_table[qc_table["status"] == "ok"].copy()
    if ok.empty:
        print("No successful cell types.")
        return ok
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (ycol, lab) in zip(axes, [("n_genes_tested", "genes tested"),
                                     ("common_bcv", "common BCV"),
                                     ("n_sig_fdr05", "DEGs at FDR<0.05")]):
        a.scatter(ok["median_cells"], ok[ycol], s=22, alpha=0.75)
        a.set(xscale="log", xlabel="median cells / pseudosample", ylabel=lab)
        a.spines[["top", "right"]].set_visible(False)
        m = ok[["median_cells", ycol]].dropna()
        if len(m) > 3:
            r = np.corrcoef(np.log10(m["median_cells"]), m[ycol])[0, 1]
            a.set_title(f"r = {r:+.2f}", fontsize=10)
    plt.tight_layout()
    return ok[["cell_type", "median_cells", "n_genes_tested", "n_genes_fbe",
               "common_bcv", "residual_df", "n_sig_fdr05"]].sort_values("median_cells")


def plot_gene_across_celltypes(de_all, gene="Myt1l", fdr_col="FDR", fdr=0.10,
                               figsize=(6, 9), ax=None):
    """Forest-style plot of one gene's logFC across cell types.

    Positive control: Myt1l should sit left of zero in most cell types in a HET.
    Caveat: logFCs near 0 to -0.2 are expected here — a frameshift that escapes NMD
    leaves transcript levels largely unchanged, and FLEX probes may not span the
    affected region. A null is therefore not automatically a pipeline failure;
    the Y-chromosome genes are the sharper control.
    """
    import matplotlib.pyplot as plt
    d = de_all[de_all["gene_symbol"] == gene].copy()
    if d.empty:
        print(f"{gene} not tested in any cell type — check the detection filter.")
        return d
    d = d.sort_values("logFC")
    sig = d[fdr_col] < fdr
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(d))
    ax.scatter(d["logFC"], y, c=np.where(sig, "#c1272d", "#9a9a9a"),
               s=np.where(sig, 46, 26), zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(d["cell_type"], fontsize=7)
    ax.set_xlabel(f"{gene} logFC (HET vs WT)")
    ax.set_ylim(-1, len(d))
    ax.spines[["top", "right"]].set_visible(False)
    n_dn = int((d["logFC"] < 0).sum())
    ax.set_title(f"{gene}: down in {n_dn}/{len(d)} cell types, "
                 f"{int(sig.sum())} at {fdr_col}<{fdr}", fontsize=9)
    print(f"median logFC = {d['logFC'].median():+.3f}  "
          f"(implied fraction of WT level: {2**d['logFC'].median():.2f})")
    return d


def sex_gene_control(counts_gxs: pd.DataFrame, meta: pd.DataFrame,
                     genes: Sequence[str] = ("Ddx3y", "Uty", "Eif2s3y", "Xist"),
                     sex_col: str = "sex") -> pd.DataFrame:
    """Positive control on the aggregation itself: Y-chromosome genes should show
    |logFC| > 5 between sexes. If they do not, the metadata join is wrong."""
    cpm = counts_gxs / counts_gxs.sum() * 1e6
    m = meta.loc[counts_gxs.columns]
    rows = []
    for g in genes:
        if g not in cpm.index:
            continue
        f = np.log2(cpm.loc[g, (m[sex_col] == "F")].mean() + 1)
        mm = np.log2(cpm.loc[g, (m[sex_col] == "M")].mean() + 1)
        rows.append(dict(gene=g, logFC_F_minus_M=f - mm))
    out = pd.DataFrame(rows)
    if not out.empty:
        print(out.round(2).to_string(index=False))
        y_genes = out[out["gene"] != "Xist"]
        if len(y_genes) and y_genes["logFC_F_minus_M"].abs().max() < 5:
            warnings.warn("Y-chromosome genes show |logFC| < 5 between sexes — "
                          "check the sample-sheet join.")
    return out


def plot_volcanoes(de_all, cell_types=None, n_top=6, fdr_col="FDR", fdr=0.10,
                   lfc=0.25, n_label=8, label_genes=("Myt1l",), ncols=3,
                   figsize_per=(4.0, 3.6)):
    """Volcano grid. Defaults to the cell types with the most significant genes."""
    import matplotlib.pyplot as plt
    if cell_types is None:
        cell_types = (de_all[de_all[fdr_col] < fdr]["cell_type"]
                      .value_counts().head(n_top).index.tolist())
    if not cell_types:
        print("No cell type has a significant gene at this threshold.")
        return None
    nrows = int(np.ceil(len(cell_types) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(figsize_per[0]*ncols, figsize_per[1]*nrows))
    for ax, ct in zip(axes.ravel(), cell_types):
        d = de_all[de_all["cell_type"] == ct].copy()
        d["y"] = -np.log10(d["PValue"].clip(lower=1e-300))
        hit = (d[fdr_col] < fdr) & (d["logFC"].abs() >= lfc)
        ax.scatter(d.loc[~hit, "logFC"], d.loc[~hit, "y"], s=4, c="#c8c8c8", lw=0)
        ax.scatter(d.loc[hit, "logFC"], d.loc[hit, "y"], s=9,
                   c=np.where(d.loc[hit, "logFC"] < 0, "#2166ac", "#b2182b"), lw=0)
        for g in label_genes:
            r = d[d["gene_symbol"] == g]
            if len(r):
                ax.scatter(r["logFC"], r["y"], s=42, facecolors="none",
                           edgecolors="k", lw=1.1, zorder=5)
                ax.annotate(g, (r["logFC"].iloc[0], r["y"].iloc[0]),
                            fontsize=8, fontweight="bold",
                            xytext=(4, 4), textcoords="offset points")
        for _, r in d[hit].nlargest(n_label, "y").iterrows():
            if r["gene_symbol"] in label_genes:
                continue
            ax.annotate(r["gene_symbol"], (r["logFC"], r["y"]), fontsize=6,
                        xytext=(3, 2), textcoords="offset points", color="#333333")
        ax.axvline(0, color="k", lw=0.5, alpha=0.4)

        # |logFC| cutoffs
        if lfc > 0:
            for x in (-lfc, lfc):
                ax.axvline(x, color="k", ls=":", lw=0.7, alpha=0.8)

        # FDR cutoff, drawn at the p-value of the least-significant gene still
        # under `fdr`. Gated on the FDR-passing set, NOT on `hit`: `hit` also
        # requires |logFC| >= lfc, so gating on it hid the line in panels that had
        # FDR-significant genes but none clearing the effect-size cutoff.
        sig_p = d.loc[d[fdr_col] < fdr, "PValue"]
        if len(sig_p):
            ax.axhline(-np.log10(sig_p.max()), color="k", ls=":", lw=0.7, alpha=0.8)
        ax.set_title(f"{ct}  ({int(hit.sum())})", fontsize=9)
        ax.set_xlabel("logFC (HET vs WT)"); ax.set_ylabel("-log10 P")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(cell_types):]:
        ax.set_visible(False)
    plt.tight_layout()
    return fig


def plot_sig_genes_per_celltype(de_all, fdr=0.05, min_lfc=0.25, top_n=30,
                                sort_by="total", savepath=None):
    """Stacked bar of up/down DEG counts per cell type."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    sig = de_all[(de_all["FDR"] <= fdr) & (de_all["logFC"].abs() >= min_lfc)].copy()
    if sig.empty:
        print("No significant genes at this threshold.")
        return None
    sig["direction"] = np.where(sig["logFC"] > 0, "up", "down")

    counts = (sig.groupby(["cell_type", "direction"]).size()
                 .unstack(fill_value=0)
                 .reindex(columns=["up", "down"], fill_value=0))
    counts["total"] = counts["up"] + counts["down"]
    counts = counts.sort_values(sort_by, ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(9, max(4, len(counts) * 0.35)))
    ax.barh(counts.index, counts["up"], color="#7AD151", label="Up in HET", height=0.7)
    ax.barh(counts.index, counts["down"], left=counts["up"],
            color="#2A788E", label="Down in HET", height=0.7)
    ax.set_xlabel("Number of significant genes", fontsize=12)
    ax.set_title(f"Significant DE genes per cell type\n"
                 f"(FDR <= {fdr}, |logFC| >= {min_lfc})", fontsize=13)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    for ct, row in counts.iterrows():
        ax.text(row["total"] + 0.3, ct, str(int(row["total"])),
                va="center", ha="left", fontsize=9, color="#555")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=200, bbox_inches="tight")
    print(f"{len(sig):,} significant results across "
          f"{sig['cell_type'].nunique()} cell types")
    return counts


def permutation_null(
    counts_gxs: pd.DataFrame,
    meta: pd.DataFrame,
    cell_type: str,
    n_expr_gxs: Optional[pd.DataFrame] = None,
    n_perm: int = 20,
    strata: str = "batch",
    fdr: float = 0.05,
    seed: int = 0,
    genotype_col: str = "genotype",
    **kwargs,
) -> pd.DataFrame:
    """Permute genotype within `strata` and re-run DE — the honest calibration check.

    A well-calibrated pipeline returns ~0 DEGs on most permutations. If a change
    raises the real DEG count but also raises the null count, it bought
    anticonservatism, not power. Slow; run it on one or two cell types after any
    change to filtering or the model.
    """
    rng = np.random.default_rng(seed)
    real, _ = run_de_celltype(cell_type, counts_gxs, meta, n_expr_gxs=n_expr_gxs,
                              verbose=False, genotype_col=genotype_col, **kwargs)
    n_real = 0 if real is None else int((real["FDR"] < fdr).sum())

    rows = []
    for i in range(n_perm):
        m = meta.copy()
        sub = m[m["cell_type"] == cell_type]
        lab = sub[genotype_col].copy()
        key = (sub[strata].astype(str) if strata in sub.columns
               else pd.Series("all", index=sub.index))
        for _, idx in lab.groupby(key):
            m.loc[idx.index, genotype_col] = rng.permutation(idx.values)
        res, _ = run_de_celltype(cell_type, counts_gxs, m, n_expr_gxs=n_expr_gxs,
                                 verbose=False, genotype_col=genotype_col, **kwargs)
        rows.append(dict(perm=i, n_deg=0 if res is None else int((res["FDR"] < fdr).sum())))

    out = pd.DataFrame(rows)
    nulls = out["n_deg"].values
    print(f"{cell_type}: real = {n_real} DEGs | null over {n_perm} permutations: "
          f"median {np.median(nulls):.0f}, 90th pct {np.percentile(nulls, 90):.0f}, "
          f"max {nulls.max()}")
    print(f"  empirical p = {(nulls >= n_real).mean():.3f}")
    out.attrs["n_real"] = n_real
    return out
