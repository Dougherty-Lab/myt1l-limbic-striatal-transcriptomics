"""
pseudobulk_de.py — pseudobulk differential expression for snRNA-seq (edgeR/edgePython).

v2 changes
----------
* Cell capping is a first-class, sweepable parameter (`cap_cells`), not a hard-coded
  preprocessing step. Default None; sweep 200/500/None with `cap_sweep()`.
* Gene filtering combines edgeR::filterByExpr with a depth-INDEPENDENT detection-rate
  filter (fraction of cells in that cell type expressing the gene). filterByExpr's
  CPM cutoff scales with median library size, so on its own it admits many more
  genes for deep (large) cell types than for shallow ones — inflating the
  multiple-testing burden precisely where large cell types were failing to reach FDR.
* `n_cells_log` is available as a model covariate, with an explicit guard for
  collinearity with genotype (mouse-to-mouse cell yield varies a lot, and yield is
  conflated with read depth).
* `bcv_vs_size()` diagnoses *why* a cell type has no DEGs: multiple-testing burden,
  biological dispersion, or residual df.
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
# 1. Confounding check — run once, before choosing a model
# ─────────────────────────────────────────────────────────────────────────────

def derive_covariates(
    obs: pd.DataFrame,
    batch_col: str = "batch",
    section_col: str = "Section_Date",
    prep_col: str = "Nuclei_Prep_Date",
    long_storage_days: float = 60,
) -> pd.DataFrame:
    """Derive the technical covariates worth modelling, from the sample sheet.

    Adds
    ----
    storage_days   : days between sectioning and nuclei prep. Frozen storage time is
                     a plausible driver of nuclear RNA quality, and here it spans
                     2 to ~197 days *within a single batch*.
    proc_group     : batch, with any batch split into short- vs long-storage arms
                     when both are present. This is the cheapest way to model
                     within-batch processing variation: 1 extra df per split batch,
                     rather than a df per prep date.

    Both are returned as new columns on a copy; nothing is overwritten.
    """
    out = obs.copy()

    def _d(x):
        # format="mixed" requires pandas >= 2.0. On older pandas it is treated as a
        # literal strptime pattern, every value fails to match, and errors="coerce"
        # turns the whole column into NaT *silently* — which makes storage_days all
        # NaN and collapses proc_group back to batch without any warning.
        try:
            out = pd.to_datetime(x, format="mixed", errors="coerce")
        except (ValueError, TypeError):
            out = pd.Series([pd.NaT] * len(x), index=pd.Series(x).index)
        if out.notna().sum() == 0:
            out = pd.to_datetime(x, errors="coerce", dayfirst=False)
        if out.notna().sum() == 0:
            for fmt in ("%m/%d/%Y", "%m/%d/%y", "%d-%b-%Y"):
                cand = pd.to_datetime(x, format=fmt, errors="coerce")
                if cand.notna().sum() > out.notna().sum():
                    out = cand
        return out

    if section_col in out.columns and prep_col in out.columns:
        sec, prep = _d(out[section_col]), _d(out[prep_col])
        out["storage_days"] = (prep - sec).dt.days
        n_ok = int(out["storage_days"].notna().sum())
        print(f"derive_covariates: storage_days parsed for {n_ok}/{len(out)} rows "
              f"({int(sec.isna().sum())} unparsed section dates, "
              f"{int(prep.isna().sum())} unparsed prep dates)")
        if n_ok == 0:
            warnings.warn(
                "storage_days is entirely NaN — date parsing failed. proc_group will "
                "be identical to batch, so any comparison between them is vacuous. "
                "Check the date formats in the sample sheet.")
    else:
        out["storage_days"] = np.nan
        warnings.warn(f"'{section_col}' or '{prep_col}' missing; storage_days = NaN.")

    arm = np.where(out["storage_days"].isna(), "",
                   np.where(out["storage_days"] >= long_storage_days, "_long", "_short"))
    proc = out[batch_col].astype(str) + pd.Series(arm, index=out.index)
    # only keep the split where a batch genuinely contains both arms
    for b, grp in proc.groupby(out[batch_col].astype(str)):
        if grp.nunique() < 2:
            proc.loc[grp.index] = b
    out["proc_group"] = proc.values
    return out


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Cramer's V between two categorical vectors. 0 = independent, 1 = fully aliased.
    Use this rather than eyeballing a crosstab: sparse tables with singleton levels
    look alarming while carrying almost no actual confounding."""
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

    Motivating case: ages of 60/63/74/96/97/98 days are not a continuous range —
    they are two collection waves separated by a 22-day gap. Fitting a linear term
    across that gap means the slope is determined almost entirely by which wave a
    mouse belongs to, while singleton mice at the extremes carry enormous leverage.
    A binary cohort factor says the same thing with 1 df and no leverage problem.

    Returns (cohort_series, gap_size). Inspect the gap before trusting the split:
    if it isn't much larger than the within-group spread, the variable is genuinely
    continuous and should stay continuous.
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
    binned[v.isna()] = np.nan          # keep missing as missing, not a "high" level
    return binned, float(gaps[i])


def check_confounding(
    obs: pd.DataFrame,
    sample_col: str = "mouse_id",
    genotype_col: str = "genotype",
    covariates: Sequence[str] = ("batch", "sex", "age", "prep"),
    cramers_v_warn: float = 0.5,
    min_level_n: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Measure how confounded genotype is with each covariate, at the SAMPLE level.

    Reports Cramer's V rather than flagging every single-genotype level: a level
    holding one mouse is a sparse-table artifact, not confounding. Levels are only
    flagged when they hold at least `min_level_n` samples.

    For numeric covariates it also checks for a dominant gap and, if found, reports
    the balance of the resulting two cohorts — which is usually the number you
    actually want to see.
    """
    samp = obs.drop_duplicates(subset=sample_col).set_index(sample_col)
    out = {}
    print(f"Sample-level table: {len(samp)} samples\n")

    for cov in covariates:
        if cov not in samp.columns:
            print(f"  [{cov}] not present — skipped\n")
            continue
        s = samp[cov]
        numeric = pd.api.types.is_numeric_dtype(s)

        if numeric:
            u = np.sort(s.dropna().unique())
            n_na = int(s.isna().sum())
            if len(u) == 0:
                print(f"  [{cov}] numeric but entirely missing ({n_na}/{len(s)} NaN) "
                      f"— nothing to assess. It will be dropped from any design.\n")
                out[cov] = pd.DataFrame()
                continue
            print(f"  [{cov}] numeric, {len(u)} distinct values "
                  f"({u.min():.4g} to {u.max():.4g})"
                  + (f", {n_na}/{len(s)} missing" if n_na else ""))
            if len(u) < 2:
                print("      constant — will be dropped from any design.\n")
                out[cov] = pd.DataFrame()
                continue
            if n_na:
                print(f"      NOTE: {n_na} samples have no value. build_design drops "
                      f"any covariate with NaN, so this term will silently vanish for "
                      f"every cell type retaining those samples. Either impute, or use "
                      f"a factor that covers all samples (e.g. proc_group).")
            cohort, gap = bin_by_gap(s)
            ctab = pd.crosstab(samp[genotype_col], cohort)
            v_raw = cramers_v(samp[genotype_col], s.astype(str))
            v_coh = cramers_v(samp[genotype_col], cohort)
            print(f"      largest gap = {gap:.4g}; Cramer's V vs genotype: "
                  f"raw {v_raw:.2f}, binned {v_coh:.2f}")
            print(f"      binned at the gap:")
            print("      " + ctab.to_string().replace("\n", "\n      "))
            if gap > 2 * max(1e-9, np.median(np.diff(u))):
                print(f"      -> bimodal. Prefer a 2-level cohort factor (1 df) over "
                      f"a linear term. A linear slope across a gap of {gap:.4g} is "
                      f"determined by wave membership, and extreme singletons carry "
                      f"high leverage.")
            if v_coh > cramers_v_warn:
                print(f"      WARNING: binned {cov} is confounded with genotype "
                      f"(V={v_coh:.2f}). Including it will absorb genotype signal.")
            else:
                print(f"      Balanced across genotype (V={v_coh:.2f}) — safe to "
                      f"include if it is not already captured by batch/prep.")
            out[cov] = ctab
        else:
            n_na = int(s.isna().sum())
            if s.dropna().empty:
                print(f"  [{cov}] entirely missing ({n_na}/{len(s)}) — skipped.\n")
                out[cov] = pd.DataFrame()
                continue
            tab = pd.crosstab(samp[genotype_col], s)
            v = cramers_v(samp[genotype_col], s.astype(str))
            if n_na:
                print(f"      NOTE: {n_na}/{len(s)} samples missing this value.")
            big_single = [c for c in tab.columns
                          if tab[c].sum() >= min_level_n and (tab[c] > 0).sum() < 2]
            print(f"  [{cov}] categorical, {s.nunique()} levels; "
                  f"Cramer's V vs genotype = {v:.2f}")
            print("      " + tab.to_string().replace("\n", "\n      "))
            if big_single:
                print(f"      WARNING: levels with >={min_level_n} samples in only "
                      f"one genotype: {big_single}")
            if v > cramers_v_warn:
                print(f"      WARNING: substantially confounded with genotype.")
            out[cov] = tab
        print()

    # Redundancy between covariates — if age cohort is nested in batch, do not add both
    cats = [c for c in covariates if c in samp.columns and not samp[c].dropna().empty
            and samp[c].nunique(dropna=True) > 1]
    if len(cats) > 1:
        print("Pairwise Cramer's V between covariates (>=0.8 means redundant — "
              "including both costs residual df for nothing):")
        vs = pd.DataFrame(index=cats, columns=cats, dtype=float)
        for a in cats:
            sa = samp[a]
            sa = bin_by_gap(sa)[0] if pd.api.types.is_numeric_dtype(sa) and sa.nunique() > 6 else sa.astype(str)
            for b in cats:
                sb = samp[b]
                sb = bin_by_gap(sb)[0] if pd.api.types.is_numeric_dtype(sb) and sb.nunique() > 6 else sb.astype(str)
                vs.loc[a, b] = cramers_v(sa, sb)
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
    obs_cols: Sequence[str] = ("genotype", "sex", "batch", "age", "prep"),
    cap_cells: Optional[int] = None,
    cap_seed: int = 0,
    check_integer: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sum raw counts within (sample x cell type).

    Returns
    -------
    counts_gxs : genes x pseudosamples, int64
    n_expr_gxs : genes x pseudosamples, number of CELLS with nonzero count.
                 Used for the depth-independent detection-rate filter.
    meta       : one row per pseudosample; adds n_cells, lib_size, n_cells_log,
                 umi_per_cell.

    cap_cells
        None (default) uses every cell. An integer caps cells per pseudosample by
        random subsampling *before* summing. Sweep it with `cap_sweep()` rather than
        fixing it: pseudobulk is a sum, so a cap directly caps depth.
    """
    if layer in adata.layers:
        M = adata.layers[layer]
    else:
        raise ValueError(f"No layer '{layer}'. Supply raw counts.")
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

    P = G @ M
    B = G @ (M > 0).astype(np.float32)   # cells expressing, per gene per group

    def _to_df(X):
        return pd.DataFrame(np.asarray(X.todense() if issparse(X) else X),
                            index=groups, columns=adata.var_names).T

    counts_gxs = _to_df(P).round().astype(np.int64)
    n_expr_gxs = _to_df(B).round().astype(np.int32)

    keep_obs = [c for c in obs_cols if c in obs.columns]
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
    """Mouse-to-mouse variability in cell yield, and whether it tracks genotype.

    Cell yield and read depth are conflated. If yield ALSO correlates with genotype,
    then adding n_cells_log to the model will compete with the genotype term — check
    this before enabling the covariate, and watch genotype_vif in the QC table.
    """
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
        print("  WARNING: yield tracks genotype. n_cells_log will absorb genotype "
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
    """Boolean gene mask, matching edgeR::filterByExpr defaults. genes x samples."""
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

    The second filter matters most for large cell types. filterByExpr's CPM
    threshold is `min_count / median_lib_size`, so a cell type with 5,000 cells per
    mouse has a ~50x lower effective CPM floor than one with 100 cells — it admits
    thousands more marginal genes, inflating the FDR burden exactly where you were
    failing to reach significance.

    `min_detect_frac` requires a gene to be detected in >=5% of the CELLS of that
    cell type, in >=50% of pseudosamples. That criterion does not move with depth,
    so the tested gene set becomes comparable across cell types. Set
    min_detect_frac=0 to disable and recover plain edgeR behaviour.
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

    Matters once batch has several levels of unequal size: after the min-cell filter,
    a small batch can be left with one surviving pseudosample, and its dummy column
    then has a single 1. That column fits that sample perfectly, burns a residual df,
    and leaves the genotype estimate resting on the remainder.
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
    """[intercept | covariates | genotype]. Genotype is always the last column.
    Continuous covariates (including n_cells_log) are z-scored. Categorical levels
    with fewer than `min_level_n` surviving samples are collapsed."""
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
                    f"'{cov}' is numeric with {s.nunique()} distinct values, so it was "
                    f"dummy-coded into {d.shape[1]} columns, costing {d.shape[1]} "
                    f"residual df. If it is bimodal, bin it with bin_by_gap() first; "
                    f"if it is genuinely continuous, raise max_continuous_levels.")
            parts.append(d.values)
            names.extend(d.columns.tolist())

    parts.append((meta_ct[genotype_col] == het_level).astype(float).values.reshape(-1, 1))
    names.append(f"genotype_{het_level}")
    design = np.hstack(parts)
    return design, design.shape[1] - 1, names, dropped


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

    The retention check is a purely technical flag: if the min-cell filter removes a
    much larger share of one genotype's samples, the sample set entering the model
    is unbalanced, which destabilises the fit — whatever the reason for the
    difference in yield (dissection, capture, or biology).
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
    lfc: float = 0.0,
    vif_warn: float = 5.0,
    verbose: bool = True,
) -> Tuple[Optional[pd.DataFrame], Dict]:
    """Returns (result_df or None, qc_dict)."""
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

    design, coef_idx, colnames, dropped = build_design(
        meta_ct, covariates=covariates, genotype_col=genotype_col)
    qc.update(design_terms=colnames, dropped_terms=dropped)

    rank = np.linalg.matrix_rank(design)
    if rank < design.shape[1]:
        if verbose:
            print(f"  SKIP {ct}: design rank-deficient ({rank} < {design.shape[1]})")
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
    if keep.sum() < 200:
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
    y = ep.calc_norm_factors(y)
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


# ─────────────────────────────────────────────────────────────────────────────
# 8. Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def bcv_vs_size(qc_table: pd.DataFrame):
    """Why do large cell types have no DEGs? Three candidate explanations; this
    tells you which one applies.

    * n_genes_tested rises steeply with cell number  -> multiple-testing burden.
      Fix: raise min_detect_frac so the tested gene set is comparable across types.
    * common_bcv rises with cell number              -> real biological variance,
      most often mouse-to-mouse variation in subtype composition *within* the
      subclass. Random downsampling does NOT fix this (it preserves the mixture);
      finer cell typing, or splitting the subclass, does.
    * neither rises, but n_sig_fdr05 is still 0      -> the effect is genuinely
      small in that cell type at this n.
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


def _deg_set(de, ct, fdr, lfc):
    d = de[(de["cell_type"] == ct) & (de["FDR"] < fdr) & (de["logFC"].abs() >= lfc)]
    return set(d["gene_symbol"])


def stability_grid(
    counts_gxs: pd.DataFrame,
    meta: pd.DataFrame,
    cell_types: Sequence[str],
    n_expr_gxs: Optional[pd.DataFrame] = None,
    min_cells_grid: Sequence[int] = (10, 20, 30, 50),
    min_samples_grid: Sequence[int] = (4, 6, 8, 10),
    covariate_sets: Sequence[Sequence[str]] = (("batch", "sex"),),
    fdr: float = 0.05,
    lfc: float = 0.25,
    **kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep thresholds; report DEG counts and pairwise Jaccard of DEG sets.

    Cell types whose median Jaccard stays near 0 are not reproducibly detectable at
    this n and should not be presented on the strength of one threshold choice.
    """
    rows, sets = [], {}
    for covs in covariate_sets:
        for mc in min_cells_grid:
            for ms in min_samples_grid:
                key = (mc, ms, "+".join(covs) or "none")
                de, qc = run_de_all(counts_gxs, meta, n_expr_gxs=n_expr_gxs,
                                    cell_types=cell_types, min_cells=mc,
                                    min_samples_per_genotype=ms, covariates=covs,
                                    verbose=False, **kwargs)
                for ct in cell_types:
                    if de.empty or ct not in set(de["cell_type"]):
                        rows.append(dict(min_cells=mc, min_samples=ms,
                                         covariates=key[2], cell_type=ct,
                                         n_deg=np.nan, tested=False))
                        continue
                    s = _deg_set(de, ct, fdr, lfc)
                    sets[(key, ct)] = s
                    q = qc[qc["cell_type"] == ct].iloc[0]
                    rows.append(dict(min_cells=mc, min_samples=ms, covariates=key[2],
                                     cell_type=ct, n_deg=len(s), tested=True,
                                     n_wt=q.get("n_wt"), n_het=q.get("n_het"),
                                     n_genes=q.get("n_genes_tested"),
                                     bcv=q.get("common_bcv"), vif=q.get("genotype_vif")))
                print(f"  swept min_cells={mc}, min_samples={ms}, cov={key[2]}")

    counts_df = pd.DataFrame(rows)
    jac = []
    for ct in cell_types:
        keys = [k for (k, c) in sets if c == ct]
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1:]:
                a, b = sets[(k1, ct)], sets[(k2, ct)]
                u = len(a | b)
                jac.append(dict(cell_type=ct, setting_a=str(k1), setting_b=str(k2),
                                n_a=len(a), n_b=len(b),
                                jaccard=(len(a & b) / u) if u else np.nan))
    jac_df = pd.DataFrame(jac)
    if not jac_df.empty:
        print("\nMedian Jaccard across settings, per cell type:")
        print(jac_df.groupby("cell_type")["jaccard"].median()
              .sort_values(ascending=False).to_string())
    return counts_df, jac_df


def compare_models(
    counts_gxs: pd.DataFrame,
    meta: pd.DataFrame,
    cell_types: Sequence[str],
    covariate_sets: Sequence[Sequence[str]],
    n_expr_gxs: Optional[pd.DataFrame] = None,
    fdr: float = 0.05,
    lfc: float = 0.25,
    **kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare candidate covariate sets empirically instead of by argument.

    For each model, reports the cost side (residual df spent, genotype VIF) against
    the benefit side (common BCV — does the covariate actually absorb variance? —
    and DEG yield). Also reports Jaccard against the first model in the list, so you
    can see whether the choice changes *which* genes you call or only how many.

    Read it this way: a covariate earns its df if it lowers common_bcv. If BCV is
    flat and DEGs drop, the term is spending df on noise. If BCV is flat and DEGs
    rise, be suspicious — check genotype_vif, since the gain may come from the term
    soaking up variance that was separating the genotypes.
    """
    per_model, ref_sets, jac_rows = [], None, []
    for covs in covariate_sets:
        label = "+".join(covs) if covs else "genotype only"
        de, qc = run_de_all(counts_gxs, meta, n_expr_gxs=n_expr_gxs,
                            cell_types=cell_types, covariates=covs,
                            verbose=False, **kwargs)
        ok = qc[qc["status"] == "ok"]
        sets = {ct: _deg_set(de, ct, fdr, lfc) for ct in cell_types
                if not de.empty and ct in set(de["cell_type"])}
        if ref_sets is None:
            ref_sets = sets
        for ct, s_ in sets.items():
            r = ref_sets.get(ct, set())
            u = len(s_ | r)
            jac_rows.append(dict(model=label, cell_type=ct, n_deg=len(s_),
                                 jaccard_vs_first=(len(s_ & r) / u) if u else np.nan))
        per_model.append(dict(
            model=label,
            n_tested=int(len(ok)),
            total_degs=int(sum(len(v) for v in sets.values())),
            median_bcv=float(ok["common_bcv"].median()) if len(ok) else np.nan,
            median_resid_df=float(ok["residual_df"].median()) if len(ok) else np.nan,
            max_genotype_vif=float(ok["genotype_vif"].max()) if len(ok) else np.nan,
            median_genes=float(ok["n_genes_tested"].median()) if len(ok) else np.nan,
        ))
        print(f"  {label}: {per_model[-1]['total_degs']} DEGs, "
              f"BCV {per_model[-1]['median_bcv']:.3f}, "
              f"resid_df {per_model[-1]['median_resid_df']:.0f}, "
              f"max VIF {per_model[-1]['max_genotype_vif']:.1f}")
    return pd.DataFrame(per_model), pd.DataFrame(jac_rows)


def cap_sweep(
    adata,
    cell_types: Sequence[str],
    caps: Sequence[Optional[int]] = (200, 500, None),
    fdr: float = 0.05,
    lfc: float = 0.25,
    aggregate_kwargs: Optional[dict] = None,
    **de_kwargs,
) -> pd.DataFrame:
    """Re-aggregate at each cell cap and compare DEG yield.

    This is the direct test of whether capping helps. It repeats the real
    aggregation rather than thinning counts, so it captures the depth effect, the
    gene-set effect, and the dispersion effect together. Run it on a handful of
    representative cell types spanning the size range.
    """
    agg_kw = dict(aggregate_kwargs or {})
    rows = []
    for cap in caps:
        print(f"\n=== cap_cells = {cap} ===")
        c, ne, m = aggregate_pseudobulk(adata, cap_cells=cap, **agg_kw)
        de, qc = run_de_all(c, m, n_expr_gxs=ne, cell_types=cell_types,
                            verbose=False, **de_kwargs)
        for ct in cell_types:
            q = qc[qc["cell_type"] == ct]
            has = (not de.empty) and (ct in set(de["cell_type"]))
            n = len(_deg_set(de, ct, fdr, lfc)) if has else np.nan
            rows.append(dict(cap=cap if cap else "all", cell_type=ct, n_deg=n,
                             n_genes=q["n_genes_tested"].iloc[0] if len(q) else np.nan,
                             bcv=q["common_bcv"].iloc[0] if len(q) else np.nan,
                             status=q["status"].iloc[0] if len(q) else "absent"))
            print(f"  {ct}: {n} DEGs")
        del c, ne, m
    return pd.DataFrame(rows)
