"""
msn_darpp32_cortex.py — do the developmental MSN-like / DARPP-32 cortex findings
replicate in the adult Xenium data?

Two questions, both asked inside the isocortex mask (ISO):

  1. MSN-like cells: are cells annotated as striatal MSNs (STR D1 / D2 Gaba)
     present in cortex, and are there more of them in HET?
  2. DARPP-32: are Ppp1r1b+ neurons more frequent in HET cortex, in which
     layers, and which subclasses do they fall into?

Design
------
* `samples` is the usual list of dicts {"sample_id", "genotype", "sex",
  "slide_id", "batch", "flip", "path"}.
* Coordinates come from sfp.load_section, so flip logic stays in one place.
* The mouse is the unit: cells are summed to sample_id before any test.
* Denominator is ISO *neurons* (subclass not ending in " NN"), because
  non-neuronal detection on Xenium is variable.
* Every result is reported with and without cells near the striatal border
  (`dist_border`, microns to the nearest CP cell), since mask-boundary or
  segmentation bleed is the obvious artefact for a striatal marker in cortex.
* Gene positivity needs RAW counts. load_cells looks for an integer matrix in
  adata.X, then adata.layers, then adata.raw, and stops with an error if none
  exists — it never thresholds normalised values. Pass layer="..." to choose.
* A count threshold is sensitive to how many transcripts a cell has overall, so
  the gene tests are also reported adjusted for per-mouse transcript depth.

Typical use (notebook)
----------------------
    import msn_darpp32_cortex as mdc

    mdc.check_genes(samples, rename_map=gene_map)          # is Ppp1r1b on each panel?
    cells = mdc.load_cells(samples, genes=["Ppp1r1b"], rename_map=gene_map)

    # 1. MSN-like cells in cortex
    msn_tests, msn_pm = mdc.msn_like_test(cells)
    mdc.where_are_they(cells, cells["is_msn"])

    # 2. Ppp1r1b+ neurons in cortex
    dp_tests, dp_pm = mdc.gene_positive_test(cells, "Ppp1r1b")
    comp, rate = mdc.positive_identity(cells, "Ppp1r1b", thr=2)
    sub_tests = mdc.subclass_rate_test(cells, "Ppp1r1b", thr=2)   # type vs phenotype

    # Supplementary figure panels
    fig = mdc.plot_per_mouse(msn_pm[0], "MSN-labelled cells\n(% of ISO neurons)")
    mdc.save(fig, "figures/supp_msn_per_mouse")
    fig = mdc.plot_maps(cells, "MYT1L_001_1_1", "MYT1L_001_5_25",
                        cells["Ppp1r1b"] >= 2, label="Ppp1r1b+")
    fig = mdc.plot_identity(comp)
"""
from __future__ import annotations

import os
import re
import warnings
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu

import spatial_figure_panels as sfp

GENO_PAL = sfp.GENO_PAL
MSN_PATTERN = r"\bSTR D[12]\b.*Gaba"       # STR D1 Gaba, STR D2 Gaba, STR D1 Sema5a Gaba
META_KEYS = ("sex", "slide_id", "batch")
COUNT_LAYERS = ("counts", "raw_counts", "raw", "count")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _gene_names(var: pd.DataFrame, rename_map: Optional[Dict[str, str]]) -> np.ndarray:
    """var_names in one namespace (pilot sections carry ENSMUSG IDs)."""
    names = np.asarray(var.index, dtype=object).astype(str)
    if rename_map:
        names = np.array([rename_map.get(x, x) for x in names], dtype=object)
    return names


def _is_integer_like(M) -> bool:
    x = M[: min(M.shape[0], 2000)]
    x = x.data if issparse(x) else np.asarray(x).ravel()
    return bool(len(x) == 0 or np.allclose(x, np.round(x)))


def _count_matrix(a, layer: Optional[str], sample_id: str):
    """(matrix, var, source) for raw counts. Never returns normalised values."""
    if layer is not None:
        if layer not in a.layers:
            raise KeyError(f"{sample_id}: no layer '{layer}'. Layers: {list(a.layers)}")
        cands = [(f"layers['{layer}']", a.layers[layer], a.var)]
    else:
        cands = [("X", a.X, a.var)]
        have = [k for k in a.layers.keys() if k is not None]
        order = [k for k in COUNT_LAYERS if k in have]
        order += [k for k in have if k not in order]
        cands += [(f"layers['{k}']", a.layers[k], a.var) for k in order]
        if a.raw is not None:
            cands.append(("raw.X", a.raw.X, a.raw.var))
    for source, M, var in cands:
        if _is_integer_like(M):
            return M, var, source
    raise ValueError(
        f"{sample_id}: no integer count matrix (checked {[c[0] for c in cands]}). "
        f"Count thresholds on normalised values are not interpretable, so this "
        f"stops here. Point layer= at the raw counts, or call load_cells(genes=()) "
        f"for the label-only MSN analysis.")


def layer_of(subclass: str) -> Optional[str]:
    """'upper' / 'deep' for cortical glutamatergic subclasses, else None.

    L2-L4 (incl. L4/5 IT) = upper; L5, L6, L6b and Car3 = deep. Edit here if
    you want a different split; everything downstream reads this function.
    """
    n = re.sub(r"^\d+\s+", "", str(subclass))
    if not n.endswith("Glut"):
        return None
    if "Car3" in n:
        return "deep"
    m = re.match(r"L(\d)", n)
    if not m:
        return None
    return "upper" if int(m.group(1)) <= 4 else "deep"


def _local_layer(xy: np.ndarray, own_layer: np.ndarray, k: int) -> np.ndarray:
    """Laminar position from the neighbourhood, independent of a cell's own label.

    Each cell gets the majority layer of its k nearest layer-labelled
    glutamatergic neighbours. This is what lets a GABAergic or mislabelled cell
    be called 'deep-layer' by where it sits.
    """
    out = np.full(len(xy), None, dtype=object)
    ref = np.flatnonzero(pd.notna(own_layer))
    if len(ref) < k:
        return out
    _, idx = cKDTree(xy[ref]).query(xy, k=k)
    is_deep = (own_layer[ref] == "deep")[idx]
    out[:] = np.where(is_deep.mean(axis=1) > 0.5, "deep", "upper")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 0. Is the gene on the panel?
# ─────────────────────────────────────────────────────────────────────────────
def check_genes(samples: Sequence[dict],
                genes: Sequence[str] = ("Ppp1r1b", "Drd1", "Drd2", "Penk", "Tac1",
                                        "Adora2a", "Gpr88", "Rarb", "Foxp1", "Bcl11b"),
                rename_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """Sections (per batch) carrying each gene. Run this first.

    The pilot and production panels differ, so a gene can be measurable in one
    cohort only; the Ppp1r1b analysis then rests on that cohort's mice alone.
    """
    rows = []
    for s in samples:
        a = sc.read_h5ad(s["path"], backed="r")
        try:
            names = set(_gene_names(a.var, rename_map))
        finally:
            if a.isbacked:
                a.file.close()
        rows.append({"sample_id": s["sample_id"], "batch": str(s.get("batch")),
                     **{g: g in names for g in genes}})
    df = pd.DataFrame(rows)
    out = df.groupby("batch")[list(genes)].sum().T
    out.columns = [f"batch {c} (n={int((df['batch'] == c).sum())})" for c in out.columns]
    print(out.to_string())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. Per-cell table for the cortex
# ─────────────────────────────────────────────────────────────────────────────
def load_cells(
    samples: Sequence[dict],
    genes: Sequence[str] = ("Ppp1r1b",),
    region: str = "ISO",
    border_region: str = "CP",
    subclass_col: str = "subclass_name",
    class_col: str = "class_name",
    rename_map: Optional[Dict[str, str]] = None,
    layer: Optional[str] = None,
    msn_pattern: str = MSN_PATTERN,
    k_layer: int = 15,
    verbose: bool = True,
) -> pd.DataFrame:
    """One row per cell inside `region`, all sections concatenated.

    Columns: x, y (flipped as in the figures), subclass, class, one raw-count
    column per gene (NaN where the section's panel lacks it), n_counts (raw
    transcripts per cell), dist_border (microns to nearest `border_region` cell; NaN if the section has
    no such region), is_neuron, is_msn, own_layer, local_layer, plus sample
    metadata. With genes=() no expression is read (labels only).
    """
    frames, sources = [], set()
    for s in samples:
        xy_all = sfp.load_section(s, [subclass_col, class_col])   # obs order, flips applied
        a = sc.read_h5ad(s["path"])
        iso = sfp._resolve_region_mask(a.obs, region)
        if iso is None or not iso.any():
            if verbose:
                print(f"  {s['sample_id']}: no '{region}' — skipped")
            continue

        df = xy_all.loc[iso].copy()
        df = df.rename(columns={subclass_col: "subclass", class_col: "class"})

        df["n_counts"] = np.nan
        if len(genes):
            M, var, source = _count_matrix(a, layer, s["sample_id"])
            sources.add(source)
            names = _gene_names(var, rename_map)
            df["n_counts"] = np.asarray(M.sum(axis=1)).ravel()[iso]
        for g in genes:
            j = np.flatnonzero(names == g)
            if len(j) == 0:
                df[g] = np.nan
                continue
            col = M[:, j[0]]
            col = col.toarray().ravel() if issparse(col) else np.asarray(col).ravel()
            df[g] = col[iso]

        cp = sfp._resolve_region_mask(a.obs, border_region)
        if cp is not None and cp.any():
            d, _ = cKDTree(xy_all.loc[cp, ["x", "y"]].to_numpy()).query(
                df[["x", "y"]].to_numpy())
            df["dist_border"] = d
        else:
            df["dist_border"] = np.nan
        del a

        sub = df["subclass"].astype(str)
        df["is_neuron"] = ~sub.str.endswith(" NN") & ~sub.isin(["nan", "None", ""])
        df["is_msn"] = sub.str.contains(msn_pattern, regex=True)
        df["own_layer"] = [layer_of(x) for x in sub]
        df["local_layer"] = _local_layer(df[["x", "y"]].to_numpy(),
                                         df["own_layer"].to_numpy(), k_layer)
        for k in META_KEYS:
            df[k] = str(s.get(k)) if s.get(k) is not None else np.nan
        frames.append(df)
        if verbose:
            have = [g for g in genes if df[g].notna().any()]
            print(f"  {s['sample_id']} ({s['genotype']}): {len(df):,} {region} cells, "
                  f"{int(df['is_neuron'].sum()):,} neurons, "
                  f"{int(df['is_msn'].sum())} MSN-labelled, genes present: {have}")
    if not frames:
        raise RuntimeError(f"No section contributed cells to '{region}'.")
    cells = pd.concat(frames, ignore_index=True)
    if verbose:
        if sources:
            print(f"\nRaw counts read from: {sorted(sources)}")
        found = sorted(cells.loc[cells["is_msn"], "subclass"].unique())
        print(f"\nSubclasses matched by msn_pattern: {found or 'NONE — check the pattern'}")
    return cells


# ─────────────────────────────────────────────────────────────────────────────
# 2. Per-mouse proportions and the genotype test
# ─────────────────────────────────────────────────────────────────────────────
def per_mouse(cells: pd.DataFrame, flag, border_um: float = 0,
              neurons_only: bool = True, by: Optional[str] = None) -> pd.DataFrame:
    """k flagged cells out of n, per mouse (optionally split by a column)."""
    d = cells.assign(_flag=np.asarray(flag, dtype=bool))
    if neurons_only:
        d = d[d["is_neuron"]]
    if border_um:
        d = d[~(d["dist_border"] < border_um)]       # NaN distance = keep
    keys = ["sample_id", "genotype"] + [k for k in META_KEYS if k in d.columns]
    if by:
        d = d[d[by].notna()]
        keys.append(by)
    pm = (d.groupby(keys, dropna=False, observed=True)
            .agg(k=("_flag", "sum"), n=("_flag", "size"),
                 depth=("n_counts", "mean")).reset_index())
    pm["k"] = pm["k"].astype(int)
    pm["prop"] = pm["k"] / pm["n"]
    pm["log_depth"] = np.log(pm["depth"].where(pm["depth"] > 0))   # mean transcripts per cell
    return pm


def test_genotype(pm: pd.DataFrame, covariates: Sequence[str] = ("sex", "slide_id")) -> dict:
    """HET vs WT with the mouse as the unit: linear model on logit proportions.

    Each mouse contributes one value, logit((k + 0.5) / (n - k + 0.5)), modelled
    as genotype + covariates. The genotype coefficient is reported as an odds
    ratio with a t-based 95% CI. Every mouse counts equally however many cells
    its section has, so mouse-to-mouse spread sets the error, not cell number
    (in null simulations this held 5% false positives where a cell-weighted
    quasi-binomial GLM ran at 7%). The Mann-Whitney on raw per-mouse proportions
    is the covariate-free cross-check; if the two disagree, say so.
    """
    wt, het = pm[pm["genotype"] == "WT"], pm[pm["genotype"] == "HET"]
    out = dict(n_WT=len(wt), n_HET=len(het),
               pct_WT=100 * wt["prop"].mean(), pct_HET=100 * het["prop"].mean(),
               cells_WT=int(wt["k"].sum()), cells_HET=int(het["k"].sum()),
               odds_ratio=np.nan, ci_lo=np.nan, ci_hi=np.nan, p_model=np.nan,
               p_mwu=np.nan)
    if len(wt) < 3 or len(het) < 3:
        return out
    if pm["prop"].nunique() > 1:
        out["p_mwu"] = mannwhitneyu(het["prop"], wt["prop"], alternative="two-sided").pvalue
    if pm["k"].sum() == 0:
        return out                                    # nothing to model
    try:
        import patsy
        import statsmodels.api as sm
        covs = [c for c in covariates if c in pm.columns and pm[c].nunique() > 1]
        f = "C(genotype, Treatment('WT'))" + "".join(
            f" + {c}" if pd.api.types.is_numeric_dtype(pm[c]) else f" + C({c})"
            for c in covs)
        X = patsy.dmatrix(f, pm, return_type="dataframe")
        y = np.log((pm["k"] + 0.5) / (pm["n"] - pm["k"] + 0.5)).to_numpy()
        fit = sm.OLS(y, X).fit()
        term = next(c for c in X.columns if "genotype" in c)
        lo, hi = fit.conf_int().loc[term]
        out.update(odds_ratio=float(np.exp(fit.params[term])), ci_lo=float(np.exp(lo)),
                   ci_hi=float(np.exp(hi)), p_model=float(fit.pvalues[term]))
    except Exception as e:                            # report, never hide
        warnings.warn(f"Model failed ({e}); only the rank test is reported.")
    return out


def _depth_adjusted(pm: pd.DataFrame, covariates: Sequence[str]) -> dict:
    ok = np.isfinite(pm["log_depth"]).all() and pm["log_depth"].nunique() > 1
    adj = test_genotype(pm, tuple(covariates) + ("log_depth",)) if ok else {}
    return {"odds_ratio_depth_adj": adj.get("odds_ratio", np.nan),
            "p_depth_adj": adj.get("p_model", np.nan)}


def msn_like_test(cells: pd.DataFrame, border_ums: Sequence[float] = (0, 100, 200),
                  covariates: Sequence[str] = ("sex", "slide_id")):
    """Question 1. Returns (tests, {border_um: per-mouse table}).

    If the HET/WT difference exists only at border_um=0, it is a boundary
    effect, not cells in cortex.
    """
    rows, pms = [], {}
    for b in border_ums:
        pm = per_mouse(cells, cells["is_msn"], border_um=b)
        pms[b] = pm
        rows.append({"border_excluded_um": b, **test_genotype(pm, covariates)})
    tests = pd.DataFrame(rows)
    print(tests.round(4).to_string(index=False))
    return tests, pms


def gene_positive_test(cells: pd.DataFrame, gene: str = "Ppp1r1b",
                       thresholds: Sequence[int] = (1, 2, 3),
                       border_ums: Sequence[float] = (0, 100),
                       covariates: Sequence[str] = ("sex", "slide_id")):
    """Question 2. gene+ neurons as a share of ISO neurons: all, deep, upper.

    Layer is `local_layer` (where the cell sits), so the deep/upper split does
    not depend on what the positive cell itself was annotated as. Returns
    (tests, {(thr, border_um, layer): per-mouse table}).

    The *_depth_adj columns repeat the model with per-mouse log mean
    transcripts per cell as a covariate. If the genotype effect is carried by
    HET sections simply having more transcripts per cell, it shrinks there.
    """
    d = cells[cells[gene].notna()]
    if d.empty:
        raise ValueError(f"'{gene}' is not on any section's panel (see check_genes).")
    print(f"{gene}: measurable in {d['sample_id'].nunique()} of "
          f"{cells['sample_id'].nunique()} mice "
          f"({d.drop_duplicates('sample_id')['genotype'].value_counts().to_dict()})")
    depth = per_mouse(d, d[gene] >= 1).groupby("genotype")["depth"].agg(["median", "min", "max"])
    print("Mean transcripts per ISO neuron, per mouse (summarised by genotype):")
    print(depth.round(1).to_string())
    rows, pms = [], {}
    for thr in thresholds:
        for b in border_ums:
            for lay in ("all", "deep", "upper"):
                dd = d if lay == "all" else d[d["local_layer"] == lay]
                pm = per_mouse(dd, dd[gene] >= thr, border_um=b)
                pms[(thr, b, lay)] = pm
                rows.append({"min_counts": thr, "border_excluded_um": b, "layer": lay,
                             **test_genotype(pm, covariates),
                             **_depth_adjusted(pm, covariates)})
    tests = pd.DataFrame(rows)
    print(tests.round(4).to_string(index=False))
    return tests, pms


def where_are_they(cells: pd.DataFrame, flag, neurons_only: bool = True) -> pd.DataFrame:
    """Position of flagged cells, per genotype: border distance and layer."""
    d = cells[np.asarray(flag, dtype=bool) & (cells["is_neuron"] | (not neurons_only))]
    out = d.groupby("genotype").agg(
        n_cells=("x", "size"),
        median_dist_border_um=("dist_border", "median"),
        frac_within_100um=("dist_border", lambda v: float((v < 100).mean())),
        frac_deep=("local_layer", lambda v: float((v.dropna() == "deep").mean())),
    )
    print(out.round(3).to_string())
    return out


def positive_identity(cells: pd.DataFrame, gene: str = "Ppp1r1b", thr: int = 2,
                      border_um: float = 100, top: int = 15):
    """Which subclasses are the gene+ cortical neurons? Returns (composition, rate).

    composition: share of each mouse's gene+ neurons falling in each subclass,
                 averaged within genotype — "what are the positive cells".
    rate:        share of each subclass that is gene+, averaged within genotype —
                 "does a subclass turn the gene on more in HET". A HET increase
                 in rate with unchanged subclass abundance is a change in cell
                 phenotype, not in cell type.
    """
    d = cells[cells[gene].notna() & cells["is_neuron"]]
    if border_um:
        d = d[~(d["dist_border"] < border_um)]
    d = d.assign(pos=d[gene] >= thr)

    tab = (d[d["pos"]].groupby(["sample_id", "genotype", "subclass"]).size()
           .rename("k").reset_index())
    tab["share"] = tab["k"] / tab.groupby("sample_id")["k"].transform("sum")
    wide = tab.pivot_table(index=["sample_id", "genotype"], columns="subclass",
                           values="share", fill_value=0.0)
    comp = wide.groupby("genotype").mean().T
    comp["mean"] = comp.mean(axis=1)
    comp = comp.sort_values("mean", ascending=False).head(top).drop(columns="mean")

    r = (d.groupby(["sample_id", "genotype", "subclass"])["pos"]
           .agg(k="sum", n="size").reset_index())
    r = r[r["n"] >= 20]                               # a rate from <20 cells is noise
    r["rate"] = r["k"] / r["n"]
    rate = r.pivot_table(index="subclass", columns="genotype", values="rate",
                         aggfunc="mean").reindex(comp.index)
    print(f"Composition of {gene}+ (>= {thr} counts) ISO neurons, top {top}:")
    print((100 * comp).round(1).to_string())
    print(f"\nShare of each subclass that is {gene}+:")
    print((100 * rate).round(1).to_string())
    return comp, rate


def subclass_rate_test(cells: pd.DataFrame, gene: str = "Ppp1r1b", thr: int = 2,
                       border_um: float = 100, min_cells: int = 50,
                       min_mice: int = 4,
                       covariates: Sequence[str] = ("sex", "slide_id")) -> pd.DataFrame:
    """Within each subclass: is a larger share of cells gene+ in HET?

    This is the cell-type-vs-cell-phenotype question. A subclass whose abundance
    is unchanged but whose gene+ share rises is changing expression, not number.
    Mice with fewer than `min_cells` of a subclass are dropped for that subclass;
    subclasses need `min_mice` per genotype. FDR is Benjamini-Hochberg across the
    subclasses tested.
    """
    d = cells[cells[gene].notna() & cells["is_neuron"]]
    rows = []
    for sub, dd in d.groupby("subclass"):
        pm = per_mouse(dd, dd[gene] >= thr, border_um=border_um)
        pm = pm[pm["n"] >= min_cells]
        if pm.groupby("genotype").size().reindex(["WT", "HET"]).fillna(0).min() < min_mice:
            continue
        rows.append({"subclass": sub, "median_cells_per_mouse": int(pm["n"].median()),
                     **test_genotype(pm, covariates),
                     **_depth_adjusted(pm, covariates)})
    out = pd.DataFrame(rows)
    if out.empty:
        print("No subclass passed the filters.")
        return out
    out = out.drop(columns=["cells_WT", "cells_HET"]).sort_values("p_model")
    p = out["p_model"].to_numpy()
    q = p * len(p) / np.arange(1, len(p) + 1)        # BH on the sorted p-values
    out["FDR"] = np.minimum.accumulate(q[::-1])[::-1].clip(max=1)
    print(out.round(4).to_string(index=False))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. Panels
# ─────────────────────────────────────────────────────────────────────────────
def plot_per_mouse(pm: pd.DataFrame, ylabel: str, title: str = "", stats: Optional[dict] = None,
                   figsize=(2.4, 3.2), seed: int = 0):
    """Per-mouse % by genotype, mean +/- SEM, marker by sex."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=figsize)
    markers = {"F": "o", "M": "^"}
    for i, g in enumerate(("WT", "HET")):
        d = pm[pm["genotype"] == g]
        xs = i + rng.uniform(-0.09, 0.09, len(d))
        for (_, row), x in zip(d.iterrows(), xs):
            ax.scatter(x, 100 * row["prop"], s=26, facecolor=GENO_PAL[g],
                       edgecolor="white", linewidth=0.5,
                       marker=markers.get(str(row.get("sex")), "o"), zorder=3)
        if len(d):
            m = 100 * d["prop"].mean()
            sem = 100 * d["prop"].std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
            ax.plot([i - 0.24, i + 0.24], [m, m], color=GENO_PAL[g], lw=2, zorder=4)
            ax.errorbar(i, m, yerr=sem, color=GENO_PAL[g], lw=1.2, capsize=3, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["WT", "HET"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(ylabel, fontsize=8)
    if stats and np.isfinite(stats.get("p_model", np.nan)):
        title += (f"\nOR {stats['odds_ratio']:.2f} [{stats['ci_lo']:.2f}, "
                  f"{stats['ci_hi']:.2f}], p = {stats['p_model']:.3g}")
    ax.set_title(title, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_maps(cells: pd.DataFrame, wt_id: str, het_id: str, flag, label: str = "",
              point_size: float = 0.5, highlight_size: float = 5, color: str = "#bd4055",
              figsize=(9, 4.4)):
    """Cortex of one WT and one HET section; flagged cells on grey."""
    d = cells.assign(_flag=np.asarray(flag, dtype=bool))
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, sid in zip(axes, (wt_id, het_id)):
        s = d[d["sample_id"] == sid]
        if s.empty:
            raise ValueError(f"{sid} not in cells.")
        bg, hit = s[~s["_flag"]], s[s["_flag"]]
        ax.scatter(bg["x"], bg["y"], s=point_size, c=sfp.GREY, linewidths=0,
                   marker=".", rasterized=True)
        ax.scatter(hit["x"], hit["y"], s=highlight_size, c=color, linewidths=0,
                   marker=".", rasterized=True)
        g = s["genotype"].iat[0]
        n_neu = int(s["is_neuron"].sum())
        ax.set_title(f"{g}  ({sid})\n{label}: {len(hit):,} cells "
                     f"({100 * len(hit) / max(n_neu, 1):.2f}% of ISO neurons)",
                     fontsize=8, color=GENO_PAL[g])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    return fig


def plot_identity(comp: pd.DataFrame, xlabel: str = "% of Ppp1r1b+ ISO neurons",
                  figsize=(3.6, 3.6)):
    """Subclass composition of the positive cells, WT vs HET."""
    c = comp.iloc[::-1]
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=figsize)
    for off, g in ((0.2, "WT"), (-0.2, "HET")):
        if g in c.columns:
            ax.barh(y + off, 100 * c[g], height=0.38, color=GENO_PAL[g], label=g)
    ax.set_yticks(y)
    ax.set_yticklabels(c.index.str.replace(r"^\d+\s+", "", regex=True), fontsize=6.5)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def save(fig, stem: str, dpi: int = 400):
    """SVG (editable text) + PNG. Creates the output folder if needed."""
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(f"{stem}.svg", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight")
    return [f"{stem}.svg", f"{stem}.png"]
