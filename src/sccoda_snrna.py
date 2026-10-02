"""
sccoda_snrna.py — subclass-level scCODA on the snRNA-seq object, plus Fig 2 panels.

Paste into 03-sccoda after cell 3 (it reuses `_obs_to_anndata` from there), or
`from sccoda_snrna import *` — it is self-contained apart from pertpy.

`_run_sccoda` below is a drop-in replacement for the one in cell 3. Defaults
(covariates=("sex",)) reproduce the spatial formula exactly; the two changes are
bug fixes — see the comments marked FIX.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

import pertpy as pt

GENO_PAL = {"WT": "#2A788E", "HET": "#7AD151"}


# ─────────────────────────────────────────────────────────────────────────────
# Core scCODA call (replaces cell-3 version)
# ─────────────────────────────────────────────────────────────────────────────
def _obs_to_anndata(obs: pd.DataFrame) -> ad.AnnData:
    X = np.zeros((obs.shape[0], 1), dtype=np.float32)
    return ad.AnnData(X=X, obs=obs.reset_index(drop=True))


def _run_sccoda(
    adata: ad.AnnData,
    cell_type_col: str,
    *,
    reference: str = "WT",
    covariates: Sequence[str] = ("sex",),
    reference_cell_type: str = "automatic",
    automatic_reference_absence_threshold: float = 0.1,
    est_fdr: float = 0.1,
    num_warmup: int = 1000,
    num_samples: int = 10000,
    rng_key: int = 1234,
) -> pd.DataFrame:
    covariates = list(covariates)
    model = pt.tl.Sccoda()
    mdata = model.load(
        adata,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier=cell_type_col,
        sample_identifier="sample_id",
        covariate_obs=["genotype", *covariates],
    )
    formula = " + ".join([f"C(genotype, Treatment('{reference}'))", *covariates])
    mdata = model.prepare(
        mdata,
        modality_key="coda",
        formula=formula,
        reference_cell_type=reference_cell_type,
        automatic_reference_absence_threshold=automatic_reference_absence_threshold,
    )
    model.run_nuts(mdata, modality_key="coda", num_warmup=num_warmup,
                   num_samples=num_samples, rng_key=rng_key)
    model.set_fdr(mdata, est_fdr=est_fdr, modality_key="coda")

    coda = mdata["coda"]
    keys = [k for k in coda.varm.keys()
            if k.startswith("effect_df_") and "genotype" in k]
    if len(keys) != 1:
        raise RuntimeError(f"Expected one genotype effect table, found {keys}")
    eff = coda.varm[keys[0]].copy()
    eff.index.name = "cell_type"
    eff = eff.reset_index()

    # FIX 1: credible_effects() stacks EVERY covariate (genotype, sex, batch...).
    # Merging it on cell type alone duplicated each row and let sex/batch
    # credibility leak into the genotype flag. set_fdr() has already written the
    # thresholded genotype effect into this table, so read it directly.
    eff["credible"] = eff["Final Parameter"] != 0

    comp = [g for g in pd.unique(adata.obs["genotype"]) if g != reference]
    eff["comparison"] = f"{comp[0]}_vs_{reference}" if comp else "?"
    # FIX 2: the model object has no .reference_cell_type attribute, so the old
    # code always recorded the string "automatic". The chosen anchor lives here.
    eff["reference_cell_type"] = coda.uns["scCODA_params"]["reference_cell_type"]
    eff["formula"] = formula
    return eff


# ─────────────────────────────────────────────────────────────────────────────
# snRNA-seq input
# ─────────────────────────────────────────────────────────────────────────────
def sn_obs(
    adata_or_path,
    cell_type_col: str = "subclass_name",
    sample_col: str = "mouse_id",
    covariates: Sequence[str] = ("sex", "batch"),
    extra_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Cell-level table for scCODA. Accepts the in-memory object or a path.

    Pass a path to read obs only (backed mode) — X is never touched, so this
    does not need the 497k-cell matrix in memory.
    """
    cols = [cell_type_col, sample_col, "genotype", *covariates, *extra_cols]
    if isinstance(adata_or_path, (str, bytes)) or hasattr(adata_or_path, "__fspath__"):
        a = sc.read_h5ad(adata_or_path, backed="r")
        try:
            obs = a.obs[cols].copy()
        finally:
            a.file.close()
    else:
        obs = adata_or_path.obs[cols].copy()
    obs = obs.astype(str).rename(columns={sample_col: "sample_id"})

    # Covariates must be constant within mouse, or scCODA's sample-level table
    # is silently built from the first cell's value.
    per_mouse = obs.groupby("sample_id")[["genotype", *covariates]].nunique()
    bad = per_mouse[(per_mouse > 1).any(axis=1)]
    if len(bad):
        raise ValueError(f"Covariates vary within mouse:\n{bad}")
    m = obs.drop_duplicates("sample_id")
    print(f"{len(m)} mice | " + " | ".join(
        f"{g}: {n}" for g, n in m["genotype"].value_counts().items()))
    return obs


def collapse_by_prevalence(
    obs: pd.DataFrame,
    cell_type_col: str,
    min_total: int = 100,
    min_present_frac: float = 0.75,
    verbose: bool = True,
) -> pd.DataFrame:
    """Fold subclasses into 'Other' by an explicit, reportable criterion.

    A subclass is kept if it has >= min_total nuclei overall AND is detected
    (>= 1 nucleus) in >= min_present_frac of mice. The second clause is the one
    that matters for the Dirichlet-multinomial: a subclass absent from a quarter
    of animals is mostly a dissection/capture variable, not a composition one.
    """
    tab = pd.crosstab(obs[cell_type_col], obs["sample_id"])
    total, present = tab.sum(1), (tab > 0).mean(1)
    rare = tab.index[(total < min_total) | (present < min_present_frac)]
    if verbose:
        print(f"kept {len(tab) - len(rare)}/{len(tab)} subclasses; "
              f"{len(rare)} folded into 'Other' "
              f"({total[rare].sum():,} nuclei, {total[rare].sum() / total.sum():.2%})")
    if len(rare):
        obs = obs.copy()
        obs.loc[obs[cell_type_col].isin(rare), cell_type_col] = "Other"
    return obs


def run_sccoda_snrna(
    obs: pd.DataFrame,
    cell_type_col: str = "subclass_name",
    *,
    covariates: Sequence[str] = ("sex", "batch"),
    within: Optional[str] = None,
    min_total: int = 100,
    min_present_frac: float = 0.75,
    reference: str = "WT",
    **sccoda_kwargs,
) -> pd.DataFrame:
    """Subclass composition HET vs WT on the snRNA-seq object.

    within=None   one model over all subclasses (proportion of all nuclei).
    within="col"  one model per level of obs[col] (e.g. "class_name"), so each
                  proportion is relative to its parent group. This removes
                  dissection-driven shifts in how much of each region a mouse
                  contributed, and is the closer analogue of the spatial
                  within-region runs. The column must be in obs (extra_cols).

    Returns one row per (scope, subclass) in the same format as the spatial
    results, with `region` holding the scope ("all" or the `within` level).
    """
    scopes = [("all", obs)] if within is None else [
        (str(k), g) for k, g in obs.groupby(within, observed=True)]
    out = []
    for scope, sub in scopes:
        if sub[cell_type_col].nunique() < 3:
            warnings.warn(f"{scope}: <3 subclasses, skipped.")
            continue
        print(f"\n── {scope} ──")
        sub = collapse_by_prevalence(sub, cell_type_col, min_total, min_present_frac)
        try:
            eff = _run_sccoda(_obs_to_anndata(sub.drop(columns=[within] if within else [])),
                              cell_type_col, reference=reference,
                              covariates=covariates, **sccoda_kwargs)
        except Exception as e:
            warnings.warn(f"{scope} failed: {e}")
            continue
        eff.insert(0, "region", scope)
        print(f"reference: {eff['reference_cell_type'].iat[0]} | "
              f"credible: {int(eff['credible'].sum())}")
        out.append(eff)
    if not out:
        raise RuntimeError("No scope produced a result.")
    return pd.concat(out, ignore_index=True)


def sn_proportions(obs: pd.DataFrame, cell_type: str, cell_type_col: str = "subclass_name",
                   within: Optional[str] = None, scope: str = "all") -> pd.DataFrame:
    """Per-mouse proportion table shaped for sfp.panel_sccoda_result.

    `scope` must match the `region` value in the scCODA result so the log2FC /
    credibility annotation is found.
    """
    d = obs if within is None else obs[obs[within].astype(str) == scope]
    tab = pd.crosstab(d["sample_id"], d[cell_type_col])
    meta = d.drop_duplicates("sample_id").set_index("sample_id")
    n = tab[cell_type] if cell_type in tab.columns else 0
    return pd.DataFrame({
        "sample_id": tab.index,
        "genotype": meta.loc[tab.index, "genotype"].values,
        "sex": meta.loc[tab.index, "sex"].values,
        "batch": meta.loc[tab.index, "batch"].values if "batch" in meta else None,
        "region": scope,
        "cell_type": cell_type,
        "count": np.asarray(n),
        "total": tab.sum(1).values,
    }).assign(proportion=lambda x: x["count"] / x["total"])


# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 panel — scCODA effects across subclasses
# ─────────────────────────────────────────────────────────────────────────────
def panel_sccoda_effects(
    res: pd.DataFrame,
    scope: str = "all",
    top_n: int = 25,
    region_map: Optional[dict] = None,
    region_colors: Optional[dict] = None,
    ax=None,
):
    """Lollipop of scCODA log2FC (HET/WT), credible subclasses filled.

    Shows every credible subclass plus the non-credible ones with the highest
    inclusion probability, up to top_n, so near-misses are visible. scCODA log2FC is relative to the
    reference subclass (noted in the x label), so read it as a shift in
    composition, not an absolute change in cell number.

    region_map    {subclass: region} — e.g. dict(zip(summary.subclass, summary.region))
    region_colors f2.REGION_COLORS, to colour tick labels as in the DE panels.
    """
    d = res[(res["region"] == scope) & (res["cell_type"] != "Other")].copy()
    l2 = next(c for c in d.columns if "log2" in c.lower())
    cred = d[d["credible"]]
    # Non-credible subclasses are ranked by inclusion probability, not |log2FC|:
    # once one subclass moves, closure shifts every other subclass's log2FC by
    # the same small amount, so |log2FC| does not separate them.
    rest = d[~d["credible"]].sort_values("Inclusion probability", ascending=False)
    d = pd.concat([cred, rest.head(max(top_n - len(cred), 0))]).sort_values(l2)

    if ax is None:
        _, ax = plt.subplots(figsize=(3.6, 0.17 * len(d) + 0.9))
    y = np.arange(len(d))
    col = np.where(~d["credible"], "#BDBDBD",
                   np.where(d[l2] > 0, GENO_PAL["HET"], GENO_PAL["WT"]))
    ax.hlines(y, 0, d[l2], color=col, lw=1.2)
    ax.scatter(d[l2], y, s=np.where(d["credible"], 30, 12), c=col,
               edgecolor=np.where(d["credible"], "#333333", "none"),
               linewidth=0.5, zorder=3)
    ax.axvline(0, color="#999999", lw=0.6)

    labels = d["cell_type"].str.replace(r"^\d+\s+", "", regex=True)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.5)
    if region_map and region_colors:
        for t, ct in zip(ax.get_yticklabels(), d["cell_type"]):
            t.set_color(region_colors.get(region_map.get(ct, "Other"), "#333333"))
    for t, c in zip(ax.get_yticklabels(), d["credible"]):
        t.set_fontweight("bold" if c else "normal")

    ref = str(res.loc[res["region"] == scope, "reference_cell_type"].iat[0])
    ax.set_xlabel("scCODA log$_2$FC (HET/WT)\nref: "
                  + ref.split(" ", 1)[-1], fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.spines[["top", "right"]].set_visible(False)
    return ax
