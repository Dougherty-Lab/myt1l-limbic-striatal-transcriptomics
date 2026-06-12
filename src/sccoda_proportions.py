"""
sccoda_proportions.py
======================
Differential cell-type composition (scCODA / pertpy) for Xenium h5ads that carry
one boolean obs column per annotated region (e.g. ``HIP`` or split hemispheres
``HIP.l`` / ``HIP.r``), comparing HET vs WT.

Two analyses are provided:

  run_sccoda_in_region()   For one region, test whether CELL-TYPE proportions
                           differ between genotypes (composition *within* a region).

  run_sccoda_across_regions()
                           Treat REGION membership as the categories and test
                           whether a cell type's (or all cells') distribution
                           *across* regions differs between genotypes
                           -> the "altered regional localization" question.

Design notes
------------
* scCODA is compositional and relative-to-a-reference. With ``automatic``
  reference selection it picks a near-constant, abundant category. Effects are
  read as enrichment/depletion *relative to that reference*, not absolute.
* Few samples per group is the norm for Xenium. scCODA is Bayesian so it runs
  fine, but credible intervals are wide. The scCODA authors recommend an
  ``est_fdr`` of 0.05 and raising up to 0.2 only if nothing is credible.
* Loading reads only ``.obs`` (backed mode) + the region mask, so full Xenium
  matrices are never concatenated into memory.

Requires: pertpy, anndata, scanpy, numpy, pandas.
"""

from __future__ import annotations

import re
import warnings
from typing import Iterable, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

try:
    import pertpy as pt
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "pertpy is required: pip install pertpy  (scCODA lives in pt.tl.Sccoda)"
    ) from e


# --------------------------------------------------------------------------- #
# Sample specification
# --------------------------------------------------------------------------- #
# A "sample" is one Xenium section. Supply samples as a list of dicts:
#   [{"sample_id": "expx1.r2", "genotype": "WT",  "path": "/data/.../r2.h5ad"},
#    {"sample_id": "expx1.r3", "genotype": "HET", "path": "/data/.../r3.h5ad"}, ...]
# (Matches the [path, condition, adata] pattern in CA_Blitz; here genotype is
#  attached per file rather than read from an obs column.)


def _region_masks(obs_cols: Iterable[str], region: str) -> list[str]:
    """Return the obs columns that define `region`.

    Handles a single boolean column (``HIP``) or hemisphere-split columns
    (``HIP.l`` / ``HIP.r``). A cell is "in region" if ANY matching column is True.
    """
    cols = list(obs_cols)
    if region in cols:
        return [region]
    pat = re.compile(rf"^{re.escape(region)}\.(l|r|left|right)$", re.IGNORECASE)
    hemi = [c for c in cols if pat.match(c)]
    if hemi:
        return hemi
    raise KeyError(
        f"No obs column matches region '{region}' "
        f"(looked for '{region}' or '{region}.l'/'{region}.r')."
    )


def _load_obs_in_region(
    samples: Sequence[dict],
    region: str,
    cell_type_col: str,
) -> pd.DataFrame:
    """Concatenate the region-masked obs (cell_type, sample_id, genotype) only."""
    frames = []
    for s in samples:
        a = sc.read_h5ad(s["path"], backed="r")
        try:
            cols = a.obs.columns
            masks = _region_masks(cols, region)
            in_region = np.zeros(a.n_obs, dtype=bool)
            for m in masks:
                vals = a.obs[m].to_numpy()
                # tolerate bool, 0/1, or string "True"/"False"
                if vals.dtype == bool:
                    in_region |= vals
                else:
                    in_region |= pd.Series(vals).astype(str).str.lower().isin(
                        ["true", "1", "1.0"]
                    ).to_numpy()
            if in_region.sum() == 0:
                warnings.warn(f"{s['sample_id']}: 0 cells in {region}; skipping.")
                continue
            sub = a.obs.loc[in_region, [cell_type_col]].copy()
        finally:
            if a.isbacked:
                a.file.close()
        sub["sample_id"] = s["sample_id"]
        sub["genotype"] = s["genotype"]
        frames.append(sub)
    if not frames:
        raise ValueError(f"No cells found in region '{region}' across any sample.")
    obs = pd.concat(frames, ignore_index=True)
    obs[cell_type_col] = obs[cell_type_col].astype(str)
    return obs


def _collapse_rare(
    obs: pd.DataFrame, cell_type_col: str, min_total: int
) -> pd.DataFrame:
    """Fold cell types with < min_total cells (summed over all samples) into 'Other'.

    Very rare categories destabilise the Dirichlet-multinomial fit. Set
    min_total=0 to disable.
    """
    if min_total <= 0:
        return obs
    counts = obs[cell_type_col].value_counts()
    rare = counts[counts < min_total].index
    if len(rare):
        obs = obs.copy()
        obs.loc[obs[cell_type_col].isin(rare), cell_type_col] = "Other"
        warnings.warn(
            f"Collapsed {len(rare)} cell types with <{min_total} cells into 'Other'."
        )
    return obs


def _obs_to_anndata(obs: pd.DataFrame) -> ad.AnnData:
    """Wrap a cell-level obs table in a minimal AnnData (dummy X) for scCODA.load."""
    X = np.zeros((obs.shape[0], 1), dtype=np.float32)
    return ad.AnnData(X=X, obs=obs.reset_index(drop=True))


def _run_sccoda(
    adata: ad.AnnData,
    cell_type_col: str,
    *,
    reference: str = "WT",
    reference_cell_type: str = "automatic",
    automatic_reference_absence_threshold: float = 0.1,
    est_fdr: float = 0.1,
    num_warmup: int = 1000,
    num_samples: int = 10000,
    rng_key: int = 1234,
) -> pd.DataFrame:
    """Core scCODA call. Returns a tidy per-cell-type effect table."""
    model = pt.tl.Sccoda()
    mdata = model.load(
        adata,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier=cell_type_col,
        sample_identifier="sample_id",
        covariate_obs=["genotype"],
    )
    formula = f"C(genotype, Treatment('{reference}'))"
    mdata = model.prepare(
        mdata,
        modality_key="coda",
        formula=formula,
        reference_cell_type=reference_cell_type,
        automatic_reference_absence_threshold=automatic_reference_absence_threshold,
    )
    model.run_nuts(
        mdata,
        modality_key="coda",
        num_warmup=num_warmup,
        num_samples=num_samples,
        rng_key=rng_key,
    )
    model.set_fdr(mdata, est_fdr=est_fdr, modality_key="coda")

    coda = mdata["coda"]
    # Find the effect_df for the non-reference (comparison) group, e.g. [T.HET]
    eff_keys = [k for k in coda.varm.keys() if k.startswith("effect_df_")]
    if not eff_keys:
        raise RuntimeError("No effect_df found in coda.varm after inference.")
    # Prefer the key matching the comparison level
    comp_levels = [g for g in adata.obs["genotype"].unique() if g != reference]
    key = next(
        (k for k in eff_keys if any(f"[T.{g}]" in k for g in comp_levels)),
        eff_keys[0],
    )
    eff = coda.varm[key].copy()
    eff.index.name = "cell_type"
    eff = eff.reset_index()

    # credible_effects -> boolean Series indexed by (Covariate, Cell Type)
    cred = model.credible_effects(mdata, modality_key="coda")
    cred = cred.reset_index()
    cred.columns = list(cred.columns[:-1]) + ["credible"]
    ct_col = cred.columns[-2]  # the cell-type level of the MultiIndex
    eff = eff.merge(
        cred[[ct_col, "credible"]].rename(columns={ct_col: "cell_type"}),
        on="cell_type",
        how="left",
    )
    eff["comparison"] = f"{comp_levels[0] if comp_levels else '?'}_vs_{reference}"
    eff["reference_cell_type"] = model.reference_cell_type if hasattr(
        model, "reference_cell_type"
    ) else reference_cell_type
    return eff


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def run_sccoda_in_region(
    samples: Sequence[dict],
    region: str,
    cell_type_col: str = "CCN20230722_SUBC.assignment",
    *,
    reference: str = "WT",
    min_total_cells: int = 25,
    **sccoda_kwargs,
) -> pd.DataFrame:
    """Within `region`, test cell-type composition HET vs WT.

    Parameters
    ----------
    samples           list of {"sample_id", "genotype", "path"} dicts.
    region            base region name; matches 'HIP' or 'HIP.l'/'HIP.r'.
    cell_type_col     obs column with the annotation to test (subclass/class/...).
    reference         genotype treated as baseline (default 'WT').
    min_total_cells   collapse cell types rarer than this into 'Other' (0 = off).
    sccoda_kwargs     forwarded to the model (est_fdr, num_samples, rng_key, ...).

    Returns a tidy DataFrame: one row per cell type, with log2-fold change,
    Final Parameter, inclusion probability, and a `credible` flag.
    """
    obs = _load_obs_in_region(samples, region, cell_type_col)
    obs = _collapse_rare(obs, cell_type_col, min_total_cells)
    out = _run_sccoda(
        _obs_to_anndata(obs), cell_type_col, reference=reference, **sccoda_kwargs
    )
    out.insert(0, "region", region)
    return out


def run_sccoda_across_regions(
    samples: Sequence[dict],
    regions: Sequence[str],
    cell_type_col: str = "CCN20230722_SUBC.assignment",
    *,
    cell_type: str | None = None,
    reference: str = "WT",
    **sccoda_kwargs,
) -> pd.DataFrame:
    """Test how cells distribute ACROSS regions, HET vs WT (localization).

    If `cell_type` is given, only cells of that annotation are used (e.g. does a
    given subclass redistribute across regions in HET?). If None, all cells are
    used. Region membership becomes the scCODA "cell type" axis.
    """
    frames = []
    for s in samples:
        a = sc.read_h5ad(s["path"], backed="r")
        try:
            assign = pd.Series(["__none__"] * a.n_obs, index=range(a.n_obs))
            keep = np.ones(a.n_obs, dtype=bool)
            if cell_type is not None:
                keep = a.obs[cell_type_col].astype(str).to_numpy() == cell_type
            for region in regions:
                masks = _region_masks(a.obs.columns, region)
                in_region = np.zeros(a.n_obs, dtype=bool)
                for m in masks:
                    vals = a.obs[m].to_numpy()
                    in_region |= (
                        vals if vals.dtype == bool
                        else pd.Series(vals).astype(str).str.lower()
                        .isin(["true", "1", "1.0"]).to_numpy()
                    )
                assign.iloc[np.where(in_region)[0]] = region
            df = pd.DataFrame({"region": assign.to_numpy()})
            df = df[keep & (df["region"] != "__none__")].copy()
        finally:
            if a.isbacked:
                a.file.close()
        df["sample_id"] = s["sample_id"]
        df["genotype"] = s["genotype"]
        frames.append(df)
    obs = pd.concat(frames, ignore_index=True)
    out = _run_sccoda(_obs_to_anndata(obs), "region", reference=reference, **sccoda_kwargs)
    out = out.rename(columns={"cell_type": "region"})
    out.insert(0, "cell_type_filter", cell_type if cell_type else "all_cells")
    return out


def run_all_regions(
    samples: Sequence[dict],
    regions: Sequence[str],
    cell_type_col: str = "CCN20230722_SUBC.assignment",
    **kwargs,
) -> pd.DataFrame:
    """Convenience driver: run_sccoda_in_region over many regions, stacked."""
    results = []
    for region in regions:
        try:
            results.append(
                run_sccoda_in_region(samples, region, cell_type_col, **kwargs)
            )
        except Exception as e:  # keep going if one region is too sparse
            warnings.warn(f"{region} failed: {e}")
    if not results:
        raise RuntimeError("All regions failed.")
    return pd.concat(results, ignore_index=True)


# --------------------------------------------------------------------------- #
# Example usage
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    samples = [
        {"sample_id": "s1", "genotype": "WT",  "path": "/data/xenium/s1.h5ad"},
        {"sample_id": "s2", "genotype": "WT",  "path": "/data/xenium/s2.h5ad"},
        {"sample_id": "s3", "genotype": "HET", "path": "/data/xenium/s3.h5ad"},
        {"sample_id": "s4", "genotype": "HET", "path": "/data/xenium/s4.h5ad"},
    ]

    # 1) Cell-type composition within each region
    res = run_all_regions(
        samples,
        regions=["HIP", "SSp", "RSP"],
        cell_type_col="CCN20230722_SUBC.assignment",
        reference="WT",
        est_fdr=0.1,          # raise to 0.2 only if nothing is credible
        num_samples=10000,
        rng_key=1234,
    )
    print(res[res["credible"]].sort_values("region"))

    # 2) Regional localization of one subclass (does it redistribute in HET?)
    loc = run_sccoda_across_regions(
        samples,
        regions=["HIP", "SSp", "RSP"],
        cell_type="CS20230722_SUBC_319",
        reference="WT",
        est_fdr=0.1,
    )
    print(loc)
