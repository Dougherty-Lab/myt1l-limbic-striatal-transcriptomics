"""
export_for_limma.py — write pseudobulk caches to disk for behavior_simple_limma.R

Spatial: `cache` from spde.run_all_regions(...)  -> {region: (counts_gxs, n_expr_gxs, meta)}
snRNA:   (counts_gxs, n_expr_gxs, meta) from pbde.aggregate_pseudobulk(...)

Usage
-----
    import export_for_limma as efl
    de_all, qc_all, cache = spde.run_all_regions(samples, regions=[...], mouse_key="mouse_id", ...)
    efl.export_cache(cache, "../res/behavior_limma/inputs/spatial")

    # snRNA: no need to reload the AnnData — notebook 01 already saved the pseudobulk
    c = pd.read_parquet("../res/pseudobulk_counts.parquet")
    b = pd.read_parquet("../res/pseudobulk_ncells_expressing.parquet")
    m = pd.read_csv("../res/pseudobulk_metadata.csv", index_col=0)
    efl.export_cache({"snRNA_all": (c, b, m)}, "../res/behavior_limma/inputs/snrna")

Then:  Rscript behavior_simple_limma.R in_dir=../res/behavior_limma/inputs/snrna ...
       (notebook 06 runs this for snRNA-seq and Xenium)

IMPORTANT: aggregate to the MOUSE (mouse_key = the mouse ID column), not the section.
The R script refuses inputs with >1 pseudosample per mouse x subclass.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


def _tag(region: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(region)).strip("_")


def export_cache(cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
                 out_dir: str) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest, cell_rows = [], []

    for region, (counts, n_expr, meta) in cache.items():
        tag = _tag(region)
        meta = meta.reindex(counts.columns).copy()
        if meta["sample"].isna().any():
            raise ValueError(f"{region}: meta does not align with count columns")

        dup = meta.duplicated(["sample", "cell_type"])
        if dup.any():
            raise ValueError(
                f"{region}: {int(dup.sum())} duplicate mouse x subclass pseudosamples. "
                "Re-aggregate with mouse_key set to the mouse ID so sections are summed.")

        f_counts, f_nexpr, f_meta = (f"{tag}_counts.csv.gz", f"{tag}_nexpr.csv.gz",
                                     f"{tag}_meta.csv")
        counts.to_csv(out / f_counts, index_label="gene")
        if n_expr is not None:
            n_expr.reindex(index=counts.index, columns=counts.columns).to_csv(
                out / f_nexpr, index_label="gene")
        else:
            f_nexpr = ""
        meta.assign(region=region).to_csv(out / f_meta, index_label="pseudosample")

        cell_rows.append(meta[["sample", "cell_type", "n_cells"]].assign(region=region))
        manifest.append(dict(region=region, tag=tag, counts=f_counts,
                             nexpr=f_nexpr, meta=f_meta))
        print(f"  {region}: {counts.shape[0]} genes x {counts.shape[1]} pseudosamples, "
              f"{meta['sample'].nunique()} mice")

    # Cell counts per mouse x subclass x region — the input for proportion models.
    # Subclasses absent from a mouse are filled with 0 in R.
    pd.concat(cell_rows).to_csv(out / "cell_counts.csv", index=False)
    man = pd.DataFrame(manifest)
    man.to_csv(out / "manifest.csv", index=False)
    print(f"Wrote {len(man)} region(s) to {out}/")
    return man
