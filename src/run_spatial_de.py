"""
run_spatial_de.py — one entry point for the Xenium pseudobulk DE analysis.

Replaces the ad-hoc notebook flow. Everything configurable sits in CONFIG at the
top; `run_cohort()` does aggregation, DE, and QC for one cohort and returns a
single object. Logging is one line per region plus a summary table, instead of
the per-cell-type stream that buries the result.

Pilot and production are run separately because their panels overlap on only
~198 of ~480 genes; intersecting would discard most of each panel. Each cohort
therefore tests its own full panel, and the shared genes support a between-
cohort replication check.

Typical use:

    import run_spatial_de as rsd
    res = rsd.run_cohort(prod, label="Production")
    rsd.save_results(res, "results/production")
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import pseudobulk_de as pbde
import spatial_pseudobulk_de as spde

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — the only place to change parameters
# ─────────────────────────────────────────────────────────────────────────────

CONFIG = dict(
    cell_type_col="subclass_name",
    mouse_key="sample_id",
    layer="raw",                 # None = adata.X; set to "counts" if raw is there
    covariates=("sex",),        # batch is constant within a cohort
    fdr=0.10,
    lfc=0.0,                    # no logFC threshold; genes are tested against zero
    min_cells=50,
    min_samples_per_genotype=4,
    min_detect_frac=0.05,
    min_genes_tested=100,
    robust=True,
)

REGIONS = ["ISO", "HPF", "CTXsp", "OLF", "CP", "PAL", "sAMY", "TH", "HY"]

# Regions reported as primary/secondary vs not assessable. Set from section
# counts and damage exclusions — i.e. from what was known before seeing results,
# not from which regions replicated.
REGION_TIER = {
    "ISO": "primary", "HPF": "primary", "TH": "primary",
    "CP": "secondary", "CTXsp": "secondary",
    "OLF": "secondary", "PAL": "secondary",
    "HY": "not assessable", "sAMY": "not assessable",
}

# Sections with tissue damage in a given region. Per region, not global: a
# section torn through hypothalamus is still fine for isocortex.
DAMAGE = {
    "ISO": ["29110-15", "29044-3"],
    "HY": ["29110-13", "29110-11", "29110-12", "Myt1l_001_1_1",
           "Myt1l_001_10_44", "Myt1l_001_5_22", "Myt1l_001_3_19", "29110-15"],
    "sAMY": ["29110-13", "29110-11", "29110-12", "29110-18", "29110-17",
             "Myt1l_001_1_1", "Myt1l_001_10_44", "Myt1l_001_3_19",
             "Myt1l_001_12_47"],
}

# Non-neuronal subclasses are analysed but reported separately: Xenium probe
# chemistry performs inconsistently in lipid-rich tissue, and the inconsistency
# varies across and within slides, so NN detection is a variance problem rather
# than a fixed offset. Kept in the results, split out at the figure stage.
NN_PATTERN = r"\bNN$"


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

class Result(dict):
    """de, qc, cache, panel, config — with attribute access for convenience."""
    __getattr__ = dict.__getitem__


def run_cohort(samples: Sequence[dict], label: str = "cohort",
               regions: Sequence[str] = tuple(REGIONS),
               rename_map: Optional[Dict[str, str]] = None,
               damage: Optional[Dict[str, Sequence[str]]] = None,
               config: Optional[dict] = None,
               verbose: bool = True) -> Result:
    """Aggregate and run DE across regions for one cohort. Quiet by default."""
    cfg = {**CONFIG, **(config or {})}
    damage = DAMAGE if damage is None else damage

    if verbose:
        print(f"{'='*66}\n{label}: {len(samples)} sections, "
              f"{len({s[cfg['mouse_key']] for s in samples})} mice\n{'='*66}")

    panel = spde.common_panel(samples, rename_map=rename_map, verbose=False)
    if verbose:
        print(f"panel: {len(panel)} genes\n")

    de_frames, qc_frames, cache = [], [], {}
    for reg in regions:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c, b, m = spde.aggregate_spatial(
                    samples, region=reg, genes=panel, rename_map=rename_map,
                    exclude=damage, exclude_key=cfg["mouse_key"],
                    cell_type_col=cfg["cell_type_col"],
                    mouse_key=cfg["mouse_key"], layer=cfg["layer"],
                    verbose=False)
        except ValueError as e:
            if verbose:
                print(f"  {reg:<6} skipped — {e}")
            continue

        cache[reg] = (c, b, m)
        de, qc = pbde.run_de_all(
            c, m, n_expr_gxs=b, verbose=False,
            covariates=cfg["covariates"], min_cells=cfg["min_cells"],
            min_samples_per_genotype=cfg["min_samples_per_genotype"],
            min_detect_frac=cfg["min_detect_frac"],
            min_genes_tested=cfg["min_genes_tested"],
            robust=cfg["robust"], lfc=cfg["lfc"])

        if not de.empty:
            de["region"] = reg
            de_frames.append(de)
        qc["region"] = reg
        qc_frames.append(qc)

        if verbose:
            n_ok = int((qc["status"] == "ok").sum()) if "status" in qc else len(qc)
            n_sig = int((de["FDR"] < cfg["fdr"]).sum()) if not de.empty else 0
            n_mice = m["sample"].nunique()
            print(f"  {reg:<6} {n_mice:>2} mice | {n_ok:>2}/{len(qc):>2} "
                  f"subclasses tested | {n_sig:>4} DEGs")

    res = Result(
        de=pd.concat(de_frames, ignore_index=True) if de_frames else pd.DataFrame(),
        qc=pd.concat(qc_frames, ignore_index=True) if qc_frames else pd.DataFrame(),
        cache=cache, panel=panel, config=cfg, label=label)

    if verbose and not res["de"].empty:
        print()
        print(top_hits(res, n=8).to_string(index=False))
        test = res["qc"].get("test")
        if test is not None and len(set(test.dropna())) == 1:
            print(f"\ntest: {test.dropna().iloc[0]}")
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Compact summaries — replacements for the per-cell-type output stream
# ─────────────────────────────────────────────────────────────────────────────

def top_hits(res: Result, n: int = 15, exclude_nn: bool = True) -> pd.DataFrame:
    """Highest-burden subclasses across all regions."""
    de, cfg = res["de"], res["config"]
    if de.empty:
        return pd.DataFrame()
    sig = de[de["FDR"] < cfg["fdr"]]
    if exclude_nn:
        sig = sig[~sig["cell_type"].astype(str).str.contains(NN_PATTERN, regex=True)]
    out = (sig.groupby(["region", "cell_type"]).size()
           .reset_index(name="n_deg").sort_values("n_deg", ascending=False))
    out["tier"] = out["region"].map(REGION_TIER).fillna("secondary")
    return out.head(n)


def skip_summary(res: Result) -> pd.DataFrame:
    """Why subclasses were skipped, counted per region rather than listed.

    The per-cell-type log prints a line for every skip, which in a nine-region
    run is thousands of lines and hides the few that matter. This collapses it:
    the reasons are what you need, not the roll call.
    """
    qc = res["qc"]
    if qc.empty or "status" not in qc.columns:
        return pd.DataFrame()
    tab = (qc.groupby(["region", "status"]).size().unstack(fill_value=0))
    tab["total"] = tab.sum(axis=1)
    if "ok" in tab.columns:
        tab["frac_tested"] = (tab["ok"] / tab["total"]).round(2)
    tab["tier"] = [REGION_TIER.get(r, "secondary") for r in tab.index]
    order = {"primary": 0, "secondary": 1, "not assessable": 2}
    return tab.sort_values("tier", key=lambda s: s.map(order))


def region_report(res: Result, region: str, top: int = 10) -> None:
    """Everything about one region, on one screen."""
    de, qc, cfg = res["de"], res["qc"], res["config"]
    q = qc[qc["region"] == region]
    d = de[de["region"] == region] if not de.empty else de
    print(f"{region}  ({REGION_TIER.get(region, 'secondary')})")
    print(f"  subclasses: {int((q['status'] == 'ok').sum())} tested, "
          f"{int((q['status'] != 'ok').sum())} skipped")
    if "n_wt" in q.columns:
        ok = q[q["status"] == "ok"]
        if len(ok):
            print(f"  mice: WT {ok['n_wt'].median():.0f}, "
                  f"HET {ok['n_het'].median():.0f} (median)")
    if d.empty:
        print("  no DEGs")
        return
    sig = d[d["FDR"] < cfg["fdr"]]
    print(f"  DEGs: {len(sig)} at FDR<{cfg['fdr']}, lfc>{cfg['lfc']}")
    by = sig.groupby("cell_type").size().sort_values(ascending=False).head(top)
    for ct, n in by.items():
        sub = sig[sig["cell_type"] == ct]
        up = int((sub["logFC"] > 0).sum())
        print(f"    {str(ct)[:38]:<38} {n:>3}  ({up} up / {n - up} down)")


def split_nn(res: Result) -> tuple:
    """(neuronal_de, nn_de) — NN kept for supplement, not deleted."""
    de = res["de"]
    if de.empty:
        return de, de
    is_nn = de["cell_type"].astype(str).str.contains(NN_PATTERN, regex=True)
    return de[~is_nn].copy(), de[is_nn].copy()


def save_results(res: Result, outdir: str) -> None:
    """Write de/qc tables and the panel gene list."""
    os.makedirs(outdir, exist_ok=True)
    res["de"].to_csv(f"{outdir}/de_all.csv", index=False)
    res["qc"].to_csv(f"{outdir}/qc_all.csv", index=False)
    pd.Series(res["panel"], name="gene").to_csv(f"{outdir}/panel_genes.csv",
                                                index=False)
    pd.Series(res["config"]).to_csv(f"{outdir}/config.csv")
    print(f"wrote {outdir}/de_all.csv, qc_all.csv, panel_genes.csv, config.csv")
