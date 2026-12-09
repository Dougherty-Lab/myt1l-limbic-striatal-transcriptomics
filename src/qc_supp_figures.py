"""
qc_supp_figures.py — per-sample QC supplementary figures, one for snRNA-seq
and one for Xenium, written for 04-spatial-pseudobulk-de.

Each figure has one row per sample and one column per metric:
    cells per sample | UMIs (transcripts) per cell | genes per cell | mitochondrial

snRNA-seq values are read from the QC columns already in `.obs`
(total_counts, n_genes_by_counts, pct_counts_mt), so the matrix is not loaded.

Xenium values are computed from each section's count matrix on real panel genes
only: control codewords are removed with spde.panel_genes, the same rule the DE
uses. Xenium counts are transcripts, not UMIs, and are labelled that way. A
targeted panel normally carries no mt- genes; when none are found the fourth
column shows the share of counts on negative-control features instead, and when
those are not in the matrix either it is left out.

Conventions follow spatial_de_figure: GENO_PAL colours, SVG + PNG via sdf.save.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import (FuncFormatter, LogLocator, MaxNLocator,
                               NullFormatter)
from scipy.sparse import csr_matrix, issparse

import spatial_pseudobulk_de as spde

GENO_PAL = {"WT": "#2A788E", "HET": "#7AD151"}          # same as sdf.GENO_PAL
QS = (5, 25, 50, 75, 95)

SN_COHORTS = {"pilot1": "Cohort 1", "pilot2": "Cohort 2", "pilot3": "Cohort 3",
              "production": "Cohort 4"}
SP_COHORTS = {"1": "Cohort 1", "2": "Cohort 2"}


def _quantiles(v: np.ndarray, prefix: str) -> dict:
    return {f"{prefix}_q{q:02d}": float(x)
            for q, x in zip(QS, np.percentile(v, QS))}


# ─────────────────────────────────────────────────────────────────────────────
# Tables: one row per sample
# ─────────────────────────────────────────────────────────────────────────────

def snrna_qc_table(src, sample_col: str = "sample_id",
                   umi_col: str = "total_counts",
                   gene_col: str = "n_genes_by_counts",
                   mt_col: str = "pct_counts_mt",
                   keys: Sequence[str] = ("genotype", "sex", "batch")
                   ) -> pd.DataFrame:
    """Per-sample QC from the snRNA-seq object's .obs.

    src is the path to the h5ad (opened backed, only .obs is used), an AnnData
    already in memory, or an obs DataFrame.
    """
    need = [sample_col, umi_col, gene_col, mt_col, *keys]
    if isinstance(src, pd.DataFrame):
        obs = src
    elif isinstance(src, ad.AnnData):
        obs = src.obs
    else:
        a = ad.read_h5ad(src, backed="r")
        try:
            obs = a.obs[[c for c in need if c in a.obs.columns]].copy()
        finally:
            a.file.close()
    missing = [c for c in need if c not in obs.columns]
    if missing:
        raise KeyError(f"obs has no {missing}; available: {list(obs.columns)}")

    g = obs.groupby(obs[sample_col].astype(str), observed=True)
    mixed = [k for k in keys if (g[k].nunique() > 1).any()]
    if mixed:
        raise ValueError(f"{mixed} vary within a '{sample_col}' — that column "
                         f"does not identify one sample.")
    tab = g[list(keys)].first().astype(str)
    tab["n_cells"] = g.size()
    for col, prefix in ((umi_col, "umi"), (gene_col, "genes")):
        q = g[col].quantile([x / 100 for x in QS]).unstack()
        q.columns = [f"{prefix}_q{x:02d}" for x in QS]
        tab = tab.join(q)
    tab["pct_mt_median"] = g[mt_col].median()
    tab["pct_control"] = np.nan
    return tab.rename_axis("sample_id").reset_index()


def spatial_qc_table(samples: Sequence[dict],
                     rename_map: Optional[Dict[str, str]] = None,
                     layer: Optional[str] = None,
                     keys: Sequence[str] = ("genotype", "sex", "batch"),
                     mt_prefix: str = "mt-", verbose: bool = True
                     ) -> pd.DataFrame:
    """Per-sample QC computed from each Xenium section's counts.

    Every cell in the file is counted (whole section, no region mask). Sections
    sharing a sample_id are pooled, as in the DE.

    layer: None = adata.X, a layer name, or "raw" for adata.raw (where these
    sections keep their counts; X is log-normalised).
    """
    per, meta, mt_seen = {}, {}, set()
    for s in samples:
        a = ad.read_h5ad(s["path"])
        if layer == "raw":
            if a.raw is None:
                raise ValueError(f"{s['sample_id']}: no .raw in this file")
            M, var = a.raw.X, a.raw.var
        else:
            M, var = (a.layers[layer] if layer else a.X), a.var
        M = M.tocsr() if issparse(M) else csr_matrix(M)
        if M.nnz and not np.allclose(M.data[:2000], np.round(M.data[:2000])):
            raise ValueError(
                f"{s['sample_id']}: {'layer ' + repr(layer) if layer else 'X'} "
                f"is not raw counts. Layers: "
                f"{[k for k in a.layers if k is not None]}; .raw present: "
                f"{a.raw is not None}. Pass layer=<name>, or layer='raw'.")
        names = spde.canonical_names(var, rename_map)
        is_gene, _ = spde.panel_genes(names)
        is_mt = is_gene & np.array([str(n).lower().startswith(mt_prefix)
                                    for n in names])
        mt_seen |= set(np.asarray(names)[is_mt])

        G = M[:, np.flatnonzero(is_gene)]
        tot = np.asarray(G.sum(axis=1)).ravel()
        d = per.setdefault(str(s["sample_id"]),
                           dict(tot=[], genes=[], mt=[], ctrl=0.0, all=0.0, n=0))
        d["tot"].append(tot)
        d["genes"].append(np.asarray((G > 0).sum(axis=1)).ravel())
        if is_mt.any():
            mt = np.asarray(M[:, np.flatnonzero(is_mt)].sum(axis=1)).ravel()
            d["mt"].append(100 * mt[tot > 0] / tot[tot > 0])
        if (~is_gene).any():
            d["ctrl"] += float(M[:, np.flatnonzero(~is_gene)].sum())
            d["has_ctrl"] = True
        d["all"] += float(M.sum())
        d["n"] += 1
        meta[str(s["sample_id"])] = {k: str(s.get(k, "")) for k in keys}
        del a, M, G

    rows = []
    for sid, d in per.items():
        tot, genes = np.concatenate(d["tot"]), np.concatenate(d["genes"])
        rows.append({"sample_id": sid, **meta[sid], "n_cells": len(tot),
                     **_quantiles(tot, "umi"), **_quantiles(genes, "genes"),
                     "pct_mt_median": (float(np.median(np.concatenate(d["mt"])))
                                       if d["mt"] else np.nan),
                     "pct_control": (100 * d["ctrl"] / d["all"]
                                     if d.get("has_ctrl") and d["all"] else np.nan),
                     "n_sections": d["n"]})
    tab = pd.DataFrame(rows)
    if verbose:
        print(f"mitochondrial genes on the panel: {sorted(mt_seen) or 'none'}")
        if tab["pct_control"].isna().all():
            print("no negative-control features in the matrices")
    return tab


# ─────────────────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_count(x, _):
    return f"{x / 1e3:g}k" if x >= 1e3 else f"{x:g}"


def plot_qc(tab: pd.DataFrame, unit: str = "nucleus", units: str = "Nuclei",
            count_label: str = "UMIs",
            batch_labels: Optional[Dict[str, str]] = None,
            title: Optional[str] = None, row_height: float = 0.17,
            width: float = 7.2, log_counts: bool = True):
    """One row per sample, one column per QC metric. Returns (fig, axes, tab).

    Rows are grouped by cohort (shaded bands), then genotype. Bars are single
    values per sample; boxes are the interquartile range with the median, on a
    5th-95th percentile line. The dashed line is the median across samples.
    """
    batch_labels = batch_labels or {}
    t = tab.copy()
    t["genotype"] = t["genotype"].str.upper()
    t["_g"] = (t["genotype"] != "WT").astype(int)
    t = t.sort_values(["batch", "_g", "sample_id"]).reset_index(drop=True)
    n = len(t)
    y = np.arange(n)
    cols = t["genotype"].map(GENO_PAL).fillna("#999999").tolist()

    panels = [("bar", "n_cells", f"{units} per sample"),
              ("box", "umi", f"{count_label} per {unit}"),
              ("box", "genes", f"Genes per {unit}")]
    if t["pct_mt_median"].notna().any():
        panels.append(("bar", "pct_mt_median", "Median % mitochondrial"))
    elif t["pct_control"].notna().any():
        panels.append(("bar", "pct_control", "% negative-control counts"))

    fig, axes = plt.subplots(1, len(panels), sharey=True,
                             figsize=(width, row_height * n + 1.15))
    for ax, (kind, key, label) in zip(axes, panels):
        if kind == "bar":
            v = t[key].values
            ax.barh(y, v, color=cols, height=0.72, lw=0, zorder=2)
            ax.set_xlim(0, np.nanmax(v) * 1.08 or 1)
            if key == "n_cells":
                ax.xaxis.set_major_formatter(FuncFormatter(_fmt_count))
        else:
            v = t[f"{key}_q50"].values
            ax.hlines(y, t[f"{key}_q05"], t[f"{key}_q95"], color=cols, lw=0.8,
                      zorder=2)
            ax.barh(y, t[f"{key}_q75"] - t[f"{key}_q25"], left=t[f"{key}_q25"],
                    color=cols, height=0.66, lw=0, zorder=3)
            ax.vlines(v, y - 0.33, y + 0.33, color="white", lw=1.0, zorder=4)
            if log_counts and key == "umi":
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                ax.xaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(_fmt_count))
        if ax.get_xscale() == "linear":
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            if key not in ("n_cells", "umi", "genes"):
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        med = float(np.nanmedian(v))
        ax.axvline(med, color="#555555", ls="--", lw=0.7, zorder=5)
        ax.set_title(f"median {med:,.0f}" if med >= 100 else f"median {med:.2g}",
                     fontsize=6, color="#555555", pad=3)
        ax.set_xlabel(label, fontsize=7.5)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)

    # cohort bands + names
    start = 0
    for i, (b, sub) in enumerate(t.groupby("batch", sort=False)):
        lo, hi = start - 0.5, start + len(sub) - 0.5
        for ax in axes:
            if i % 2 == 0:
                ax.axhspan(lo, hi, color="#f2f2f2", lw=0, zorder=0)
        axes[-1].text(1.03, (lo + hi) / 2, batch_labels.get(str(b), str(b)),
                      transform=axes[-1].get_yaxis_transform(), rotation=270,
                      ha="left", va="center", fontsize=6.5, color="#444444")
        start += len(sub)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(t["sample_id"], fontsize=5.8)
    axes[0].set_ylim(n - 0.5, -0.5)
    # Title and genotype key sit a fixed distance above the panels, whatever
    # the number of rows.
    fig.tight_layout(rect=(0, 0, 0.975, 1), w_pad=1.0)
    ytop = axes[0].get_position().y1 + 0.30 / fig.get_figheight()
    fig.legend(handles=[Patch(facecolor=GENO_PAL[g], label=g)
                        for g in ("WT", "HET") if g in set(t["genotype"])],
               loc="lower right", ncol=2, frameon=False, fontsize=7,
               bbox_to_anchor=(axes[-1].get_position().x1, ytop),
               borderaxespad=0, handlelength=1.0, columnspacing=1.0)
    if title:
        fig.text(axes[0].get_position().x0, ytop, title, fontsize=8.5,
                 ha="left", va="bottom")

    print(f"{title or 'QC'}: {n} samples, {int(t['n_cells'].sum()):,} "
          f"{units.lower()}")
    summ = {f"{units} per sample": t["n_cells"],
            f"median {count_label} per {unit}": t["umi_q50"],
            f"median genes per {unit}": t["genes_q50"]}
    for kind, key, label in panels[3:]:
        summ[label] = t[key]
    for k, v in summ.items():
        print(f"  {k}: median {np.nanmedian(v):,.2f} "
              f"(range {np.nanmin(v):,.2f}-{np.nanmax(v):,.2f})")
    return fig, axes, t.drop(columns="_g")
