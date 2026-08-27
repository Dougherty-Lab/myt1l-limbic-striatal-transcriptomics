"""
spatial_de_figure.py — region x cell type panels for the Xenium pseudobulk DE.

pbde.plot_sig_genes_per_celltype collapses region, which is the axis the spatial
data exists to resolve. These panels keep it.

Conventions match the rest of the project: GENO_PAL, SVG + PNG export with
svg.fonttype="none" so <text> stays editable in Inkscape, ABCA prefixes stripped
for display.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

GENO_PAL = {"WT": "#2A788E", "HET": "#7AD151"}
DIR_PAL = {"up": "#7AD151", "down": "#2A788E"}

REGION_ORDER = ["ISO", "OLF", "HPF", "CTXsp", "CP", "PAL", "sAMY", "TH", "HY"]
REGION_LABEL = {
    "ISO": "Isocortex", "OLF": "Olfactory", "HPF": "Hippocampal form.",
    "CTXsp": "Cortical subplate", "CP": "Caudoputamen", "PAL": "Pallidum",
    "sAMY": "Striatal amygdala", "TH": "Thalamus", "HY": "Hypothalamus",
}

mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42


def _strip_prefix(x: str) -> str:
    """'001 CLA-EPd-CTX Car3 Glut' -> 'CLA-EPd-CTX Car3 Glut'."""
    s = str(x)
    parts = s.split(" ", 1)
    return parts[1] if len(parts) == 2 and parts[0].isdigit() else s


def _order_regions(regs: Sequence[str]) -> list:
    known = [r for r in REGION_ORDER if r in set(regs)]
    return known + sorted(set(regs) - set(known))


def save(fig, stem: str, dpi: int = 300):
    """Write stem.svg and stem.png."""
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight")
    print(f"wrote {stem}.svg / {stem}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Panel A — DEG burden across region x cell type
# ─────────────────────────────────────────────────────────────────────────────

def deg_matrix(de_all: pd.DataFrame, qc_all: Optional[pd.DataFrame] = None,
               fdr: float = 0.10, signed: bool = False) -> pd.DataFrame:
    """cell type x region matrix of DEG counts.

    Cells that were never tested (too few cells, too few mice) become NaN rather
    than 0, using qc_all. This distinction carries most of the interpretive
    weight: a subclass absent from a region and a subclass present with no
    effect look identical at zero, and only one of them is a finding.
    """
    sig = de_all[de_all["FDR"] < fdr]
    if signed:
        counts = (sig.assign(v=np.sign(sig["logFC"]))
                  .groupby(["cell_type", "region"])["v"].sum().unstack())
    else:
        counts = sig.groupby(["cell_type", "region"]).size().unstack()

    if qc_all is not None and "status" in qc_all.columns:
        tested = (qc_all[qc_all["status"] == "ok"]
                  .assign(t=True).pivot_table(index="cell_type", columns="region",
                                              values="t", aggfunc="any"))
        counts = counts.reindex(index=tested.index.union(counts.index),
                                columns=tested.columns.union(counts.columns))
        tested = tested.reindex(index=counts.index, columns=counts.columns)
        counts = counts.where(~(tested.fillna(False)) | counts.notna(),
                              other=0)                      # tested, no DEGs -> 0
        counts = counts.where(tested.fillna(False), other=np.nan)   # untested
    else:
        counts = counts.fillna(0)

    cols = [c for c in _order_regions(counts.columns) if c in counts.columns]
    counts = counts[cols]
    order = counts.sum(axis=1, skipna=True).sort_values(ascending=False).index
    return counts.loc[order]


def plot_deg_heatmap(de_all: pd.DataFrame, qc_all: Optional[pd.DataFrame] = None,
                     fdr: float = 0.10, top_n: int = 30,
                     signed: bool = False, annot: bool = True,
                     figsize: Optional[Tuple[float, float]] = None,
                     ax=None):
    """Region-resolved replacement for plot_sig_genes_per_celltype."""
    M = deg_matrix(de_all, qc_all, fdr=fdr, signed=signed)
    if top_n:
        M = M.head(top_n)
    M.index = [_strip_prefix(i) for i in M.index]

    if figsize is None:
        figsize = (1.05 * M.shape[1] + 3.4, 0.30 * M.shape[0] + 1.6)
    _owned = True
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
        _owned = False

    if signed:
        vmax = np.nanmax(np.abs(M.values)) or 1
        cmap = LinearSegmentedColormap.from_list(
            "geno", [GENO_PAL["WT"], "#f7f7f7", GENO_PAL["HET"]])
        norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
        im = ax.imshow(M.values, cmap=cmap, norm=norm, aspect="auto")
        cbar_label = f"DEGs (up − down), FDR<{fdr:g}"
    else:
        cmap = LinearSegmentedColormap.from_list(
            "burden", ["#f7f7f7", GENO_PAL["WT"], "#1a2f4a"])
        im = ax.imshow(M.values, cmap=cmap, aspect="auto",
                       vmin=0, vmax=np.nanmax(M.values) or 1)
        cbar_label = f"DEGs (FDR<{fdr:g})"
    cmap.set_bad("#e3e3e3")

    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([REGION_LABEL.get(c, c) for c in M.columns],
                       rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(M.index, fontsize=7)
    ax.set_xticks(np.arange(-.5, M.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, M.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.1)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    if annot:
        vals = M.values
        hi = np.nanmax(np.abs(vals)) or 1
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                if np.isnan(v):
                    ax.text(j, i, "·", ha="center", va="center",
                            color="#9a9a9a", fontsize=8)
                elif v != 0:
                    ax.text(j, i, f"{int(v)}", ha="center", va="center",
                            fontsize=6.5,
                            color="white" if abs(v) > 0.55 * hi else "#222222")

    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label(cbar_label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_title("Grey = not testable in that region", fontsize=7,
                 color="#666666", loc="right", pad=4)
    if _owned:
        fig.tight_layout()
    return fig, ax, M


# ─────────────────────────────────────────────────────────────────────────────
# Panel B — what was actually testable
# ─────────────────────────────────────────────────────────────────────────────

def plot_power_map(qc_all: pd.DataFrame, value: str = "median_cells",
                   top_n: int = 30, log: bool = True, ax=None):
    """Cells per pseudosample across region x cell type.

    Pair this with the DEG heatmap. A reader cannot interpret an empty cell in
    panel A without knowing whether it held 40 cells or 40,000, and reviewers
    will ask.
    """
    ok = qc_all[qc_all.get("status", "ok") == "ok"] if "status" in qc_all else qc_all
    M = ok.pivot_table(index="cell_type", columns="region", values=value,
                       aggfunc="median")
    cols = [c for c in _order_regions(M.columns) if c in M.columns]
    M = M[cols]
    M = M.loc[M.notna().sum(axis=1).sort_values(ascending=False).index].head(top_n)
    M.index = [_strip_prefix(i) for i in M.index]

    _owned = True
    if ax is None:
        fig, ax = plt.subplots(figsize=(1.05 * M.shape[1] + 3.4,
                                        0.30 * M.shape[0] + 1.6))
    else:
        fig = ax.figure
        _owned = False

    V = np.log10(M.values) if log else M.values
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_bad("#e3e3e3")
    im = ax.imshow(V, cmap=cmap, aspect="auto")
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([REGION_LABEL.get(c, c) for c in M.columns],
                       rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(M.index, fontsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label(f"log10 {value}" if log else value, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    if _owned:
        fig.tight_layout()
    return fig, ax, M


# ─────────────────────────────────────────────────────────────────────────────
# Panel C — concordance with snRNA-seq
# ─────────────────────────────────────────────────────────────────────────────

def plot_concordance(spatial_de: pd.DataFrame, sn_de: pd.DataFrame,
                     cell_type: str, region: Optional[str] = None,
                     fdr: float = 0.10, label_top: int = 8, ax=None):
    """Spatial vs snRNA-seq logFC for one cell type. The positive control.

    Since the panel probe does not span the MYT1L point mutation, Myt1l itself
    cannot validate anything. This can: filled points are snRNA-seq DEGs, and
    the statistic that matters is how many sit in the two agreeing quadrants.
    """
    sp = spatial_de.copy()
    if region is not None and "region" in sp.columns:
        sp = sp[sp["region"] == region]
    sp = sp[sp["cell_type"].astype(str) == cell_type]
    sn = sn_de[sn_de["cell_type"].astype(str) == cell_type]
    sp = sp.drop_duplicates("gene_symbol").set_index("gene_symbol")
    sn = sn.drop_duplicates("gene_symbol").set_index("gene_symbol")
    g = sp.index.intersection(sn.index)
    if len(g) < 5:
        raise ValueError(f"only {len(g)} shared genes for {cell_type}")

    x, y = sn.loc[g, "logFC"].values, sp.loc[g, "logFC"].values
    is_sig = (sn.loc[g, "FDR"] < fdr).values
    r = np.corrcoef(x, y)[0, 1]
    conc = float(np.mean(np.sign(x[is_sig]) == np.sign(y[is_sig]))) if is_sig.any() else np.nan

    _owned = True
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.0, 4.0))
    else:
        fig = ax.figure
        _owned = False

    lim = np.nanmax(np.abs(np.r_[x, y])) * 1.12
    ax.axhspan(0, lim, xmin=0.5, color=GENO_PAL["HET"], alpha=0.05, zorder=0)
    ax.axhspan(-lim, 0, xmax=0.5, color=GENO_PAL["WT"], alpha=0.05, zorder=0)
    ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=1)
    ax.axvline(0, color="#bbbbbb", lw=0.7, zorder=1)
    ax.plot([-lim, lim], [-lim, lim], ls=":", color="#999999", lw=0.8, zorder=1)

    ax.scatter(x[~is_sig], y[~is_sig], s=13, facecolor="none",
               edgecolor="#b6b6b6", lw=0.6, zorder=2, label="not sig. (snRNA)")
    cols = [DIR_PAL["up"] if v > 0 else DIR_PAL["down"] for v in x[is_sig]]
    ax.scatter(x[is_sig], y[is_sig], s=30, c=cols, edgecolor="#333333",
               lw=0.4, zorder=3, label=f"snRNA DEG (FDR<{fdr:g})")

    if label_top and is_sig.any():
        sub = pd.DataFrame({"g": g[is_sig], "x": x[is_sig], "y": y[is_sig]})
        for _, row in sub.reindex(sub["x"].abs().sort_values(ascending=False).index
                                  ).head(label_top).iterrows():
            ax.annotate(row["g"], (row["x"], row["y"]), fontsize=6.5,
                        xytext=(3, 3), textcoords="offset points")

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("snRNA-seq log$_2$FC (HET/WT)", fontsize=9)
    ax.set_ylabel("Xenium log$_2$FC (HET/WT)", fontsize=9)
    ttl = _strip_prefix(cell_type) + (f" — {REGION_LABEL.get(region, region)}"
                                      if region else "")
    ax.set_title(ttl, fontsize=9)
    txt = f"r = {r:.2f}   n = {len(g)}"
    if not np.isnan(conc):
        txt += f"\nsign concordance = {conc:.0%}  ({int(is_sig.sum())} DEGs)"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7.5,
            bbox=dict(fc="white", ec="#dddddd", alpha=0.85, pad=3))
    ax.legend(fontsize=6.5, loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if _owned:
        fig.tight_layout()
    return fig, ax, dict(r=r, concordance=conc, n_shared=len(g))


# ─────────────────────────────────────────────────────────────────────────────
# Panel D — pilot vs production replication
# ─────────────────────────────────────────────────────────────────────────────

def plot_batch_replication(de_a: pd.DataFrame, de_b: pd.DataFrame,
                           label_a: str = "Cohort A", label_b: str = "Cohort B",
                           fdr: float = 0.10, min_genes: int = 20,
                           ax=None) -> pd.DataFrame:
    """Per (region, cell type) logFC agreement between two independent cohorts.

    Because the two panels were designed separately, the shared genes give a
    genuine between-cohort replication rather than a re-analysis of one dataset.
    Point size is the number of shared genes; only pairs meeting min_genes show.
    """
    keys = ["region", "cell_type"]
    a = de_a.copy(); b = de_b.copy()
    for d in (a, b):
        if "region" not in d.columns:
            d["region"] = "all"
    m = a.merge(b, on=keys + ["gene_symbol"], suffixes=("_a", "_b"))
    rows = []
    for (reg, ct), sub in m.groupby(keys):
        if len(sub) < min_genes:
            continue
        r = np.corrcoef(sub["logFC_a"], sub["logFC_b"])[0, 1]
        hit = sub[(sub["FDR_a"] < fdr) | (sub["FDR_b"] < fdr)]
        conc = (float(np.mean(np.sign(hit["logFC_a"]) == np.sign(hit["logFC_b"])))
                if len(hit) else np.nan)
        rows.append(dict(region=reg, cell_type=ct, n_genes=len(sub), r=r,
                         n_hits=len(hit), concordance=conc))
    out = pd.DataFrame(rows).sort_values("r", ascending=False)
    if out.empty:
        raise ValueError("no region x cell type pair met min_genes")

    _owned = True
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.2, 0.26 * len(out) + 1.4))
    else:
        fig = ax.figure
        _owned = False
    yy = np.arange(len(out))
    ax.axvline(0, color="#bbbbbb", lw=0.7)
    ax.hlines(yy, 0, out["r"], color="#cccccc", lw=0.8, zorder=1)
    ax.scatter(out["r"], yy, s=np.clip(out["n_genes"], 10, 120),
               c=[GENO_PAL["WT"] if v > 0 else "#b5651d" for v in out["r"]],
               edgecolor="#333333", lw=0.4, zorder=2)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{_strip_prefix(c)}  ({REGION_LABEL.get(r, r)})"
                        for r, c in zip(out["region"], out["cell_type"])],
                       fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(f"Pearson r, log$_2$FC  ({label_a} vs {label_b})", fontsize=9)
    ax.set_xlim(-1, 1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if _owned:
        fig.tight_layout()
    return fig, ax, out


# ─────────────────────────────────────────────────────────────────────────────
# Composite
# ─────────────────────────────────────────────────────────────────────────────

def figure_spatial_de(de_all: pd.DataFrame, qc_all: pd.DataFrame,
                      sn_de: Optional[pd.DataFrame] = None,
                      focus_cell_type: str = "CA1-ProS Glut",
                      focus_region: str = "HPF",
                      fdr: float = 0.10, top_n: int = 26,
                      stem: Optional[str] = None):
    """A (burden) + B (power) + C (snRNA concordance) in one figure."""
    ncol = 3 if sn_de is not None else 2
    fig = plt.figure(figsize=(6.0 * ncol, 0.32 * top_n + 3.0))
    gs = fig.add_gridspec(1, ncol, wspace=0.75)

    axA = fig.add_subplot(gs[0, 0])
    plot_deg_heatmap(de_all, qc_all, fdr=fdr, top_n=top_n, ax=axA)
    axB = fig.add_subplot(gs[0, 1])
    plot_power_map(qc_all, top_n=top_n, ax=axB)
    if sn_de is not None:
        axC = fig.add_subplot(gs[0, 2])
        try:
            plot_concordance(de_all, sn_de, focus_cell_type,
                             region=focus_region, fdr=fdr, ax=axC)
        except ValueError as e:
            axC.text(0.5, 0.5, str(e), ha="center", va="center", fontsize=8)
            axC.axis("off")

    axes = [axA, axB] + ([axC] if sn_de is not None else [])
    for ax, lab in zip(axes, "ABC"):
        ax.text(-0.30, 1.05, lab, transform=ax.transAxes, fontsize=13,
                fontweight="bold", va="bottom", ha="left")
    fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.22)
    if stem:
        save(fig, stem)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Cell-class filtering, on an a priori criterion
# ─────────────────────────────────────────────────────────────────────────────

NN_PATTERN = r"\bNN$"


def celltype_detection_qc(cache: Dict[str, tuple],
                          regions: Optional[Sequence[str]] = None,
                          min_transcripts_per_cell: float = 25.0
                          ) -> pd.DataFrame:
    """Transcripts per cell per subclass, pooled across regions.

    Use this to justify excluding a cell class, rather than excluding it because
    it replicated badly — that would be selecting on the outcome, and the
    exclusion could no longer be reported as a QC decision.

    In Xenium the limiting factor for glia is segmentation, not chemistry:
    astrocyte and oligodendrocyte somata are small with processes that
    nucleus-expansion segmentation either clips or backfills with neighbouring
    neuronal transcripts. The result is low counts and high contamination, both
    of which show up here as transcripts per cell.
    """
    rows = []
    for reg, (counts, n_expr, meta) in cache.items():
        if regions is not None and reg not in regions:
            continue
        m = meta.copy()
        m["region"] = reg
        rows.append(m[["cell_type", "region", "n_cells", "lib_size",
                       "umi_per_cell"]])
    if not rows:
        raise ValueError("cache is empty")
    df = pd.concat(rows, ignore_index=True)

    out = (df.groupby("cell_type")
           .agg(n_regions=("region", "nunique"),
                total_cells=("n_cells", "sum"),
                median_transcripts_per_cell=("umi_per_cell", "median"),
                min_transcripts_per_cell=("umi_per_cell", "min"))
           .reset_index())
    out["is_NN"] = out["cell_type"].astype(str).str.contains(NN_PATTERN, regex=True)
    out["passes_detection"] = (out["median_transcripts_per_cell"]
                               >= min_transcripts_per_cell)
    out = out.sort_values("median_transcripts_per_cell")

    n_fail = int((~out["passes_detection"]).sum())
    print(f"{n_fail}/{len(out)} subclasses below "
          f"{min_transcripts_per_cell:g} transcripts/cell")
    if n_fail:
        agree = out.loc[~out["passes_detection"], "is_NN"].mean()
        print(f"  of those, {agree:.0%} are non-neuronal (NN)")
        print(out[~out["passes_detection"]]
              [["cell_type", "median_transcripts_per_cell", "total_cells"]]
              .round(1).to_string(index=False))
    return out


def filter_cell_types(*frames: pd.DataFrame, drop_pattern: str = NN_PATTERN,
                      keep: Optional[Sequence[str]] = None,
                      col: str = "cell_type", verbose: bool = True):
    """Drop matching subclasses from any number of result frames at once.

    Applied to de_all and qc_all together so the DEG heatmap and the power map
    never disagree about which rows exist.
    """
    out = []
    for f in frames:
        s = f[col].astype(str)
        mask = ~s.str.contains(drop_pattern, regex=True)
        if keep is not None:
            mask |= s.isin(set(keep))
        if verbose:
            dropped = sorted(s[~mask].unique())
            print(f"  dropped {len(dropped)} subclass(es): {dropped[:6]}"
                  f"{' ...' if len(dropped) > 6 else ''}")
        out.append(f[mask].copy())
    return out[0] if len(out) == 1 else tuple(out)


# ─────────────────────────────────────────────────────────────────────────────
# Concordance that does not require shared DEGs
# ─────────────────────────────────────────────────────────────────────────────

def global_concordance(spatial_de: pd.DataFrame, sn_de: pd.DataFrame,
                       region: Optional[str] = None, min_genes: int = 30,
                       n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Spearman rho of logFC across ALL shared genes, per cell type.

    With a 198-gene panel and 182 snRNA-seq DEGs, the expected overlap of the
    two significant lists is ~2 genes, so a DEG-restricted concordance test has
    no power and its absence says nothing. Correlating the full logFC vectors
    uses every shared gene instead, significant or not, and asks the question
    that actually matters: do the two assays order the same genes the same way?

    p is by permutation of gene labels, which handles the non-normal logFC
    distribution and the correlation induced by shared cell-type composition.
    """
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    sp = spatial_de.copy()
    if region is not None and "region" in sp.columns:
        sp = sp[sp["region"] == region]

    rows = []
    for ct in sorted(set(sp["cell_type"].astype(str))
                     & set(sn_de["cell_type"].astype(str))):
        a = (sp[sp["cell_type"].astype(str) == ct]
             .drop_duplicates("gene_symbol").set_index("gene_symbol"))
        b = (sn_de[sn_de["cell_type"].astype(str) == ct]
             .drop_duplicates("gene_symbol").set_index("gene_symbol"))
        g = a.index.intersection(b.index)
        if len(g) < min_genes:
            continue
        x, y = b.loc[g, "logFC"].values, a.loc[g, "logFC"].values
        rho = spearmanr(x, y).statistic
        null = np.array([spearmanr(x, rng.permutation(y)).statistic
                         for _ in range(n_perm)])
        p = (np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1)
        # direction agreement among the nominally moving genes in either assay
        nom = ((b.loc[g, "PValue"] < 0.05) if "PValue" in b.columns
               else (b.loc[g, "FDR"] < 0.25)).values
        conc = (float(np.mean(np.sign(x[nom]) == np.sign(y[nom])))
                if nom.sum() >= 5 else np.nan)
        rows.append(dict(cell_type=ct, n_shared=len(g), spearman_rho=rho,
                         p_perm=p, n_nominal=int(nom.sum()),
                         sign_concordance=conc))
    out = pd.DataFrame(rows)
    if out.empty:
        print(f"No cell type had >= {min_genes} genes tested in BOTH assays"
              + (f" for region={region}" if region else "")
              + ". Lower min_genes, or drop the region filter — per-region "
                "spatial results only contain genes that survived filtering "
                "there, which is far fewer than the full panel.")
        return pd.DataFrame(columns=["cell_type", "n_shared", "spearman_rho",
                                     "p_perm", "n_nominal", "sign_concordance"])
    out = out.sort_values("spearman_rho", ascending=False)
    if not out.empty:
        print(out.round(3).to_string(index=False))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Rank agreement between cohorts
# ─────────────────────────────────────────────────────────────────────────────

def plot_rank_comparison(de_a: pd.DataFrame, de_b: pd.DataFrame,
                         label_a: str = "Pilot", label_b: str = "Production",
                         sn_de: Optional[pd.DataFrame] = None,
                         sn_label: str = "snRNA-seq",
                         fdr: float = 0.10, top_n: int = 12,
                         highlight: Sequence[str] = ("CA1-ProS Glut", "DG Glut"),
                         ax=None):
    """Slope chart of DEG-burden rank across cohorts.

    Rank is a noisy statistic when burdens are small and close together: the gap
    between 1st and 4th can be two or three genes. Read a rank shift as weak
    evidence unless the underlying counts are far apart, which is why the counts
    are printed beside each label.
    """
    def burden(d):
        s = d[d["FDR"] < fdr]
        return s.groupby(d["cell_type"].astype(str)).size().sort_values(
            ascending=False)

    series = {label_a: burden(de_a), label_b: burden(de_b)}
    if sn_de is not None:
        series[sn_label] = burden(sn_de)

    cts = set()
    for s in series.values():
        cts |= set(s.head(top_n).index)
    cts = sorted(cts)

    ranks = {}
    for k, s in series.items():
        full = s.reindex(cts).fillna(0)
        ranks[k] = full.rank(ascending=False, method="min")
    R = pd.DataFrame(ranks)

    if ax is None:
        fig, ax = plt.subplots(figsize=(1.9 * len(series) + 3.2,
                                        0.34 * len(cts) + 1.4))
    else:
        fig = ax.figure
    xs = np.arange(len(R.columns))
    for ct in R.index:
        hl = any(h in ct for h in highlight)
        ax.plot(xs, R.loc[ct].values, "-o", ms=4.5,
                color=GENO_PAL["WT"] if hl else "#cfcfcf",
                lw=2.0 if hl else 1.0, zorder=3 if hl else 2,
                alpha=1.0 if hl else 0.85)
        for x, k in zip(xs, R.columns):
            n = int(series[k].reindex([ct]).fillna(0).iloc[0])
            if x == 0:
                ax.annotate(f"{_strip_prefix(ct)} ({n})",
                            (x, R.loc[ct, k]), xytext=(-8, 0),
                            textcoords="offset points", ha="right", va="center",
                            fontsize=7 if hl else 6.5,
                            fontweight="bold" if hl else "normal",
                            color="#222222" if hl else "#888888")
            elif x == len(xs) - 1:
                ax.annotate(f"({n})", (x, R.loc[ct, k]), xytext=(7, 0),
                            textcoords="offset points", va="center",
                            fontsize=6.5, color="#666666")
    ax.set_xticks(xs)
    ax.set_xticklabels(R.columns, fontsize=9)
    ax.set_xlim(-0.9, len(xs) - 0.1 + 0.6)
    ax.invert_yaxis()
    ax.set_ylabel("Rank by DEG burden", fontsize=9)
    ax.set_yticks(range(1, int(R.max().max()) + 1))
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"DEGs per subclass, FDR<{fdr:g}  (count in parentheses)",
                 fontsize=8, color="#555555")
    fig.tight_layout()
    return fig, ax, R
