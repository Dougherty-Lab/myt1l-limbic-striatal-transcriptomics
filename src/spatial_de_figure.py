"""
spatial_de_figure.py — region x cell type panels for the Xenium pseudobulk DE.

pbde.plot_sig_genes_per_celltype collapses region, which is the axis the spatial
data exists to resolve. These panels keep it.

Conventions match the rest of the project: GENO_PAL, SVG + PNG export with
svg.fonttype="none" so <text> stays editable in Inkscape, ABCA prefixes stripped
for display.
"""

from __future__ import annotations

from pathlib import Path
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


RES_DIR = Path(__file__).resolve().parent.parent / "res"


def save(fig, stem: str, dpi: int = 300):
    """Write stem.svg and stem.png. A bare name ("supp_pvalue_calibration") is written to
    res/, never to the working directory; a stem with a directory part is used as given."""
    stem = Path(stem)
    if stem.parent == Path("."):
        stem = RES_DIR / stem.name
    stem.parent.mkdir(parents=True, exist_ok=True)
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
                         max_label_len: int = 26, ax=None):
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

    _owned = ax is None
    series = {label_a: burden(de_a), label_b: burden(de_b)}
    if sn_de is not None:
        series[sn_label] = burden(sn_de)

    cts = set()
    for s in series.values():
        cts |= set(s.head(top_n).index)
    cts = sorted(cts)

    ranks, true_ranks = {}, {}
    for k, s in series.items():
        full = s.reindex(cts).fillna(0)
        # True competition rank for the label, but a distinct row per subclass
        # for the y position — otherwise tied subclasses share a y and their
        # labels draw on top of each other.
        true_ranks[k] = full.rank(ascending=False, method="min")
        order = full.sort_values(ascending=False, kind="mergesort")
        ranks[k] = pd.Series(np.arange(1, len(order) + 1), index=order.index)
    R = pd.DataFrame(ranks).loc[cts]
    T = pd.DataFrame(true_ranks).loc[cts]

    if ax is None:
        fig, ax = plt.subplots(figsize=(2.9 * len(series) + 4.6,
                                        0.50 * len(cts) + 1.8))
    else:
        fig = ax.figure
    xs = np.arange(len(R.columns))

    def _short(s, n=max_label_len):
        s = _strip_prefix(s)
        return s if len(s) <= n else s[:n - 1] + "\u2026"

    for ct in R.index:
        hl = any(h in ct for h in highlight)
        ax.plot(xs, R.loc[ct].values, "-o", ms=4.5,
                color=GENO_PAL["WT"] if hl else "#cfcfcf",
                lw=2.0 if hl else 1.0, zorder=3 if hl else 2,
                alpha=1.0 if hl else 0.85)

    first = R.columns[0]
    for ct in R.index:
        hl = any(h in ct for h in highlight)
        # Subclass name in the left margin only.
        ax.annotate(_short(ct), (0, R.loc[ct, first]), xytext=(-11, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=7.8 if hl else 7.0,
                    fontweight="bold" if hl else "normal",
                    color="#222222" if hl else "#8a8a8a")
        # rank (count) above every marker, in every column, so the middle
        # cohorts are readable too. Repeated rank numbers on adjacent rows are
        # how ties show — a separate tie glyph only added clutter.
        for x, k in zip(xs, R.columns):
            n = int(series[k].reindex([ct]).fillna(0).iloc[0])
            ax.annotate(f"{int(T.loc[ct, k])} ({n})", (x, R.loc[ct, k]),
                        xytext=(0, 8), textcoords="offset points",
                        ha="center", va="bottom",
                        fontsize=7.0 if hl else 6.4,
                        fontweight="bold" if hl else "normal",
                        color="#222222" if hl else "#8a8a8a",
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8),
                        zorder=4)

    ax.set_xticks(xs)
    ax.set_xticklabels(R.columns, fontsize=9)
    ax.set_xlim(-0.55, len(xs) - 1 + 0.55)
    ax.set_ylim(len(cts) + 0.6, 0.4)
    ax.set_ylabel("Rank by DEG burden", fontsize=9)
    ax.set_yticks([])
    ax.tick_params(labelsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"Labels show rank (DEG count) at FDR<{fdr:g}",
                 fontsize=7.5, color="#666666")
    if _owned:
        fig.tight_layout()
    return fig, ax, R.assign(**{f"rank_{c}": T[c] for c in T.columns})


# ─────────────────────────────────────────────────────────────────────────────
# Calibration diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def calibration_report(de_all: pd.DataFrame, fdr: float = 0.10,
                       n_tested: Optional[int] = None,
                       min_genes: int = 20) -> pd.DataFrame:
    """Is the significant fraction plausible, and is it directionally balanced?

    Three signatures, read together:

    * `frac_sig` far above a few percent means either a very strong effect or a
      miscalibrated test. On a marker-enriched panel some elevation is expected;
      a third of the panel is not.
    * `frac_up` near 0.5 is what a real, gene-specific effect looks like. A
      lopsided split is the signature of a global shift the normalisation could
      not remove — composition, segmentation bleed-through, or differing
      transcript yield between genotypes. TMM cannot fix a shift it cannot see,
      because a targeted panel has no unchanged majority to anchor on.
    * `p_flat_frac` is the share of genes with p > 0.5. Under a true null this is
      ~0.5, and even with real signal it should stay well above 0.2. A collapsed
      value means the null distribution itself is wrong, which points at the
      dispersion estimate rather than at biology.
    """
    key = ["region", "cell_type"] if "region" in de_all.columns else ["cell_type"]
    pcol = "PValue" if "PValue" in de_all.columns else None
    rows = []
    for k, sub in de_all.groupby(key):
        if len(sub) < min_genes:
            continue
        sig = sub[sub["FDR"] < fdr]
        rec = dict(zip(key, k if isinstance(k, tuple) else (k,)))
        rec["n_tested"] = n_tested or len(sub)
        rec["n_sig"] = len(sig)
        rec["frac_sig"] = len(sig) / rec["n_tested"]
        rec["frac_up"] = float((sig["logFC"] > 0).mean()) if len(sig) else np.nan
        rec["median_abs_lfc"] = float(sig["logFC"].abs().median()) if len(sig) else np.nan
        if pcol:
            rec["p_flat_frac"] = float((sub[pcol] > 0.5).mean())
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values("frac_sig", ascending=False)

    if not out.empty:
        print(out.round(3).head(15).to_string(index=False))
        hi = out[out["frac_sig"] > 0.20]
        if len(hi):
            print(f"\n{len(hi)} group(s) call >20% of tested genes significant.")
        skew = out.dropna(subset=["frac_up"])
        skew = skew[(skew["n_sig"] >= 10) &
                    ((skew["frac_up"] > 0.8) | (skew["frac_up"] < 0.2))]
        if len(skew):
            print(f"{len(skew)} group(s) are >80% one-directional — check "
                  f"normalisation and composition before interpreting.")
        if pcol and (out["p_flat_frac"] < 0.2).any():
            print("Some groups have almost no large p-values; the null "
                  "distribution looks wrong, not just shifted.")
    return out


def plot_pvalue_hist(de_all: pd.DataFrame, groups: Optional[Sequence] = None,
                     region: Optional[str] = None, ncol: int = 4,
                     pcol: str = "PValue"):
    """p-value histograms per cell type — the fastest read on calibration.

    Well behaved: flat with a spike near zero. A uniform-with-spike shape means
    the test is calibrated and the spike is signal. A histogram that rises
    steadily toward zero across the whole range, or one that is depleted at the
    right edge, means dispersion is underestimated and the FDR is not what it
    claims. With only ~198 genes the trended fit and prior df in estimateDisp
    are themselves estimated from very little, which is the most likely cause.
    """
    d = de_all if region is None else de_all[de_all["region"] == region]
    if pcol not in d.columns:
        raise KeyError(f"no '{pcol}' column; pass pcol=")
    cts = list(groups) if groups is not None else (
        d.groupby("cell_type").size().sort_values(ascending=False).head(8).index)
    nrow = int(np.ceil(len(cts) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.5 * ncol, 2.1 * nrow),
                             squeeze=False)
    for ax, ct in zip(axes.ravel(), cts):
        p = d.loc[d["cell_type"] == ct, pcol].dropna().values
        ax.hist(p, bins=20, range=(0, 1), color=GENO_PAL["WT"],
                edgecolor="white", lw=0.5)
        ax.axhline(len(p) / 20, color="#cc4444", ls="--", lw=1.0)
        ax.set_title(f"{_short_ct(ct)}  (n={len(p)})", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes.ravel()[len(cts):]:
        ax.axis("off")
    fig.supxlabel("p-value", fontsize=9)
    fig.supylabel("genes", fontsize=9)
    fig.tight_layout()
    return fig, axes


def _short_ct(s, n=22):
    s = _strip_prefix(s)
    return s if len(s) <= n else s[:n - 1] + "\u2026"


# ─────────────────────────────────────────────────────────────────────────────
# Bleed-through, tested relatively rather than against an absolute cutoff
# ─────────────────────────────────────────────────────────────────────────────

def specificity_metrics(counts_gxs: pd.DataFrame, meta: pd.DataFrame,
                        pseudocount: float = 1.0) -> pd.DataFrame:
    """Several specificity measures per (gene, cell type).

    `ratio_to_max` divides by the largest mean among the other subclasses. With
    ~25 subclasses that maximum is an extreme order statistic inflated by noise,
    so the ratio reads low for almost every gene and an absolute cutoff on it is
    meaningless. It is kept for continuity but should not be thresholded.

    Prefer `tau` or `zscore`:

    * `tau` is the standard tissue-specificity index, 0 (uniform across
      subclasses) to 1 (exclusive to one). It uses the whole profile rather than
      one competitor, so it is stable under pervasive contamination.
    * `zscore` places the gene's expression in this subclass against its own
      across-subclass distribution, which is the scale-free version of the same
      question.

    All three are depressed by Xenium's segmentation contamination. That is
    expected and is why the test below is relative, not absolute.
    """
    cpm = counts_gxs / counts_gxs.sum(axis=0) * 1e6
    ct = meta["cell_type"].astype(str)
    prof = cpm.T.groupby(ct.values).mean().T          # genes x cell types
    P = prof.values
    n_ct = P.shape[1]

    # tau, computed once per gene from the full profile
    with np.errstate(divide="ignore", invalid="ignore"):
        Pn = P / np.nanmax(P, axis=1, keepdims=True)
        tau = np.nansum(1 - Pn, axis=1) / max(n_ct - 1, 1)

    mu = P.mean(axis=1, keepdims=True)
    sd = P.std(axis=1, keepdims=True)
    Z = (P - mu) / np.where(sd > 0, sd, np.nan)

    rows = []
    for j, c in enumerate(prof.columns):
        other = np.delete(P, j, axis=1)
        rows.append(pd.DataFrame({
            "gene_symbol": prof.index,
            "cell_type": c,
            "cpm_self": P[:, j],
            "cpm_median_other": np.median(other, axis=1),
            "cpm_max_other": other.max(axis=1),
            "top_other_cell_type": np.array(prof.columns.delete(j))[
                other.argmax(axis=1)],
            "tau": tau,
            "zscore": Z[:, j],
        }))
    out = pd.concat(rows, ignore_index=True)
    out["ratio_to_max"] = out["cpm_self"] / out["cpm_max_other"].clip(lower=1e-6)
    out["ratio_to_median"] = (out["cpm_self"] + pseudocount) / \
                             (out["cpm_median_other"] + pseudocount)
    return out


def bleedthrough_test(de_all: pd.DataFrame, spec: pd.DataFrame,
                      fdr: float = 0.10, metric: str = "zscore",
                      region: Optional[str] = None,
                      min_sig: int = 5) -> pd.DataFrame:
    """Are DEGs less specific than the rest of the panel, in the same cell type?

    This is the question an absolute cutoff cannot answer. If segmentation
    bleed-through were manufacturing the hits, they would sit preferentially
    among genes this subclass does not own — so their specificity distribution
    would be shifted below the panel background. If the two distributions
    overlap, contamination is present (it always is) but is not what is
    generating the calls.

    Reported per cell type as a Mann-Whitney U with a rank-biserial effect size.
    A negative `effect` means DEGs are less specific than background, which is
    the direction that would worry you; positive means DEGs are *more* specific,
    which is what a real cell-intrinsic effect on identity genes looks like.
    """
    from scipy.stats import mannwhitneyu

    d = de_all if region is None else de_all[de_all["region"] == region]
    if metric not in spec.columns:
        raise KeyError(f"metric '{metric}' not in spec; "
                       f"have {[c for c in spec.columns]}")
    m = d.merge(spec[["gene_symbol", "cell_type", metric,
                      "top_other_cell_type"]],
                on=["gene_symbol", "cell_type"], how="left")

    # A silent merge failure looks identical to "no cell type qualified", so
    # check coverage before concluding anything about the data.
    rows_skipped = []
    cover = float(m[metric].notna().mean()) if len(m) else 0.0
    if cover < 0.5:
        de_ct = set(d["cell_type"].astype(str))
        sp_ct = set(spec["cell_type"].astype(str))
        print(f"Only {cover:.0%} of rows matched the specificity table.")
        if not (de_ct & sp_ct):
            print(f"  No cell_type values in common.\n"
                  f"  de_all e.g.: {sorted(de_ct)[:2]}\n"
                  f"  spec   e.g.: {sorted(sp_ct)[:2]}")
        else:
            de_g = set(d["gene_symbol"].astype(str))
            sp_g = set(spec["gene_symbol"].astype(str))
            print(f"  cell types overlap ({len(de_ct & sp_ct)}), but genes "
                  f"share only {len(de_g & sp_g)} of {len(de_g)}.")
        print("  spec must come from the SAME region's cache entry as de_all "
              "(the region= filter here does not re-derive it).")

    rows = []
    for ct, sub in m.groupby("cell_type"):
        sig = sub.loc[sub["FDR"] < fdr, metric].dropna()
        bg = sub.loc[sub["FDR"] >= fdr, metric].dropna()
        if len(sig) < min_sig or len(bg) < min_sig:
            rows_skipped.append((ct, len(sig), len(bg)))
            continue
        u, p = mannwhitneyu(sig, bg, alternative="two-sided")
        # rank-biserial: -1 = DEGs entirely below background, +1 = entirely above
        eff = 2 * u / (len(sig) * len(bg)) - 1
        rows.append(dict(cell_type=ct, n_sig=len(sig), n_bg=len(bg),
                         median_sig=float(np.median(sig)),
                         median_bg=float(np.median(bg)),
                         effect=eff, p=p))

    cols = ["cell_type", "n_sig", "n_bg", "median_sig", "median_bg",
            "effect", "p"]
    if not rows:
        print(f"No cell type had >= {min_sig} significant and >= {min_sig} "
              f"background genes with a specificity value.")
        if rows_skipped:
            sk = pd.DataFrame(rows_skipped,
                              columns=["cell_type", "n_sig", "n_bg"])
            print(sk.sort_values("n_sig", ascending=False).head(10)
                  .to_string(index=False))
            if sk["n_sig"].max() >= min_sig:
                print("Some cell types have enough DEGs but too few background "
                      "genes — lower min_sig, or check the merge above.")
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(rows).sort_values("effect")
    print(f"Specificity of DEGs vs panel background ({metric}):")
    print(out.round(3).to_string(index=False))
    worry = out[(out["effect"] < -0.2) & (out["p"] < 0.05)]
    if len(worry):
        print(f"\n{len(worry)} cell type(s) have DEGs shifted toward LOW "
              f"specificity — consistent with bleed-through:")
        print(worry[["cell_type", "n_sig", "effect", "p"]].round(3)
              .to_string(index=False))
    else:
        print("\nNo cell type shows DEGs shifted toward low specificity. "
              "Contamination is present but is not generating the calls.")
    return out


def plot_specificity_contrast(de_all: pd.DataFrame, spec: pd.DataFrame,
                              cell_types: Optional[Sequence[str]] = None,
                              fdr: float = 0.10, metric: str = "zscore",
                              region: Optional[str] = None, ax=None):
    """DEG vs background specificity per cell type, as paired distributions."""
    d = de_all if region is None else de_all[de_all["region"] == region]
    m = d.merge(spec[["gene_symbol", "cell_type", metric]],
                on=["gene_symbol", "cell_type"], how="left")
    if cell_types is None:
        cell_types = (m[m["FDR"] < fdr].groupby("cell_type").size()
                      .sort_values(ascending=False).head(10).index.tolist())
    m = m[m["cell_type"].isin(cell_types)]

    _owned = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(1.0 * len(cell_types) + 2.6, 3.8))
    else:
        fig = ax.figure

    for i, ct in enumerate(cell_types):
        sub = m[m["cell_type"] == ct]
        for off, key, col in ((-0.17, sub["FDR"] >= fdr, "#c9c9c9"),
                              (0.17, sub["FDR"] < fdr, GENO_PAL["WT"])):
            v = sub.loc[key, metric].dropna().values
            if len(v) == 0:
                continue
            ax.scatter(np.full(len(v), i + off) +
                       np.random.default_rng(0).normal(0, 0.035, len(v)),
                       v, s=6, color=col, alpha=0.55, lw=0, zorder=2)
            ax.hlines(np.median(v), i + off - 0.11, i + off + 0.11,
                      color="#222222", lw=1.6, zorder=3)
    ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=1)
    ax.set_xticks(range(len(cell_types)))
    ax.set_xticklabels([_short_ct(c, 18) for c in cell_types], rotation=45,
                       ha="right", fontsize=7)
    ax.set_ylabel(f"specificity ({metric})", fontsize=9)
    ax.set_title("grey = panel background,  blue = DEGs", fontsize=8,
                 color="#666666")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if _owned:
        fig.tight_layout()
    return fig, ax
