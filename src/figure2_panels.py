"""
figure2_panels.py — Figure 2 (differential expression) panels for the MYT1L
haploinsufficiency snRNA-seq manuscript.

Every function takes an optional `ax` and returns the Axes, so panels can be
composed into a gridspec layout without re-running anything.

Expected inputs
---------------
summary     : subclass_summary_table.csv
              cols: subclass, region, nDEGs_total, nDEGs_up, nDEGs_down, ...
de_all      : pseudobulk DE table
              cols: gene_symbol, logFC, FDR, PValue, cell_type
counts_gxs  : genes x pseudosamples raw counts (from pb.aggregate_pseudobulk)
meta        : one row per pseudosample, index "sample||cell_type"
              cols: sample, cell_type, genotype, sex, batch, tech_pc1, n_cells, lib_size
              (pseudobulk_metadata.csv as re-saved by notebook 01 step 4c)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats

import pseudobulk_de as pb

FDR_CUT = 0.10
LFC_CUT = 0.25

# Every figure these modules write goes under <repo>/res/figures, wherever the code is run
# from. Nothing is written next to the source files.
RES_DIR = Path(__file__).resolve().parent.parent / "res"
FIG_ROOT = RES_DIR / "figures"

# The DE model's covariates and sample filter (notebook 01, Step 5). Per-mouse panels
# adjust for exactly these, so the points match the model the statistics came from.
DE_COVARIATES = ("batch", "sex", "tech_pc1")
DE_MIN_CELLS = 20

# Manuscript genotype palette. Kept as the single source of truth — any panel that
# encodes genotype reads from here.
GENO_PAL = {"WT": "#2A788E", "HET": "#7AD151"}

# Region palette. Deliberately avoids the two GENO_PAL hues: reusing #2A788E for
# both "WT" and "Hippocampus" inside one figure is the kind of collision that
# survives all the way to proof stage.
REGION_COLORS = {
    "Hippocampus":    "#B45F06",
    "Cortex":         "#7B3294",
    "Thalamus":       "#C2185B",
    "Amygdala":       "#1A1A1A",
    "Hypothalamus":   "#B8B8B8",
    "Striatum":       "#B8B8B8",
    "Olfactory Bulb": "#D4D4D4",
    "Brainstem":      "#D4D4D4",
    "Other":          "#D4D4D4",
}

# Direction of change. Tied to GENO_PAL rather than an independent pair: "up in
# HET" and "higher in HET" are the same statement, so they should be the same
# colour everywhere in the figure.
UP_COLOR, DOWN_COLOR = GENO_PAL["HET"], GENO_PAL["WT"]

# Diverging map for the heatmap and dot plot, so a green cell there means the same
# thing as a green bar in panel A.
GENO_CMAP = LinearSegmentedColormap.from_list(
    "wt_het", [GENO_PAL["WT"], "#F2F2F2", GENO_PAL["HET"]])


def _new_ax(ax, figsize):
    return ax if ax is not None else plt.subplots(figsize=figsize)[1]


def _despine(ax):
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def sig_table(de_all, fdr=FDR_CUT, lfc=LFC_CUT):
    """The significant set, defined once so every panel uses the same rule."""
    return de_all[(de_all["FDR"] < fdr) & (de_all["logFC"].abs() >= lfc)].copy()


# ─────────────────────────────────────────────────────────────────────────────
# Panel A — DEG burden per subclass, coloured by region
# ─────────────────────────────────────────────────────────────────────────────
def panel_a_deg_counts(summary, top_n=10, ax=None, show_region_legend=True,
                       shorten_labels=True):
    """Horizontal stacked up/down bars for the top_n subclasses, region-coloured.

    Region is encoded on the y-tick labels rather than the bars, so the bars stay
    free to carry direction (the mechanistically interesting axis for a repressor).
    """
    ax = _new_ax(ax, (5.2, 3.4))
    d = (summary[summary["nDEGs_total"] > 0]
         .nlargest(top_n, "nDEGs_total")
         .sort_values("nDEGs_total"))

    labels = d["subclass"].str.replace(r"^\d+\s+", "", regex=True) if shorten_labels \
        else d["subclass"]
    y = np.arange(len(d))

    ax.barh(y, d["nDEGs_up"], color=UP_COLOR, height=0.72, label="Higher in HET")
    ax.barh(y, d["nDEGs_down"], left=d["nDEGs_up"], color=DOWN_COLOR,
            height=0.72, label="Higher in WT")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    for tick, region in zip(ax.get_yticklabels(), d["region"]):
        tick.set_color(REGION_COLORS.get(region, "#333333"))

    for i, (tot, region) in enumerate(zip(d["nDEGs_total"], d["region"])):
        ax.text(tot + max(d["nDEGs_total"]) * 0.015, i, str(int(tot)),
                va="center", ha="left", fontsize=6.5, color="#555")

    ax.set_xlabel(f"DEGs (FDR < {FDR_CUT}, |log$_2$FC| $\\geq$ {LFC_CUT})", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    _despine(ax)

    if show_region_legend:
        present = [r for r in REGION_COLORS if r in set(d["region"])]
        handles = [plt.Line2D([], [], marker="s", ls="", ms=5,
                              color=REGION_COLORS[r], label=r) for r in present]
        ax.figure.legend(handles=handles, loc="upper left", frameon=False,
                         fontsize=7, bbox_to_anchor=(1.0, 0.95))
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Panel B — shared vs. cell-type-specific effects
# ─────────────────────────────────────────────────────────────────────────────
def panel_b_effect_heatmap(de_all, cell_types=None, n_cell_types=10, max_genes=45,
                           fdr=FDR_CUT, lfc=LFC_CUT, ax=None, cbar=True,
                           cluster_genes=True, shorten_labels=True):
    """logFC heatmap over the union of DEGs x top subclasses.

    Dots mark where a gene is significant in that cell type. The point of the panel
    is what is *between* the dots: a gene that is subthreshold-but-concordant across
    many subclasses is a shared MYT1L signature, while an isolated dot in a sea of
    zero is a cell-type-restricted effect. That distinction is invisible in panel A.
    """
    ax = _new_ax(ax, (5.0, 6.5))
    sig = sig_table(de_all, fdr, lfc)
    if sig.empty:
        warnings.warn("No significant genes — nothing to plot.")
        return ax

    if cell_types is None:
        cell_types = sig["cell_type"].value_counts().head(n_cell_types).index.tolist()

    sub = sig[sig["cell_type"].isin(cell_types)]
    genes = (sub.groupby("gene_symbol")
                .agg(n_ct=("cell_type", "nunique"), max_abs=("logFC", lambda s: s.abs().max()))
                .sort_values(["n_ct", "max_abs"], ascending=False)
                .head(max_genes).index.tolist())

    wide = (de_all[de_all["cell_type"].isin(cell_types) & de_all["gene_symbol"].isin(genes)]
            .pivot_table(index="gene_symbol", columns="cell_type", values="logFC"))
    wide = wide.reindex(index=genes, columns=cell_types)

    if cluster_genes and wide.shape[0] > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage
        filled = wide.fillna(0.0).values
        order = leaves_list(linkage(filled, method="average", metric="euclidean"))
        wide = wide.iloc[order]

    vmax = np.nanmax(np.abs(wide.values))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im = ax.imshow(wide.values, cmap=GENO_CMAP, norm=norm, aspect="auto",
                   interpolation="nearest")

    # Significance dots
    sig_pairs = set(zip(sub["gene_symbol"], sub["cell_type"]))
    ys, xs = np.nonzero(np.array(
        [[(g, c) in sig_pairs for c in wide.columns] for g in wide.index]))
    ax.scatter(xs, ys, s=5, c="k", marker="o", lw=0, zorder=3)

    # Grey out untested gene x cell-type combinations (filtered, not null)
    ny, nx = np.nonzero(np.isnan(wide.values))
    ax.scatter(nx, ny, s=6, c="#999999", marker="x", lw=0.5, zorder=3)

    labels = [c.split(" ", 1)[-1] if shorten_labels else c for c in wide.columns]
    ax.set_xticks(range(wide.shape[1]))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(wide.shape[0]))
    ax.set_yticklabels(wide.index, fontsize=5.5, style="italic")
    ax.set_xticks(np.arange(-0.5, wide.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, wide.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.4)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("log$_2$FC (HET vs WT)", fontsize=7)
        cb.ax.tick_params(labelsize=6)
    return ax


def panel_b_alt_direction(de_all, n_cell_types=12, fdr=FDR_CUT, lfc=LFC_CUT, ax=None,
                          shorten_labels=True):
    """Up-fraction per cell type with a binomial CI — the repressor prediction.

    MYT1L is a transcriptional repressor, so a de-repression bias in HET is a
    directional prediction rather than a descriptive statistic. Also prints the
    pooled binomial test, which is the number to quote in the text.
    """
    ax = _new_ax(ax, (4.2, 3.4))
    sig = sig_table(de_all, fdr, lfc)
    g = (sig.assign(up=sig["logFC"] > 0)
            .groupby("cell_type")["up"].agg(["sum", "size"])
            .rename(columns={"sum": "n_up", "size": "n"}))
    g = g[g["n"] >= 3].nlargest(n_cell_types, "n").sort_values("n")
    g["frac"] = g["n_up"] / g["n"]

    lo, hi = [], []
    for n_up, n in zip(g["n_up"], g["n"]):
        ci = stats.binomtest(int(n_up), int(n)).proportion_ci(method="wilson")
        lo.append(ci.low); hi.append(ci.high)
    y = np.arange(len(g))
    ax.hlines(y, lo, hi, color="#666666", lw=1.0, zorder=1)
    ax.scatter(g["frac"], y, s=np.clip(g["n"] * 2.5, 12, 90),
               c=np.where(g["frac"] > 0.5, UP_COLOR, DOWN_COLOR), zorder=2, lw=0)
    ax.axvline(0.5, color="k", ls="--", lw=0.7, alpha=0.6)

    labels = [c.split(" ", 1)[-1] if shorten_labels else c for c in g.index]
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Fraction of DEGs up in HET", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    _despine(ax)

    n_up, n = int((sig["logFC"] > 0).sum()), len(sig)
    p = stats.binomtest(n_up, n, 0.5).pvalue
    print(f"Pooled: {n_up}/{n} DEGs up in HET ({n_up/n:.1%}), binomial p = {p:.3g}")
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Panels C-D — single publication volcano
# ─────────────────────────────────────────────────────────────────────────────
def panel_volcano(de_all, cell_type, ax=None, fdr=FDR_CUT, lfc=LFC_CUT, n_label=10,
                  label_genes=("Myt1l",), title=None, use_fdr_axis=True,
                  use_adjust_text=False, label_per_side=True, adjust_kwargs=None):
    """One volcano. -log10 FDR on y by default, since that is the axis your
    thresholds are actually defined on — a -log10 P axis invites the reader to
    read significance off a scale you did not use.

    `use_adjust_text` is off by default. adjustText optimises for non-overlap with
    no notion of which side of zero a gene sits on, so on a two-lobed volcano it
    will happily drag an up-gene's label across the midline and attach a long
    arrow to it. Fewer labels usually reads better than more labels repelled apart:
    try n_label=6 before turning it on.

    `label_per_side=True` splits n_label between the up and down lobes, so a
    lopsided cell type does not end up labelling one side only.
    """
    ax = _new_ax(ax, (3.2, 3.0))
    d = de_all[de_all["cell_type"] == cell_type].copy()
    if d.empty:
        warnings.warn(f"No rows for cell type '{cell_type}'.")
        return ax

    ycol = "FDR" if use_fdr_axis else "PValue"
    d["y"] = -np.log10(d[ycol].clip(lower=1e-300))
    hit = (d["FDR"] < fdr) & (d["logFC"].abs() >= lfc)

    ax.scatter(d.loc[~hit, "logFC"], d.loc[~hit, "y"], s=3.5, c="#D0D0D0", lw=0, rasterized=True)
    ax.scatter(d.loc[hit, "logFC"], d.loc[hit, "y"], s=11, lw=0,
               c=np.where(d.loc[hit, "logFC"] < 0, DOWN_COLOR, UP_COLOR))

    ax.axhline(-np.log10(fdr) if use_fdr_axis else
               -np.log10(d.loc[d["FDR"] < fdr, "PValue"].max() if hit.any() else 1),
               color="k", ls=":", lw=0.7, alpha=0.8)
    for x in (-lfc, lfc):
        ax.axvline(x, color="k", ls=":", lw=0.7, alpha=0.8)

    texts = []
    for g in label_genes:
        r = d[d["gene_symbol"] == g]
        if len(r):
            ax.scatter(r["logFC"], r["y"], s=38, facecolors="none",
                       edgecolors="k", lw=1.0, zorder=5)
            texts.append(ax.annotate(g, (r["logFC"].iloc[0], r["y"].iloc[0]),
                                     fontsize=7, fontweight="bold", style="italic",
                                     xytext=(4, 3), textcoords="offset points"))
    hits = d[hit]
    if label_per_side:
        half = max(1, n_label // 2)
        chosen = pd.concat([hits[hits["logFC"] > 0].nlargest(half, "y"),
                            hits[hits["logFC"] < 0].nlargest(n_label - half, "y")])
    else:
        chosen = hits.nlargest(n_label, "y")

    for _, r in chosen.iterrows():
        if r["gene_symbol"] in label_genes:
            continue
        # Nudge outward from the midline so a label never reads as belonging to
        # the opposite lobe.
        dx, ha = (3, "left") if r["logFC"] > 0 else (-3, "right")
        texts.append(ax.annotate(r["gene_symbol"], (r["logFC"], r["y"]), fontsize=6,
                                 style="italic", xytext=(dx, 2), ha=ha,
                                 textcoords="offset points", color="#222222"))

    if use_adjust_text:
        try:
            from adjustText import adjust_text
            kw = dict(only_move={"text": "y"}, force_text=(0.1, 0.25),
                      arrowprops=dict(arrowstyle="-", lw=0.4, color="#888"))
            kw.update(adjust_kwargs or {})
            adjust_text(texts, ax=ax, **kw)
        except ImportError:
            warnings.warn("adjustText not installed; labels left as placed.")

    ax.set_title(title or cell_type, fontsize=8)
    ax.set_xlabel("log$_2$FC (HET vs WT)", fontsize=8)
    ax.set_ylabel(f"-log$_{{10}}$ {'FDR' if use_fdr_axis else 'P'}", fontsize=8)
    ax.tick_params(labelsize=7)
    _despine(ax)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Regulator nomination — rebuild the gene set from the current results
# ─────────────────────────────────────────────────────────────────────────────
_TF_URL = "https://raw.githubusercontent.com/aertslab/pySCENIC/master/resources/mm_mgi_tfs.txt"


def load_tf_list(path="../doc/mm_mgi_tfs.txt", url=_TF_URL, cache=True):
    """Mouse TF symbols. Local file first, then `url`, because the cluster's egress
    is restricted and a panel that silently returns nothing when the network is down
    is worse than one that raises."""
    from pathlib import Path
    p = Path(path)
    if p.exists():
        return set(p.read_text().split())
    try:
        import urllib.request
        txt = urllib.request.urlopen(url, timeout=30).read().decode()
    except Exception as e:
        raise RuntimeError(
            f"No TF list at '{path}' and could not fetch it ({e}). Download "
            f"{url} once and place it beside this module.") from e
    if cache:
        p.write_text(txt)
    return set(txt.split())


def nominate_regulators(de_all, tf_list=None, n=12, fdr=FDR_CUT, lfc=LFC_CUT,
                        cell_types=None, min_cell_types=1, verbose=True):
    """Pick the regulator panel from the current DE results rather than a saved list.

    Ranked by (i) how many subclasses the gene is significant in, then (ii) its
    largest absolute effect. Recurrence is weighted first on purpose: a TF that
    moves in several independent subclasses is far more defensible than one large
    effect in a single deep cell type, which is exactly the failure mode a
    variable 4-batch dataset produces.

    Returns a DataFrame; the `gene_symbol` column is what to pass to
    `panel_e_tf_dotplot`. Nothing is hard-coded, so re-running after a
    reprocessing gives you the updated set.
    """
    tfs = set(tf_list) if tf_list is not None else load_tf_list()
    sig = sig_table(de_all, fdr, lfc)
    if cell_types is not None:
        sig = sig[sig["cell_type"].isin(cell_types)]
    sig = sig[sig["gene_symbol"].isin(tfs)]
    if sig.empty:
        warnings.warn("No TF passed the significance thresholds.")
        return pd.DataFrame(columns=["gene_symbol", "n_cell_types", "max_abs_lfc"])

    out = (sig.groupby("gene_symbol")
              .agg(n_cell_types=("cell_type", "nunique"),
                   max_abs_lfc=("logFC", lambda s: s.abs().max()),
                   mean_lfc=("logFC", "mean"),
                   min_FDR=("FDR", "min"),
                   cell_types=("cell_type", lambda s: "; ".join(sorted(set(s)))))
              .sort_values(["n_cell_types", "max_abs_lfc"], ascending=False)
              .reset_index())
    if verbose:
        print(f"{len(out)} TFs significant in >=1 subclass; "
              f"{(out['n_cell_types'] >= 2).sum()} in >=2.")
    return out[out["n_cell_types"] >= min_cell_types].head(n)


def nominate_recurrent_genes(de_all, n=15, fdr=FDR_CUT, lfc=LFC_CUT, exclude_tfs=False,
                             tf_list=None):
    """Same ranking without the TF restriction — the honest fallback if the TF hits
    are thin. A panel of recurrent DEGs is a real result; a panel of TFs padded out
    with single-cell-type hits to fill the grid is not."""
    sig = sig_table(de_all, fdr, lfc)
    if exclude_tfs:
        tfs = set(tf_list) if tf_list is not None else load_tf_list()
        sig = sig[~sig["gene_symbol"].isin(tfs)]
    return (sig.groupby("gene_symbol")
               .agg(n_cell_types=("cell_type", "nunique"),
                    max_abs_lfc=("logFC", lambda s: s.abs().max()),
                    mean_lfc=("logFC", "mean"),
                    min_FDR=("FDR", "min"),
                    cell_types=("cell_type", lambda s: "; ".join(sorted(set(s)))))
               .sort_values(["n_cell_types", "max_abs_lfc"], ascending=False)
               .head(n).reset_index())


# ─────────────────────────────────────────────────────────────────────────────
# Panel E — consolidated regulator dot plot (replaces the E-I bar wall)
# ─────────────────────────────────────────────────────────────────────────────
def panel_e_tf_dotplot(de_all, tf_genes=None, summary=None, cell_types=None,
                       n_cell_types=12, n_genes=12, fdr=FDR_CUT, lfc=LFC_CUT, ax=None,
                       region_order=None, shorten_labels=True):
    """logFC (colour) x -log10 FDR (size) for a curated regulator set.

    Uses the pseudobulk `de_all` statistics, NOT the single-cell Wilcoxon screen:
    Wilcoxon p-values over nuclei are pseudoreplicated within mouse and will be
    challenged. Keep the Wilcoxon screen upstream, as the thing that nominated
    `tf_genes`, and report pseudobulk statistics in the figure.
    """
    ax = _new_ax(ax, (6.0, 3.6))
    if tf_genes is None:
        tf_genes = nominate_regulators(de_all, n=n_genes, fdr=fdr, lfc=lfc)
    if isinstance(tf_genes, pd.DataFrame):
        tf_genes = tf_genes["gene_symbol"].tolist()
    tf_genes = list(tf_genes)
    if not tf_genes:
        warnings.warn("Empty regulator set — nothing to plot.")
        return ax

    if cell_types is None:
        # Top cell types by overall DEG burden, not only those where a TF is
        # significant — showing the non-significant context is the point of a dot
        # plot, and selecting on significance would make every dot a hit.
        sig = sig_table(de_all, fdr, lfc)
        cell_types = sig["cell_type"].value_counts().head(n_cell_types).index.tolist()
    if summary is not None and region_order is not None:
        reg = summary.set_index("subclass")["region"]
        cell_types = sorted(cell_types,
                            key=lambda c: (region_order.index(reg.get(c, "Other"))
                                           if reg.get(c, "Other") in region_order else 99, c))

    d = de_all[de_all["cell_type"].isin(cell_types) & de_all["gene_symbol"].isin(tf_genes)].copy()
    if d.empty:
        warnings.warn("None of `tf_genes` were tested in the selected cell types.")
        return ax

    gene_order = [g for g in tf_genes if g in set(d["gene_symbol"])]
    xi = {c: i for i, c in enumerate(cell_types)}
    yi = {g: i for i, g in enumerate(gene_order)}
    d["x"] = d["cell_type"].map(xi)
    d["y"] = d["gene_symbol"].map(yi)
    d["size"] = np.clip(-np.log10(d["FDR"].clip(lower=1e-30)) * 22, 4, 150)

    vmax = float(np.nanmax(np.abs(d["logFC"])))
    sc = ax.scatter(d["x"], d["y"], s=d["size"], c=d["logFC"], cmap=GENO_CMAP,
                    norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
                    edgecolors="none")
    hits = d[(d["FDR"] < fdr) & (d["logFC"].abs() >= lfc)]
    ax.scatter(hits["x"], hits["y"], s=hits["size"], facecolors="none",
               edgecolors="k", lw=0.8, zorder=4)

    labels = [c.split(" ", 1)[-1] if shorten_labels else c for c in cell_types]
    ax.set_xticks(range(len(cell_types)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(gene_order)))
    ax.set_yticklabels(gene_order, fontsize=7, style="italic")
    ax.set_xlim(-0.6, len(cell_types) - 0.4)
    ax.set_ylim(-0.6, len(gene_order) - 0.4)
    ax.grid(color="#EEEEEE", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = ax.figure.colorbar(sc, ax=ax, fraction=0.02, pad=0.02)
    cb.set_label("log$_2$FC", fontsize=7); cb.ax.tick_params(labelsize=6)
    for v in (0.05, 0.01, 0.001):
        ax.scatter([], [], s=np.clip(-np.log10(v) * 22, 4, 150), c="#888888",
                   label=f"FDR {v}")
    ax.legend(frameon=False, fontsize=6, loc="upper left",
              bbox_to_anchor=(1.10, 1.0), labelspacing=1.1, title="", borderpad=0.8)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Panel F — per-mouse expression for individual genes
# ─────────────────────────────────────────────────────────────────────────────
def adjusted_logcpm(counts_gxs, meta, gene, cell_type, covariates=DE_COVARIATES,
                    prior_count=1.0, min_cells=DE_MIN_CELLS):
    """log2 CPM for one gene x cell type with the DE model's nuisance terms removed.

    The design is built by `pseudobulk_de` itself (same dummy coding, same within-
    subclass z-scoring of continuous covariates such as tech_pc1, same rare-level
    collapse and rank fallback), on the same pseudosamples the model kept
    (`n_cells >= min_cells`; pass 0 to draw every mouse). The fit includes genotype;
    only the covariate terms are subtracted, centered so the grand mean is unchanged.
    That is limma's removeBatchEffect(design=) logic: with balanced categorical
    covariates it equals regressing the covariates alone, but a continuous covariate
    is never exactly balanced across genotypes, and fitting it without genotype would
    let it absorb part of the difference the panel is there to show.

    Display only. The model is a negative-binomial GLM with TMM offsets; this is OLS on
    log CPM, so read P and FDR from `de_all`, never from these points.
    """
    cols = meta.index[meta["cell_type"] == cell_type]
    cols = [c for c in cols if c in counts_gxs.columns]
    if not cols:
        raise ValueError(f"No pseudosamples for cell type '{cell_type}'.")
    if gene not in counts_gxs.index:
        raise ValueError(f"Gene '{gene}' not in counts_gxs.")

    m = meta.loc[cols].copy()
    if min_cells:
        m = m[m["n_cells"] >= min_cells]
        if m.empty:
            raise ValueError(f"No pseudosamples of '{cell_type}' with >= {min_cells} cells.")
    cols = list(m.index)

    missing = [c for c in covariates if c not in m.columns]
    if missing:
        warnings.warn(
            f"covariates {missing} are not in meta and were NOT adjusted for. If "
            f"'tech_pc1' is missing, meta predates notebook 01 step 4c: reload "
            f"pseudobulk_metadata.csv after rerunning it.")

    lib = counts_gxs[cols].sum(axis=0).astype(float)
    y = np.log2((counts_gxs.loc[gene, cols].astype(float) + prior_count)
                / (lib + 2 * prior_count) * 1e6)

    design, coef_idx, names, _, used = pb._get_full_rank_design(
        m, covariates=[c for c in covariates if c in m.columns], verbose=False)
    if design is not None and coef_idx > 1:
        beta, *_ = np.linalg.lstsq(design, y.values, rcond=None)
        nuis = design[:, 1:coef_idx]
        y = pd.Series(y.values - (nuis - nuis.mean(axis=0)) @ beta[1:coef_idx], index=cols)
    else:
        warnings.warn(f"No usable covariates for '{cell_type}'; plotting raw logCPM.")

    out = m[["sample", "genotype", "n_cells"]].copy()
    out["logCPM_adj"] = y
    out.attrs["covariates_used"] = "+".join(used) if design is not None else "none"
    return out


def panel_f_gene_bars(counts_gxs, meta, genes, cell_types, de_all=None, axes=None,
                      genotype_order=("WT", "HET"), covariates=DE_COVARIATES,
                      figsize_per=(1.5, 2.2), min_cells=DE_MIN_CELLS):
    """Per-mouse adjusted logCPM, one small panel per (gene, cell_type) pair.

    Bars are group means with 95% CI; every mouse the model used is drawn (a mouse
    with fewer than `min_cells` nuclei of that subclass was not in the test, so it is
    not in the panel either). With n=16 per genotype there is no reason to hide the
    points, and a reviewer who cannot see them will assume the worst. Significance is
    annotated from `de_all` (the pseudobulk model), never recomputed here — a t-test
    on these points would ignore the covariates.
    """
    pairs = list(zip(genes, cell_types)) if len(genes) == len(cell_types) \
        else [(g, c) for c in cell_types for g in genes]
    if axes is None:
        fig, axes = plt.subplots(1, len(pairs), squeeze=False,
                                 figsize=(figsize_per[0] * len(pairs), figsize_per[1]))
        axes = axes.ravel()
    axes = np.atleast_1d(axes).ravel()

    rng = np.random.default_rng(0)
    for ax, (gene, ct) in zip(axes, pairs):
        df = adjusted_logcpm(counts_gxs, meta, gene, ct, covariates=covariates,
                             min_cells=min_cells)
        order = [g for g in genotype_order if g in set(df["genotype"])]
        # Mean + 95% CI crossbar rather than a bar: these are log2 values, so a bar
        # would either start at an arbitrary baseline or be truncated, and a
        # truncated bar is the first thing a reviewer circles.
        for i, gt in enumerate(order):
            v = df.loc[df["genotype"] == gt, "logCPM_adj"].values
            col = GENO_PAL.get(gt, "#777777")
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=11,
                       facecolors="none", edgecolors=col, lw=0.7, zorder=2)
            ax.hlines(v.mean(), i - 0.26, i + 0.26, color=col, lw=1.8, zorder=3)
            if len(v) > 1:
                ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                ax.vlines(i, v.mean() - ci, v.mean() + ci, color=col, lw=1.1, zorder=3)

        if de_all is not None:
            r = de_all[(de_all["gene_symbol"] == gene) & (de_all["cell_type"] == ct)]
            if len(r):
                fdr_v = float(r["FDR"].iloc[0])
                star = "***" if fdr_v < 0.001 else "**" if fdr_v < 0.01 else \
                       "*" if fdr_v < 0.05 else "†" if fdr_v < 0.10 else "n.s."
                top = df["logCPM_adj"].max()
                rngv = np.ptp(df["logCPM_adj"]) or 1.0
                ax.plot([0, 1], [top + rngv * 0.12] * 2, color="k", lw=0.8)
                ax.text(0.5, top + rngv * 0.16, star, ha="center", va="bottom", fontsize=8)
                ax.set_ylim(top=top + rngv * 0.42)

        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, fontsize=7)
        ax.set_title(gene, fontsize=8, style="italic")
        if ax is axes[0]:
            ax.set_ylabel("adj. log$_2$ CPM", fontsize=7)
        ax.set_xlim(-0.55, len(order) - 0.45)
        ax.tick_params(axis="y", labelsize=6.5)
        _despine(ax)
    for ax in axes[len(pairs):]:
        ax.set_visible(False)
    return axes


# ─────────────────────────────────────────────────────────────────────────────
# Supplement — the power control panel A implicitly claims
# ─────────────────────────────────────────────────────────────────────────────
def _perm_column(df):
    """Resolve the DEG-count column of a pb.permutation_null() result."""
    for c in ("n_deg", "n_sig", "n_sig_fdr05"):
        if c in df.columns:
            return c
    numeric = [c for c in df.columns if c != "perm"
               and pd.api.types.is_numeric_dtype(df[c])]
    if not numeric:
        raise ValueError(f"No DEG-count column found in {list(df.columns)}.")
    warnings.warn(f"Guessing '{numeric[-1]}' as the permutation DEG-count column.")
    return numeric[-1]


def supp_power_control(de_all, meta, fdr=FDR_CUT, lfc=LFC_CUT, ax=None,
                       annotate_top=6, perm_null=None):
    """DEG count vs. sequencing depth per cell type, on log axes with Spearman rho.

    This is the panel that decides whether panel A is biology. If rho is high, the
    ranking in A is a depth ranking and needs to be presented as such; if it is low,
    say so in the legend and the objection is closed before it is raised.

    `perm_null` is optional: pass one pb.permutation_null() frame for a global
    reference line, or {cell_type: frame} to mark each permuted cell type at its own
    depth. The per-cell-type form is the more informative one, since the null itself
    scales with depth.
    """
    ax = _new_ax(ax, (3.6, 3.0))
    sig = sig_table(de_all, fdr, lfc)
    n_deg = sig.groupby("cell_type").size()
    depth = meta.groupby("cell_type", observed=True)["n_cells"].median()

    d = pd.DataFrame({"n_cells": depth}).join(
        n_deg.rename("n_deg")).fillna({"n_deg": 0})
    d = d[d["n_cells"] > 0]

    ax.scatter(d["n_cells"], d["n_deg"] + 0.5, s=20, alpha=0.7,
               c=np.where(d["n_deg"] > 0, "#555555", "#CCCCCC"), lw=0)

    if isinstance(perm_null, dict):
        for ct, df in perm_null.items():
            if ct not in d.index:
                warnings.warn(f"'{ct}' not in meta; skipping its null.")
                continue
            v = df[_perm_column(df)].values
            x = d.loc[ct, "n_cells"]
            ax.vlines(x, np.percentile(v, 10) + 0.5, np.percentile(v, 90) + 0.5,
                      color=UP_COLOR, lw=2.0, alpha=0.85, zorder=3)
            ax.scatter([x], [np.median(v) + 0.5], marker="_", s=90,
                       color=UP_COLOR, zorder=4)
        ax.scatter([], [], marker="_", s=90, color=UP_COLOR,
                   label="permuted null (10-90%)")
        ax.legend(frameon=False, fontsize=6, loc="upper left")
    elif perm_null is not None and len(perm_null):
        v = perm_null[_perm_column(perm_null)].values
        ax.axhline(np.median(v) + 0.5, color=UP_COLOR, ls="--", lw=0.9)
        ax.text(0.98, 0.04, "permuted median", transform=ax.transAxes, ha="right",
                fontsize=6, color=UP_COLOR)

    rho, p = stats.spearmanr(d["n_cells"], d["n_deg"])
    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("median cells / pseudosample", fontsize=8)
    ax.set_ylabel("DEGs (+0.5)", fontsize=8)
    ax.set_title(f"Spearman $\\rho$ = {rho:+.2f}, p = {p:.2g}", fontsize=8)
    ax.tick_params(labelsize=7)
    for ct, row in d.nlargest(annotate_top, "n_deg").iterrows():
        ax.annotate(ct.split(" ", 1)[-1], (row["n_cells"], row["n_deg"] + 0.5),
                    fontsize=5.5, xytext=(3, 2), textcoords="offset points")
    _despine(ax)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────────────
def set_publication_style(font="Arial", base_size=7):
    """Call once before building panels.

    svg.fonttype="none" is the important line: it leaves labels as <text> elements
    that Inkscape can select and retype. The default converts them to <path>
    outlines, which look identical but cannot be edited or restyled. pdf/ps
    fonttype 42 is set too, for the rare case a journal demands PDF.
    """
    import matplotlib as mpl
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": [font, "DejaVu Sans"],
        "font.size": base_size,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "savefig.transparent": True,
        "figure.dpi": 110,
    })


def save_panel(ax_or_fig, name, outdir=None, formats=("svg", "png"),
               dpi=600, transparent=True, width=None, height=None):
    """Save one panel as SVG (+ a PNG for quick viewing). `outdir` defaults to
    res/figures/fig2_panels.

    Pass the object the panel function returned; a bare Axes is resolved to its
    parent Figure so colorbars and legends outside the Axes are not clipped away.
    `width`/`height` in inches resize before saving, which is easier than fighting
    the layout after the fact.
    """
    fig = ax_or_fig.figure if hasattr(ax_or_fig, "figure") else ax_or_fig
    if width or height:
        w, h = fig.get_size_inches()
        fig.set_size_inches(width or w, height or h)
    out = Path(outdir) if outdir is not None else FIG_ROOT / "fig2_panels"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out / f"{name}.{fmt}"
        # svg.fonttype="none" (set in set_publication_style) keeps text as <text>
        # elements, so Inkscape can select and re-edit labels rather than
        # receiving them as <path> outlines.
        fig.savefig(p, format=fmt, dpi=dpi, bbox_inches="tight",
                    pad_inches=0.02, transparent=transparent)
        paths.append(p)
    print("  " + "  ".join(str(p) for p in paths))
    return paths


def save_all_panels(summary, de_all, counts_gxs=None, meta=None,
                    volcano_cell_types=("016 CA1-ProS Glut",),
                    dotplot_genes=None, highlight=None,
                    outdir=None, formats=("svg", "png")):
    """Rebuild every panel as its own figure and write it out (res/figures/fig2_panels
    unless `outdir` is given).

    Panels are regenerated rather than pulled off an assembled figure, so each one
    gets its own canvas and none of them inherit a gridspec's cramped size.
    """
    set_publication_style()
    save_panel(panel_a_deg_counts(summary), "A_deg_counts", outdir, formats)
    save_panel(panel_b_alt_direction(de_all), "B_up_fraction", outdir, formats)
    save_panel(panel_b_effect_heatmap(de_all), "C_effect_heatmap", outdir, formats)
    for i, ct in enumerate(volcano_cell_types):
        tag = ct.split(" ", 1)[-1].replace("/", "-").replace(" ", "_")
        save_panel(panel_volcano(de_all, ct), f"D{i+1}_volcano_{tag}", outdir, formats)
    if dotplot_genes is not None:
        save_panel(panel_e_tf_dotplot(de_all, dotplot_genes, summary=summary),
                   "E_recurrent_dotplot", outdir, formats)
    if highlight and counts_gxs is not None and meta is not None:
        for gene, ct in highlight:
            axes = panel_f_gene_bars(counts_gxs, meta, [gene], [ct], de_all=de_all,
                                     figsize_per=(1.6, 2.2))
            tag = ct.split(" ", 1)[-1].replace("/", "-").replace(" ", "_")
            save_panel(axes[0], f"F_{gene}_{tag}", outdir, formats)
    if meta is not None:
        save_panel(supp_power_control(de_all, meta), "S_power_control", outdir, formats)


# ─────────────────────────────────────────────────────────────────────────────
# Assembly
# ─────────────────────────────────────────────────────────────────────────────
def assemble_figure2(summary, de_all, counts_gxs, meta, volcano_cell_types,
                     tf_genes=None, highlight=None, figsize=(14, 12)):
    """Draft layout. Panel sizes will need tuning once real content is in.

    `highlight` : list of (gene, cell_type) for panel F.
    """
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.35, 0.95],
                          hspace=0.55, wspace=0.9)

    panels = [
        panel_a_deg_counts(summary, ax=fig.add_subplot(gs[0, 0:3])),
        panel_b_alt_direction(de_all, ax=fig.add_subplot(gs[0, 3:6])),
        panel_b_effect_heatmap(de_all, ax=fig.add_subplot(gs[1, 0:2])),
    ]
    for i, ct in enumerate(volcano_cell_types[:2]):
        panels.append(panel_volcano(de_all, ct, ax=fig.add_subplot(gs[1, 2 + i * 2:4 + i * 2])))
    panels.append(panel_e_tf_dotplot(de_all, tf_genes, summary=summary,
                                     ax=fig.add_subplot(gs[2, 0:4])))
    if highlight:
        axes = [fig.add_subplot(gs[2, 4 + i]) for i in range(min(2, len(highlight)))]
        panels += list(panel_f_gene_bars(
            counts_gxs, meta,
            [g for g, _ in highlight[:2]], [c for _, c in highlight[:2]],
            de_all=de_all, axes=axes))

    # Label only the panel axes — fig.axes also contains the colorbars.
    for ax, lab in zip(panels, "ABCDEFGHIJ"):
        ax.text(-0.14, 1.06, lab, transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="bottom", ha="right")
    return fig