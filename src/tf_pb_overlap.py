"""
tf_pb_overlap.py
────────────────
Quantify and visualise overlaps between:
  • Pseudobulk DEGs      (edgeR/edgePython, HET vs WT)
  • Wilcoxon TF-screen   (signed rank test on pseudo-activities)

Three main entry points
─────────────────────────────────────────────────────────────────────────────
  compute_overlap_stats()   → per-cell-type DataFrame of overlap metrics
  plot_overlap_overview()   → 3-panel horizontal bar chart summary
  run_all_region_upsets()   → one UpSet plot per brain region
  plot_region_upset()       → UpSet for a single region (called by the above)

Typical notebook usage
─────────────────────────────────────────────────────────────────────────────
    from tf_pb_overlap import (
        compute_overlap_stats,
        plot_overlap_overview,
        run_all_region_upsets,
    )

    # 1. Quantify overlaps
    overlap_df = compute_overlap_stats(de_all, tf_de_screen, summary_df=summary)
    overlap_df.to_csv('../res/tf_pb_overlap_stats.csv', index=False)

    # 2. Overview bar chart
    plot_overlap_overview(overlap_df, top_n=40)

    # 3. UpSet plots — all major regions
    run_all_region_upsets(summary, de_all, tf_de_screen, direction='both')

Requirements
────────────
    pip install upsetplot    # tested with 0.6 – 0.9
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from upsetplot import UpSet, from_memberships
    _HAS_UPSET = True
except ImportError:
    _HAS_UPSET = False
    warnings.warn(
        "upsetplot is not installed – UpSet plots will be skipped.\n"
        "Install with:  pip install upsetplot",
        ImportWarning,
        stacklevel=2,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Default thresholds  (override via keyword arguments)
# ─────────────────────────────────────────────────────────────────────────────
_PB_FDR  = 0.10   # pseudobulk FDR
_PB_LFC  = 0.25   # pseudobulk |logFC|
_TF_FDR  = 0.01   # Wilcoxon TF-screen FDR
_TOP_N   = 6      # max subclasses per region in UpSet plots

# Region colour palette (viridis-inspired + extras)
REGION_COLORS: Dict[str, str] = {
    "Cortex":       "#3B4A8C",
    "Hippocampus":  "#2A788E",
    "Striatum":     "#1FA187",
    "Amygdala":     "#44BF70",
    "Hypothalamus": "#A0CF63",
    "Thalamus":     "#F4A261",
    "Brainstem":    "#D62728",
    "Olfactory Bulb": "#9467BD",
    "Other":        "#AAAAAA",
    "Unknown":      "#CCCCCC",
}

# Canonical order for region-level display
REGION_ORDER: List[str] = [
    "Cortex", "Hippocampus", "Striatum", "Amygdala",
    "Hypothalamus", "Thalamus", "Brainstem", "Olfactory Bulb",
]


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _norm_tf_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Coerce tf_de_screen to canonical column names:
        names | logfoldchanges | pvals_adj | subclass_name
    Mirrors _normalise_tf_screen() in the main notebook.
    """
    df = df.copy()
    renames: Dict[str, str] = {}
    for alt in ("adj_p_val", "FDR", "padj"):
        if alt in df.columns and "pvals_adj" not in df.columns:
            renames[alt] = "pvals_adj"
    for alt in ("logFC", "log2FC", "lfc"):
        if alt in df.columns and "logfoldchanges" not in df.columns:
            renames[alt] = "logfoldchanges"
    for alt in ("cell_type", "cluster", "group"):
        if alt in df.columns and "subclass_name" not in df.columns:
            renames[alt] = "subclass_name"
    for alt in ("gene", "Gene", "gene_symbol", "feature"):
        if alt in df.columns and "names" not in df.columns:
            renames[alt] = "names"
    return df.rename(columns=renames)


def _sig_pb(de_all: pd.DataFrame, fdr: float, lfc: float) -> pd.DataFrame:
    """Return filtered pseudobulk DE table."""
    mask = (de_all["FDR"] <= fdr) & (de_all["logFC"].abs() >= lfc)
    return de_all[mask].copy()


def _sig_tf(tf_df: pd.DataFrame, fdr: float) -> pd.DataFrame:
    """Return filtered TF-screen table with canonical columns."""
    tf = _norm_tf_cols(tf_df)
    missing = [c for c in ("pvals_adj", "names", "subclass_name") if c not in tf.columns]
    if missing:
        raise ValueError(
            f"tf_de_screen is missing columns after normalisation: {missing}.\n"
            f"Available columns: {tf.columns.tolist()}"
        )
    return tf[tf["pvals_adj"] <= fdr].copy()


def _short_name(s: str, n: int = 3) -> str:
    """
    Abbreviate an Allen-style subclass name.
    '028 IT Rorb L4 Glut'  →  'Rorb L4 Glut'  (n=3)
    '136 HY GABA'           →  'HY GABA'        (n=2)
    """
    tokens = str(s).split()
    return " ".join(tokens[-n:]) if len(tokens) > n else str(s)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Per-cell-type overlap table
# ─────────────────────────────────────────────────────────────────────────────

def compute_overlap_stats(
    de_all: pd.DataFrame,
    tf_de_screen: pd.DataFrame,
    summary_df: Optional[pd.DataFrame] = None,
    pb_fdr: float = _PB_FDR,
    pb_lfc: float = _PB_LFC,
    tf_fdr: float = _TF_FDR,
) -> pd.DataFrame:
    """
    For every cell type with pseudobulk DE results, compute overlap metrics
    against the Wilcoxon TF-screen.

    Columns in the returned DataFrame
    ──────────────────────────────────
    cell_type         Allen-style subclass name
    region            brain region (if summary_df provided)
    n_pb_DEGs         total significant pseudobulk DEGs
    n_pb_up           up-regulated pseudobulk DEGs
    n_pb_down         down-regulated pseudobulk DEGs
    n_sig_TFs         TFs significant in Wilcoxon screen (any direction)
    n_tf_up           Wilcoxon-sig TFs up in HET
    n_tf_down         Wilcoxon-sig TFs down in HET
    n_overlap_any     genes significant in BOTH assays (any direction)
    n_overlap_up      concordant up overlaps
    n_overlap_down    concordant down overlaps
    pct_pb_are_TF     % of pb DEGs that also appear in TF screen
    pct_TFs_in_pb     % of TF-screen hits that also are pb DEGs
    overlap_genes     semicolon-joined gene names in n_overlap_any

    Parameters
    ──────────
    summary_df : output of build_subclass_summary_table; adds 'region' column.
    """
    spb = _sig_pb(de_all, pb_fdr, pb_lfc)
    stf = _sig_tf(tf_de_screen, tf_fdr)
    has_lfc = "logfoldchanges" in stf.columns

    rows = []
    for ct in sorted(spb["cell_type"].unique()):
        pb_up   = set(spb.query("cell_type == @ct and logFC > 0")["gene_symbol"])
        pb_down = set(spb.query("cell_type == @ct and logFC < 0")["gene_symbol"])
        pb_all  = pb_up | pb_down

        ct_tf   = stf[stf["subclass_name"] == ct]
        if has_lfc and len(ct_tf):
            tf_up   = set(ct_tf.query("logfoldchanges > 0")["names"])
            tf_down = set(ct_tf.query("logfoldchanges < 0")["names"])
        else:
            tf_up = tf_down = set()
        tf_all = set(ct_tf["names"]) if len(ct_tf) else set()

        ov_any  = pb_all  & tf_all
        ov_up   = pb_up   & tf_up
        ov_down = pb_down & tf_down

        rows.append(dict(
            cell_type       = ct,
            n_pb_DEGs       = len(pb_all),
            n_pb_up         = len(pb_up),
            n_pb_down       = len(pb_down),
            n_sig_TFs       = len(tf_all),
            n_tf_up         = len(tf_up),
            n_tf_down       = len(tf_down),
            n_overlap_any   = len(ov_any),
            n_overlap_up    = len(ov_up),
            n_overlap_down  = len(ov_down),
            pct_pb_are_TF   = round(100 * len(ov_any) / len(pb_all),  1) if pb_all else 0.0,
            pct_TFs_in_pb   = round(100 * len(ov_any) / len(tf_all),  1) if tf_all else 0.0,
            overlap_genes   = "; ".join(sorted(ov_any)) if ov_any else "—",
        ))

    df = (pd.DataFrame(rows)
            .sort_values("n_overlap_any", ascending=False)
            .reset_index(drop=True))

    if summary_df is not None and "region" in summary_df.columns:
        rmap = summary_df.set_index("subclass")["region"].to_dict()
        df.insert(1, "region", df["cell_type"].map(rmap).fillna("Unknown"))

    # Stash thresholds as metadata for downstream labelling
    df.attrs.update(pb_fdr=pb_fdr, pb_lfc=pb_lfc, tf_fdr=tf_fdr)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Overview 3-panel bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_overlap_overview(
    overlap_df: pd.DataFrame,
    top_n: int = 40,
    sort_by: str = "n_pb_DEGs",
    out_path: Optional[str] = "../res/tf_pb_overlap_overview.png",
    figsize_scale: float = 0.32,
) -> plt.Figure:
    """
    Three-panel horizontal bar chart:
      panel 1 – pseudobulk DEGs (up + down stacked)
      panel 2 – Wilcoxon TF-screen hits (up + down stacked)
      panel 3 – overlap (any direction)

    Bars are colour-coded by brain region if 'region' column is present.

    Parameters
    ──────────
    top_n      : how many cell types to show (ranked by sort_by)
    sort_by    : column to rank by (default 'n_pb_DEGs')
    out_path   : save path; pass None to skip saving
    """
    has_region = "region" in overlap_df.columns
    pb_fdr = overlap_df.attrs.get("pb_fdr", _PB_FDR)
    pb_lfc = overlap_df.attrs.get("pb_lfc", _PB_LFC)
    tf_fdr = overlap_df.attrs.get("tf_fdr", _TF_FDR)

    df = (overlap_df
          .nlargest(top_n, sort_by)
          .sort_values(sort_by, ascending=True)
          .copy())
    df["short"] = df["cell_type"].apply(lambda x: _short_name(x, 3))

    face_colors = (df["region"].map(REGION_COLORS).fillna("#AAAAAA").tolist()
                   if has_region else ["#2A788E"] * len(df))

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, max(5, len(df) * figsize_scale)),
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05)

    # ── Panel 1: pseudobulk DEGs ─────────────────────────────────────────────
    ax = axes[0]
    ax.barh(df["short"], df["n_pb_up"],   color="#7AD151", height=0.72,
            label="Up in HET")
    ax.barh(df["short"], df["n_pb_down"], left=df["n_pb_up"],
            color="#2A788E", height=0.72, label="Down in HET")
    ax.set_title(f"Pseudobulk DEGs\nFDR≤{pb_fdr}, |logFC|≥{pb_lfc}", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    # ── Panel 2: Wilcoxon TF-screen ──────────────────────────────────────────
    ax = axes[1]
    ax.barh(df["short"], df["n_tf_up"],   color="#FDAE6B", height=0.72,
            label="TF up in HET")
    ax.barh(df["short"], df["n_tf_down"], left=df["n_tf_up"],
            color="#E6550D", height=0.72, label="TF down in HET")
    ax.set_title(f"Wilcoxon TF-screen hits\nFDR≤{tf_fdr}", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    # ── Panel 3: overlap ─────────────────────────────────────────────────────
    ax = axes[2]
    bars = ax.barh(df["short"], df["n_overlap_any"],
                   color=face_colors, height=0.72)
    # Annotate % of pb DEGs
    for i, (_, row) in enumerate(df.iterrows()):
        pct = row["pct_pb_are_TF"]
        ax.text(row["n_overlap_any"] + 0.15, i,
                f"{pct:.0f}%", va="center", ha="left", fontsize=7, color="#555")
    ax.set_title(f"Overlap\n(% of pb DEGs that are TF hits)", fontsize=10)

    # ── Shared formatting ────────────────────────────────────────────────────
    for ax in axes:
        ax.set_xlabel("# genes", fontsize=9)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=4))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)

    # Region legend on rightmost panel
    if has_region:
        unique_regions = df["region"].dropna().unique()
        patches = [mpatches.Patch(color=REGION_COLORS.get(r, "#AAAAAA"), label=r)
                   for r in REGION_ORDER if r in unique_regions]
        axes[2].legend(handles=patches, loc="lower right", fontsize=7,
                       frameon=False, title="Region", title_fontsize=8)

    fig.suptitle(
        f"Pseudobulk DEG × Wilcoxon TF-screen overlap — top {len(df)} subclasses",
        fontsize=12, y=1.01,
    )
    fig.tight_layout()

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved: {out_path}")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3a.  UpSet helper: build the per-gene membership frame
# ─────────────────────────────────────────────────────────────────────────────

def _build_upset_frame(
    gene_sets: Dict[str, set],
    tf_genes: set,
) -> pd.DataFrame:
    """
    Build a DataFrame for upsetplot.UpSet.

    Index   : boolean MultiIndex (one level per subclass in gene_sets)
    Columns : 'is_tf'  (bool – True if gene is a TF-screen hit)
              'gene'   (str  – gene symbol, for inspection)

    Only genes present in at least one set are included.
    """
    all_genes = sorted(set.union(*gene_sets.values()))
    set_names = list(gene_sets.keys())

    data: Dict[str, np.ndarray] = {
        sn: np.array([g in gene_sets[sn] for g in all_genes], dtype=bool)
        for sn in set_names
    }
    data["is_tf"] = np.array([g in tf_genes for g in all_genes], dtype=bool)
    data["gene"]  = np.array(all_genes)

    df = pd.DataFrame(data, index=all_genes)
    # Paranoia: keep only genes in ≥1 set
    df = df[df[set_names].any(axis=1)]
    return df.set_index(set_names)


def _build_simple_upset(gene_sets: Dict[str, set]):
    """
    Fallback: build a plain upsetplot Series (no extra columns).
    Works with all upsetplot versions.
    """
    all_genes = sorted(set.union(*gene_sets.values()))
    memberships = [
        [ct for ct, gs in gene_sets.items() if gene in gs]
        for gene in all_genes
    ]
    return from_memberships(memberships, data=all_genes)


# ─────────────────────────────────────────────────────────────────────────────
# 3b.  UpSet plot for a single region
# ─────────────────────────────────────────────────────────────────────────────

def plot_region_upset(
    region: str,
    summary_df: pd.DataFrame,
    de_all: pd.DataFrame,
    tf_de_screen: pd.DataFrame,
    pb_fdr: float = _PB_FDR,
    pb_lfc: float = _PB_LFC,
    tf_fdr: float = _TF_FDR,
    top_n: int = _TOP_N,
    min_degs: int = 5,
    min_intersection_size: int = 1,
    direction: str = "both",
    short_name_tokens: int = 3,
    out_dir: str = "../res",
) -> Optional[plt.Figure]:
    """
    UpSet plot for one brain region.

    For the top-N subclasses (by nDEGs_total), DEG sets are compared.
    Each bar height = number of genes in that intersection.
    An orange strip plot below shows how many genes in each intersection
    are also Wilcoxon TF-screen hits.

    Parameters
    ──────────
    region                : brain region label (matches summary_df['region'])
    summary_df            : output of build_subclass_summary_table
    de_all                : pseudobulk DE results
    tf_de_screen          : Wilcoxon TF-screen results
    pb_fdr / pb_lfc       : pseudobulk significance thresholds
    tf_fdr                : TF-screen significance threshold
    top_n                 : max subclasses to include (ranked by nDEGs_total)
    min_degs              : skip subclasses with fewer than this many DEGs
    min_intersection_size : hide UpSet bars with fewer genes (reduces clutter)
    direction             : 'up', 'down', or 'both' (which DEGs to use)
    short_name_tokens     : how many trailing tokens to keep in subclass labels
    out_dir               : directory for saved PNG

    Returns
    ───────
    matplotlib Figure, or None if plotting was skipped.
    """
    if not _HAS_UPSET:
        print("upsetplot not installed – run: pip install upsetplot")
        return None

    # ── Select top subclasses ────────────────────────────────────────────────
    region_rows = summary_df[summary_df["region"] == region]
    if region_rows.empty:
        print(f"  No subclasses found for region '{region}'")
        return None

    top_sc = (region_rows
              .nlargest(top_n, "nDEGs_total")
              .query("nDEGs_total >= @min_degs")
              ["subclass"]
              .tolist())

    if len(top_sc) < 2:
        print(f"  '{region}': fewer than 2 subclasses with ≥{min_degs} DEGs – skipping")
        return None

    # ── Build per-subclass gene sets ─────────────────────────────────────────
    spb = _sig_pb(de_all, pb_fdr, pb_lfc)
    tf_genes = set(_sig_tf(tf_de_screen, tf_fdr)["names"])

    gene_sets: Dict[str, set] = {}
    for ct in top_sc:
        ct_de = spb[spb["cell_type"] == ct]
        if direction == "up":
            genes = set(ct_de[ct_de["logFC"] > 0]["gene_symbol"])
        elif direction == "down":
            genes = set(ct_de[ct_de["logFC"] < 0]["gene_symbol"])
        else:
            genes = set(ct_de["gene_symbol"])

        if genes:
            label = _short_name(ct, short_name_tokens)
            gene_sets[label] = genes

    if len(gene_sets) < 2:
        print(f"  '{region}': not enough non-empty gene sets after filtering")
        return None

    n_unique = len(set.union(*gene_sets.values()))
    dir_label = {"up": "Up in HET", "down": "Down in HET", "both": "All sig DEGs"}[direction]

    # ── Attempt full DataFrame UpSet (upsetplot ≥ 0.6) ──────────────────────
    fig = None
    try:
        frame = _build_upset_frame(gene_sets, tf_genes)

        upset = UpSet(
            frame,
            sort_by="cardinality",
            sort_categories_by="-input",
            show_counts="%d",
            show_setsize=True,
            min_subset_size=min_intersection_size,
            totals_plot_elements=3,
        )
        upset.add_catplot(
            value="is_tf",
            kind="sum",
            color="#F4A261",
            label="TF-screen hits",
        )
        dict_axes = upset.plot()
        fig = plt.gcf()

        # Try labelling the TF-count axis (key varies by version)
        for key in ("extra0", "extras", "catplot0"):
            if key in dict_axes:
                try:
                    ax_tf = dict_axes[key]
                    if hasattr(ax_tf, "set_ylabel"):
                        ax_tf.set_ylabel("TF hits", fontsize=8)
                except Exception:
                    pass
                break

    except Exception as exc:
        warnings.warn(
            f"  Full UpSet failed for '{region}' ({exc}); "
            "falling back to simple UpSet without TF annotation."
        )
        # ── Fallback: simple UpSet ────────────────────────────────────────
        try:
            data = _build_simple_upset(gene_sets)
            upset = UpSet(
                data,
                sort_by="cardinality",
                show_counts=True,
                min_subset_size=min_intersection_size,
            )
            upset.plot()
            fig = plt.gcf()
        except Exception as exc2:
            print(f"  UpSet completely failed for '{region}': {exc2}")
            return None

    # ── Annotate & save ──────────────────────────────────────────────────────
    tf_overlap_n = len(set.union(*gene_sets.values()) & tf_genes)
    plt.suptitle(
        f"{region}  ·  {dir_label}  ·  top {len(gene_sets)} subclasses\n"
        f"{n_unique} unique genes  |  {tf_overlap_n} are TF-screen hits  |  "
        f"pb FDR≤{pb_fdr}, |logFC|≥{pb_lfc}  ·  TF FDR≤{tf_fdr}",
        fontsize=10,
        y=1.03,
    )

    out_path = (
        Path(out_dir)
        / f"upset_{region.replace(' ', '_').replace('/', '_')}"
          f"_{direction}_top{len(gene_sets)}.png"
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.show()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Run UpSet plots for all (or selected) regions
# ─────────────────────────────────────────────────────────────────────────────

def run_all_region_upsets(
    summary_df: pd.DataFrame,
    de_all: pd.DataFrame,
    tf_de_screen: pd.DataFrame,
    regions: Optional[List[str]] = None,
    direction: Union[str, List[str]] = "both",
    pb_fdr: float = _PB_FDR,
    pb_lfc: float = _PB_LFC,
    tf_fdr: float = _TF_FDR,
    top_n: int = _TOP_N,
    min_degs: int = 5,
    min_intersection_size: int = 1,
    out_dir: str = "../res",
    **kwargs,
) -> Dict[str, plt.Figure]:
    """
    Iterate over brain regions and produce one UpSet plot per region.

    Parameters
    ──────────
    summary_df    : output of build_subclass_summary_table
    de_all        : pseudobulk DE results
    tf_de_screen  : Wilcoxon TF-screen results
    regions       : list of region names; None → all regions in REGION_ORDER
                    that appear in summary_df, plus any extras
    direction     : 'up', 'down', 'both', or a list to run multiple directions
    **kwargs      : forwarded to plot_region_upset()

    Returns
    ───────
    dict {region: Figure}
    """
    if not _HAS_UPSET:
        print("upsetplot is not installed.  Install with: pip install upsetplot")
        return {}

    if regions is None:
        present = set(summary_df["region"].dropna().unique())
        regions = [r for r in REGION_ORDER if r in present]
        extra   = sorted(present - set(REGION_ORDER) - {"Unknown", "Other", "Non-neuronal"})
        regions = regions + extra

    directions = [direction] if isinstance(direction, str) else direction

    figs: Dict[str, plt.Figure] = {}
    for region in regions:
        for d in directions:
            tag = f"{region} ({d})"
            print(f"\n── {tag} {'─' * max(1, 50 - len(tag))}")
            fig = plot_region_upset(
                region=region,
                summary_df=summary_df,
                de_all=de_all,
                tf_de_screen=tf_de_screen,
                pb_fdr=pb_fdr,
                pb_lfc=pb_lfc,
                tf_fdr=tf_fdr,
                top_n=top_n,
                min_degs=min_degs,
                min_intersection_size=min_intersection_size,
                direction=d,
                out_dir=out_dir,
                **kwargs,
            )
            if fig is not None:
                figs[tag] = fig

    print(f"\nDone – {len(figs)} UpSet plots produced.")
    return figs


# ─────────────────────────────────────────────────────────────────────────────
# 5.  (Bonus) region-level summary heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_overlap_heatmap(
    overlap_df: pd.DataFrame,
    metric: str = "pct_pb_are_TF",
    min_degs: int = 5,
    out_path: Optional[str] = "../res/tf_pb_overlap_heatmap.png",
) -> plt.Figure:
    """
    Heatmap of a per-cell-type overlap metric, grouped by brain region.

    Parameters
    ──────────
    metric  : column in overlap_df to display
              e.g. 'pct_pb_are_TF', 'pct_TFs_in_pb', 'n_overlap_any'
    min_degs: hide subclasses with fewer than this many pb DEGs
    """
    try:
        import seaborn as sns
    except ImportError:
        print("seaborn not installed; skipping heatmap. pip install seaborn")
        return None

    if "region" not in overlap_df.columns:
        print("overlap_df has no 'region' column – run compute_overlap_stats with summary_df")
        return None

    df = overlap_df[overlap_df["n_pb_DEGs"] >= min_degs].copy()
    df["short"] = df["cell_type"].apply(lambda x: _short_name(x, 3))

    # Sort by region order then metric
    df["_rank"] = df["region"].map({r: i for i, r in enumerate(REGION_ORDER)}).fillna(99)
    df = df.sort_values(["_rank", metric], ascending=[True, False])

    fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.3)))

    pivot = df.set_index("short")[[metric]].rename(columns={metric: metric.replace("_", " ")})
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="YlOrRd",
        annot=True,
        fmt=".0f",
        linewidths=0.4,
        cbar_kws={"shrink": 0.6},
    )

    # Add region group separators
    region_sizes = df.groupby("region", sort=False).size().reindex(
        [r for r in REGION_ORDER if r in df["region"].values]
    ).fillna(0).astype(int)
    cumsum = 0
    for size in region_sizes.values[:-1]:
        cumsum += size
        ax.axhline(cumsum, color="white", linewidth=2)

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(f"TF × pseudobulk overlap: {metric}", fontsize=11)
    fig.tight_layout()

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved: {out_path}")

    return fig
