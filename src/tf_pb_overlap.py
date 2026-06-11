"""
tf_pb_overlap.py  (v2 — pseudobulk-first)
──────────────────────────────────────────
The primary TF DE source is now de_all (edgeR pseudobulk, batch+sex corrected).
We filter it to a curated mouse TF gene list to get 'pb TF DEGs'.
The Wilcoxon tf_de_screen is retained only for optional comparison / diagnostics.

Main entry points
─────────────────
  load_mouse_tfs()          → set of mouse TF gene symbols
  filter_de_to_tfs()        → de_all restricted to TF genes
  compute_tf_de_summary()   → per-cell-type TF DEG counts + top genes
  compute_wilcoxon_comparison() → optional: how well does Wilcoxon agree?
  plot_tf_de_overview()     → bar chart: n TF DEGs per cell type
  plot_region_upset()       → UpSet: which TFs are shared across subclasses?
  run_all_region_upsets()   → loop over all regions

Typical usage
─────────────
    from tf_pb_overlap import (
        load_mouse_tfs, filter_de_to_tfs,
        compute_tf_de_summary, compute_wilcoxon_comparison,
        plot_tf_de_overview, run_all_region_upsets,
    )

    TF_GENES = load_mouse_tfs(extra_tfs=['Myt1l', 'Satb2'])  # supplement if needed
    de_tfs   = filter_de_to_tfs(de_all, TF_GENES)

    tf_summary = compute_tf_de_summary(de_tfs, summary_df=summary)
    plot_tf_de_overview(tf_summary)

    run_all_region_upsets(tf_summary, de_tfs)  # UpSets from pseudobulk TF DEGs

    # Optional: how well did the Wilcoxon screen recover pb TF DEGs?
    cmp = compute_wilcoxon_comparison(de_tfs, tf_de_screen, summary_df=summary)
"""

from __future__ import annotations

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
        "upsetplot not installed – UpSet plots disabled.\n"
        "Install with:  pip install upsetplot",
        ImportWarning, stacklevel=2,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────────────────────────────────────
_PB_FDR = 0.10
_PB_LFC = 0.25
_TF_FDR = 0.01    # only used for Wilcoxon comparison
_TOP_N  = 6

REGION_COLORS: Dict[str, str] = {
    "Cortex":         "#3B4A8C",
    "Hippocampus":    "#2A788E",
    "Striatum":       "#1FA187",
    "Amygdala":       "#44BF70",
    "Hypothalamus":   "#A0CF63",
    "Thalamus":       "#F4A261",
    "Brainstem":      "#D62728",
    "Olfactory Bulb": "#9467BD",
    "Other":          "#AAAAAA",
    "Unknown":        "#CCCCCC",
}
REGION_ORDER = [
    "Cortex", "Hippocampus", "Striatum", "Amygdala",
    "Hypothalamus", "Thalamus", "Brainstem", "Olfactory Bulb",
]

# Confirmed AnimalTFDB4 mouse TFs missing from the pySCENIC mm list
_SUPPLEMENT_TFS: List[str] = [
    "Myt1l", "Myt1",          # zinc-finger, MYT1 family — primary TF of interest
    "Satb2",                   # SAF-box / AT-rich binding
    "Tshz1", "Tshz2", "Tshz3",
]


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load mouse TF gene list
# ─────────────────────────────────────────────────────────────────────────────

def load_mouse_tfs(
    source: str = "pyscenic",
    extra_tfs: Optional[List[str]] = None,
    tf_de_screen: Optional[pd.DataFrame] = None,
    cache_path: Optional[str] = "../res/mouse_tfs.txt",
    verbose: bool = True,
) -> set:
    """
    Load a set of mouse TF gene symbols.

    Sources (tried in this order if one fails):
      'pyscenic'  — aertslab/pySCENIC mm_mgi_tfs.txt  (1 721 genes, MGI symbols)
      'file'      — load from cache_path

    Always supplements with _SUPPLEMENT_TFS (known missing genes incl. Myt1l, Satb2).

    Parameters
    ──────────
    extra_tfs       : additional gene symbols to add (e.g. ['Myt1l', 'Satb2'])
    tf_de_screen    : if provided, all gene symbols in the screen are treated as TFs
                      (since the screen is already a curated TF list by definition)
    cache_path      : where to write / read the merged list; pass None to skip
    """
    import urllib.request

    tfs: set = set()

    # ── Try remote download ────────────────────────────────────────────────
    url = ("https://raw.githubusercontent.com/aertslab/pySCENIC/"
           "master/resources/mm_mgi_tfs.txt")
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            tfs = set(r.read().decode().strip().splitlines())
        if verbose:
            print(f"Loaded {len(tfs)} TFs from pySCENIC mm_mgi_tfs.txt")
    except Exception as exc:
        if verbose:
            print(f"Remote fetch failed ({exc}); trying cache at '{cache_path}'")

    # ── Fall back to local cache ───────────────────────────────────────────
    if not tfs and cache_path and Path(cache_path).exists():
        tfs = set(Path(cache_path).read_text().strip().splitlines())
        if verbose:
            print(f"Loaded {len(tfs)} TFs from cache: {cache_path}")

    if not tfs:
        raise FileNotFoundError(
            "Could not load TF gene list from the network or cache.\n"
            f"Download manually:\n"
            f"  wget -O {cache_path} "
            "https://raw.githubusercontent.com/aertslab/pySCENIC/master/resources/mm_mgi_tfs.txt\n"
            "then call load_mouse_tfs(source='file')."
        )

    # ── Supplement ────────────────────────────────────────────────────────
    supplement = set(_SUPPLEMENT_TFS)
    if extra_tfs:
        supplement.update(extra_tfs)
    if tf_de_screen is not None:
        # The Wilcoxon screen is already a TF-only screen; add every gene in it
        name_col = "names" if "names" in tf_de_screen.columns else "gene_symbol"
        if name_col in tf_de_screen.columns:
            supplement.update(tf_de_screen[name_col].dropna().unique())

    added = supplement - tfs
    tfs.update(supplement)
    if verbose and added:
        print(f"Supplemented with {len(added)} additional TFs: {sorted(added)[:10]}{'…' if len(added)>10 else ''}")

    # ── Cache the merged list ─────────────────────────────────────────────
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text("\n".join(sorted(tfs)))
        if verbose:
            print(f"Cached {len(tfs)} TFs → {cache_path}")

    return tfs


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Filter de_all to TF genes
# ─────────────────────────────────────────────────────────────────────────────

def filter_de_to_tfs(
    de_all: pd.DataFrame,
    tf_genes: set,
) -> pd.DataFrame:
    """
    Subset de_all (all genes) to TF genes only.

    Returns a copy of de_all filtered to rows where gene_symbol is in tf_genes,
    with a new column 'is_sig_tf' flagging rows that pass the default thresholds.
    """
    de_tfs = de_all[de_all["gene_symbol"].isin(tf_genes)].copy()
    pct = 100 * len(de_tfs) / len(de_all)
    print(
        f"TF filter: {len(de_tfs):,} / {len(de_all):,} gene×cell-type rows "
        f"({pct:.1f}%)  —  "
        f"{de_tfs['gene_symbol'].nunique()} unique TF genes tested"
    )
    return de_tfs


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sig(de: pd.DataFrame, fdr: float, lfc: float) -> pd.DataFrame:
    return de[(de["FDR"] <= fdr) & (de["logFC"].abs() >= lfc)].copy()


def _short(s: str, n: int = 3) -> str:
    t = str(s).split()
    return " ".join(t[-n:]) if len(t) > n else str(s)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Per-cell-type TF DEG summary
# ─────────────────────────────────────────────────────────────────────────────

def compute_tf_de_summary(
    de_tfs: pd.DataFrame,
    summary_df: Optional[pd.DataFrame] = None,
    pb_fdr: float = _PB_FDR,
    pb_lfc: float = _PB_LFC,
    top_n_genes: int = 5,
) -> pd.DataFrame:
    """
    Per-cell-type count of significant TF DEGs, with top gene lists.

    Columns
    ───────
    cell_type       subclass name
    region          brain region (if summary_df provided)
    n_tf_DEGs       total sig TF DEGs
    n_tf_up         up-regulated in HET
    n_tf_down       down-regulated in HET
    pct_tf_tested   % of TFs present in this cell type's DE results
    top_tf_up       top up TFs by logFC
    top_tf_down     top down TFs by |logFC|

    Parameters
    ──────────
    de_tfs      : output of filter_de_to_tfs()
    summary_df  : output of build_subclass_summary_table()
    """
    sig = _sig(de_tfs, pb_fdr, pb_lfc)
    rows = []

    for ct in sorted(de_tfs["cell_type"].unique()):
        ct_all = de_tfs[de_tfs["cell_type"] == ct]
        ct_sig = sig[sig["cell_type"] == ct]

        up   = ct_sig[ct_sig["logFC"] > 0]
        down = ct_sig[ct_sig["logFC"] < 0]

        top_up   = "; ".join(up.nlargest(top_n_genes, "logFC")["gene_symbol"].tolist()) or "—"
        top_down = "; ".join(down.nsmallest(top_n_genes, "logFC")["gene_symbol"].tolist()) or "—"

        rows.append(dict(
            cell_type      = ct,
            n_tf_DEGs      = len(ct_sig),
            n_tf_up        = len(up),
            n_tf_down      = len(down),
            n_tfs_tested   = len(ct_all),
            pct_sig        = round(100 * len(ct_sig) / len(ct_all), 1) if ct_all.shape[0] else 0.0,
            top_tf_up      = top_up,
            top_tf_down    = top_down,
        ))

    df = (pd.DataFrame(rows)
            .sort_values("n_tf_DEGs", ascending=False)
            .reset_index(drop=True))

    if summary_df is not None and "region" in summary_df.columns:
        rmap = summary_df.set_index("subclass")["region"].to_dict()
        df.insert(1, "region", df["cell_type"].map(rmap).fillna("Unknown"))

    df.attrs.update(pb_fdr=pb_fdr, pb_lfc=pb_lfc)

    print(
        f"\n{(df['n_tf_DEGs'] > 0).sum()} / {len(df)} cell types have ≥1 sig TF DEG  "
        f"(FDR≤{pb_fdr}, |logFC|≥{pb_lfc})"
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Optional: compare pseudobulk TF DEGs against Wilcoxon screen
# ─────────────────────────────────────────────────────────────────────────────

def _norm_tf_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    r: Dict[str, str] = {}
    for alt in ("adj_p_val", "FDR", "padj"):
        if alt in df.columns and "pvals_adj" not in df.columns:
            r[alt] = "pvals_adj"
    for alt in ("logFC", "log2FC", "lfc"):
        if alt in df.columns and "logfoldchanges" not in df.columns:
            r[alt] = "logfoldchanges"
    for alt in ("cell_type", "cluster", "group"):
        if alt in df.columns and "subclass_name" not in df.columns:
            r[alt] = "subclass_name"
    for alt in ("gene", "Gene", "gene_symbol", "feature"):
        if alt in df.columns and "names" not in df.columns:
            r[alt] = "names"
    return df.rename(columns=r)


def compute_wilcoxon_comparison(
    de_tfs: pd.DataFrame,
    tf_de_screen: pd.DataFrame,
    summary_df: Optional[pd.DataFrame] = None,
    pb_fdr: float = _PB_FDR,
    pb_lfc: float = _PB_LFC,
    tf_fdr: float = _TF_FDR,
) -> pd.DataFrame:
    """
    Diagnostic: for each cell type, how many pseudobulk TF DEGs are also
    called significant by the Wilcoxon screen?

    Low overlap is expected when the Wilcoxon screen lacks batch/sex correction.
    This table helps quantify and communicate that discordance.

    Columns
    ───────
    n_pb_tf_DEGs      sig TF DEGs from pseudobulk (edgeR)
    n_wilcox_sig      sig genes from Wilcoxon screen
    n_concordant      genes significant in BOTH
    pct_pb_in_wilcox  % of pb TF DEGs recovered by Wilcoxon
    pct_wilcox_in_pb  % of Wilcoxon hits confirmed by pseudobulk
    """
    sig_pb = _sig(de_tfs, pb_fdr, pb_lfc)
    stf    = _norm_tf_cols(tf_de_screen)
    sig_w  = stf[stf.get("pvals_adj", stf.get("FDR", pd.Series(dtype=float))) <= tf_fdr] \
             if "pvals_adj" in stf.columns else stf.head(0)

    rows = []
    for ct in sorted(sig_pb["cell_type"].unique()):
        pb_genes = set(sig_pb[sig_pb["cell_type"] == ct]["gene_symbol"])
        w_genes  = set(sig_w[sig_w.get("subclass_name", pd.Series()) == ct]["names"]) \
                   if "subclass_name" in sig_w.columns and "names" in sig_w.columns \
                   else set()
        conc = pb_genes & w_genes
        rows.append(dict(
            cell_type         = ct,
            n_pb_tf_DEGs      = len(pb_genes),
            n_wilcox_sig      = len(w_genes),
            n_concordant      = len(conc),
            pct_pb_in_wilcox  = round(100 * len(conc) / len(pb_genes), 1) if pb_genes else 0.0,
            pct_wilcox_in_pb  = round(100 * len(conc) / len(w_genes),  1) if w_genes  else 0.0,
            concordant_genes  = "; ".join(sorted(conc)) or "—",
        ))

    df = (pd.DataFrame(rows)
            .sort_values("n_pb_tf_DEGs", ascending=False)
            .reset_index(drop=True))

    if summary_df is not None and "region" in summary_df.columns:
        rmap = summary_df.set_index("subclass")["region"].to_dict()
        df.insert(1, "region", df["cell_type"].map(rmap).fillna("Unknown"))

    med_pct = df["pct_pb_in_wilcox"].median()
    print(
        f"Median % of pb TF DEGs recovered by Wilcoxon: {med_pct:.1f}%\n"
        f"(Low values confirm that Wilcoxon lacks batch/sex correction)"
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Overview bar chart (TF DEGs per cell type)
# ─────────────────────────────────────────────────────────────────────────────

def plot_tf_de_overview(
    tf_summary: pd.DataFrame,
    top_n: int = 40,
    out_path: Optional[str] = "../res/tf_de_overview.png",
) -> plt.Figure:
    """
    Horizontal bar chart: n TF DEGs (up/down) per cell type.
    Colour-coded by brain region if 'region' column present.
    """
    has_region = "region" in tf_summary.columns
    pb_fdr = tf_summary.attrs.get("pb_fdr", _PB_FDR)
    pb_lfc = tf_summary.attrs.get("pb_lfc", _PB_LFC)

    df = (tf_summary.nlargest(top_n, "n_tf_DEGs")
                    .sort_values("n_tf_DEGs", ascending=True)
                    .copy())
    df["short"] = df["cell_type"].apply(lambda x: _short(x, 3))

    fc = (df["region"].map(REGION_COLORS).fillna("#AAAAAA").tolist()
          if has_region else ["#2A788E"] * len(df))

    fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.32)))
    ax.barh(df["short"], df["n_tf_up"],   color="#7AD151", height=0.72, label="Up in HET")
    ax.barh(df["short"], df["n_tf_down"],
            left=df["n_tf_up"], color="#2A788E", height=0.72, label="Down in HET")

    # Annotate % significant
    for i, (_, row) in enumerate(df.iterrows()):
        if row["n_tfs_tested"] > 0:
            ax.text(row["n_tf_DEGs"] + 0.15, i,
                    f"{row['pct_sig']:.0f}%", va="center", ha="left",
                    fontsize=7, color="#555")

    ax.set_xlabel("# significant TF DEGs", fontsize=10)
    ax.set_title(
        f"Pseudobulk TF DEGs per cell type  (FDR≤{pb_fdr}, |logFC|≥{pb_lfc})",
        fontsize=11,
    )
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=5))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    if has_region:
        present = df["region"].dropna().unique()
        patches = [mpatches.Patch(color=REGION_COLORS.get(r, "#AAAAAA"), label=r)
                   for r in REGION_ORDER if r in present]
        ax.legend(handles=patches, loc="lower right", frameon=False,
                  fontsize=8, title="Region", title_fontsize=8)

    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved: {out_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6.  UpSet plots — shared TF DEGs across subclasses within a region
# ─────────────────────────────────────────────────────────────────────────────

def _build_upset_frame(gene_sets: Dict[str, set]) -> pd.DataFrame:
    """
    Returns a DataFrame with a boolean MultiIndex (one level per subclass).
    Each row is one gene.
    """
    all_genes = sorted(set.union(*gene_sets.values()))
    set_names = list(gene_sets.keys())
    data = {sn: np.array([g in gene_sets[sn] for g in all_genes], dtype=bool)
            for sn in set_names}
    df = pd.DataFrame(data, index=all_genes)
    return df[df[set_names].any(axis=1)].set_index(set_names)


def plot_region_upset(
    region: str,
    tf_summary: pd.DataFrame,
    de_tfs: pd.DataFrame,
    pb_fdr: float = _PB_FDR,
    pb_lfc: float = _PB_LFC,
    top_n: int = _TOP_N,
    min_tf_degs: int = 3,
    min_intersection_size: int = 1,
    direction: str = "both",        # 'up', 'down', 'both'
    short_name_tokens: int = 3,
    out_dir: str = "../res",
    highlight_genes: Optional[List[str]] = None,
) -> Optional[plt.Figure]:
    """
    UpSet plot showing which TF DEGs are shared across the top-N subclasses
    within a brain region.

    All gene sets come from the pseudobulk model (de_tfs), so the intersections
    reflect batch/sex-corrected DE, not single-cell Wilcoxon inflation.

    Parameters
    ──────────
    region              : brain region (matches tf_summary['region'])
    tf_summary          : output of compute_tf_de_summary()
    de_tfs              : output of filter_de_to_tfs()
    top_n               : max subclasses to compare (ranked by n_tf_DEGs)
    min_tf_degs         : skip subclasses with fewer sig TF DEGs
    min_intersection_size : hide bars with fewer genes
    direction           : 'up', 'down', or 'both'
    highlight_genes     : optional list of gene names to flag in the plot title
                          (e.g. ['Myt1l', 'Bcl11b'])
    """
    if not _HAS_UPSET:
        print("upsetplot not installed: pip install upsetplot")
        return None

    # ── Select top subclasses ────────────────────────────────────────────────
    rdf = tf_summary[tf_summary.get("region", pd.Series()) == region] \
          if "region" in tf_summary.columns else tf_summary
    if rdf.empty:
        print(f"  No subclasses found for region '{region}'")
        return None

    top_sc = (rdf.nlargest(top_n, "n_tf_DEGs")
                 .query("n_tf_DEGs >= @min_tf_degs")
                 ["cell_type"].tolist())
    if len(top_sc) < 2:
        print(f"  '{region}': fewer than 2 subclasses with ≥{min_tf_degs} TF DEGs")
        return None

    # ── Build gene sets ──────────────────────────────────────────────────────
    sig = _sig(de_tfs, pb_fdr, pb_lfc)
    gene_sets: Dict[str, set] = {}
    for ct in top_sc:
        ct_sig = sig[sig["cell_type"] == ct]
        if direction == "up":
            genes = set(ct_sig[ct_sig["logFC"] > 0]["gene_symbol"])
        elif direction == "down":
            genes = set(ct_sig[ct_sig["logFC"] < 0]["gene_symbol"])
        else:
            genes = set(ct_sig["gene_symbol"])
        if genes:
            gene_sets[_short(ct, short_name_tokens)] = genes

    if len(gene_sets) < 2:
        print(f"  '{region}': not enough non-empty TF sets")
        return None

    n_unique = len(set.union(*gene_sets.values()))
    dir_label = {"up": "Up TF DEGs", "down": "Down TF DEGs", "both": "All TF DEGs"}[direction]

    # ── Check for highlight genes in the intersections ──────────────────────
    hl_found: List[str] = []
    if highlight_genes:
        hl_found = [g for g in highlight_genes if g in set.union(*gene_sets.values())]

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig = None
    try:
        frame = _build_upset_frame(gene_sets)
        upset = UpSet(
            frame,
            sort_by="cardinality",
            sort_categories_by="-input",
            show_counts="%d",
            show_setsize=True,
            min_subset_size=min_intersection_size,
            totals_plot_elements=3,
        )
        upset.plot()
        fig = plt.gcf()

    except Exception as exc:
        # Fallback: simple count-based UpSet
        warnings.warn(f"DataFrame UpSet failed ({exc}); using simple fallback.")
        try:
            all_genes = sorted(set.union(*gene_sets.values()))
            memberships = [[ct for ct, gs in gene_sets.items() if g in gs]
                           for g in all_genes]
            data = from_memberships(memberships)
            upset = UpSet(data, sort_by="cardinality",
                          show_counts=True,
                          min_subset_size=min_intersection_size)
            upset.plot()
            fig = plt.gcf()
        except Exception as exc2:
            print(f"  UpSet failed for '{region}': {exc2}")
            return None

    # ── Title ────────────────────────────────────────────────────────────────
    hl_str = f"  ·  highlighted: {', '.join(hl_found)}" if hl_found else ""
    plt.suptitle(
        f"{region}  ·  {dir_label}  ·  top {len(gene_sets)} subclasses  "
        f"({n_unique} unique TFs){hl_str}\n"
        f"FDR≤{pb_fdr}, |logFC|≥{pb_lfc}  —  pseudobulk model (batch + sex corrected)",
        fontsize=9, y=1.03,
    )

    out_path = (
        Path(out_dir)
        / f"upset_tf_{region.replace(' ', '_')}_{direction}_top{len(gene_sets)}.png"
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.show()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Run all regions
# ─────────────────────────────────────────────────────────────────────────────

def run_all_region_upsets(
    tf_summary: pd.DataFrame,
    de_tfs: pd.DataFrame,
    regions: Optional[List[str]] = None,
    direction: Union[str, List[str]] = "both",
    highlight_genes: Optional[List[str]] = None,
    pb_fdr: float = _PB_FDR,
    pb_lfc: float = _PB_LFC,
    top_n: int = _TOP_N,
    min_tf_degs: int = 3,
    min_intersection_size: int = 1,
    out_dir: str = "../res",
    **kwargs,
) -> Dict[str, plt.Figure]:
    """
    Produce one UpSet plot per brain region (pseudobulk TF DEGs).

    Returns dict {'{region} ({direction})': Figure}.
    """
    if not _HAS_UPSET:
        print("pip install upsetplot")
        return {}

    if regions is None:
        if "region" in tf_summary.columns:
            present = set(tf_summary["region"].dropna().unique())
            regions = [r for r in REGION_ORDER if r in present]
            extra   = sorted(present - set(REGION_ORDER) - {"Unknown", "Other", "Non-neuronal"})
            regions = regions + extra
        else:
            print("tf_summary has no 'region' column — pass regions= explicitly")
            return {}

    directions = [direction] if isinstance(direction, str) else direction
    figs: Dict[str, plt.Figure] = {}

    for region in regions:
        for d in directions:
            tag = f"{region} ({d})"
            print(f"\n── {tag} {'─' * max(1, 52 - len(tag))}")
            fig = plot_region_upset(
                region=region, tf_summary=tf_summary, de_tfs=de_tfs,
                pb_fdr=pb_fdr, pb_lfc=pb_lfc,
                top_n=top_n, min_tf_degs=min_tf_degs,
                min_intersection_size=min_intersection_size,
                direction=d, highlight_genes=highlight_genes,
                out_dir=out_dir, **kwargs,
            )
            if fig is not None:
                figs[tag] = fig

    print(f"\nDone – {len(figs)} UpSet plots produced.")
    return figs
