"""
deg_sfari_crtarget_overlap.py
------------------------------
Three-way comparison of:
  1) Pseudobulk HET-vs-WT DEGs (de_all)               -- mouse gene symbols
  2) SFARI Gene autism risk genes                      -- human gene symbols
  3) MYT1L CUT&RUN promoter-proximal binding targets    -- mouse gene symbols (HOMER annotatePeaks.pl output)

Mouse genes are linked to SFARI (human) via a 1:1 ortholog table built from
NCBI Gene orthologs (Allen Institute GeneOrthology snapshot). CUT&RUN targets
are matched directly to DEGs by mouse gene symbol (no ortholog step needed,
since both are mouse).

Drop this file next to your notebook (or import via sys.path.insert) and call:

    from deg_sfari_crtarget_overlap import run_overlap_analysis
    combined_df, percell_df = run_overlap_analysis(
        de_all_path   = "edgepy_HET_vs_WT_pseudobulk.csv",
        bed_path      = "cr_pfc_overlapped_peaks_annotated_1.bed",
        sfari_path    = "SFARI-Gene_genes_....csv",
        ortholog_path = "mouse_human_orthologs.csv",
        fdr_cutoff=0.1, lfc_cutoff=0.25,
    )

If de_all is already in memory (a DataFrame), pass de_all=<df> instead of de_all_path.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union


# ─────────────────────────────────────────────────────────────────────────
# 1. Loaders
# ─────────────────────────────────────────────────────────────────────────

def load_ortholog_map(ortholog_path: Union[str, Path]) -> dict:
    """
    Load the mouse->human ortholog map (1:1 pairs).

    Source: Allen Institute GeneOrthology snapshot, built from NCBI Gene
    orthologs (https://github.com/AllenInstitute/GeneOrthology). Columns
    expected: 'mouse_Symbol', 'human_Symbol'.

    IMPORTANT: filters mouse_Symbol and human_Symbol with the SAME boolean
    mask before zipping. Calling .dropna() on the two columns independently
    (different NaN counts) desyncs row alignment and silently corrupts the
    mapping -- this happened once during development and was caught by a
    sanity check (Il1rapl2 incorrectly mapped to ACAP2 instead of IL1RAPL2).
    """
    ortho = pd.read_csv(ortholog_path)
    mask = ortho["mouse_Symbol"].notna() & ortho["human_Symbol"].notna()
    ortho_map = dict(zip(ortho.loc[mask, "mouse_Symbol"], ortho.loc[mask, "human_Symbol"]))
    return ortho_map


def load_sfari(sfari_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load a SFARI Gene human-gene-module export CSV.
    Expected columns include: gene-symbol, gene-score, syndromic, genetic-category.
    Returns the df with gene-symbol upper-cased for robust matching, indexed by gene-symbol.
    """
    sfari = pd.read_csv(sfari_path)
    sfari = sfari.copy()
    sfari["gene_symbol_upper"] = sfari["gene-symbol"].astype(str).str.upper()
    sfari = sfari.drop_duplicates(subset="gene_symbol_upper").set_index("gene_symbol_upper")
    return sfari


def load_cr_promoter_targets(
    bed_path: Union[str, Path],
    annotation_category: str = "promoter-TSS",
) -> pd.DataFrame:
    """
    Load a HOMER annotatePeaks.pl output ("bed" file with annotation columns)
    and return only peaks whose 'Annotation' field falls in the requested
    category (default: promoter-TSS, i.e. -1kb to ~+100bp of a TSS -- HOMER's
    own definition of "direct promoter" binding, as opposed to intronic /
    intergenic / enhancer-like peaks elsewhere in the file).

    One row per peak (a gene can have >1 promoter peak, e.g. alternative TSS).
    Use `cr_promoter_targets_genes()` to collapse to a unique gene set.
    """
    bed = pd.read_csv(bed_path, sep="\t", low_memory=False)
    bed.columns = [c.strip() for c in bed.columns]
    bed["Annotation_cat"] = bed["Annotation"].astype(str).str.split("(").str[0].str.strip()
    promo = bed[bed["Annotation_cat"] == annotation_category].copy()
    return promo


def cr_promoter_targets_genes(promo_df: pd.DataFrame) -> set:
    """Unique mouse gene symbols among promoter-proximal CUT&RUN peaks."""
    return set(promo_df["Gene Name"].dropna().unique())


def load_de_all(de_all_path: Union[str, Path], usecols=None) -> pd.DataFrame:
    """Load the pseudobulk DE results table (edgePython output)."""
    if usecols is None:
        usecols = ["gene_symbol", "logFC", "logCPM", "PValue", "FDR", "cell_type"]
    return pd.read_csv(de_all_path, usecols=usecols)


# ─────────────────────────────────────────────────────────────────────────
# 2. DEG significance filter
# ─────────────────────────────────────────────────────────────────────────

def get_significant_degs(de_all: pd.DataFrame, fdr_cutoff: float = 0.1, lfc_cutoff: float = 0.25) -> pd.DataFrame:
    sig = de_all[(de_all["FDR"] <= fdr_cutoff) & (de_all["logFC"].abs() >= lfc_cutoff)].copy()
    sig["direction"] = np.where(sig["logFC"] > 0, "up", "down")
    return sig


# ─────────────────────────────────────────────────────────────────────────
# 3. Annotation helpers
# ─────────────────────────────────────────────────────────────────────────

def annotate_genes(
    genes: list,
    ortho_map: dict,
    sfari_df: pd.DataFrame,
    cr_target_genes: set,
    cr_promo_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a per-gene annotation table:
      gene_symbol | human_ortholog | is_SFARI | SFARI_gene_score | SFARI_syndromic |
      SFARI_genetic_category | is_CR_promoter_target | CR_distance_to_TSS | CR_gene_type
    """
    rows = []
    for g in genes:
        human = ortho_map.get(g)
        is_sfari = isinstance(human, str) and human.upper() in sfari_df.index
        sfari_row = sfari_df.loc[human.upper()] if is_sfari else None

        is_cr = g in cr_target_genes
        cr_dist, cr_gtype = None, None
        if is_cr:
            sub = cr_promo_df[cr_promo_df["Gene Name"] == g]
            if not sub.empty:
                # take the peak closest to the TSS if there are multiple
                closest = sub.iloc[sub["Distance to TSS"].abs().argsort()[:1]]
                cr_dist = closest["Distance to TSS"].iloc[0]
                cr_gtype = closest["Gene Type"].iloc[0]

        rows.append({
            "gene_symbol": g,
            "human_ortholog": human,
            "is_SFARI": is_sfari,
            "SFARI_gene_score": sfari_row["gene-score"] if is_sfari else np.nan,
            "SFARI_syndromic": bool(sfari_row["syndromic"]) if is_sfari else np.nan,
            "SFARI_genetic_category": sfari_row["genetic-category"] if is_sfari else None,
            "is_CR_promoter_target": is_cr,
            "CR_distance_to_TSS": cr_dist,
            "CR_gene_type": cr_gtype,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────
# 4. Main driver
# ─────────────────────────────────────────────────────────────────────────

def run_overlap_analysis(
    de_all_path: Optional[Union[str, Path]] = None,
    de_all: Optional[pd.DataFrame] = None,
    bed_path: Union[str, Path] = None,
    sfari_path: Union[str, Path] = None,
    ortholog_path: Union[str, Path] = None,
    fdr_cutoff: float = 0.1,
    lfc_cutoff: float = 0.25,
):
    """
    Returns (combined_df, percelltype_df):
      combined_df    -- one row per gene, collapsed across all cell types
                         (significant in >=1 cell type), with annotation columns
                         and a `cell_types` column listing where it's significant.
      percelltype_df -- one row per (gene, cell_type) significant DEG, with the
                         same annotation columns, for per-cell-type breakdowns.
    """
    if de_all is None:
        if de_all_path is None:
            raise ValueError("Provide either de_all or de_all_path")
        de_all = load_de_all(de_all_path)

    ortho_map = load_ortholog_map(ortholog_path)
    sfari_df = load_sfari(sfari_path)
    cr_promo_df = load_cr_promoter_targets(bed_path)
    cr_target_genes = cr_promoter_targets_genes(cr_promo_df)

    sig = get_significant_degs(de_all, fdr_cutoff=fdr_cutoff, lfc_cutoff=lfc_cutoff)

    # ---- per-cell-type view ----
    genes_all = sorted(sig["gene_symbol"].unique())
    ann = annotate_genes(genes_all, ortho_map, sfari_df, cr_target_genes, cr_promo_df)
    percell_df = sig.merge(ann, on="gene_symbol", how="left")
    percell_df = percell_df[
        ["gene_symbol", "cell_type", "logFC", "FDR", "direction", "human_ortholog",
         "is_SFARI", "SFARI_gene_score", "SFARI_syndromic", "SFARI_genetic_category",
         "is_CR_promoter_target", "CR_distance_to_TSS", "CR_gene_type"]
    ].sort_values(["is_SFARI", "is_CR_promoter_target", "FDR"], ascending=[False, False, True])

    # ---- combined (collapsed across cell type) view ----
    agg = (
        sig.groupby("gene_symbol")
        .agg(
            n_celltypes_sig=("cell_type", "nunique"),
            cell_types=("cell_type", lambda x: ";".join(sorted(set(x)))),
            max_abs_logFC=("logFC", lambda x: x.abs().max()),
            min_FDR=("FDR", "min"),
            directions=("direction", lambda x: ";".join(sorted(set(x)))),
        )
        .reset_index()
    )
    combined_df = agg.merge(ann, on="gene_symbol", how="left")
    combined_df = combined_df.sort_values(
        ["is_SFARI", "is_CR_promoter_target", "n_celltypes_sig"], ascending=[False, False, False]
    )

    return combined_df, percell_df


def build_full_gene_sets(de_all, ortho_map, sfari_df, cr_target_genes, fdr_cutoff=0.1, lfc_cutoff=0.25):
    """
    Build the three full gene sets (in mouse-symbol space) used for the
    3-way Venn: significant DEGs, CUT&RUN promoter targets, and SFARI genes
    mapped down to their mouse ortholog (regardless of whether that mouse
    gene was even tested in the DE pipeline -- this set is independent of
    the DE gene universe by design, since SFARI is an external reference list).
    """
    sig = get_significant_degs(de_all, fdr_cutoff, lfc_cutoff)
    deg_set = set(sig["gene_symbol"].unique())

    human_upper_to_mouse = {h.upper(): m for m, h in ortho_map.items()}
    sfari_mouse_set = {
        human_upper_to_mouse[g.upper()] for g in sfari_df["gene-symbol"]
        if g.upper() in human_upper_to_mouse
    }

    return {
        "DEG_significant": deg_set,
        "CR_promoter_target": set(cr_target_genes),
        "SFARI_mouse_ortholog": sfari_mouse_set,
    }


def plot_three_way_venn(gene_sets: dict, title: str, out_path: str):
    from matplotlib_venn import venn3
    import matplotlib.pyplot as plt

    labels = list(gene_sets.keys())
    sets = [gene_sets[k] for k in labels]

    fig, ax = plt.subplots(figsize=(7, 7))
    venn3(sets, set_labels=labels, ax=ax)
    ax.set_title(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def summarize_overlap(combined_df: pd.DataFrame) -> dict:
    """Quick counts for a sanity-check printout."""
    n_total = len(combined_df)
    n_sfari = combined_df["is_SFARI"].sum()
    n_cr = combined_df["is_CR_promoter_target"].sum()
    n_both = (combined_df["is_SFARI"] & combined_df["is_CR_promoter_target"]).sum()
    triple_genes = combined_df.loc[
        combined_df["is_SFARI"] & combined_df["is_CR_promoter_target"], "gene_symbol"
    ].tolist()
    return {
        "n_significant_DEGs_combined": n_total,
        "n_DEGs_that_are_SFARI": int(n_sfari),
        "n_DEGs_that_are_CR_promoter_targets": int(n_cr),
        "n_DEGs_triple_overlap": int(n_both),
        "triple_overlap_genes": triple_genes,
    }
