"""
subclass_summary_table.py
─────────────────────────────────────────────────────────────────────────────
Build a per-neuronal-subclass summary table:

  | subclass | region | nDEGs_total | nDEGs_up | nDEGs_down
  | top_pathways_up | top_pathways_down | TF_DEGs |

Inputs
------
  adata           – AnnData with obs["subclass_name"]
  de_all          – pseudobulk DE DataFrame
                    (cols: gene_symbol, logFC, FDR, cell_type, …)
  tf_de_screen    – Wilcoxon TF-screen DataFrame from screen_tf_activity()
                    (cols: names, logfoldchanges, pvals_adj, subclass_name)
                    or path to tf_de_screen.csv
  pathway_results – gProfiler results; accepts either:
                      (a) flat DataFrame with columns
                          [cell_type, direction, name, p_value, source]
                      (b) dict  {cell_type: df}  where df has those cols
                      (c) None  → pathway columns left blank
"""

import re
import warnings
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Allen Brain Cell Atlas abbreviation → broad region label
# Based on the 6 focal regions in the paper + olfactory bulb + brainstem.
# Keys are compared against token-2 of each subclass name (split by "-").
# Add / rename entries here if your naming convention differs.
# ─────────────────────────────────────────────────────────────────────────────
ABCA_REGION_MAP: Dict[str, str] = {
    # ── Cortex ──────────────────────────────────────────────────────────────
    "CTX": "Cortex",  "IT":  "Cortex",  "ET":  "Cortex",  "PT": "Cortex",
    "NP":  "Cortex",  "CT":  "Cortex",  "CLA": "Cortex",
    # ── Hippocampus ─────────────────────────────────────────────────────────
    "HIP": "Hippocampus", "CA1": "Hippocampus", "CA2": "Hippocampus",
    "CA3": "Hippocampus", "DG":  "Hippocampus", "ENT": "Hippocampus",
    "SUB": "Hippocampus", "HPF": "Hippocampus", "ProS": "Hippocampus",
    # ── Striatum / septum (CNU) ──────────────────────────────────────────────
    "STR": "Striatum", "CP":  "Striatum", "ACB": "Striatum",
    "LSX": "Striatum", "LS":  "Striatum", "OT":  "Striatum",
    "CNU": "Striatum", "MSC": "Striatum",
    # ── Amygdala ─────────────────────────────────────────────────────────────
    "AMY":  "Amygdala", "LA":  "Amygdala", "BLA":  "Amygdala",
    "MEA":  "Amygdala", "CEA": "Amygdala", "COA":  "Amygdala",
    "AAA":  "Amygdala", "BA":  "Amygdala", "PAA":  "Amygdala",
    "sAMY": "Amygdala",
    # ── Hypothalamus ─────────────────────────────────────────────────────────
    "HY":  "Hypothalamus", "PVH": "Hypothalamus", "LHA": "Hypothalamus",
    "DMH": "Hypothalamus", "VMH": "Hypothalamus", "ARC": "Hypothalamus",
    "SCH": "Hypothalamus", "SON": "Hypothalamus", "MM":  "Hypothalamus",
    "TU":  "Hypothalamus", "ZI":  "Hypothalamus",
    # ── Thalamus ─────────────────────────────────────────────────────────────
    "TH":  "Thalamus", "ATN": "Thalamus", "ILM": "Thalamus",
    "LGd": "Thalamus", "MGv": "Thalamus", "VPL": "Thalamus",
    "VPM": "Thalamus", "MD":  "Thalamus", "PF":  "Thalamus",
    # ── Brainstem / midbrain ─────────────────────────────────────────────────
    "MRN": "Brainstem", "PAG": "Brainstem", "PPN": "Brainstem",
    "CUN": "Brainstem", "SC":  "Brainstem", "IC":  "Brainstem",
    "TRS": "Brainstem", "APN": "Brainstem", "BAC": "Brainstem",
    # ── Olfactory ────────────────────────────────────────────────────────────
    "OB":  "Olfactory Bulb", "AON": "Olfactory Bulb",
}

# Neurotransmitter suffixes that identify neuronal subclasses
NEURONAL_SUFFIXES = ("Glut", "Gaba", "Sero", "Dopa", "Glyc", "Chol", "Nora", "Hist")
# Keywords that identify glial / non-neuronal subclasses
GLIAL_KEYWORDS    = ("Astro", "Oligo", "OPC", "Micro", "Endo", "VLMC",
                     "Peri", "Epen", "Immune", "Vascular")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_region(subclass_name: str,
                    region_map: Dict[str, str] = ABCA_REGION_MAP) -> str:
    """
    Parse brain region from an Allen Brain Cell Atlas–style subclass name.

    Expected format:  '{NNN} {REGION[-REGION2]} {TF1} {TF2} {Type}'
    Examples:
      '170 PAG-MRN Tfap2b Glut'  →  'Brainstem'
      '067 LSX Sall3 Pax6 Gaba'  →  'Striatum'
      '028 IT Gaba'               →  'Cortex'

    Falls back to prefix matching for variants like "HYa" → HY.
    """
    parts = str(subclass_name).strip().split()
    if len(parts) < 2:
        return "Unknown"

    # Token 1 (0-indexed) is the region; may be compound: "PAG-MRN"
    region_codes = parts[1].split("-")
    for code in region_codes:
        if code in region_map:
            return region_map[code]
        # Prefix-match fallback: "HYa" → "HY"
        for key in sorted(region_map.keys(), key=len, reverse=True):
            if code.startswith(key):
                return region_map[key]
    return "Other"


def _is_neuronal(subclass_name: str) -> bool:
    """True if subclass looks neuronal; False if clearly glial."""
    name = str(subclass_name)
    # Positive: ends with or contains a neurotransmitter type
    if any(name.endswith(s) or name.endswith(f"-{s}") for s in NEURONAL_SUFFIXES):
        return True
    # Negative: contains a glial keyword
    if any(kw in name for kw in GLIAL_KEYWORDS):
        return False
    return True  # ambiguous → include


def _normalise_tf_screen(df: pd.DataFrame) -> pd.DataFrame:
    """
    Coerce tf_de_screen to canonical column names:
      names | logfoldchanges | pvals_adj | subclass_name
    Handles minor column-name variations from rank_genes_groups_df.
    """
    df = df.copy()
    renames = {}
    # p-value column
    for alt in ("adj_p_val", "FDR", "padj"):
        if alt in df.columns and "pvals_adj" not in df.columns:
            renames[alt] = "pvals_adj"
    # logFC column
    for alt in ("logFC", "log2FC", "lfc"):
        if alt in df.columns and "logfoldchanges" not in df.columns:
            renames[alt] = "logfoldchanges"
    # cell-type column
    for alt in ("cell_type", "cluster", "group"):
        if alt in df.columns and "subclass_name" not in df.columns:
            renames[alt] = "subclass_name"
    return df.rename(columns=renames)


def _get_top_pathways(pw_df: pd.DataFrame,
                      direction: str,
                      top_n: int) -> str:
    """
    Extract the top-N pathway names for a given direction from a
    gProfiler result DataFrame.  Returns '; '-joined string or '—'.
    """
    if pw_df is None or pw_df.empty:
        return "—"

    df = pw_df.copy()

    # Filter by direction if column exists
    if "direction" in df.columns:
        df = df[df["direction"] == direction]

    if df.empty:
        return "—"

    # Sort by p_value ascending
    p_col = next((c for c in ("p_value", "pval", "PValue", "FDR") if c in df.columns), None)
    if p_col:
        df = df.sort_values(p_col)

    names = df["name"].dropna().head(top_n).tolist()
    return "; ".join(names) if names else "—"


# ─────────────────────────────────────────────────────────────────────────────
# Main function
# ─────────────────────────────────────────────────────────────────────────────

def build_subclass_summary_table(
    adata,
    de_all: pd.DataFrame,
    tf_de_screen: Union[pd.DataFrame, str, Path, None] = None,
    pathway_results: Union[pd.DataFrame, Dict[str, pd.DataFrame], None] = None,
    region_col: Optional[str] = None,
    cell_type_col: str = "subclass_name",
    fdr_cutoff: float = 0.05,
    lfc_cutoff: float = 0.25,
    tf_fdr_cutoff: float = 0.05,
    top_n_pathways: int = 3,
    top_n_tfs: int = 5,
    neuronal_only: bool = True,
) -> pd.DataFrame:
    """
    Build a per-neuronal-subclass summary table.

    Returns a DataFrame with one row per subclass, sorted by region then
    nDEGs_total (descending), ready to export or display.

    Parameters
    ----------
    adata           : AnnData with obs[cell_type_col]
    de_all          : pseudobulk DE table
                      (cols: gene_symbol, logFC, FDR, cell_type, …)
    tf_de_screen    : Wilcoxon TF-screen output from screen_tf_activity().
                      Pass a DataFrame, a path to tf_de_screen.csv, or None.
    pathway_results : gProfiler output.  Either:
                        • flat DataFrame with columns
                          [cell_type, direction, name, p_value, source]
                        • dict {cell_type → df} with the same column schema
                        • None (pathway columns will be '—')
    region_col      : obs column to use as region label.
                      If None (default), region is parsed from subclass_name.
    fdr_cutoff      : FDR threshold for pseudobulk DEGs    (default 0.05)
    lfc_cutoff      : |logFC| threshold for pseudobulk DEGs (default 0.25)
    tf_fdr_cutoff   : FDR threshold for Wilcoxon TF screen  (default 0.05)
    top_n_pathways  : pathways to list per direction        (default 3)
    top_n_tfs       : TFs to list in TF_DEGs column         (default 5)
    neuronal_only   : restrict to neuronal subclasses       (default True)
    """

    # ── 0. Collect subclasses ─────────────────────────────────────────────
    all_subclasses = sorted(adata.obs[cell_type_col].unique())
    if neuronal_only:
        all_subclasses = [s for s in all_subclasses if _is_neuronal(s)]
    print(f"Summarising {len(all_subclasses)} {'neuronal ' if neuronal_only else ''}subclasses")

    # ── 1. Prepare DE table ───────────────────────────────────────────────
    de = de_all.copy()
    de.columns = de.columns.str.strip()

    # Require these columns; rename common alternatives
    if "gene_symbol" not in de.columns:
        for alt in ("gene", "Gene", "GENE", "names"):
            if alt in de.columns:
                de = de.rename(columns={alt: "gene_symbol"})
                break

    missing = [c for c in ("logFC", "FDR", "cell_type") if c not in de.columns]
    if missing:
        raise ValueError(f"de_all is missing required columns: {missing}")

    sig_de = de[
        (de["FDR"]        <  fdr_cutoff) &
        (de["logFC"].abs() >= lfc_cutoff)
    ].copy()
    print(f"  Sig DEGs (FDR<{fdr_cutoff}, |logFC|≥{lfc_cutoff}): {len(sig_de):,} "
          f"across {sig_de['cell_type'].nunique()} cell types")

    # ── 2. Prepare TF screen table ────────────────────────────────────────
    sig_tf = None
    if tf_de_screen is not None:
        if isinstance(tf_de_screen, (str, Path)):
            tf_de_screen = pd.read_csv(tf_de_screen)
        tf = _normalise_tf_screen(tf_de_screen)

        required_tf = [c for c in ("names", "logfoldchanges", "pvals_adj", "subclass_name")
                       if c not in tf.columns]
        if required_tf:
            warnings.warn(f"tf_de_screen missing columns after normalisation: {required_tf}. "
                          "TF_DEGs column will be '—'.")
        else:
            sig_tf = tf[tf["pvals_adj"] < tf_fdr_cutoff].copy()
            print(f"  Sig TF hits (Wilcoxon FDR<{tf_fdr_cutoff}): {len(sig_tf):,} "
                  f"across {sig_tf['subclass_name'].nunique()} cell types")

    # ── 3. Prepare pathway results ────────────────────────────────────────
    # Normalise to dict {cell_type → df}
    pw_by_ct: Optional[Dict[str, pd.DataFrame]] = None
    if pathway_results is not None:
        if isinstance(pathway_results, pd.DataFrame):
            if "cell_type" not in pathway_results.columns:
                warnings.warn("pathway_results DataFrame has no 'cell_type' column; "
                              "pathway columns will be '—'.")
            else:
                pw_by_ct = {
                    ct: grp.reset_index(drop=True)
                    for ct, grp in pathway_results.groupby("cell_type")
                }
        elif isinstance(pathway_results, dict):
            pw_by_ct = pathway_results
        else:
            warnings.warn("pathway_results must be a DataFrame or dict; ignoring.")

        if pw_by_ct is not None:
            print(f"  Pathway results available for {len(pw_by_ct)} cell types")

    # ── 4. Build rows ─────────────────────────────────────────────────────
    rows = []
    n_no_region = 0

    for subclass in all_subclasses:

        # -- Region --
        if region_col and region_col in adata.obs.columns:
            vals = adata.obs.loc[adata.obs[cell_type_col] == subclass, region_col]
            region = vals.mode().iloc[0] if len(vals) > 0 else "Unknown"
        else:
            region = _extract_region(subclass)
            if region == "Other":
                n_no_region += 1

        # -- nDEGs --
        ct_de   = sig_de[sig_de["cell_type"] == subclass]
        n_up    = int((ct_de["logFC"] > 0).sum())
        n_down  = int((ct_de["logFC"] < 0).sum())
        n_total = n_up + n_down

        # -- Top DEG symbols (optional convenience column) --
        top_up_genes   = "; ".join(
            ct_de[ct_de["logFC"] > 0]
                .nlargest(5, "logFC")["gene_symbol"].tolist()
        ) or "—"
        top_down_genes = "; ".join(
            ct_de[ct_de["logFC"] < 0]
                .nsmallest(5, "logFC")["gene_symbol"].tolist()
        ) or "—"

        # -- Pathways --
        pw_df   = pw_by_ct.get(subclass) if pw_by_ct else None
        top_pw_up   = _get_top_pathways(pw_df, "up",   top_n_pathways)
        top_pw_down = _get_top_pathways(pw_df, "down", top_n_pathways)

        # -- TF DEGs (Wilcoxon screen) --
        tf_deg_str = "—"
        if sig_tf is not None:
            ct_tfs = sig_tf[sig_tf["subclass_name"] == subclass].copy()
            if not ct_tfs.empty:
                # Sort by |logfoldchanges|, take top N
                ct_tfs = ct_tfs.reindex(
                    ct_tfs["logfoldchanges"].abs().sort_values(ascending=False).index
                ).head(top_n_tfs)
                tf_parts = []
                for _, row in ct_tfs.iterrows():
                    arrow = "↑" if row["logfoldchanges"] > 0 else "↓"
                    tf_parts.append(f"{row['names']}{arrow}")
                tf_deg_str = "; ".join(tf_parts)

        rows.append({
            "subclass":          subclass,
            "region":            region,
            "nDEGs_total":       n_total,
            "nDEGs_up":          n_up,
            "nDEGs_down":        n_down,
            "top_up_DEGs":       top_up_genes,
            "top_down_DEGs":     top_down_genes,
            "top_pathways_up":   top_pw_up,
            "top_pathways_down": top_pw_down,
            "TF_DEGs":           tf_deg_str,
        })

    summary = pd.DataFrame(rows)

    # Sort: region (alphabetical) → nDEGs_total (descending)
    region_order = ["Cortex", "Hippocampus", "Striatum", "Amygdala",
                    "Hypothalamus", "Thalamus", "Brainstem", "Olfactory Bulb", "Other"]
    summary["_region_rank"] = summary["region"].map(
        {r: i for i, r in enumerate(region_order)}
    ).fillna(len(region_order))
    summary = (summary
               .sort_values(["_region_rank", "nDEGs_total"], ascending=[True, False])
               .drop(columns="_region_rank")
               .reset_index(drop=True))

    if n_no_region:
        warnings.warn(
            f"{n_no_region} subclass(es) mapped to 'Other' — their region token "
            f"wasn't found in ABCA_REGION_MAP. Print summary['region'].value_counts() "
            f"to see which, and add entries to ABCA_REGION_MAP as needed."
        )

    print(f"\nSummary table shape: {summary.shape}")
    print(summary.groupby("region")["nDEGs_total"]
          .agg(["count", "mean", "sum"])
          .rename(columns={"count": "n_subclasses",
                           "mean":  "mean_nDEGs",
                           "sum":   "total_DEGs"})
          .round(1)
          .to_string())

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: styled HTML preview (for Jupyter)
# ─────────────────────────────────────────────────────────────────────────────

def style_summary_table(summary: pd.DataFrame,
                        region_colors: Optional[Dict[str, str]] = None):
    """
    Return a Pandas Styler with region-coloured rows and a gradient
    on nDEGs_total.  Call display() on the result in Jupyter.
    """
    default_colors = {
        "Cortex":         "#dbeafe",
        "Hippocampus":    "#dcfce7",
        "Striatum":       "#fef9c3",
        "Amygdala":       "#fee2e2",
        "Hypothalamus":   "#f3e8ff",
        "Thalamus":       "#ffedd5",
        "Brainstem":      "#e0e7ff",
        "Olfactory Bulb": "#d1fae5",
        "Other":          "#f1f5f9",
    }
    if region_colors:
        default_colors.update(region_colors)

    def row_color(row):
        c = default_colors.get(row["region"], "#ffffff")
        return [f"background-color: {c}"] * len(row)

    styler = (
        summary.style
        .apply(row_color, axis=1)
        .background_gradient(subset=["nDEGs_total"], cmap="YlOrRd",
                              vmin=0, vmax=summary["nDEGs_total"].quantile(0.95))
        .set_properties(**{"font-size": "11px", "text-align": "left"})
        .set_table_styles([
            {"selector": "th",
             "props": [("background-color", "#374151"),
                       ("color", "white"),
                       ("font-size", "11px"),
                       ("text-align", "left"),
                       ("padding", "4px 8px")]},
            {"selector": "td",
             "props": [("padding", "3px 8px"), ("vertical-align", "top")]},
        ])
    )
    return styler
