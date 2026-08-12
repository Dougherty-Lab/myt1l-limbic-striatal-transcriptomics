"""
subclass_summary_table.py — one row per neuronal subclass: region, DEG counts,
top DEGs, top pathways.

All the region-map additions and the three `_extract_region` patches that used to
be applied from the notebook are folded in here, so nothing needs monkey-patching
at runtime. Extend `ABCA_REGION_MAP` directly if a new subclass appears.

Region parsing, in order:
  1. split token-2 on both '-' and '/'   ('L2/3', 'PAG-MRN', 'SPA-SPFm-SPFp-POL')
  2. prefix match                         ('HYa' -> 'HY', 'ENTl' -> 'ENT')
  3. scan all remaining tokens
  4. interneuron-marker lookup            ('047 Sncg Gaba' -> Cortex)
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Dict, Optional, Union

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Allen Brain Cell Atlas abbreviation -> broad region label
# ─────────────────────────────────────────────────────────────────────────────

ABCA_REGION_MAP: Dict[str, str] = {
    # ── Cortex ───────────────────────────────────────────────────────────────
    "CTX": "Cortex",   "IT": "Cortex",    "ET": "Cortex",    "PT": "Cortex",
    "NP": "Cortex",    "CT": "Cortex",    "CLA": "Cortex",
    "L2/3": "Cortex",  "L2": "Cortex",    "L3": "Cortex",    "L4": "Cortex",
    "L4/5": "Cortex",  "L5": "Cortex",    "L6": "Cortex",    "L6b": "Cortex",
    "EPd": "Cortex",   # endopiriform, deep
    "RSP": "Cortex",   # retrosplenial
    "ACA": "Cortex",   # anterior cingulate
    "PPP": "Cortex",   # parahippocampal
    "PIR": "Cortex",   # piriform
    "TPE": "Cortex",   # temporal association
    "APr": "Cortex",   # area prostriata
    "NLOT": "Cortex",  # n. lateral olfactory tract (CTX in ABCA)

    # ── Hippocampus ──────────────────────────────────────────────────────────
    "HIP": "Hippocampus",  "CA1": "Hippocampus", "CA2": "Hippocampus",
    "CA3": "Hippocampus",  "DG": "Hippocampus",  "ENT": "Hippocampus",
    "SUB": "Hippocampus",  "HPF": "Hippocampus", "ProS": "Hippocampus",

    # ── Striatum / pallidum / septum (CNU) ───────────────────────────────────
    "STR": "Striatum", "CP": "Striatum",  "ACB": "Striatum", "LSX": "Striatum",
    "LS": "Striatum",  "OT": "Striatum",  "CNU": "Striatum", "MSC": "Striatum",
    "GPe": "Striatum", "GPi": "Striatum", "SI": "Striatum",  "NDB": "Striatum",
    "BST": "Striatum", "MS": "Striatum",  "SF": "Striatum",

    # ── Amygdala ─────────────────────────────────────────────────────────────
    "AMY": "Amygdala", "LA": "Amygdala",  "BLA": "Amygdala", "MEA": "Amygdala",
    "CEA": "Amygdala", "COA": "Amygdala", "AAA": "Amygdala", "BA": "Amygdala",
    "PAA": "Amygdala", "sAMY": "Amygdala", "IA": "Amygdala",

    # ── Hypothalamus ─────────────────────────────────────────────────────────
    "HY": "Hypothalamus",   "PVH": "Hypothalamus",  "LHA": "Hypothalamus",
    "DMH": "Hypothalamus",  "VMH": "Hypothalamus",  "ARC": "Hypothalamus",
    "ARH": "Hypothalamus",  "SCH": "Hypothalamus",  "SON": "Hypothalamus",
    "MM": "Hypothalamus",   "TU": "Hypothalamus",   "ZI": "Hypothalamus",
    "MPO": "Hypothalamus",  "LPO": "Hypothalamus",  "MPN": "Hypothalamus",
    "ADP": "Hypothalamus",  "PVR": "Hypothalamus",  "SBPV": "Hypothalamus",
    "PVa": "Hypothalamus",  "PVp": "Hypothalamus",  "AHN": "Hypothalamus",
    "AVPV": "Hypothalamus", "MEPO": "Hypothalamus", "SFO": "Hypothalamus",
    "TMv": "Hypothalamus",  "PMv": "Hypothalamus",  "PH": "Hypothalamus",
    "SUM": "Hypothalamus",

    # ── Thalamus (incl. epithalamus / prethalamus) ───────────────────────────
    "TH": "Thalamus",   "ATN": "Thalamus",  "ILM": "Thalamus",  "LGd": "Thalamus",
    "MGv": "Thalamus",  "VPL": "Thalamus",  "VPM": "Thalamus",  "MD": "Thalamus",
    "PF": "Thalamus",   "AD": "Thalamus",   "RE": "Thalamus",   "Xi": "Thalamus",
    "CM": "Thalamus",   "IAD": "Thalamus",  "CL": "Thalamus",   "PCN": "Thalamus",
    "SPA": "Thalamus",  "SPF": "Thalamus",  "SPFm": "Thalamus", "SPFp": "Thalamus",
    "POL": "Thalamus",  "PIL": "Thalamus",  "PoT": "Thalamus",
    "MH": "Thalamus",   "LH": "Thalamus",   # habenula (LHA = hypothalamus, distinct)
    "STN": "Thalamus",  "PSTN": "Thalamus",

    # ── Brainstem / midbrain ─────────────────────────────────────────────────
    "MRN": "Brainstem", "PAG": "Brainstem", "PPN": "Brainstem", "CUN": "Brainstem",
    "SC": "Brainstem",  "IC": "Brainstem",  "TRS": "Brainstem", "APN": "Brainstem",
    "BAC": "Brainstem", "MB": "Brainstem",  "SNr": "Brainstem", "VTA": "Brainstem",
    "PRT": "Brainstem", "ND": "Brainstem",  "INC": "Brainstem", "RN": "Midbrain",
    "IPN": "Midbrain",

    # ── Olfactory ────────────────────────────────────────────────────────────
    "OB": "Olfactory Bulb", "AON": "Olfactory Nucleus",

    # ── Non-neuronal (excluded when neuronal_only=True; mapped for completeness)
    "ABC": "Non-neuronal",   # arachnoid barrier cells
    "CHOR": "Non-neuronal",  # choroid plexus
}

# Subclasses named by marker rather than region.
INTERNEURON_MARKER_REGION: Dict[str, str] = {
    "Lamp5": "Cortex",  "Vip": "Cortex",    "Sst": "Cortex",
    "Pvalb": "Cortex",  "Ndnf": "Cortex",   "Pthlh": "Cortex",
    "Sncg": "Cortex",
    "Meis2": "Striatum",
}

NEURONAL_SUFFIXES = ("Glut", "Gaba", "Sero", "Dopa", "Glyc", "Chol", "Nora", "Hist")
GLIAL_KEYWORDS = ("Astro", "Oligo", "OPC", "Micro", "Endo", "VLMC",
                  "Peri", "Epen", "Immune", "Vascular", "NN")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _match_code(code: str, region_map: Dict[str, str]) -> Optional[str]:
    if code in region_map:
        return region_map[code]
    for key in sorted(region_map, key=len, reverse=True):
        if len(key) >= 2 and code.startswith(key):
            return region_map[key]
    return None


def _extract_region(subclass_name: str,
                    region_map: Optional[Dict[str, str]] = None) -> str:
    """Parse a broad brain region from an ABCA-style subclass name.

    '170 PAG-MRN Tfap2b Glut' -> 'Brainstem'
    '007 L2/3 IT CTX Glut'    -> 'Cortex'
    '047 Sncg Gaba'           -> 'Cortex'
    """
    region_map = region_map if region_map is not None else ABCA_REGION_MAP
    parts = str(subclass_name).strip().split()
    if len(parts) < 2:
        return "Unknown"

    for tok in parts[1:]:
        for code in re.split(r"[-/]", tok):
            hit = _match_code(code, region_map)
            if hit:
                return hit

    marker = parts[1]
    if marker in INTERNEURON_MARKER_REGION:
        return INTERNEURON_MARKER_REGION[marker]
    return "Other"


def _is_neuronal(subclass_name: str) -> bool:
    """True if the subclass looks neuronal, False if clearly glial/non-neuronal."""
    name = str(subclass_name)
    if any(name.endswith(s) or name.endswith(f"-{s}") for s in NEURONAL_SUFFIXES):
        return True
    if any(kw in name for kw in GLIAL_KEYWORDS):
        return False
    return True  # ambiguous -> include


def _get_top_pathways(pw_df: Optional[pd.DataFrame], direction: str,
                      top_n: int) -> str:
    """Top-N pathway names for one direction; '; '-joined, or em dash if none."""
    if pw_df is None or pw_df.empty:
        return "—"
    df = pw_df.copy()
    if "direction" in df.columns:
        df = df[df["direction"] == direction]
    if df.empty:
        return "—"
    p_col = next((c for c in ("fdr", "p_value", "pval", "PValue", "FDR")
                  if c in df.columns), None)
    if p_col:
        df = df.sort_values(p_col)
    names = df["name"].dropna().head(top_n).tolist()
    return "; ".join(names) if names else "—"


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def build_subclass_summary_table(
    adata,
    de_all: pd.DataFrame,
    pathway_results: Union[pd.DataFrame, Dict[str, pd.DataFrame], None] = None,
    region_col: Optional[str] = None,
    cell_type_col: str = "subclass_name",
    fdr_cutoff: float = 0.05,
    lfc_cutoff: float = 0.25,
    top_n_pathways: int = 3,
    top_n_genes: int = 5,
    neuronal_only: bool = True,
) -> pd.DataFrame:
    """One row per subclass: region, DEG counts, top DEGs, top pathways.

    pathway_results : long DataFrame with [cell_type, direction, name, p_value]
                      (the output of pathway_analysis.run_gsea_all or
                      run_gprofiler_all), a dict {cell_type: df}, or None.
    region_col      : an obs column to use as region; if None, region is parsed
                      from the subclass name.
    """
    subclasses = sorted(adata.obs[cell_type_col].astype(str).unique())
    if neuronal_only:
        subclasses = [s for s in subclasses if _is_neuronal(s)]
    print(f"Summarising {len(subclasses)} "
          f"{'neuronal ' if neuronal_only else ''}subclasses")

    de = de_all.copy()
    de.columns = de.columns.str.strip()
    if "gene_symbol" not in de.columns:
        for alt in ("gene", "Gene", "names", "index"):
            if alt in de.columns:
                de = de.rename(columns={alt: "gene_symbol"})
                break
    missing = [c for c in ("logFC", "FDR", "cell_type") if c not in de.columns]
    if missing:
        raise ValueError(f"de_all is missing required columns: {missing}")

    sig_de = de[(de["FDR"] < fdr_cutoff) & (de["logFC"].abs() >= lfc_cutoff)].copy()
    print(f"  Sig DEGs (FDR<{fdr_cutoff}, |logFC|>={lfc_cutoff}): {len(sig_de):,} "
          f"across {sig_de['cell_type'].nunique()} cell types")

    pw_by_ct: Optional[Dict[str, pd.DataFrame]] = None
    if pathway_results is not None:
        if isinstance(pathway_results, pd.DataFrame):
            if pathway_results.empty:
                pass
            elif "cell_type" not in pathway_results.columns:
                warnings.warn("pathway_results has no 'cell_type' column; "
                              "pathway columns will be '—'.")
            else:
                pw_by_ct = {ct: g.reset_index(drop=True)
                            for ct, g in pathway_results.groupby("cell_type")}
        elif isinstance(pathway_results, dict):
            pw_by_ct = pathway_results
        else:
            warnings.warn("pathway_results must be a DataFrame or dict; ignoring.")
        if pw_by_ct:
            print(f"  Pathway results available for {len(pw_by_ct)} cell types")

    rows, n_other = [], 0
    for subclass in subclasses:
        if region_col and region_col in adata.obs.columns:
            vals = adata.obs.loc[adata.obs[cell_type_col].astype(str) == subclass,
                                 region_col]
            region = vals.mode().iloc[0] if len(vals) else "Unknown"
        else:
            region = _extract_region(subclass)
            n_other += region == "Other"

        ct_de = sig_de[sig_de["cell_type"] == subclass]
        up, down = ct_de[ct_de["logFC"] > 0], ct_de[ct_de["logFC"] < 0]
        pw_df = pw_by_ct.get(subclass) if pw_by_ct else None

        rows.append({
            "subclass": subclass,
            "region": region,
            "nDEGs_total": len(up) + len(down),
            "nDEGs_up": len(up),
            "nDEGs_down": len(down),
            "top_up_DEGs": "; ".join(up.nlargest(top_n_genes, "logFC")
                                     ["gene_symbol"].tolist()) or "—",
            "top_down_DEGs": "; ".join(down.nsmallest(top_n_genes, "logFC")
                                       ["gene_symbol"].tolist()) or "—",
            "top_pathways_up": _get_top_pathways(pw_df, "up", top_n_pathways),
            "top_pathways_down": _get_top_pathways(pw_df, "down", top_n_pathways),
        })

    summary = pd.DataFrame(rows)
    region_order = ["Cortex", "Hippocampus", "Striatum", "Amygdala", "Hypothalamus",
                    "Thalamus", "Brainstem", "Olfactory Bulb", "Olfactory Nucleus",
                    "Non-neuronal", "Other"]
    summary["_rank"] = summary["region"].map(
        {r: i for i, r in enumerate(region_order)}).fillna(len(region_order))
    summary = (summary.sort_values(["_rank", "nDEGs_total"], ascending=[True, False])
                      .drop(columns="_rank").reset_index(drop=True))

    if n_other:
        warnings.warn(
            f"{n_other} subclass(es) mapped to 'Other'. Check "
            f"summary.loc[summary['region']=='Other','subclass'] and add the missing "
            f"codes to ABCA_REGION_MAP.")

    print(f"\nSummary table shape: {summary.shape}")
    print(summary.groupby("region")["nDEGs_total"]
          .agg(n_subclasses="count", mean_nDEGs="mean", total_DEGs="sum")
          .round(1).to_string())
    return summary


def style_summary_table(summary: pd.DataFrame, max_chars: int = 70):
    """Readable rendering for a notebook: truncated text, DEG counts colour-scaled."""
    df = summary.copy()
    for c in ("top_up_DEGs", "top_down_DEGs", "top_pathways_up", "top_pathways_down"):
        if c in df.columns:
            df[c] = df[c].astype(str).str.slice(0, max_chars)
    return (df.style
              .background_gradient(subset=["nDEGs_total"], cmap="Greys")
              .background_gradient(subset=["nDEGs_up"], cmap="Greens")
              .background_gradient(subset=["nDEGs_down"], cmap="Blues")
              .set_properties(**{"font-size": "9pt", "text-align": "left"}))
