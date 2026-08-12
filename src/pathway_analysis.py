"""
pathway_analysis.py — enrichment for the per-cell-type pseudobulk DE results.

Two entry points:

    run_gsea_all(de_all, ...)      GSEA preranked (gseapy). PREFERRED.
    run_gprofiler_all(de_all, ...) ORA with a per-cell-type custom background.

Why GSEA preranked is the default here: ORA requires a DEG cutoff, and the DEG
counts in this dataset are cutoff-sensitive across cell types, so the enrichment
result inherits that sensitivity. Preranked GSEA uses the whole ranked list and
sidesteps the choice entirely.

Why the background matters for ORA: gProfiler's default background is the whole
annotated genome, but only the genes surviving `filter_genes` for that cell type
were ever testable. Using the genome inflates every term. `run_gprofiler_all`
passes the tested genes per cell type with domain_scope='custom_annotated'.

Both functions return one tidy long DataFrame with a `cell_type` column, in the
schema `subclass_summary_table.build_subclass_summary_table` expects
(cell_type, direction, name, p_value, source).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Ranking
# ─────────────────────────────────────────────────────────────────────────────

def make_rank(
    de_ct: pd.DataFrame,
    method: str = "signed_logp",
    gene_col: str = "gene_symbol",
) -> pd.Series:
    """Rank vector for one cell type, highest = most up in HET.

    method
    ------
    'signed_logp' : sign(logFC) * -log10(PValue). Default. Uses both effect
                    direction and evidence, and does not collapse ties among the
                    many genes with small p-values.
    'logfc'       : logFC alone. Noisier for low-expression genes, but the more
                    conventional choice if a reviewer asks.
    'stat'        : the F/t statistic if edgePython exposed one, else falls back.
    """
    d = de_ct.dropna(subset=["PValue", "logFC"]).copy()
    if method == "logfc":
        r = d["logFC"]
    elif method == "stat" and "F" in d.columns:
        r = np.sign(d["logFC"]) * d["F"].abs()
    else:
        r = np.sign(d["logFC"]) * -np.log10(d["PValue"].clip(lower=1e-300))
    r.index = d[gene_col]
    r = r[~r.index.duplicated(keep="first")]
    return r.sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# Gene sets
# ─────────────────────────────────────────────────────────────────────────────

def load_gene_sets(
    libraries: Sequence[str] = ("GO_Biological_Process_2023",
                                "GO_Molecular_Function_2023",
                                "KEGG_2019_Mouse"),
    organism: str = "Mouse",
    gmt_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, List[str]]]:
    """Fetch Enrichr libraries as {library: {term: [genes]}}.

    Downloading and caching the libraries up front, rather than passing library
    names straight to `prerank`, means the symbols are mouse-cased to match
    `de_all` and the network is hit once instead of once per cell type — which
    matters on a compute node with restricted egress.

    If `gmt_dir` is given, a local `<library>.gmt` is used when present and any
    downloaded library is cached there for the next run.
    """
    import gseapy as gp

    gmt_dir = Path(gmt_dir) if gmt_dir else None
    if gmt_dir:
        gmt_dir.mkdir(parents=True, exist_ok=True)

    out = {}
    for lib in libraries:
        local = gmt_dir / f"{lib}.gmt" if gmt_dir else None
        if local and local.exists():
            out[lib] = gp.read_gmt(str(local))
            print(f"  {lib}: {len(out[lib]):,} terms (local)")
            continue
        try:
            sets = gp.get_library(name=lib, organism=organism)
            out[lib] = sets
            print(f"  {lib}: {len(sets):,} terms (downloaded)")
            if local:
                with open(local, "w") as fh:
                    for term, genes in sets.items():
                        fh.write("\t".join([term, ""] + list(genes)) + "\n")
        except Exception as e:
            warnings.warn(f"Could not load '{lib}': {e}. Skipping. If this node has "
                          f"no egress, download the GMT elsewhere and pass gmt_dir.")
    if not out:
        raise RuntimeError("No gene set libraries could be loaded.")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# GSEA preranked
# ─────────────────────────────────────────────────────────────────────────────

def run_gsea_celltype(
    de_ct: pd.DataFrame,
    gene_sets: Dict[str, Dict[str, List[str]]],
    rank_method: str = "signed_logp",
    min_size: int = 15,
    max_size: int = 500,
    permutation_num: int = 1000,
    seed: int = 0,
    threads: int = 4,
) -> pd.DataFrame:
    """GSEA preranked for one cell type across all libraries."""
    import gseapy as gp

    rnk = make_rank(de_ct, method=rank_method)
    if len(rnk) < min_size * 2:
        return pd.DataFrame()

    frames = []
    for lib, sets in gene_sets.items():
        # Restrict each set to genes actually tested in this cell type: a term whose
        # genes were mostly filtered out should not be scored as if they were absent
        # from the ranking by biology.
        tested = set(rnk.index)
        sets_ct = {t: [g for g in gs if g in tested] for t, gs in sets.items()}
        sets_ct = {t: gs for t, gs in sets_ct.items() if len(gs) >= min_size}
        if not sets_ct:
            continue
        try:
            res = gp.prerank(rnk=rnk, gene_sets=sets_ct, min_size=min_size,
                             max_size=max_size, permutation_num=permutation_num,
                             seed=seed, threads=threads, no_plot=True,
                             outdir=None, verbose=False)
        except Exception as e:
            warnings.warn(f"prerank failed for library '{lib}': {e}")
            continue
        df = res.res2d.copy()
        df["source"] = lib
        # True set size AFTER restricting to genes tested in this cell type.
        # gseapy's 'Gene %' / 'Tag %' columns are percentage strings, not sizes.
        term_col = "Term" if "Term" in df.columns else "term"
        df["set_size"] = df[term_col].map(lambda t: len(sets_ct.get(t, [])))
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def run_gsea_all(
    de_all: pd.DataFrame,
    gene_sets: Optional[Dict[str, Dict[str, List[str]]]] = None,
    cell_types: Optional[Iterable[str]] = None,
    libraries: Sequence[str] = ("GO_Biological_Process_2023",
                                "GO_Molecular_Function_2023",
                                "KEGG_2019_Mouse"),
    organism: str = "Mouse",
    gmt_dir: Optional[Union[str, Path]] = None,
    fdr: float = 0.25,
    verbose: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """GSEA preranked across cell types.

    Returns a long table: cell_type, name, source, nes, p_value, fdr, direction,
    lead_genes, set_size. `direction` is 'up'/'down' by the sign of NES, so the
    result plugs straight into the summary table builder.

    FDR 0.25 is the GSEA convention for exploratory work, not the 0.05 used for
    genes; tighten it before making a claim about a single pathway.
    """
    if gene_sets is None:
        print("Loading gene set libraries...")
        gene_sets = load_gene_sets(libraries, organism=organism, gmt_dir=gmt_dir)

    cts = list(cell_types) if cell_types is not None else sorted(de_all["cell_type"].unique())
    frames = []
    for ct in cts:
        de_ct = de_all[de_all["cell_type"] == ct]
        res = run_gsea_celltype(de_ct, gene_sets, **kwargs)
        if res.empty:
            if verbose:
                print(f"  {ct}: no result")
            continue
        res["cell_type"] = ct
        frames.append(res)
        if verbose:
            fdr_col = _first_col(res, ("FDR q-val", "fdr"))
            n_sig = int((pd.to_numeric(res[fdr_col], errors="coerce") < fdr).sum())
            print(f"  {ct}: {len(res):,} terms, {n_sig} at FDR<{fdr}")

    if not frames:
        warnings.warn("GSEA returned nothing for any cell type.")
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out = _tidy_gsea(out)
    if verbose:
        n = int((out["fdr"] < fdr).sum())
        print(f"\n{n:,} significant term x cell-type results at FDR<{fdr} "
              f"across {out.loc[out['fdr'] < fdr, 'cell_type'].nunique()} cell types")
    return out


def _first_col(df: pd.DataFrame, candidates: Sequence[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} in columns: {list(df.columns)}")


def _tidy_gsea(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise gseapy's column names, which differ across versions."""
    ren = {
        _first_col(df, ("Term", "term")): "name",
        _first_col(df, ("NES", "nes")): "nes",
        _first_col(df, ("NOM p-val", "pval", "p-val")): "p_value",
        _first_col(df, ("FDR q-val", "fdr")): "fdr",
    }
    out = df.rename(columns=ren)
    for c in ("Lead_genes", "Genes", "ledge_genes"):
        if c in out.columns:
            out = out.rename(columns={c: "lead_genes"})
            break
    if "set_size" not in out.columns:
        for c in ("geneset_size", "Gene_set_size"):
            if c in out.columns:
                out = out.rename(columns={c: "set_size"})
                break
    for c in ("nes", "p_value", "fdr"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["direction"] = np.where(out["nes"] > 0, "up", "down")
    keep = [c for c in ("cell_type", "name", "source", "direction", "nes",
                        "p_value", "fdr", "set_size", "lead_genes") if c in out.columns]
    return out[keep].sort_values(["cell_type", "fdr"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# gProfiler ORA (custom background)
# ─────────────────────────────────────────────────────────────────────────────

def run_gprofiler_all(
    de_all: pd.DataFrame,
    cell_types: Optional[Iterable[str]] = None,
    fdr_cutoff: float = 0.05,
    lfc_cutoff: float = 0.25,
    min_genes: int = 10,
    organism: str = "mmusculus",
    sources: Sequence[str] = ("GO:BP", "GO:MF", "KEGG", "REAC"),
    split_direction: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """ORA per cell type and direction, with the tested genes as background.

    The background is the genes that survived `filter_genes` for that cell type —
    the only genes that could have been called. `domain_scope='custom_annotated'`
    restricts to background genes that are annotated in each source, which is the
    correct denominator.

    Returns cell_type, direction, name, p_value, source, term_size,
    intersection_size, intersections.
    """
    from gprofiler import GProfiler

    gp = GProfiler(return_dataframe=True)
    cts = list(cell_types) if cell_types is not None else sorted(de_all["cell_type"].unique())
    frames = []

    for ct in cts:
        de_ct = de_all[de_all["cell_type"] == ct]
        background = de_ct["gene_symbol"].unique().tolist()
        sig = de_ct[(de_ct["FDR"] < fdr_cutoff) &
                    (de_ct["logFC"].abs() >= lfc_cutoff)]
        if sig.empty:
            continue

        groups = ({"up": sig[sig["logFC"] > 0], "down": sig[sig["logFC"] < 0]}
                  if split_direction else {"both": sig})

        for direction, g in groups.items():
            genes = g["gene_symbol"].unique().tolist()
            if len(genes) < min_genes:
                continue
            try:
                res = gp.profile(
                    organism=organism,
                    query=genes,
                    background=background,
                    domain_scope="custom_annotated",
                    sources=list(sources),
                    no_evidences=False,
                )
            except Exception as e:
                warnings.warn(f"gProfiler failed for {ct} ({direction}): {e}")
                continue
            if res is None or res.empty:
                continue
            res = res.copy()
            res["cell_type"] = ct
            res["direction"] = direction
            frames.append(res)
            if verbose:
                print(f"  {ct} [{direction}]: {len(genes)} genes, "
                      f"{len(res)} terms (bg {len(background):,})")

    if not frames:
        warnings.warn("gProfiler returned nothing — check DEG counts at this cutoff.")
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    if "source" not in out.columns and "native" in out.columns:
        out["source"] = out["native"].str.split(":").str[0]
    keep = [c for c in ("cell_type", "direction", "name", "p_value", "source",
                        "native", "term_size", "query_size", "intersection_size",
                        "intersections") if c in out.columns]
    return out[keep].sort_values(["cell_type", "direction", "p_value"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Summaries and plots
# ─────────────────────────────────────────────────────────────────────────────

def top_terms(pathway_df: pd.DataFrame, n: int = 5, fdr: float = 0.25,
              fdr_col: Optional[str] = None) -> pd.DataFrame:
    """Top n terms per cell type x direction, for eyeballing or for the paper."""
    if pathway_df.empty:
        return pathway_df
    fdr_col = fdr_col or ("fdr" if "fdr" in pathway_df.columns else "p_value")
    sig = pathway_df[pathway_df[fdr_col] < fdr]
    if sig.empty:
        print(f"No terms below {fdr_col} < {fdr}.")
        return sig
    return (sig.sort_values(fdr_col)
               .groupby(["cell_type", "direction"], observed=True)
               .head(n)
               .reset_index(drop=True))


def plot_pathway_heatmap(pathway_df: pd.DataFrame, cell_types: Optional[Sequence[str]] = None,
                         n_terms: int = 4, fdr: float = 0.25, value: str = "nes",
                         figsize=(11, 9), savepath: Optional[str] = None):
    """Heatmap of NES for the top terms, cell types x terms.

    Terms are selected as the top `n_terms` per cell type, then pooled — so a term
    strong in one cell type is shown across all of them, which is what makes the
    regional pattern readable.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    if pathway_df.empty:
        print("Nothing to plot.")
        return None
    fdr_col = "fdr" if "fdr" in pathway_df.columns else "p_value"
    d = pathway_df[pathway_df[fdr_col] < fdr].copy()
    if cell_types is not None:
        d = d[d["cell_type"].isin(cell_types)]
    if d.empty:
        print(f"No terms below {fdr_col} < {fdr}.")
        return None

    picks = (d.sort_values(fdr_col).groupby("cell_type").head(n_terms)["name"].unique())
    sub = d[d["name"].isin(picks)]
    mat = sub.pivot_table(index="cell_type", columns="name", values=value,
                          aggfunc="mean")

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(mat, cmap="RdBu_r", center=0, ax=ax,
                cbar_kws={"label": value.upper()}, linewidths=0.3, linecolor="white")
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_xticklabels([t.get_text()[:60] for t in ax.get_xticklabels()],
                       rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
    ax.set_title(f"Top pathways per cell type ({fdr_col} < {fdr})", fontsize=11)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=200, bbox_inches="tight")
    return fig
