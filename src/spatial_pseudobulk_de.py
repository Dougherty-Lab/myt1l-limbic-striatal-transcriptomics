"""
spatial_pseudobulk_de.py — pseudobulk DE for Xenium sections, per brain region.

Wraps `pseudobulk_de.py` (the snRNA-seq pipeline) with the changes a ~480-plex
targeted panel requires:

  * negative-control / blank codewords stripped before aggregation
  * no cell cap (the cap existed to equalise the tested gene set across cell
    types; irrelevant when every cell type tests the same fixed panel)
  * min_genes_tested lowered from 200 -> 100
  * sections summed to the MOUSE, so sections are not pseudoreplicates
  * region masks resolved with the same `.l`/`.r`/`.1`/`.2` logic as
    spatial_figure_panels.py

`Myt1l` is NOT a usable positive control here: the panel probe does not span the
point mutation, so transcript level is expected to be unchanged regardless of
genotype. The positive control is `crossvalidate_with_snrna()` — logFC
concordance with the snRNA-seq result on shared panel genes.

Requires the two additive edits to pseudobulk_de.run_de_celltype:
  min_genes_tested: int = 200      (replaces the hardcoded `< 200` skip)
  norm_method: str = "TMM"         (gates calc_norm_factors)
"""

from __future__ import annotations

import re
import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import coo_matrix, csr_matrix, issparse

import pseudobulk_de as pbde


# Xenium control codewords. Anything matching these is not a measurement of a
# gene; leaving them in corrupts the mean-dispersion trend, which with only ~480
# features is fit from very little data.
CONTROL_PREFIXES = (
    "NegControlProbe", "NegControlCodeword", "NegPrb", "NegControl",
    "UnassignedCodeword", "Unassigned", "BLANK", "Blank", "antisense",
    "DeprecatedCodeword", "Deprecated", "Intergenic",
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Panel handling
# ─────────────────────────────────────────────────────────────────────────────

def panel_genes(var_names: Iterable[str],
                extra_drop: Sequence[str] = ()) -> Tuple[np.ndarray, List[str]]:
    """Boolean mask over var_names keeping real genes. Returns (mask, dropped)."""
    v = np.asarray(list(var_names), dtype=object)
    drop = np.zeros(len(v), bool)
    for p in tuple(CONTROL_PREFIXES) + tuple(extra_drop):
        drop |= np.array([str(x).startswith(p) for x in v])
    return ~drop, sorted(v[drop].tolist())


def common_panel(samples: Sequence[dict], extra_drop: Sequence[str] = (),
                 rename_map: Optional[Dict[str, str]] = None,
                 gene_id_col: Optional[str] = None,
                 verbose: bool = True) -> List[str]:
    """Genes measured in EVERY section, control probes removed.

    Pilot and production Xenium runs are frequently on different panel versions.
    Aggregating without intersecting first takes the union of gene names and
    fills the gaps with NaN. Worse, if you drop the NaN rows instead, genes
    absent from one batch vanish with no message.

    Also reports whether panel membership tracks genotype — if it did, every
    logFC for a batch-specific gene would be a batch effect wearing a genotype
    label. It never should, but it is one line to check and catastrophic to miss.
    """
    per_sample, geno = {}, {}
    for s in samples:
        a = sc.read_h5ad(s["path"], backed="r")
        try:
            names = canonical_names(a.var, rename_map, gene_id_col)
            mask, _ = panel_genes(names, extra_drop)
            per_sample[s["sample_id"]] = set(names[mask])
            geno[s["sample_id"]] = s.get("genotype")
        finally:
            if a.isbacked:
                a.file.close()

    common = set.intersection(*per_sample.values())
    union = set.union(*per_sample.values())
    dropped = union - common

    n_ens = sum(bool(ENSMUSG.match(str(g))) for g in dropped)
    if n_ens > 0.2 * max(len(dropped), 1):
        warnings.warn(
            f"{n_ens} of {len(dropped)} non-shared genes are raw ENSMUSG "
            f"accessions. This is an identifier mismatch, not a panel "
            f"difference — sections use different namespaces. Build a map with "
            f"build_gene_id_map(samples) and pass rename_map=, or the "
            f"intersection will discard most of the panel.")

    if verbose:
        sizes = pd.Series({k: len(v) for k, v in per_sample.items()})
        print(f"Panel sizes per section: {sizes.min()}-{sizes.max()} genes")
        print(f"  intersection: {len(common)} genes  "
              f"(union {len(union)}, {len(dropped)} not shared)")
        if dropped:
            by_geno = {}
            for g in sorted(dropped):
                have = {geno[k] for k, v in per_sample.items() if g in v}
                by_geno.setdefault(frozenset(have), []).append(g)
            for k, v in by_geno.items():
                print(f"  present only in {sorted(x for x in k if x)}: "
                      f"{len(v)} genes, e.g. {v[:6]}")
                if len(k) == 1:
                    warnings.warn(
                        f"{len(v)} panel genes are present in only one genotype. "
                        f"These are excluded, but the fact that panel membership "
                        f"tracks genotype at all needs explaining.")
    return sorted(common)


ENSMUSG = re.compile(r"^ENSMUSG\d{11}$")


def inspect_var(samples: Sequence[dict], per_group: int = 2,
                group_key: str = "batch") -> pd.DataFrame:
    """What identifier does each section use, and what else is in `.var`?

    Run this when common_panel reports a large non-shared set full of ENSMUSG
    accessions: that is an identifier mismatch, not a panel difference, and
    intersecting on raw var_names silently discards most of the panel.
    """
    rows, seen = [], {}
    for s in samples:
        g = str(s.get(group_key))
        if seen.get(g, 0) >= per_group:
            continue
        seen[g] = seen.get(g, 0) + 1
        a = sc.read_h5ad(s["path"], backed="r")
        try:
            v = np.asarray(a.var_names, dtype=object)
            frac_ens = float(np.mean([bool(ENSMUSG.match(str(x))) for x in v]))
            row = {"sample_id": s["sample_id"], group_key: g, "n_var": len(v),
                   "frac_ensembl_in_index": round(frac_ens, 3),
                   "var_columns": list(a.var.columns),
                   "index_head": list(v[:3])}
            for c in a.var.columns:
                col = a.var[c].astype(str).values
                f = float(np.mean([bool(ENSMUSG.match(x)) for x in col]))
                if f > 0.5:
                    row["ensembl_col"] = c
                elif col.dtype == object and not row.get("symbol_col"):
                    if np.mean([x[:1].isupper() and not ENSMUSG.match(x)
                                for x in col if x]) > 0.8:
                        row["symbol_col"] = c
            rows.append(row)
        finally:
            if a.isbacked:
                a.file.close()
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def build_gene_id_map(samples: Sequence[dict], ensembl_col: Optional[str] = None,
                      symbol_col: Optional[str] = None,
                      verbose: bool = True) -> Dict[str, str]:
    """ENSMUSG -> symbol, harvested from the files themselves.

    Any section that carries both an accession and a symbol for the same row
    supplies mapping pairs. This is preferable to an external annotation
    download: it is guaranteed to use the same Ensembl release the panel was
    designed against, so it cannot silently mismap a retired accession.

    Pass explicit column names if auto-detection picks the wrong ones.
    """
    m: Dict[str, str] = {}
    for s in samples:
        a = sc.read_h5ad(s["path"], backed="r")
        try:
            idx = np.asarray(a.var_names, dtype=object)
            idx_is_ens = np.mean([bool(ENSMUSG.match(str(x))) for x in idx]) > 0.5

            ens_vals = sym_vals = None
            if idx_is_ens:
                ens_vals = idx
            else:
                sym_vals = idx
            for c in a.var.columns:
                col = a.var[c].astype(str).values
                is_ens = np.mean([bool(ENSMUSG.match(x)) for x in col]) > 0.5
                if is_ens and (ensembl_col is None or c == ensembl_col):
                    ens_vals = col
                elif (not is_ens) and (symbol_col is None or c == symbol_col):
                    if sym_vals is None:
                        sym_vals = col
            if ens_vals is not None and sym_vals is not None:
                for e, y in zip(ens_vals, sym_vals):
                    e, y = str(e), str(y)
                    if ENSMUSG.match(e) and y and y != "nan" and not ENSMUSG.match(y):
                        m.setdefault(e, y)
        finally:
            if a.isbacked:
                a.file.close()
    if verbose:
        print(f"build_gene_id_map: {len(m)} ENSMUSG -> symbol pairs harvested")
        if not m:
            warnings.warn(
                "No section carries both an accession and a symbol, so no map "
                "could be built from the data. Inspect with inspect_var() and "
                "supply rename_map= yourself.")
    return m


def gene_map_from_adata(adata, ensembl_col: Optional[str] = None,
                        symbol_col: Optional[str] = None,
                        verbose: bool = True) -> Dict[str, str]:
    """ENSMUSG -> symbol harvested from any AnnData's `.var`.

    Use your snRNA-seq object when the Xenium files do not carry both
    identifiers: 16k genes covers a 480-plex panel comfortably, and because it
    is the same annotation build the two datasets were processed against, a
    symbol that maps here is the same symbol used in your DE tables. An external
    BioMart pull can silently resolve a retired accession to a renamed symbol
    that then fails to join against your snRNA-seq results.
    """
    var = adata.var if hasattr(adata, "var") else adata
    idx = np.asarray(var.index, dtype=object)
    idx_is_ens = np.mean([bool(ENSMUSG.match(str(x))) for x in idx]) > 0.5

    ens = sym = None
    if idx_is_ens:
        ens = idx
    else:
        sym = idx
    for c in var.columns:
        col = var[c].astype(str).values
        is_ens = np.mean([bool(ENSMUSG.match(x)) for x in col]) > 0.5
        if is_ens and (ensembl_col is None or c == ensembl_col) and ens is None:
            ens = col
        elif (not is_ens) and (symbol_col is None or c == symbol_col) and sym is None:
            sym = col

    if ens is None or sym is None:
        cols = list(var.columns)
        raise ValueError(
            f"Could not find both an accession and a symbol in .var "
            f"(index looks {'Ensembl' if idx_is_ens else 'symbol'}-like; "
            f"columns={cols}). Pass ensembl_col=/symbol_col= explicitly.")

    m = {}
    for e, y in zip(ens, sym):
        e, y = str(e), str(y)
        if ENSMUSG.match(e) and y and y != "nan" and not ENSMUSG.match(y):
            m.setdefault(e, y)
    if verbose:
        print(f"gene_map_from_adata: {len(m)} ENSMUSG -> symbol pairs")
    return m


def panel_coverage(panel: Sequence[str], sn_de: pd.DataFrame,
                   fdr: float = 0.10, verbose: bool = True) -> pd.DataFrame:
    """How much of the snRNA-seq result the shared panel can actually test.

    This is the number that decides whether intersecting the two panels was
    acceptable or whether you should analyse the production sections alone. A
    shared panel that drops the genes you set out to validate is a smaller panel
    for no benefit.
    """
    panel = set(map(str, panel))
    sig = sn_de[sn_de["FDR"] < fdr].copy()
    sig["on_panel"] = sig["gene_symbol"].astype(str).isin(panel)
    by_ct = (sig.groupby("cell_type")["on_panel"]
             .agg(n_deg="size", n_on_panel="sum").reset_index())
    by_ct["frac"] = by_ct["n_on_panel"] / by_ct["n_deg"]
    by_ct = by_ct.sort_values("n_deg", ascending=False)
    if verbose:
        print(f"snRNA-seq DEGs at FDR<{fdr}: {len(sig)}; "
              f"{int(sig['on_panel'].sum())} measurable on the shared panel "
              f"({sig['on_panel'].mean():.0%})")
        print(by_ct.head(15).round(2).to_string(index=False))
        miss = sorted(sig.loc[~sig["on_panel"], "gene_symbol"].unique())
        if miss:
            print(f"\nNot on panel ({len(miss)}): {miss[:25]}")
    return by_ct


def canonical_names(var: pd.DataFrame, rename_map: Optional[Dict[str, str]] = None,
                    gene_id_col: Optional[str] = None) -> np.ndarray:
    """Gene names for one section, in a single namespace.

    `gene_id_col` overrides the index; `rename_map` then translates whatever
    remains (typically ENSMUSG -> symbol). Unmapped names pass through unchanged
    so nothing disappears without appearing in the non-shared report.
    """
    if gene_id_col is not None and gene_id_col in var.columns:
        names = var[gene_id_col].astype(str).values
    else:
        names = np.asarray(var.index, dtype=object)
    if rename_map:
        names = np.array([rename_map.get(str(x), str(x)) for x in names],
                         dtype=object)
    return names


def apply_exclusions(samples: Sequence[dict], region: Optional[str],
                     exclude: Optional[Dict[str, Sequence[str]]],
                     key: str = "sample_id",
                     verbose: bool = True) -> List[dict]:
    """Drop sections whose tissue was damaged in `region`.

    Exclusions are per region, not global: a section torn through hypothalamus
    is still perfectly good for isocortex. Dropping it everywhere throws away
    usable data and, because damage is rarely balanced across genotype, can bias
    regions that were never affected.

    Reports the surviving genotype balance, because that is the thing that
    determines whether an exclusion set is safe. A drop that leaves 8 WT and 3
    HET has traded a tissue-quality problem for a worse statistical one.
    """
    if not exclude or region is None or region not in exclude:
        return list(samples)
    drop = set(map(str, exclude[region]))
    kept = [s for s in samples if str(s.get(key)) not in drop]
    missing = drop - {str(s.get(key)) for s in samples}

    if verbose:
        before = pd.Series([s.get("genotype") for s in samples]).value_counts()
        after = pd.Series([s.get("genotype") for s in kept]).value_counts()
        print(f"  exclusions for {region}: dropped {len(samples) - len(kept)} "
              f"section(s)")
        print(f"    genotype before {before.to_dict()} -> after {after.to_dict()}")
        if missing:
            warnings.warn(
                f"{region}: {len(missing)} exclusion ID(s) matched no section "
                f"({sorted(missing)[:5]}). Check they are '{key}' values.")
        if len(after) < 2 or after.min() < 3:
            warnings.warn(
                f"{region}: only {after.to_dict()} sections remain after "
                f"exclusions — too few for a genotype contrast.")
        elif before.min() > 0 and (after / before).min() < 0.6:
            warnings.warn(
                f"{region}: exclusions removed >40% of one genotype "
                f"({(after / before).round(2).to_dict()} retained). Damage is "
                f"not balanced across genotype; note this in the methods.")
    return kept


def _resolve_region_mask(obs: pd.DataFrame, region: str,
                         region_combine: Optional[dict] = None,
                         auto_combine: bool = True) -> Optional[np.ndarray]:
    """Boolean mask for `region`, OR-ing split sub-columns. None if unresolvable.

    Same resolution order as spatial_figure_panels: explicit region_combine, then an
    exact column, then `region.l`/`region.r`/`region.1`/`region.2`.
    """
    cols = list(obs.columns)

    def as_bool(c):
        v = obs[c].to_numpy()
        if v.dtype == bool:
            return v
        return (pd.Series(v).astype(str).str.lower()
                .isin(["true", "1", "1.0"]).to_numpy())

    use = None
    if region_combine and region in region_combine:
        use = [c for c in region_combine[region] if c in cols]
    elif region in cols:
        use = [region]
    elif auto_combine:
        pat = re.compile(rf"^{re.escape(region)}\.(l|r|left|right|\d+)$", re.I)
        use = [c for c in cols if pat.match(c)]
    if not use:
        return None
    m = np.zeros(len(obs), bool)
    for c in use:
        m |= as_bool(c)
    return m


def discover_regions(samples: Sequence[dict], min_sections: int = 4,
                     ignore: Sequence[str] = ()) -> pd.DataFrame:
    """List candidate region columns and how many sections carry each.

    Run this before anything else — a region present in 3 of 20 sections cannot
    support a genotype contrast no matter how many cells it has.
    """
    hits: Dict[str, set] = {}
    for s in samples:
        a = sc.read_h5ad(s["path"], backed="r")
        try:
            for c in a.obs.columns:
                v = a.obs[c]
                is_boolish = (v.dtype == bool) or (
                    v.dtype == object and set(v.astype(str).str.lower().unique())
                    <= {"true", "false", "nan", "1", "0", "1.0", "0.0"})
                if not is_boolish:
                    continue
                base = re.sub(r"\.(l|r|left|right|\d+)$", "", c, flags=re.I)
                if base in ignore:
                    continue
                hits.setdefault(base, set()).add(s["sample_id"])
        finally:
            if a.isbacked:
                a.file.close()
    out = (pd.DataFrame([{"region": k, "n_sections": len(v)} for k, v in hits.items()])
           .sort_values("n_sections", ascending=False).reset_index(drop=True))
    out["usable"] = out["n_sections"] >= min_sections
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. Aggregation
# ─────────────────────────────────────────────────────────────────────────────

def _sum_one_section(adata, cell_type_col: str, mask: np.ndarray,
                     gene_mask: np.ndarray, layer: Optional[str],
                     names: Optional[np.ndarray] = None):
    """(counts_df, n_expr_df, n_cells) for one section, columns = cell types."""
    M = adata.layers[layer] if layer else adata.X
    if not issparse(M):
        M = csr_matrix(M)
    M = M[mask][:, gene_mask]

    ct = adata.obs.loc[mask, cell_type_col].astype(str)
    cat = pd.Categorical(ct)
    groups, codes = list(cat.categories), cat.codes
    if len(groups) == 0:
        return None, None, None

    G = coo_matrix((np.ones(M.shape[0]), (codes, np.arange(M.shape[0]))),
                   shape=(len(groups), M.shape[0])).tocsr()
    P = np.asarray((G @ M).todense())
    B = np.asarray((G @ (M > 0).astype(np.float32)).todense())

    genes = (np.asarray(names) if names is not None
             else np.asarray(adata.var_names))[gene_mask]
    counts = pd.DataFrame(P, index=groups, columns=genes).T
    n_expr = pd.DataFrame(B, index=groups, columns=genes).T
    n_cells = pd.Series(np.bincount(codes[codes >= 0], minlength=len(groups)),
                        index=groups)
    return counts, n_expr, n_cells


def aggregate_spatial(
    samples: Sequence[dict],
    region: Optional[str] = None,
    cell_type_col: str = "subclass_name",
    mouse_key: str = "sample_id",
    obs_keys: Sequence[str] = ("genotype", "sex", "batch"),
    layer: Optional[str] = None,
    region_combine: Optional[dict] = None,
    auto_combine: bool = True,
    extra_drop: Sequence[str] = (),
    genes: Optional[Sequence[str]] = None,
    rename_map: Optional[Dict[str, str]] = None,
    gene_id_col: Optional[str] = None,
    exclude: Optional[Dict[str, Sequence[str]]] = None,
    exclude_key: str = "sample_id",
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stream sections, sum counts to (mouse x cell type) within `region`.

    Sections sharing a `mouse_key` are summed into one pseudosample. This is the
    part that matters most: if the same animal contributed two sections and they
    enter as separate columns, they are pseudoreplicates and every p-value from
    the run is anticonservative.

    `region=None` aggregates the whole section.

    Returns (counts_gxs, n_expr_gxs, meta) in exactly the shape
    pseudobulk_de.run_de_all expects.
    """
    # Exclusions first, but the panel is resolved from ALL sections so the gene
    # set stays identical across regions — otherwise a region whose exclusions
    # happened to remove the last pilot section would silently test a different
    # (larger) panel than its neighbours, and DEG counts would not be comparable.
    if genes is None:
        genes = common_panel(samples, extra_drop=extra_drop,
                             rename_map=rename_map, gene_id_col=gene_id_col,
                             verbose=verbose)
    genes = list(genes)
    samples = apply_exclusions(samples, region, exclude, exclude_key, verbose)
    if not samples:
        raise ValueError(f"All sections excluded for region={region!r}.")

    counts_parts, nexpr_parts, meta_rows = {}, {}, {}
    n_skipped, dropped_report = 0, None

    for s in samples:
        a = sc.read_h5ad(s["path"])
        try:
            if layer == "raw":
                a = a.raw.to_adata()
            lyr = None if layer == "raw" else layer
            if lyr is not None and lyr not in a.layers:
                raise ValueError(f"{s['sample_id']}: no layer '{layer}'")
            names = canonical_names(a.var, rename_map, gene_id_col)
            _, dropped = panel_genes(names, extra_drop)
            if dropped_report is None:
                dropped_report = dropped

            gene_mask = np.isin(names, genes)
            # Two accessions can map to the same symbol; keep the first so the
            # matrix stays aligned to `genes` rather than silently gaining rows.
            dup = pd.Series(names[gene_mask]).duplicated().values
            if dup.any():
                pos = np.flatnonzero(gene_mask)[dup]
                gene_mask[pos] = False
                if verbose:
                    print(f"  {s['sample_id']}: {dup.sum()} duplicate gene "
                          f"name(s) after mapping — first occurrence kept")
            if gene_mask.sum() != len(genes):
                missing = sorted(set(genes) - set(names[gene_mask]))
                raise ValueError(
                    f"{s['sample_id']}: {gene_mask.sum()} of {len(genes)} shared "
                    f"panel genes found; missing e.g. {missing[:6]}")

            if region is None:
                mask = np.ones(a.n_obs, bool)
            else:
                mask = _resolve_region_mask(a.obs, region, region_combine,
                                            auto_combine)
                if mask is None or mask.sum() == 0:
                    n_skipped += 1
                    if verbose:
                        print(f"  {s['sample_id']}: no '{region}' — skipped")
                    continue

            if cell_type_col not in a.obs.columns:
                raise KeyError(f"{s['sample_id']}: no obs column "
                               f"'{cell_type_col}'")

            c, b, ncell = _sum_one_section(a, cell_type_col, mask, gene_mask,
                                           lyr, names=names)
            if c is None:
                continue
            # canonical order, so every section's Series aligns identically
            c, b = c.reindex(genes), b.reindex(genes)

            mouse = str(s[mouse_key])
            for ct in c.columns:
                key = f"{mouse}||{ct}"
                if key in counts_parts:
                    counts_parts[key] = counts_parts[key] + c[ct]
                    nexpr_parts[key] = nexpr_parts[key] + b[ct]
                    meta_rows[key]["n_cells"] += int(ncell[ct])
                    meta_rows[key]["n_sections"] += 1
                else:
                    counts_parts[key] = c[ct]
                    nexpr_parts[key] = b[ct]
                    row = {"sample": mouse, "cell_type": ct,
                           "n_cells": int(ncell[ct]), "n_sections": 1}
                    for k in obs_keys:
                        row[k] = s.get(k, np.nan)
                    meta_rows[key] = row
            if verbose:
                print(f"  {s['sample_id']}: {int(mask.sum()):,} cells, "
                      f"{len(c.columns)} cell types")
        finally:
            del a

    if not counts_parts:
        raise ValueError(f"No section contributed cells for region={region!r}.")

    counts_gxs = pd.DataFrame(counts_parts)
    n_expr_gxs = pd.DataFrame(nexpr_parts)

    # A NaN here means gene indices did not align across sections — almost always
    # differing panel versions. Say so, rather than failing inside astype.
    if counts_gxs.isna().any().any():
        bad = counts_gxs.index[counts_gxs.isna().any(axis=1)]
        raise ValueError(
            f"{len(bad)} genes are missing from at least one section "
            f"(e.g. {list(bad[:8])}). Sections are not on the same panel. Pass "
            f"genes=common_panel(samples) explicitly, or inspect with "
            f"common_panel(samples, verbose=True).")

    counts_gxs = counts_gxs.round().astype(np.int64)
    n_expr_gxs = n_expr_gxs.round().astype(np.int32)
    meta = pd.DataFrame(meta_rows).T.reindex(counts_gxs.columns)
    meta.index.name = "pseudosample"
    meta["n_cells"] = meta["n_cells"].astype(int)
    meta["lib_size"] = counts_gxs.sum(axis=0)
    meta["umi_per_cell"] = meta["lib_size"] / meta["n_cells"]

    if verbose:
        multi = int((meta["n_sections"] > 1).sum())
        print(f"\nregion={region}: {counts_gxs.shape[1]:,} pseudosamples x "
              f"{counts_gxs.shape[0]:,} panel genes "
              f"({len(dropped_report or [])} control probes dropped)")
        print(f"  {meta['sample'].nunique()} mice, {n_skipped} sections skipped, "
              f"{multi} pseudosamples pooled from >1 section")
        print(f"  cells/pseudosample: median {meta['n_cells'].median():.0f} "
              f"(range {meta['n_cells'].min()}-{meta['n_cells'].max()})")
        print(f"  transcripts/cell: median {meta['umi_per_cell'].median():.1f}")
    return counts_gxs, n_expr_gxs, meta


# ─────────────────────────────────────────────────────────────────────────────
# 3. DE, with panel-appropriate defaults
# ─────────────────────────────────────────────────────────────────────────────

PANEL_DEFAULTS = dict(
    covariates=("batch", "sex"),
    min_cells=50,                 # Xenium yields far more cells than snRNA-seq
    min_samples_per_genotype=4,
    min_detect_frac=0.05,
    min_genes_tested=100,         # NOT 200 — a 480-plex panel cannot reach it
    robust=True,
)


def run_region_de(counts_gxs, n_expr_gxs, meta, verbose: bool = True, **kwargs):
    """pbde.run_de_all with panel defaults. kwargs override PANEL_DEFAULTS."""
    params = {**PANEL_DEFAULTS, **kwargs}
    return pbde.run_de_all(counts_gxs, meta, n_expr_gxs=n_expr_gxs,
                           verbose=verbose, **params)


def run_all_regions(
    samples: Sequence[dict],
    regions: Sequence[str],
    cell_type_col: str = "subclass_name",
    mouse_key: str = "sample_id",
    layer: Optional[str] = None,
    region_combine: Optional[dict] = None,
    agg_kwargs: Optional[dict] = None,
    verbose: bool = True,
    **de_kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, tuple]]:
    """Aggregate and run DE region by region. Returns (de_all, qc_all, cache).

    `cache[region] = (counts_gxs, n_expr_gxs, meta)` so you can re-run DE with
    different parameters without re-reading every h5ad.
    """
    agg_kwargs = dict(agg_kwargs or {})
    if "genes" not in agg_kwargs:
        if verbose:
            print("Resolving shared panel across sections...")
        agg_kwargs["genes"] = common_panel(
            samples, extra_drop=agg_kwargs.get("extra_drop", ()),
            rename_map=agg_kwargs.get("rename_map"),
            gene_id_col=agg_kwargs.get("gene_id_col"), verbose=verbose)

    de_frames, qc_frames, cache = [], [], {}
    for reg in regions:
        if verbose:
            print(f"\n{'='*70}\n{reg}\n{'='*70}")
        try:
            c, b, m = aggregate_spatial(
                samples, region=reg, cell_type_col=cell_type_col,
                mouse_key=mouse_key, layer=layer,
                region_combine=region_combine, verbose=verbose, **agg_kwargs)
        except ValueError as e:
            warnings.warn(f"{reg}: {e}")
            continue
        cache[reg] = (c, b, m)
        de, qc = run_region_de(c, b, m, verbose=verbose, **de_kwargs)
        if not de.empty:
            de["region"] = reg
            de_frames.append(de)
        qc["region"] = reg
        qc_frames.append(qc)

    de_all = (pd.concat(de_frames, ignore_index=True) if de_frames
              else pd.DataFrame())
    qc_all = (pd.concat(qc_frames, ignore_index=True) if qc_frames
              else pd.DataFrame())
    if verbose and not de_all.empty:
        n = de_all[de_all["FDR"] < 0.10].groupby("region").size()
        print(f"\n{'='*70}\nDEGs at FDR<0.10 per region:")
        print(n.to_string())
    return de_all, qc_all, cache


# ─────────────────────────────────────────────────────────────────────────────
# 4. Controls
# ─────────────────────────────────────────────────────────────────────────────

def normalization_check(counts_gxs: pd.DataFrame, meta: pd.DataFrame,
                        cell_type: str) -> pd.DataFrame:
    """TMM factors for one cell type.

    TMM assumes most genes are non-DE and that up/down are roughly symmetric. On
    a curated marker panel that assumption is weaker than on a transcriptome, so
    check the factors are tight before trusting the default. A spread beyond
    ~0.7-1.4, or factors that track genotype, means rerun with
    norm_method="none" and compare the DEG lists.
    """
    if pbde.ep is None:
        raise ImportError("edgepython not importable")
    ids = meta.index[meta["cell_type"] == cell_type]
    mat = counts_gxs[ids].values.astype(np.int64)
    m = meta.loc[ids]
    y = pbde.ep.make_dgelist(counts=mat, group=m["genotype"].values)
    y = pbde.ep.calc_norm_factors(y)
    nf = np.asarray(getattr(y, "samples", y)["norm_factors"]
                    if not hasattr(y, "norm_factors")
                    else y.norm_factors).ravel()
    out = pd.DataFrame({"pseudosample": ids, "genotype": m["genotype"].values,
                        "n_cells": m["n_cells"].values, "norm_factor": nf})
    by_geno = out.groupby("genotype")["norm_factor"].mean()
    print(f"{cell_type}: norm factors {nf.min():.3f}-{nf.max():.3f}")
    print(f"  mean by genotype: {by_geno.to_dict()}")
    if nf.max() / nf.min() > 2:
        warnings.warn("Norm factors span >2x — composition bias is large for a "
                      "targeted panel. Compare against norm_method='none'.")
    if abs(by_geno.diff().iloc[-1]) > 0.05:
        warnings.warn("Norm factors differ systematically by genotype — TMM may "
                      "be absorbing real signal.")
    return out


def marker_control(counts_gxs: pd.DataFrame, meta: pd.DataFrame,
                   markers: Dict[str, Sequence[str]],
                   min_fold: float = 5.0) -> pd.DataFrame:
    """Replacement for pbde.sex_gene_control, which no-ops on a panel.

    Ddx3y/Uty/Eif2s3y/Xist are almost never on a Xenium panel, so that check
    returns an empty frame and silently stops validating the metadata join. This
    does the same job with panel-native genes: each marker should be strongly
    enriched in its own cell type relative to all others.

    markers : {"L2/3 IT CTX Glut": ["Cux2", "Rasgrf2"], "Astro-TE NN": ["Aqp4"]}
    """
    cpm = counts_gxs / counts_gxs.sum(axis=0) * 1e6
    rows = []
    for ct, genes in markers.items():
        ids = meta.index[meta["cell_type"].astype(str) == ct]
        other = meta.index[meta["cell_type"].astype(str) != ct]
        if len(ids) == 0:
            warnings.warn(f"marker_control: cell type '{ct}' absent")
            continue
        for g in genes:
            if g not in cpm.index:
                warnings.warn(f"marker_control: '{g}' not on panel")
                continue
            a, b = cpm.loc[g, ids].mean(), cpm.loc[g, other].mean()
            rows.append(dict(cell_type=ct, gene=g, cpm_in=a, cpm_out=b,
                             fold=a / max(b, 1e-6)))
    out = pd.DataFrame(rows)
    if not out.empty:
        print(out.round(2).to_string(index=False))
        bad = out[out["fold"] < min_fold]
        if len(bad):
            warnings.warn(
                f"{len(bad)} marker(s) enriched <{min_fold}x in their own cell "
                f"type: {bad['gene'].tolist()}. Either the sample-sheet join or "
                f"the cell type transfer is wrong, or segmentation bleed-through "
                f"is severe.")
    return out


def crossvalidate_with_snrna(
    spatial_de: pd.DataFrame,
    sn_de: pd.DataFrame,
    fdr: float = 0.10,
    min_genes: int = 30,
    match_on: str = "cell_type",
) -> pd.DataFrame:
    """The positive control, since Myt1l cannot serve as one.

    The panel probe does not span the point mutation, so Myt1l transcript level
    is expected to be genotype-invariant — its logFC says nothing about whether
    the model works. What does: whether spatial logFCs agree with snRNA-seq
    logFCs on the genes both assays measure.

    Per matched cell type, reports Pearson r over shared genes, and sign
    concordance restricted to the snRNA-seq DEGs (the informative subset — r over
    all shared genes is diluted by hundreds of true nulls).
    """
    rows = []
    shared_cts = (set(spatial_de[match_on].astype(str))
                  & set(sn_de[match_on].astype(str)))
    for ct in sorted(shared_cts):
        sp = spatial_de[spatial_de[match_on].astype(str) == ct]
        sn = sn_de[sn_de[match_on].astype(str) == ct]
        sp = sp.drop_duplicates("gene_symbol").set_index("gene_symbol")
        sn = sn.drop_duplicates("gene_symbol").set_index("gene_symbol")
        g = sp.index.intersection(sn.index)
        if len(g) < min_genes:
            continue
        r = np.corrcoef(sp.loc[g, "logFC"], sn.loc[g, "logFC"])[0, 1]

        hit = sn.loc[g]
        hit = hit[hit["FDR"] < fdr]
        if len(hit):
            same = np.sign(sp.loc[hit.index, "logFC"]) == np.sign(hit["logFC"])
            conc, n_hit = float(same.mean()), int(len(hit))
            # one-sided binomial vs 50/50
            from scipy.stats import binomtest
            p = binomtest(int(same.sum()), n_hit, 0.5, alternative="greater").pvalue
        else:
            conc, n_hit, p = np.nan, 0, np.nan

        rows.append(dict(cell_type=ct, n_shared_genes=len(g), pearson_r=r,
                         n_snrna_deg_on_panel=n_hit, sign_concordance=conc,
                         p_concordance=p))
    out = pd.DataFrame(rows).sort_values("n_snrna_deg_on_panel", ascending=False)
    if not out.empty:
        print(out.round(3).to_string(index=False))
        pooled = out["n_snrna_deg_on_panel"].sum()
        print(f"\n{pooled} snRNA-seq DEG x cell-type pairs are measurable on the "
              f"panel; median sign concordance "
              f"{out['sign_concordance'].median():.2f}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 5. Segmentation bleed-through
# ─────────────────────────────────────────────────────────────────────────────

def gene_specificity(counts_gxs: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """For each (gene, cell type): its CPM there vs the highest CPM elsewhere.

    A DEG whose gene is expressed 20x higher in a neighbouring cell type is a
    bleed-through candidate: transcripts misassigned across segmentation
    boundaries scale with local neighbourhood composition, so a genotype
    difference in what sits next to a cell type produces an apparent expression
    difference inside it.
    """
    cpm = counts_gxs / counts_gxs.sum(axis=0) * 1e6
    ct = meta["cell_type"].astype(str)
    prof = cpm.T.groupby(ct.values).mean().T          # genes x cell types
    rows = []
    for c in prof.columns:
        others = prof.drop(columns=[c])
        rows.append(pd.DataFrame({
            "gene_symbol": prof.index, "cell_type": c,
            "cpm_self": prof[c].values,
            "cpm_max_other": others.max(axis=1).values,
            "top_other_cell_type": others.idxmax(axis=1).values,
        }))
    out = pd.concat(rows, ignore_index=True)
    out["specificity"] = out["cpm_self"] / out["cpm_max_other"].clip(lower=1e-6)
    return out


def flag_bleedthrough(de_all: pd.DataFrame, spec: pd.DataFrame,
                      fdr: float = 0.10, spec_warn: float = 1.0) -> pd.DataFrame:
    """Annotate significant hits with specificity and flag the risky ones.

    Interpretation: a hit with specificity < 1 is a gene the cell type does not
    own — it is expressed more highly by a neighbour. That does not make it
    false, but it cannot be reported as cell-intrinsic without a spatial control
    (e.g. showing the effect survives when the cell type is restricted to cells
    far from the neighbour, or that neighbour abundance is unchanged).
    """
    sig = de_all[de_all["FDR"] < fdr].copy()
    if sig.empty:
        print("No significant hits at this threshold.")
        return sig
    keys = ["gene_symbol", "cell_type"]
    out = sig.merge(spec[keys + ["specificity", "top_other_cell_type",
                                 "cpm_self", "cpm_max_other"]],
                    on=keys, how="left")
    out["bleedthrough_risk"] = out["specificity"] < spec_warn
    n = int(out["bleedthrough_risk"].sum())
    print(f"{n}/{len(out)} significant hits are for genes expressed more highly "
          f"in another cell type (specificity < {spec_warn}).")
    if n:
        print(out[out["bleedthrough_risk"]]
              .nsmallest(min(n, 15), "specificity")
              [["cell_type", "gene_symbol", "logFC", "FDR", "specificity",
                "top_other_cell_type"]].round(3).to_string(index=False))
    return out.sort_values("specificity")
