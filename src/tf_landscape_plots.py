# ─────────────────────────────────────────────────────────────────────────────
# TF landscape visualisations — for use when significant TF DEGs are sparse.
#
# Two complementary plots:
#   plot_tf_heatmap()  — logFC heatmap across cell types, one panel per region
#   plot_tf_dotplot()  — bubble chart: logFC (colour) × -log10(FDR) (size)
#                        for the top-N TFs across all regions
#
# Both show the full ranked landscape rather than requiring significance,
# with significance overlaid as annotations / opacity.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from pathlib import Path
from typing import Optional, List


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Per-region TF logFC heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_tf_heatmap(
    de_tfs: pd.DataFrame,
    tf_summary: pd.DataFrame,
    regions: Optional[List[str]] = None,
    top_n_tfs: int = 30,          # TFs shown per region (ranked by max |logFC|)
    top_n_cts: int = 12,          # cell types shown per region
    select_by: str = 'max_lfc',   # 'max_lfc' | 'min_fdr' | 'n_sig'
    nominal_p: float = 0.10,      # p-value (not FDR) used to pick candidate TFs
    fdr_sig: float = 0.10,        # FDR threshold for significance dot overlay
    lfc_sig: float = 0.25,
    cmap: str = 'RdBu_r',
    lfc_vmax: float = 1.5,        # logFC colour scale limit (symmetric)
    out_dir: str = '../res',
    figsize_per_region: tuple = (10, 7),
):
    """
    For each brain region: heatmap of TF logFC (rows = TFs, cols = cell types).

    TFs shown are those with the strongest signal *within that region*,
    selected by max |logFC| (or min FDR, or n_sig) across the region's
    cell types, using a lenient nominal-p filter so we capture subtle signals.

    Significant hits (FDR ≤ fdr_sig, |logFC| ≥ lfc_sig) are marked with a dot.
    Cells with no test result are shown in light grey.

    Parameters
    ──────────
    select_by : how to rank TFs for display
        'max_lfc'  — by max |logFC| across cell types in the region
        'min_fdr'  — by min FDR across cell types
        'n_sig'    — by number of cell types where FDR ≤ fdr_sig
    nominal_p : lenient p-value gate to pre-filter TFs before ranking
                (set to 1.0 to use all tested TFs)
    """
    REGION_ORDER = [
        'Cortex', 'Hippocampus', 'Striatum', 'Amygdala',
        'Hypothalamus', 'Thalamus', 'Brainstem', 'Olfactory Bulb',
    ]

    if 'region' not in tf_summary.columns:
        raise ValueError("tf_summary must have a 'region' column")

    if regions is None:
        present = set(tf_summary['region'].dropna().unique())
        regions = [r for r in REGION_ORDER if r in present]

    figs = {}
    for region in regions:
        # ── Cell types in this region ────────────────────────────────────────
        rdf = tf_summary[tf_summary['region'] == region]
        cts = (rdf.nlargest(top_n_cts, 'n_tf_DEGs')['cell_type'].tolist()
               if top_n_cts else rdf['cell_type'].tolist())
        if not cts:
            print(f"  '{region}': no cell types — skipping")
            continue

        region_de = de_tfs[de_tfs['cell_type'].isin(cts)].copy()
        if region_de.empty:
            print(f"  '{region}': no DE data — skipping")
            continue

        # ── Select TFs to display ─────────────────────────────────────────────
        # 1. Lenient pre-filter: keep TFs with p < nominal_p in ≥1 cell type
        candidate_tfs = set(
            region_de[region_de['PValue'] <= nominal_p]['gene_symbol'].unique()
        )
        if not candidate_tfs:
            # Fallback: top by max |logFC| regardless of p-value
            candidate_tfs = set(region_de['gene_symbol'].unique())

        cand_de = region_de[region_de['gene_symbol'].isin(candidate_tfs)]

        # 2. Rank candidates
        if select_by == 'min_fdr':
            rank = (cand_de.groupby('gene_symbol')['FDR']
                           .min().sort_values().head(top_n_tfs).index.tolist())
        elif select_by == 'n_sig':
            sig_mask = (cand_de['FDR'] <= fdr_sig) & (cand_de['logFC'].abs() >= lfc_sig)
            rank = (cand_de[sig_mask].groupby('gene_symbol')['cell_type']
                           .nunique().sort_values(ascending=False)
                           .head(top_n_tfs).index.tolist())
            # Pad with max-|logFC| if too few sig TFs
            if len(rank) < top_n_tfs:
                extra = (cand_de.groupby('gene_symbol')['logFC']
                                .apply(lambda x: x.abs().max())
                                .sort_values(ascending=False)
                                .index.tolist())
                rank = list(dict.fromkeys(rank + extra))[:top_n_tfs]
        else:   # max_lfc (default)
            rank = (cand_de.groupby('gene_symbol')['logFC']
                           .apply(lambda x: x.abs().max())
                           .sort_values(ascending=False)
                           .head(top_n_tfs).index.tolist())

        if not rank:
            print(f"  '{region}': no TFs to display — skipping")
            continue

        # ── Build logFC matrix ────────────────────────────────────────────────
        lfc_mat = (region_de[region_de['gene_symbol'].isin(rank)]
                   .pivot_table(index='gene_symbol', columns='cell_type',
                                values='logFC', aggfunc='first')
                   .reindex(index=rank, columns=cts))

        fdr_mat = (region_de[region_de['gene_symbol'].isin(rank)]
                   .pivot_table(index='gene_symbol', columns='cell_type',
                                values='FDR', aggfunc='first')
                   .reindex(index=rank, columns=cts))

        # Shorten cell type labels (last 3 tokens)
        ct_labels = {ct: ' '.join(str(ct).split()[-3:]) for ct in cts}

        # ── Plot ──────────────────────────────────────────────────────────────
        n_rows, n_cols = len(rank), len(cts)
        fig_w = max(figsize_per_region[0], n_cols * 0.9 + 2)
        fig_h = max(figsize_per_region[1], n_rows * 0.38 + 1.5)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        # logFC heatmap
        norm = mcolors.TwoSlopeNorm(vmin=-lfc_vmax, vcenter=0, vmax=lfc_vmax)
        im = ax.imshow(lfc_mat.values, aspect='auto', cmap=cmap, norm=norm,
                       interpolation='none')

        # Grey-out missing values
        missing = np.isnan(lfc_mat.values)
        grey = np.zeros((*missing.shape, 4))
        grey[missing] = [0.88, 0.88, 0.88, 1.0]
        ax.imshow(grey, aspect='auto', interpolation='none')

        # Significance dots
        sig_mask_mat = ((fdr_mat.values <= fdr_sig) &
                        (np.abs(lfc_mat.values) >= lfc_sig))
        ri, ci = np.where(sig_mask_mat)
        ax.scatter(ci, ri, s=18, c='black', marker='.', zorder=3,
                   label=f'FDR≤{fdr_sig}, |logFC|≥{lfc_sig}')

        # Axes
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels([ct_labels[ct] for ct in cts],
                           rotation=40, ha='right', fontsize=8)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(rank, fontsize=8)
        ax.set_title(
            f"{region}  —  top {n_rows} TFs by {select_by}  "
            f"(nominal p<{nominal_p} gate)\n"
            f"Colour = logFC(HET/WT)  ·  dot = FDR≤{fdr_sig}, |logFC|≥{lfc_sig}",
            fontsize=10,
        )

        cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
        cb.set_label('logFC (HET vs WT)', fontsize=9)
        cb.ax.tick_params(labelsize=8)

        ax.legend(handles=[mpatches.Patch(color='none',
                  label=f'• = sig (FDR≤{fdr_sig}, |logFC|≥{lfc_sig})')],
                  loc='lower left', frameon=False, fontsize=7)

        fig.tight_layout()
        out_path = Path(out_dir) / f"tf_heatmap_{region.replace(' ','_')}.png"
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches='tight')
        print(f"  Saved: {out_path}")
        plt.show()
        figs[region] = fig

    return figs


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Global TF bubble / dot chart  (one figure, all regions)
# ─────────────────────────────────────────────────────────────────────────────

def plot_tf_dotplot(
    de_tfs: pd.DataFrame,
    tf_summary: pd.DataFrame,
    top_n_tfs: int = 40,           # TFs to show (ranked globally by max |logFC|)
    nominal_p: float = 0.05,       # lenient gate to pre-filter candidate TFs
    fdr_sig: float = 0.10,
    lfc_sig: float = 0.25,
    max_dot_size: float = 200,
    lfc_vmax: float = 1.5,
    cmap: str = 'RdBu_r',
    highlight: Optional[List[str]] = None,   # e.g. ['Myt1l','Bcl11b']
    out_path: str = '../res/tf_dotplot_global.png',
):
    """
    Bubble chart: rows = top TFs, columns = cell types (sorted by region).

    Dot colour   = logFC (HET vs WT)
    Dot size     = –log10(FDR)   [larger = more significant]
    Empty cell   = TF not detected / not tested in that cell type

    Only TFs with nominal p < nominal_p in ≥1 cell type are included,
    then ranked by max |logFC| across all cell types.

    Parameters
    ──────────
    highlight : gene names to label with a star ★ on the y-axis
    """
    REGION_ORDER = [
        'Cortex','Hippocampus','Striatum','Amygdala',
        'Hypothalamus','Thalamus','Brainstem','Olfactory Bulb',
    ]

    if 'region' not in tf_summary.columns:
        raise ValueError("tf_summary must have a 'region' column")

    # ── Sort cell types by region ────────────────────────────────────────────
    rmap = tf_summary.set_index('cell_type')['region'].to_dict()
    all_cts = tf_summary['cell_type'].tolist()
    region_rank = {r: i for i, r in enumerate(REGION_ORDER)}
    all_cts_sorted = sorted(
        all_cts,
        key=lambda ct: (region_rank.get(rmap.get(ct, 'Unknown'), 99),
                        -(tf_summary.set_index('cell_type')
                                    .reindex([ct])['n_tf_DEGs']
                                    .fillna(0).iloc[0]))
    )
    ct_short = {ct: ' '.join(str(ct).split()[-3:]) for ct in all_cts_sorted}

    # ── Select TFs ──────────────────────────────────────────────────────────
    cand = set(de_tfs[de_tfs['PValue'] <= nominal_p]['gene_symbol'].unique())
    if not cand:
        cand = set(de_tfs['gene_symbol'].unique())

    cand_de = de_tfs[de_tfs['gene_symbol'].isin(cand)]
    top_tfs = (cand_de.groupby('gene_symbol')['logFC']
                      .apply(lambda x: x.abs().max())
                      .sort_values(ascending=False)
                      .head(top_n_tfs)
                      .index.tolist())

    if not top_tfs:
        print("No TFs to plot — try relaxing nominal_p")
        return None

    # ── Build matrices ───────────────────────────────────────────────────────
    sub = de_tfs[de_tfs['gene_symbol'].isin(top_tfs) &
                 de_tfs['cell_type'].isin(all_cts_sorted)]

    lfc_mat = (sub.pivot_table(index='gene_symbol', columns='cell_type',
                               values='logFC', aggfunc='first')
                  .reindex(index=top_tfs, columns=all_cts_sorted))

    fdr_mat = (sub.pivot_table(index='gene_symbol', columns='cell_type',
                               values='FDR', aggfunc='first')
                  .reindex(index=top_tfs, columns=all_cts_sorted))

    # ── Plot ─────────────────────────────────────────────────────────────────
    n_rows, n_cols = len(top_tfs), len(all_cts_sorted)
    fig_w = max(12, n_cols * 0.55 + 3)
    fig_h = max(8,  n_rows * 0.38 + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    norm  = mcolors.TwoSlopeNorm(vmin=-lfc_vmax, vcenter=0, vmax=lfc_vmax)
    cmap_ = plt.get_cmap(cmap)

    for ri, tf in enumerate(top_tfs):
        for ci, ct in enumerate(all_cts_sorted):
            lfc = lfc_mat.loc[tf, ct]
            fdr = fdr_mat.loc[tf, ct]
            if pd.isna(lfc) or pd.isna(fdr):
                continue
            size  = max(5, min(max_dot_size, max_dot_size * (-np.log10(max(fdr, 1e-10))) / 10))
            color = cmap_(norm(lfc))
            edge  = 'black' if (fdr <= fdr_sig and abs(lfc) >= lfc_sig) else 'none'
            ax.scatter(ci, ri, s=size, color=color, edgecolors=edge,
                       linewidths=0.7, zorder=3)

    # Region separators
    prev_region, sep_pos = None, []
    for ci, ct in enumerate(all_cts_sorted):
        r = rmap.get(ct, 'Unknown')
        if r != prev_region and ci > 0:
            sep_pos.append(ci - 0.5)
        prev_region = r
    for xpos in sep_pos:
        ax.axvline(xpos, color='#888', linewidth=0.8, linestyle='--', zorder=1)

    # Region labels at top
    region_mid = {}
    for ci, ct in enumerate(all_cts_sorted):
        r = rmap.get(ct, 'Unknown')
        region_mid.setdefault(r, []).append(ci)
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks([np.mean(v) for v in region_mid.values()])
    ax2.set_xticklabels(list(region_mid.keys()), fontsize=8, rotation=30, ha='left')
    ax2.tick_params(length=0)

    # y-axis TF labels (highlight key genes)
    ylabels = []
    for tf in top_tfs:
        lbl = tf
        if highlight and tf in highlight:
            lbl = f'★ {tf}'
        ylabels.append(lbl)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(ylabels, fontsize=8)

    # x-axis cell type labels
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([ct_short[ct] for ct in all_cts_sorted],
                       rotation=45, ha='right', fontsize=7)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.invert_yaxis()

    # Colourbar
    sm = plt.cm.ScalarMappable(cmap=cmap_, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.01)
    cb.set_label('logFC (HET vs WT)', fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # Size legend
    for fdr_ex, label in [(0.001, 'FDR 0.001'), (0.01, 'FDR 0.01'), (0.1, 'FDR 0.1')]:
        s_ex = max(5, min(max_dot_size, max_dot_size * (-np.log10(fdr_ex)) / 10))
        ax.scatter([], [], s=s_ex, color='grey', label=label)
    ax.scatter([], [], s=30, color='grey', edgecolors='black', linewidths=0.7,
               label=f'FDR≤{fdr_sig} & |logFC|≥{lfc_sig}')
    ax.legend(loc='lower right', fontsize=7, frameon=True,
              framealpha=0.9, title='Dot size = –log₁₀(FDR)', title_fontsize=7)

    ax.set_title(
        f"Top {len(top_tfs)} TFs by max |logFC|  (nominal p<{nominal_p} gate)  "
        f"·  black ring = FDR≤{fdr_sig}, |logFC|≥{lfc_sig}",
        fontsize=10,
    )
    fig.tight_layout()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.show()
    return fig
