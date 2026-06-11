"""
plot_tf_boxplots.py
────────────────────────────────────────────────────────────────
Figure 2D — Boxplots of top 5 TF DEGs in MYT1L HET vs WT mice.

Expects these objects already in scope (from all-flex-pseudo-de.ipynb):
  - pseudobulk  : DataFrame (groups × genes), raw pseudobulk counts
  - meta        : DataFrame (groups × metadata), index = "mouse_id_subclass_name"
  - de_all      : DataFrame of pseudobulk DE results
  - adata       : AnnData (used as fallback if pseudobulk not available)

Run from within the notebook or import and call plot_tf_boxplots().
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import seaborn as sns
from scipy.sparse import issparse


# ── Panel definitions ─────────────────────────────────────────────────────────
# (gene, exact subclass_name in meta, region label, HET color)
TF_PANELS = [
    ("Myt1l", "037 DG Glut",            "Hippocampus",  "#2A788E"),
    ("Cux2",  "006 L4/5 IT CTX Glut",   "Cortex",       "#39B185"),
    ("Sox8",  "014 LA-BLA-BMA-PA Glut", "Amygdala",     "#CF597E"),
    ("Epas1", "128 VMH Fezf1 Glut",     "Hypothalamus", "#E07A00"),
    ("Rara",  "016 CA1-ProS Glut",      "Hippocampus",  "#7B5EA7"),
]

WT_COLOR    = "#A8A8A8"
SAVE_PATH   = "../res/tf_boxplots_top5.png"


# ── Helper: compute log2-CPM from pseudobulk raw counts ──────────────────────
def _compute_logcpm(pseudobulk: pd.DataFrame) -> pd.DataFrame:
    """
    log2-CPM with a +0.5 prior count offset (matches edgeR default).
    Returns a DataFrame with the same index/columns as pseudobulk.
    """
    lib_size = pseudobulk.sum(axis=1)                        # total counts/group
    cpm      = pseudobulk.divide(lib_size, axis=0) * 1e6
    return np.log2(cpm + 0.5)


# ── Helper: fall back to per-cell expression if pseudobulk unavailable ────────
def _pseudobulk_from_adata(adata, gene: str, ct: str,
                            cell_type_col="subclass_name",
                            sample_col="mouse_id",
                            genotype_col="genotype") -> pd.DataFrame:
    """
    Compute per-sample mean log-normalised expression directly from adata.
    Used as a fallback; pseudobulk CPM is preferred.
    """
    ct_mask = adata.obs[cell_type_col] == ct
    adata_ct = adata[ct_mask]
    if gene not in adata_ct.var_names:
        return pd.DataFrame()

    gene_idx = list(adata_ct.var_names).index(gene)

    if 'counts' in adata_ct.layers:
        X = adata_ct.layers['counts']
    else:
        X = adata_ct.X

    if issparse(X):
        expr = np.asarray(X[:, gene_idx].todense()).flatten()
    else:
        expr = X[:, gene_idx]

    # log-normalise per cell, then average per sample
    total = np.asarray(X.sum(axis=1)).flatten()
    lognorm = np.log1p(expr / (total + 1) * 1e4)   # log(TP10K + 1)

    obs = adata_ct.obs[[sample_col, genotype_col]].copy()
    obs['lognorm'] = lognorm
    result = (obs.groupby([sample_col, genotype_col])['lognorm']
                 .mean()
                 .reset_index()
                 .rename(columns={'lognorm': 'logCPM', genotype_col: 'Genotype'}))
    return result[['logCPM', 'Genotype']]


# ── Helper: FDR label from de_all ────────────────────────────────────────────
def _fdr_label(de_all: pd.DataFrame, gene: str, ct: str) -> str:
    row = de_all[(de_all['gene_symbol'] == gene) & (de_all['cell_type'] == ct)]
    if row.empty:
        return ''
    fdr = row['FDR'].values[0]
    if fdr < 0.001:
        return f'FDR = {fdr:.1e}'
    return f'FDR = {fdr:.3f}'


# ── Helper: significance bracket ─────────────────────────────────────────────
def _draw_bracket(ax, y_bar, tip_h, fdr_str, color='#444'):
    ax.plot([0, 0, 1, 1],
            [y_bar - tip_h, y_bar, y_bar, y_bar - tip_h],
            lw=0.8, color=color, solid_capstyle='round')
    ax.text(0.5, y_bar, fdr_str,
            ha='center', va='bottom', fontsize=8, color=color,
            transform=ax.get_xaxis_transform())    # x in data, y in axes (0–1)


# ── Main plotting function ────────────────────────────────────────────────────
def plot_tf_boxplots(
    pseudobulk,
    meta,
    de_all,
    adata=None,
    panels=TF_PANELS,
    save_path=SAVE_PATH,
):
    """
    Draw 5-panel boxplot figure for top TF DEGs.

    Parameters
    ----------
    pseudobulk : pd.DataFrame  (groups × genes), raw pseudobulk counts
    meta       : pd.DataFrame  (groups × metadata), index = group IDs
    de_all     : pd.DataFrame  pseudobulk DE results
    adata      : AnnData       used as fallback if pseudobulk index misses a CT
    panels     : list of (gene, ct, region, color) tuples
    save_path  : str           output PNG path
    """
    # Validate cell types present in meta
    available_cts = set(meta['subclass_name'].unique())
    for gene, ct, *_ in panels:
        if ct not in available_cts:
            print(f"  WARNING: '{ct}' not found in meta['subclass_name']. "
                  f"Check spelling against: {[c for c in sorted(available_cts) if ct[:6] in c]}")

    logcpm_df = _compute_logcpm(pseudobulk)

    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.8))
    fig.subplots_adjust(wspace=0.38)

    for ax, (gene, ct, region, het_color) in zip(axes, panels):

        # ── Pull data ────────────────────────────────────────────────────
        ct_meta = meta[meta['subclass_name'] == ct]

        if ct_meta.empty or gene not in logcpm_df.columns:
            # Fallback: compute from adata
            if adata is not None:
                plot_df = _pseudobulk_from_adata(adata, gene, ct)
                y_label = 'log(TP10K+1)'
                if plot_df.empty:
                    ax.text(0.5, 0.5, f'no data\n{gene}', ha='center', va='center',
                            transform=ax.transAxes, fontsize=9, color='gray')
                    ax.axis('off')
                    continue
            else:
                ax.text(0.5, 0.5, f'no data\n{gene}', ha='center', va='center',
                        transform=ax.transAxes, fontsize=9, color='gray')
                ax.axis('off')
                continue
        else:
            plot_df = pd.DataFrame({
                'logCPM':   logcpm_df.loc[ct_meta.index, gene].values,
                'Genotype': ct_meta['genotype'].values,
            })
            y_label = 'log₂-CPM'

        # Drop any NaN rows
        plot_df = plot_df.dropna()

        palette   = {'WT': WT_COLOR, 'HET': het_color}
        geno_order = ['WT', 'HET']

        # ── Boxplot ──────────────────────────────────────────────────────
        sns.boxplot(
            data=plot_df, x='Genotype', y='logCPM', order=geno_order,
            palette=palette, width=0.42, linewidth=0.85,
            fliersize=0, saturation=1.0, ax=ax,
            boxprops=dict(alpha=0.5, zorder=2),
            whiskerprops=dict(linewidth=0.85),
            capprops=dict(linewidth=0.85),
            medianprops=dict(color='black', linewidth=1.3, zorder=5),
        )

        # ── Strip plot ───────────────────────────────────────────────────
        sns.stripplot(
            data=plot_df, x='Genotype', y='logCPM', order=geno_order,
            palette=palette, size=5, jitter=0.13, alpha=0.88, ax=ax,
            linewidth=0.5, edgecolor='white', zorder=6,
        )

        # ── FDR annotation bracket (all in data coordinates) ────────────
        fdr_str = _fdr_label(de_all, gene, ct)
        vals    = plot_df['logCPM']
        y_min_v = vals.min()
        y_max_v = vals.max()
        y_span  = y_max_v - y_min_v if y_max_v != y_min_v else 1.0

        if fdr_str:
            tip_h = y_span * 0.03
            y_bar = y_max_v + y_span * 0.06          # small gap above max point
            ax.plot([0, 0, 1, 1],
                    [y_bar - tip_h, y_bar, y_bar, y_bar - tip_h],
                    lw=0.8, color='#555', transform=ax.transData,
                    solid_capstyle='round')
            ax.text(0.5, y_bar + tip_h * 0.5, fdr_str,
                    ha='center', va='bottom', fontsize=7.5, color='#444',
                    transform=ax.transData)           # data coords throughout
            ax.set_ylim(y_min_v - y_span * 0.05,
                        y_bar + y_span * 0.16)        # tight: just fits the text
        else:
            ax.set_ylim(y_min_v - y_span * 0.05,
                        y_max_v + y_span * 0.10)

        # ── Formatting ───────────────────────────────────────────────────
        # Italic gene name as panel title
        ax.set_title(f'$\\it{{{gene}}}$', fontsize=12, pad=8, fontweight='normal',
                     color='#1a1a1a')

        # Region label above title
        ax.text(0.5, 1.14, region,
                ha='center', va='bottom', transform=ax.transAxes,
                fontsize=8, color=het_color, style='italic')

        # Cell type label below x-axis (drop leading number)
        ct_label = ct.split(' ', 1)[1] if ' ' in ct else ct
        ax.text(0.5, -0.19, ct_label,
                ha='center', va='top', transform=ax.transAxes,
                fontsize=7, color='#666')

        ax.set_xlabel('')
        ax.set_ylabel(y_label if ax is axes[0] else '', fontsize=9)
        ax.tick_params(axis='x', labelsize=9)
        ax.tick_params(axis='y', labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)

    # ── n per group legend (count unique mice per genotype) ─────────────
    n_wt  = meta.loc[meta['genotype'] == 'WT',  'mouse_id'].nunique()
    n_het = meta.loc[meta['genotype'] == 'HET', 'mouse_id'].nunique()
    fig.text(
        0.5, -0.04,
        f'Each point = one mouse  (WT n = {n_wt}, HET n = {n_het})',
        ha='center', fontsize=8.5, color='#777',
    )

    fig.suptitle(
        'TF dysregulation across cell types in MYT1L haploinsufficiency',
        fontsize=11, y=1.18, color='#222',
    )

    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"Saved → {save_path}")
    plt.show()
    return fig, axes


# ── Entry point (call from notebook) ─────────────────────────────────────────
if __name__ == "__main__":
    # These must already be defined in the calling notebook scope
    fig, axes = plot_tf_boxplots(
        pseudobulk=pseudobulk,
        meta=meta,
        de_all=de_all,
        adata=adata,
    )