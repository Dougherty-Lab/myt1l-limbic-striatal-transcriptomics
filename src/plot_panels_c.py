"""
plot_panels.py
────────────────────────────────────────────────────────────────
Remaining figure panels for MYT1L haploinsufficiency snRNA-seq paper.

Figure 1
  C  – UMAP coloured by brain region
  D  – Cell-type composition stacked bars per sample
  E  – Myt1l expression per major class, HET vs WT

Figure 2
  B  – Volcano plot, 037 DG Glut
  C  – Volcano plot, 016 CA1-ProS Glut
  E  – GO:BP pathway enrichment dot plot

Expects in scope from all-flex-pseudo-de.ipynb:
  adata, de_all, go_all
"""

import re
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import seaborn as sns
from scipy.sparse import issparse


# ══════════════════════════════════════════════════════════════════════════════
# Shared constants
# ══════════════════════════════════════════════════════════════════════════════

REGION_PALETTE = {
    "Cortex":        "#7B5EA7",
    "Hippocampus":   "#2A788E",
    "Striatum":      "#3B82C4",
    "Amygdala":      "#CF597E",
    "Hypothalamus":  "#E07A00",
    "Thalamus":      "#39B185",
    "Brainstem":     "#888780",
    "Olfactory Bulb":"#FAC775",
    "Other":         "#D3D1C7",
}

# Broad class simplification for composition bars
# Keys are substrings matched against class_name (Allen Brain Cell Atlas format)
CLASS_SIMPLIFY = {
    "Glut":  "Glutamatergic",
    "GABA":  "GABAergic",
    "Astro": "Astrocyte",
    "Oligo": "Oligodendrocyte",
    "Immune": "Immune",
    "Vascular":  "Vascular",
}
CLASS_PALETTE = {
    "Glutamatergic":   "#2A788E",
    "GABAergic":       "#51c7db",
    "Astrocyte":       "#E07A00",
    "Oligodendrocyte": "#39B185",
    "Immune":       "#e8d638",
    "Vascular":            "#CF597E",
    "Other":           "#EBEBEB",
}

GENO_ORDER  = ["WT", "HET"]
GENO_COLORS = {"WT": "#2A788E", "HET": "#7AD151"}
#genotype_palette = {"HET": "#7AD151", "WT": "#2A788E"}
#genotype_colors = [genotype_palette[g] for g in adata_clean.obs["genotype"].cat.categories]

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

# ── Compact ABCA region map (subset sufficient for this dataset) ──────────────
_ABCA = {
    "CTX":"Cortex","IT":"Cortex","ET":"Cortex","PT":"Cortex","NP":"Cortex",
    "CT":"Cortex","L2":"Cortex","L3":"Cortex","L4":"Cortex","L5":"Cortex",
    "L6":"Cortex","L6b":"Cortex","RSP":"Cortex","PIR":"Cortex","ENT":"Cortex",
    "CLA":"Cortex","EPd":"Cortex","APr":"Cortex","NLOT":"Cortex",
    "CA1":"Hippocampus","CA2":"Hippocampus","CA3":"Hippocampus",
    "DG":"Hippocampus","SUB":"Hippocampus","HPF":"Hippocampus",
    "HIP":"Hippocampus","ProS":"Hippocampus",
    "STR":"Striatum","CP":"Striatum","ACB":"Striatum","LSX":"Striatum",
    "LS":"Striatum","OT":"Striatum","CNU":"Striatum","MSC":"Striatum",
    "GPe":"Striatum","GPi":"Striatum","SI":"Striatum","BST":"Striatum",
    "MS":"Striatum","NDB":"Striatum","SF":"Striatum",
    "AMY":"Amygdala","LA":"Amygdala","BLA":"Amygdala","MEA":"Amygdala",
    "CEA":"Amygdala","COA":"Amygdala","AAA":"Amygdala","BA":"Amygdala",
    "PAA":"Amygdala","sAMY":"Amygdala","IA":"Amygdala",
    "HY":"Hypothalamus","PVH":"Hypothalamus","LHA":"Hypothalamus",
    "DMH":"Hypothalamus","VMH":"Hypothalamus","ARC":"Hypothalamus",
    "SCH":"Hypothalamus","MM":"Hypothalamus","TU":"Hypothalamus",
    "ZI":"Hypothalamus","ARH":"Hypothalamus","SUM":"Hypothalamus",
    "MPO":"Hypothalamus","MPN":"Hypothalamus","AHN":"Hypothalamus",
    "PMv":"Hypothalamus","PH":"Hypothalamus","AVPV":"Hypothalamus",
    "TH":"Thalamus","ATN":"Thalamus","ILM":"Thalamus","LGd":"Thalamus",
    "MGv":"Thalamus","VPL":"Thalamus","VPM":"Thalamus","MD":"Thalamus",
    "PF":"Thalamus","MH":"Thalamus","LH":"Thalamus","STN":"Thalamus",
    "RE":"Thalamus","CM":"Thalamus","CL":"Thalamus","PCN":"Thalamus",
    "SPA":"Thalamus","SPF":"Thalamus","AD":"Thalamus","PSTN":"Thalamus",
    "MRN":"Brainstem","PAG":"Brainstem","PPN":"Brainstem","SC":"Brainstem",
    "IC":"Brainstem","MB":"Brainstem","SNr":"Brainstem","VTA":"Brainstem",
    "OB":"Olfactory Bulb","AON":"Olfactory Bulb",
}
_INTERNEURON_MAP = {
    "Lamp5":"Cortex","Vip":"Cortex","Sst":"Cortex","Pvalb":"Cortex",
    "Ndnf":"Cortex","Pthlh":"Cortex","Sncg":"Cortex","Meis2":"Striatum",
}


def _parse_region(subclass_name: str) -> str:
    parts = str(subclass_name).strip().split()
    if len(parts) < 2:
        return "Other"
    for tok in parts[1:]:
        for code in re.split(r"[-/]", tok):
            if code in _ABCA:
                return _ABCA[code]
            for key in sorted(_ABCA, key=len, reverse=True):
                if code.startswith(key) and len(key) >= 2:
                    return _ABCA[key]
    marker = parts[1] if len(parts) > 1 else ""
    return _INTERNEURON_MAP.get(marker, "Other")


def _simplify_class(class_name: str) -> str:
    for kw, label in CLASS_SIMPLIFY.items():
        if kw in str(class_name):
            return label
    return "Other"


def _get_log_norm(adata, gene: str) -> np.ndarray:
    """Return log-normalised expression for one gene (per cell)."""
    if gene not in adata.var_names:
        raise KeyError(f"Gene '{gene}' not in adata.var_names")
    idx = list(adata.var_names).index(gene)
    if 'counts' in adata.layers:
        X = adata.layers['counts']
    else:
        X = adata.X
    col = X[:, idx]
    if issparse(col):
        col = np.asarray(col.todense()).flatten()
    total = np.asarray(X.sum(axis=1)).flatten()
    return np.log1p(col / (total + 1) * 1e4)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1C  –  UMAP coloured by brain region
# ══════════════════════════════════════════════════════════════════════════════

def plot_umap_region(
    adata,
    save_path: str = "../res/fig1c_umap_region.png",
):
    """
    Add 'region' to adata.obs (parsed from subclass_name) then plot.
    Returns the modified adata.
    """
    if "region" not in adata.obs.columns:
        adata.obs["region"] = (
            adata.obs["subclass_name"].astype(str).map(_parse_region)
        )
        print("Added adata.obs['region']")

    region_counts = adata.obs["region"].value_counts()
    print(f"Region breakdown:\n{region_counts}\n")

    # Reorder so dominant regions are drawn last (on top)
    order = list(REGION_PALETTE.keys())
    palette = {r: REGION_PALETTE.get(r, "#CCCCCC") for r in order
               if r in adata.obs["region"].unique()}

    fig, ax = plt.subplots(figsize=(5.5, 5))
    sc.pl.umap(
        adata,
        color="region",
        palette=palette,
        groups=list(palette.keys()),
        ax=ax,
        show=False,
        frameon=False,
        title="Brain region",
        legend_loc="right margin",
        legend_fontsize=8,
        size=0.8,
        alpha=0.6,
    )
    ax.set_title("Brain region", fontsize=11, pad=6)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()
    return adata


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1D  –  Composition stacked bars per sample
# ══════════════════════════════════════════════════════════════════════════════

def plot_composition_bars(
    adata,
    save_path: str = "../res/fig1d_composition.png",
):
    """
    Stacked bar chart of broad cell-class proportions for each sample,
    samples grouped and ordered by genotype then sex.
    """
    obs = adata.obs[["sample_id", "genotype", "sex", "class_name"]].copy()
    obs["broad_class"] = obs["class_name"].map(_simplify_class)

    # Proportions per sample
    props = (
        obs.groupby(["sample_id", "broad_class"])
           .size()
           .unstack(fill_value=0)
    )
    props = props.div(props.sum(axis=1), axis=0)

    # Sort samples: WT then HET, within each by sex
    sample_meta = (
        obs[["sample_id", "genotype", "sex"]]
        .drop_duplicates("sample_id")
        .set_index("sample_id")
    )
    sample_order = (
        sample_meta
        .sort_values(["genotype", "sex"], key=lambda s: s.map({"WT": 0, "HET": 1, "M": 0, "F": 1}))
        .index.tolist()
    )
    props = props.reindex(sample_order)

    # Class display order (most abundant first)
    class_order = [c for c in CLASS_PALETTE if c in props.columns]

    fig, ax = plt.subplots(figsize=(11, 3.5))
    bottom = np.zeros(len(props))

    for cls in class_order:
        if cls not in props.columns:
            continue
        vals = props[cls].values
        ax.bar(
            range(len(props)), vals, bottom=bottom,
            color=CLASS_PALETTE[cls], label=cls,
            width=0.85, linewidth=0,
        )
        bottom += vals

    # Genotype divider line and labels
    n_wt = (sample_meta.loc[sample_order, "genotype"] == "WT").sum()
    ax.axvline(n_wt - 0.5, color="#555", linewidth=0.8, linestyle="--")
    ax.text(n_wt / 2 - 0.5,       1.02, "WT",  ha="center", va="bottom",
            transform=ax.get_xaxis_transform(), fontsize=9, color="#555")
    ax.text(n_wt + (len(props) - n_wt) / 2 - 0.5, 1.02, "HET",
            ha="center", va="bottom",
            transform=ax.get_xaxis_transform(), fontsize=9, color="#CF597E")

    ax.set_xlim(-0.5, len(props) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(len(props)))
    ax.set_xticklabels(
        [s.replace("_", "\n") for s in sample_order],
        fontsize=6, rotation=90,
    )
    ax.set_ylabel("Proportion", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    legend = ax.legend(
        loc="upper left", bbox_to_anchor=(1.01, 1),
        frameon=False, fontsize=8,
        title="Cell class", title_fontsize=8,
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1E  –  Myt1l expression per major class, HET vs WT
# ══════════════════════════════════════════════════════════════════════════════

def plot_myt1l_expression(
    adata,
    gene: str = "Myt1l",
    save_path: str = "../res/fig1e_myt1l_expression.png",
    min_frac_expressing: float = 0.01,
):
    """
    Per-cell log-normalised expression of Myt1l (or any gene) broken down
    by broad class and genotype. Classes with very few expressing cells
    are dropped for clarity.
    """
    expr = _get_log_norm(adata, gene)
    obs  = adata.obs[["genotype", "class_name"]].copy()
    obs["broad_class"] = obs["class_name"].map(_simplify_class)
    obs["expr"]        = expr

    # Drop classes where almost no cells express the gene
    frac_expr = obs.groupby("broad_class")["expr"].apply(lambda x: (x > 0).mean())
    keep_classes = frac_expr[frac_expr >= min_frac_expressing].index.tolist()
    obs = obs[obs["broad_class"].isin(keep_classes)]

    # Order classes by median expression in WT (descending)
    class_order = (
        obs[obs["genotype"] == "WT"]
        .groupby("broad_class")["expr"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(len(class_order) * 1.1 + 1, 4))

    sns.violinplot(
        data=obs, x="broad_class", y="expr", hue="genotype",
        order=class_order, hue_order=GENO_ORDER,
        palette=GENO_COLORS, split=True,
        inner="quartile", linewidth=0.7,
        scale="width", bw=0.3,
        ax=ax,
    )

    ax.set_xlabel("")
    ax.set_ylabel(f"log(TP10K+1)  [{gene}]", fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"$\\it{{{gene}}}$ expression across cell classes",
                 fontsize=11, pad=8)

    handles = [
        mpatches.Patch(color=GENO_COLORS["WT"],  label="WT"),
        mpatches.Patch(color=GENO_COLORS["HET"], label="HET"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=9,
              loc="upper right", title="Genotype", title_fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2B / 2C  –  Volcano plots
# ══════════════════════════════════════════════════════════════════════════════

def _volcano_ax(
    ax,
    de_ct: pd.DataFrame,
    cell_type: str,
    fdr_thresh: float = 0.1,
    lfc_thresh: float = 0.25,
    n_label: int = 12,
    highlight_genes: list = None,
):
    """
    Draw a single volcano on ax.
    highlight_genes: list of gene names to always label (e.g. ['Myt1l']).
    """
    df = de_ct.copy()
    df["neg_log10_fdr"] = -np.log10(df["FDR"].clip(lower=1e-10))

    sig_up = (df["FDR"] <= fdr_thresh) & (df["logFC"] >= lfc_thresh)
    sig_dn = (df["FDR"] <= fdr_thresh) & (df["logFC"] <= -lfc_thresh)
    ns      = ~(sig_up | sig_dn)

    color_map = {
        "ns":   "#D3D1C7",
        "up":   "#7AD151",
        "down": "#2A788E",
    }
    df["color"] = color_map["ns"]
    df.loc[sig_up, "color"] = color_map["up"]
    df.loc[sig_dn, "color"] = color_map["down"]

    ax.scatter(
        df.loc[ns, "logFC"],  df.loc[ns,  "neg_log10_fdr"],
        c=color_map["ns"], s=8, alpha=0.5, linewidths=0, rasterized=True,
    )
    ax.scatter(
        df.loc[sig_up, "logFC"], df.loc[sig_up, "neg_log10_fdr"],
        c=color_map["up"], s=14, alpha=0.85, linewidths=0,
    )
    ax.scatter(
        df.loc[sig_dn, "logFC"], df.loc[sig_dn, "neg_log10_fdr"],
        c=color_map["down"], s=14, alpha=0.85, linewidths=0,
    )

    # Threshold lines
    ax.axhline(-np.log10(fdr_thresh), color="#888", linewidth=0.6, linestyle="--")
    ax.axvline( lfc_thresh,           color="#888", linewidth=0.6, linestyle="--")
    ax.axvline(-lfc_thresh,           color="#888", linewidth=0.6, linestyle="--")

    # Gene labels: top by significance + any forced highlights
    label_pool = df[sig_up | sig_dn].nsmallest(n_label, "FDR")
    if highlight_genes:
        forced = df[df["gene_symbol"].isin(highlight_genes)]
        label_pool = pd.concat([label_pool, forced]).drop_duplicates("gene_symbol")

    for _, row in label_pool.iterrows():
        is_highlight = highlight_genes and row["gene_symbol"] in highlight_genes
        ax.annotate(
            f"$\\it{{{row['gene_symbol']}}}$",
            xy=(row["logFC"], row["neg_log10_fdr"]),
            xytext=(6, 2), textcoords="offset points",
            fontsize=7.5,
            color="#1a1a1a" if not is_highlight else "#CF597E",
            fontweight="bold" if is_highlight else "normal",
            arrowprops=dict(
                arrowstyle="-", color="#999",
                lw=0.5, relpos=(0, 0.5),
                shrinkA=3, shrinkB=2,
            ) if is_highlight else None,
        )

    # Sig counts
    n_up = sig_up.sum(); n_dn = sig_dn.sum()
    ax.text(0.98, 0.97, f"↑ {n_up}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=color_map["up"])
    ax.text(0.02, 0.97, f"↓ {n_dn}", transform=ax.transAxes,
            ha="left",  va="top", fontsize=8, color=color_map["down"])

    # Title: drop leading number from cell type name
    ct_label = cell_type.split(" ", 1)[1] if " " in cell_type else cell_type
    ax.set_title(ct_label, fontsize=9, pad=5)
    ax.set_xlabel("log₂ fold change  (HET / WT)", fontsize=9)
    ax.set_ylabel("−log₁₀ FDR", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_volcanos(
    de_all: pd.DataFrame,
    cell_types: list = None,
    highlight: dict = None,
    fdr_thresh: float = 0.1,
    lfc_thresh: float = 0.25,
    n_label: int = 12,
    save_path: str = "../res/fig2bc_volcanos.png",
):
    """
    Side-by-side volcano plots for one or more cell types.

    Parameters
    ----------
    de_all      : pseudobulk DE table
    cell_types  : list of cell_type strings (default: DG Glut + CA1-ProS)
    highlight   : dict {cell_type: [gene_list]} — genes always labelled
    fdr_thresh  : FDR cutoff for significance colour
    lfc_thresh  : |logFC| cutoff
    n_label     : top N genes to label per panel
    save_path   : output path
    """
    if cell_types is None:
        cell_types = ["037 DG Glut", "016 CA1-ProS Glut"]
    if highlight is None:
        highlight = {
            "037 DG Glut":    ["Myt1l"],
            "016 CA1-ProS Glut": ["Ltf", "Rara"],
        }

    fig, axes = plt.subplots(1, len(cell_types),
                             figsize=(5.5 * len(cell_types), 4.5))
    if len(cell_types) == 1:
        axes = [axes]

    for ax, ct in zip(axes, cell_types):
        de_ct = de_all[de_all["cell_type"] == ct].copy()
        if de_ct.empty:
            ax.text(0.5, 0.5, f"No DE results\nfor {ct}",
                    ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue
        _volcano_ax(
            ax, de_ct, ct,
            fdr_thresh=fdr_thresh, lfc_thresh=lfc_thresh,
            n_label=n_label,
            highlight_genes=highlight.get(ct),
        )

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2E  –  GO:BP pathway enrichment dot plot
# ══════════════════════════════════════════════════════════════════════════════

def plot_pathway_dotplot(
    go_all: pd.DataFrame,
    cell_types: list = None,
    direction: str = "both",
    top_n_terms: int = 8,
    fdr_thresh: float = 0.05,
    save_path: str = "../res/fig2e_pathways.png",
):
    """
    Dot plot of GO:BP enrichment across key cell types.

    Parameters
    ----------
    go_all      : gProfiler output (flat DataFrame with cell_type, direction,
                  name, p_value, precision columns)
    cell_types  : cell types to show on x-axis (default: 5 TF panel CTs)
    direction   : 'up', 'down', or 'both' (two-row facet)
    top_n_terms : terms per direction to include (selected by n cell types,
                  then min p-value)
    fdr_thresh  : significance cutoff applied to go_all
    save_path   : output path
    """
    if cell_types is None:
        cell_types = [
            "037 DG Glut",
            "016 CA1-ProS Glut",
            "006 L4/5 IT CTX Glut",
            "014 LA-BLA-BMA-PA Glut",
            "128 VMH Fezf1 Glut",
        ]

    # Short labels for x-axis
    def _short(ct):
        return ct.split(" ", 1)[1] if " " in ct else ct

    sig = go_all[
        (go_all["p_value"] <= fdr_thresh) &
        (go_all["source"].str.startswith("GO")) &
        (go_all["cell_type"].isin(cell_types))
    ].copy()

    if sig.empty:
        print("No significant GO terms found for the selected cell types / threshold.")
        return

    sig["neg_log10_p"] = -np.log10(sig["p_value"].clip(lower=1e-10))

    def _top_terms(df, n):
        """Pick top n terms: most cell types, then lowest p."""
        freq  = df.groupby("name")["cell_type"].nunique().rename("n_cts")
        minp  = df.groupby("name")["p_value"].min().rename("min_p")
        ranked = pd.concat([freq, minp], axis=1).sort_values(
            ["n_cts", "min_p"], ascending=[False, True]
        )
        return ranked.head(n).index.tolist()

    directions = ["up", "down"] if direction == "both" else [direction]
    nrows = len(directions)

    fig, axes = plt.subplots(
        nrows, 1,
        figsize=(len(cell_types) * 1.4 + 3.5, top_n_terms * 0.42 * nrows + 1.5),
        squeeze=False,
    )

    dir_colors = {"up": "#7AD151", "down": "#2A788E"}
    dir_labels = {"up": "Up in HET", "down": "Down in HET"}

    for row_idx, dirn in enumerate(directions):
        ax  = axes[row_idx, 0]
        sub = sig[sig["direction"] == dirn]

        if sub.empty:
            ax.text(0.5, 0.5, f"No significant terms ({dirn})",
                    ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue

        terms = _top_terms(sub, top_n_terms)
        if not terms:
            ax.axis("off")
            continue

        # Build matrix for plotting
        plot_rows = []
        for term in terms:
            for ct in cell_types:
                match = sub[(sub["name"] == term) & (sub["cell_type"] == ct)]
                if match.empty:
                    plot_rows.append({"term": term, "cell_type": ct,
                                      "neg_log10_p": 0, "precision": 0, "sig": False})
                else:
                    r = match.iloc[0]
                    plot_rows.append({"term": term, "cell_type": ct,
                                      "neg_log10_p": r["neg_log10_p"],
                                      "precision": r.get("precision", 0.05),
                                      "sig": True})
        pdf = pd.DataFrame(plot_rows)

        x_pos = {ct: i for i, ct in enumerate(cell_types)}
        y_pos = {t: i  for i, t  in enumerate(reversed(terms))}

        # Non-significant background dots
        ns = pdf[~pdf["sig"]]
        ax.scatter(
            [x_pos[r.cell_type] for _, r in ns.iterrows()],
            [y_pos[r.term]      for _, r in ns.iterrows()],
            s=6, c="#EBEBEB", zorder=1,
        )

        # Significant dots: size = precision, color = -log10(p)
        s_df = pdf[pdf["sig"]]
        if not s_df.empty:
            vmax = s_df["neg_log10_p"].quantile(0.95)
            sc = ax.scatter(
                [x_pos[r.cell_type] for _, r in s_df.iterrows()],
                [y_pos[r.term]      for _, r in s_df.iterrows()],
                s=s_df["precision"].values * 600 + 20,
                c=s_df["neg_log10_p"].values,
                cmap="YlOrRd",
                vmin=0, vmax=max(vmax, 1),
                zorder=2, linewidths=0.4, edgecolors="#999",
            )
            cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02, aspect=15)
            cbar.set_label("−log₁₀ FDR", fontsize=8)
            cbar.ax.tick_params(labelsize=7)

        ax.set_xticks(range(len(cell_types)))
        ax.set_xticklabels([_short(ct) for ct in cell_types],
                           rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(terms)))
        ax.set_yticklabels(list(reversed(terms)), fontsize=8)
        ax.set_xlim(-0.6, len(cell_types) - 0.4)
        ax.set_ylim(-0.6, len(terms) - 0.4)
        ax.set_title(dir_labels[dirn], fontsize=9, color=dir_colors[dirn],
                     loc="left", pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", linewidth=0.3, color="#EBEBEB", zorder=0)

        # Dot size legend
        for prec, lbl in [(0.1, "10%"), (0.25, "25%"), (0.5, "50%")]:
            ax.scatter([], [], s=prec * 600 + 20, c="#CCCCCC",
                       edgecolors="#999", linewidths=0.4, label=lbl)
        ax.legend(title="Precision", fontsize=7, title_fontsize=7,
                  frameon=False, loc="lower right",
                  bbox_to_anchor=(1.22, 0))

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# Convenience: run all panels in one call
# ══════════════════════════════════════════════════════════════════════════════

def plot_all_panels(adata, de_all, go_all):
    """Generate every panel in order. Saves each to ../res/."""
    print("── Figure 1C: UMAP by region ──")
    plot_umap_region(adata)

    print("\n── Figure 1D: Composition bars ──")
    plot_composition_bars(adata)

    print("\n── Figure 1E: Myt1l expression ──")
    plot_myt1l_expression(adata)

    print("\n── Figure 2B/C: Volcano plots ──")
    plot_volcanos(de_all)

    print("\n── Figure 2E: Pathway dot plot ──")
    plot_pathway_dotplot(go_all)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    plot_all_panels(adata, de_all, go_all)
