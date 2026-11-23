"""
figure1_panels.py  —  Figure 1 panel production + assembly for MYT1L paper.

Paste each section as a cell (or run as a script with adata_clean / de_all
already loaded).  All panels are saved as panel_X.png so the assembler can
find them.  Panel A (BioRender) is excluded and should be composited in
Illustrator / PowerPoint afterwards.

Sections
--------
0 – Shared setup (CELL_TYPE_COLORS, output directory)
1 – Panel B : cell-class UMAP
2 – Panels C-H : marker-gene UMAPs  (saves individually — needed for lettering)
3 – Panel I : genotype UMAP
4 – Panel K : Myt1l expression UMAP
5 – Panel J : cell-class proportion per sample, WT | HET split
6 – Panel L : Myt1l expression by cell class × genotype (split violin)
7 – Figure 1 assembly (B–L)
"""

# ──────────────────────────────────────────────────────────────────────────────
# 0. Shared setup
# ──────────────────────────────────────────────────────────────────────────────
import warnings
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
import scanpy as sc
import seaborn as sns

# ─── Output directory ─────────────────────────────────────────────────────────
# <repo>/res/figures/snRNA_panels, the same folder notebook 02 writes to; not relative to the
# working directory, so nothing lands next to the source files.
FIG_DIR = Path(__file__).resolve().parent.parent / "res" / "figures" / "snRNA_panels"

def _save(name, fig=None, dpi=300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    if fig is None:
        plt.savefig(path, dpi=dpi, bbox_inches="tight")
    else:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close("all")
    print(f"saved → {path}")
    return path


# ─── Color palette (keep in sync with notebook) ───────────────────────────────
CELL_TYPE_COLORS = {
    "Astro-Epen":      "#F2C94C",
    "Immune":          "#bd4055",
    "OPC-Oligo":       "#ba47b8",
    "Vascular":        "#ED7953",
    "CNU-HYa GABA":    "#0D0887",
    "CNU-HYa Glut":    "#2E4057",
    "CNU-LGE GABA":    "#414487",
    "CNU-MGE GABA":    "#482677",
    "CTX-CGE GABA":    "#31688E",
    "CTX-MGE GABA":    "#4B878B",
    "DG-IMN Glut":     "#52E3E1",
    "HY GABA":         "#1FAD8E",
    "HY Glut":         "#0B525B",
    "HY Gnrh1 Glut":   "#22A884",
    "HY MM Glut":      "#35B779",
    "IT-ET Glut":      "#2A788E",
    "LSX GABA":        "#5E5086",
    "MB GABA":         "#6C4E97",
    "MB Glut":         "#6AAF3D",
    "MH-LH Glut":      "#90D743",
    "NP-CT-L6b Glut":  "#A8D96B",
    "OB-CR Glut":      "#B8DE29",
    "OB-IMN GABA":     "#DCE318",
    "TH Glut":         "#C9E52F",
}

GENO_PAL = {"WT": "#2A788E", "HET": "#7AD151"}


def _expr(adata, gene):
    """Return dense 1-D expression array; use adata.X (normalised/log1p)."""
    idx = adata.var_names.get_loc(gene)
    x = adata.X[:, idx]
    return x.toarray().flatten() if hasattr(x, "toarray") else np.asarray(x).flatten()


# ──────────────────────────────────────────────────────────────────────────────
# 1. Panel B — cell-class UMAP
# ──────────────────────────────────────────────────────────────────────────────
def make_panel_B(adata_clean):
    ax = sc.pl.umap(
        adata_clean,
        color="class_name_clean",
        palette=CELL_TYPE_COLORS,
        legend_loc="right margin",
        legend_fontsize=7,
        frameon=False,
        title="Cell class",
        show=False,
        save=False,
    )
    _save("panel_B.png", ax.figure)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Panels C-H — canonical marker UMAPs  (individually saved for assembly)
# ──────────────────────────────────────────────────────────────────────────────
MARKER_GENES = [
    ("Slc17a6", "Glutamatergic"),   # C
    ("Slc17a7", "Glutamatergic"),   # D
    ("Gad1",    "GABAergic"),        # E
    ("Gad2",    "GABAergic"),        # F
    ("Mbp",     "Oligodendrocyte"),  # G
    ("Aldh1l1", "Astrocyte"),        # H
]

def make_panels_CH(adata_clean):
    for (gene, label), letter in zip(MARKER_GENES, "CDEFGH"):
        expr = _expr(adata_clean, gene)
        vmax = float(np.percentile(expr, 99))

        fig, ax = plt.subplots(figsize=(3.5, 3.2))
        sc.pl.umap(
            adata_clean,
            color=gene,
            vmin=0, vmax=vmax,
            frameon=False,
            title=f"{label}\n({gene})",
            show=False, save=False,
            ax=ax,
        )
        _save(f"panel_{letter}.png", fig)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Panel I — genotype UMAP
# ──────────────────────────────────────────────────────────────────────────────
def make_panel_I(adata_clean):
    geno_cats = adata_clean.obs["genotype"].cat.categories
    colors = [GENO_PAL[g] for g in geno_cats]

    ax = sc.pl.umap(
        adata_clean,
        color="genotype",
        palette=colors,
        legend_loc="right margin",
        legend_fontsize=10,
        frameon=False,
        title="Genotype",
        show=False,
        save=False,
    )
    _save("panel_I.png", ax.figure)


# ──────────────────────────────────────────────────────────────────────────────
# 4. Panel K — Myt1l expression UMAP
# ──────────────────────────────────────────────────────────────────────────────
def make_panel_K(adata_clean):
    expr = _expr(adata_clean, "Myt1l")
    vmax = float(np.percentile(expr, 99))

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    sc.pl.umap(
        adata_clean,
        color="Myt1l",
        vmin=0, vmax=vmax,
        frameon=False,
        title="Myt1l",
        show=False, save=False,
        ax=ax,
    )
    _save("panel_K.png", fig)


# ──────────────────────────────────────────────────────────────────────────────
# 5. Panel J — cell-class proportions per sample, WT (left) | HET (right)
# ──────────────────────────────────────────────────────────────────────────────
def make_panel_J(adata_clean,
                 class_col="class_name_clean",
                 genotype_col="genotype",
                 sample_col="sample_id"):

    obs = adata_clean.obs[[class_col, genotype_col, sample_col]].copy()

    counts = obs.groupby([sample_col, class_col]).size().unstack(fill_value=0)
    props  = counts.div(counts.sum(axis=1), axis=0)

    gt_map  = obs.drop_duplicates(sample_col).set_index(sample_col)[genotype_col]
    wt_s    = sorted(gt_map[gt_map == "WT"].index.tolist())
    het_s   = sorted(gt_map[gt_map == "HET"].index.tolist())

    # consistent column order: palette order first, then any extras
    ct_order = [ct for ct in CELL_TYPE_COLORS if ct in props.columns]
    ct_order += [ct for ct in props.columns if ct not in CELL_TYPE_COLORS]
    props = props.reindex(columns=ct_order, fill_value=0)

    n_wt, n_het = len(wt_s), len(het_s)
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 3.6), sharey=True,
        gridspec_kw={"width_ratios": [n_wt, n_het], "wspace": 0.03},
    )

    for ax, samples, title in zip(axes, [wt_s, het_s], ["Wildtype", "Heterozygous"]):
        p = props.loc[samples]
        xs = np.arange(len(samples))
        bottom = np.zeros(len(samples))
        for ct in ct_order:
            col = CELL_TYPE_COLORS.get(ct, "#cccccc")
            ax.bar(xs, p[ct].values, bottom=bottom,
                   color=col, width=0.85, linewidth=0)
            bottom += p[ct].values
        ax.set_xticks(xs)
        ax.set_xticklabels(samples, fontsize=6, rotation=50, ha="right")
        ax.set_title(title, fontsize=10, pad=4)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Cell class proportion", fontsize=10)
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(left=False)

    # Reserve the right margin *before* tight_layout so it doesn't collapse it.
    # Adjust LEGEND_RIGHT (fraction of figure width) to taste — 0.80 leaves ~20%
    # for the legend column, which fits ~24 entries at fontsize=7.
    LEGEND_RIGHT = 0.80
    fig.tight_layout(rect=[0, 0, LEGEND_RIGHT, 1])

    handles = [
        mpatches.Patch(facecolor=CELL_TYPE_COLORS.get(ct, "#cccccc"),
                       label=ct, linewidth=0)
        for ct in ct_order if ct in props.columns
    ]
    fig.legend(handles=handles,
               loc="center left", bbox_to_anchor=(LEGEND_RIGHT + 0.005, 0.5),
               fontsize=7, frameon=False,
               title="Cell class", title_fontsize=8,
               ncol=1)

    _save("panel_J.png", fig)


# ──────────────────────────────────────────────────────────────────────────────
# 6. Panel L — Myt1l expression by cell class × genotype (split violin)
# ──────────────────────────────────────────────────────────────────────────────
def make_panel_L(adata_clean,
                 class_col="class_name_clean",
                 genotype_col="genotype",
                 min_cells=1000):
    """
    min_cells : minimum total cells across both genotypes to include a class.
                With ~497k cells across ~24 classes the mean is ~20k; 1000 drops
                only genuinely rare classes (e.g. HY Gnrh1 Glut, OB-CR Glut).
                Lower to 500 to be more inclusive.
    """
    expr = _expr(adata_clean, "Myt1l")

    df = adata_clean.obs[[class_col, genotype_col]].copy()
    df["Myt1l"] = expr

    # ── drop low-abundance classes ────────────────────────────────────────────
    class_n = df[class_col].value_counts()
    keep    = class_n[class_n >= min_cells].index
    dropped = class_n[class_n < min_cells].index.tolist()
    if dropped:
        print(f"panel L: dropping {len(dropped)} low-abundance class(es): {dropped}")
    df = df[df[class_col].isin(keep)].copy()

    # order classes by WT median expression (high → low)
    class_order = (
        df[df[genotype_col] == "WT"]
        .groupby(class_col)["Myt1l"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(13, 3.6))

    # seaborn ≥0.13 renamed `scale` → `density_norm`, dropped `cut` default change
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sns.violinplot(
            data=df, x=class_col, y="Myt1l", hue=genotype_col,
            order=class_order,
            palette=GENO_PAL,
            split=True,          # half-violin per hue level
            inner="quart",       # quartile lines
            linewidth=0.6,
            density_norm="width",
            cut=0,               # do not extend beyond observed data range
            ax=ax,
        )

    ax.set_xlabel("")
    ax.set_ylabel("Myt1l expression\n(log-normalized)", fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    ax.legend(title="Genotype", frameon=False,
              fontsize=9, title_fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save("panel_L.png", fig)


# ──────────────────────────────────────────────────────────────────────────────
# 7. Panel M — brain region UMAP  [RECOMMENDED ADDITION]
#
# Multi-region snRNA-seq papers at NatNeuro / Neuron almost always include this.
# It lets reviewers see which UMAP territories come from which dissection region,
# which is essential context for interpreting cluster positions.
#
# The function tries common column names in order; if none is found it derives
# major_region from subclass_name using the same ABCA prefix map as the DE
# summary table.  Pass region_col="your_col" to override.
# ──────────────────────────────────────────────────────────────────────────────
ABCA_REGION_MAP = {
    # Cortex
    "CTX": "Cortex",   "IT": "Cortex",    "ET": "Cortex",    "PT": "Cortex",
    "NP":  "Cortex",   "CT": "Cortex",    "CLA": "Cortex",
    # Hippocampus
    "HIP": "Hippocampus", "CA1": "Hippocampus", "CA2": "Hippocampus",
    "CA3": "Hippocampus", "DG":  "Hippocampus", "ENT": "Hippocampus",
    "SUB": "Hippocampus", "HPF": "Hippocampus", "ProS": "Hippocampus",
    # Amygdala
    "AMY": "Amygdala", "BLA": "Amygdala", "CEA": "Amygdala",
    "MEA": "Amygdala", "PA":  "Amygdala", "sAMY": "Amygdala",
    "AAA": "Amygdala",
    # Hypothalamus
    "HY": "Hypothalamus", "AHN": "Hypothalamus", "ARH": "Hypothalamus",
    "DMH": "Hypothalamus", "LHA": "Hypothalamus", "PVH": "Hypothalamus",
    "VMH": "Hypothalamus", "ZI":  "Hypothalamus",
    # Thalamus
    "TH":  "Thalamus", "MH": "Thalamus",  "LH": "Thalamus",
    # Striatum
    "STR": "Striatum", "CP":  "Striatum", "ACB": "Striatum",
    "OT":  "Striatum", "LSX": "Striatum", "CNU": "Striatum",
    # Midbrain / other
    "MB":  "Midbrain", "PAG": "Midbrain",
    "OB":  "Olfactory Bulb",
}

REGION_COLORS = {
    "Cortex":          "#2A788E",
    "Hippocampus":     "#22A884",
    "Amygdala":        "#7AD151",
    "Hypothalamus":    "#F2C94C",
    "Thalamus":        "#ED7953",
    "Striatum":        "#bd4055",
    "Midbrain":        "#ba47b8",
    "Olfactory Bulb":  "#A8D96B",
    "Other":           "#cccccc",
}

def _derive_region(subclass_name: str) -> str:
    """Best-effort region from ABCA subclass name (e.g. '037 DG Glut' → 'Hippocampus')."""
    tokens = str(subclass_name).split()
    for tok in tokens:
        tok_clean = tok.rstrip("0123456789")
        if tok_clean in ABCA_REGION_MAP:
            return ABCA_REGION_MAP[tok_clean]
    return "Other"

def make_panel_M(adata_clean, region_col=None):
    """
    UMAP coloured by major brain region.

    Parameters
    ----------
    region_col : str or None
        Name of an existing obs column.  If None, the function checks for
        common names ('major_region', 'brain_region', 'region') and falls back
        to deriving region from 'subclass_name'.
    """
    _CANDIDATES = ["major_region", "brain_region", "region", "dissection_region"]

    if region_col is None:
        for c in _CANDIDATES:
            if c in adata_clean.obs.columns:
                region_col = c
                break

    if region_col is not None and region_col in adata_clean.obs.columns:
        regions = adata_clean.obs[region_col].astype(str)
    else:
        print("panel M: no region column found — deriving from subclass_name")
        regions = adata_clean.obs["subclass_name"].map(_derive_region)

    adata_clean.obs["_major_region"] = regions.astype("category")

    present = [r for r in REGION_COLORS if r in regions.unique()]
    palette  = {r: REGION_COLORS[r] for r in present}
    palette.update({r: "#cccccc" for r in regions.unique() if r not in REGION_COLORS})

    ax = sc.pl.umap(
        adata_clean,
        color="_major_region",
        palette=palette,
        groups=list(palette.keys()),
        legend_loc="right margin",
        legend_fontsize=8,
        frameon=False,
        title="Brain region",
        show=False,
        save=False,
    )
    _save("panel_M.png", ax.figure)
    del adata_clean.obs["_major_region"]


# ──────────────────────────────────────────────────────────────────────────────
# 8. Panel N — cells per sample QC bar  [RECOMMENDED ADDITION]
#
# Reviewers at NatNeuro / Neuron routinely ask about capture efficiency and
# batch balance.  A simple bar coloured by batch (or sex) with a horizontal
# line at the median gives QC at a glance without a full supplementary figure.
# ──────────────────────────────────────────────────────────────────────────────
BATCH_COLORS = {
    "pilot1":     "#482677",
    "pilot2":     "#31688E",
    "pilot3":     "#35B779",
    "production": "#F2C94C",
}

def make_panel_N(adata_clean,
                 sample_col="sample_id",
                 genotype_col="genotype",
                 batch_col="batch"):
    """
    Horizontal bar: n cells per sample, coloured by batch, sorted by genotype
    then sample ID.  Dashed line at overall median.
    """
    obs = adata_clean.obs[[sample_col, genotype_col, batch_col]].copy()
    per_sample = (
        obs.groupby([sample_col, genotype_col, batch_col])
           .size()
           .reset_index(name="n_cells")
    )
    per_sample = per_sample.sort_values([genotype_col, sample_col])

    fig, ax = plt.subplots(figsize=(5, max(4, len(per_sample) * 0.28)))

    colors = [BATCH_COLORS.get(b, "#cccccc") for b in per_sample[batch_col]]
    ys = np.arange(len(per_sample))
    ax.barh(ys, per_sample["n_cells"], color=colors, height=0.75, linewidth=0)

    # shade WT / HET backgrounds
    wt_mask  = (per_sample[genotype_col] == "WT").values
    het_mask = ~wt_mask
    if wt_mask.any():
        ax.axhspan(ys[wt_mask].min()  - 0.5, ys[wt_mask].max()  + 0.5,
                   color="#2A788E", alpha=0.06, zorder=0)
    if het_mask.any():
        ax.axhspan(ys[het_mask].min() - 0.5, ys[het_mask].max() + 0.5,
                   color="#7AD151", alpha=0.06, zorder=0)

    # median line
    med = per_sample["n_cells"].median()
    ax.axvline(med, color="#555", ls="--", lw=0.9, label=f"median {int(med):,}")

    ax.set_yticks(ys)
    ax.set_yticklabels(per_sample[sample_col], fontsize=7)
    ax.set_xlabel("Nuclei per sample", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    # batch legend
    batch_handles = [
        mpatches.Patch(facecolor=BATCH_COLORS.get(b, "#cccccc"), label=b)
        for b in per_sample[batch_col].unique()
    ]
    ax.legend(handles=batch_handles, title="Batch", fontsize=8,
              title_fontsize=8, frameon=False, loc="lower right")

    plt.tight_layout()
    _save("panel_N.png", fig)


# ──────────────────────────────────────────────────────────────────────────────
# 9. Figure 1 assembly  (panels B–N; A is added externally)
# ──────────────────────────────────────────────────────────────────────────────
#
# Layout (approximate, scales with figsize):
#
#   ┌──────────────────┬──────────────┬──────────────┐
#   │   B  cell class  │  I  genotype │  K  Myt1l    │  row 1 — UMAPs
#   ├──────┬──────┬────┴──┬──────┬───┴──┬──────┐     │
#   │  C   │  D   │  E   │  F   │  G   │  H   │     │  row 2 — markers
#   ├──────┴──────┴──────┴──────┴──────┴──────┴─────┤
#   │          J  proportions            │  L violin │  row 3
#   └────────────────────────────────────┴───────────┘
#
def assemble_figure1(
    panel_dir=None,
    out="figure1_assembled.png",
    figsize=(18, 18),
    dpi=300,
    letter_fontsize=14,
    include_MN=True,
):
    """
    Load saved panel PNGs and composite into a single figure with bold letters.

    Layout (with M and N):

      Row 1  │ B (cell class)  │ M (region)  │ I (genotype)  │ K (Myt1l)  │
      Row 2  │ C   D   E   F   G   H  (2 × 3 marker grid)                  │
      Row 3  │ J (proportions, wide)          │ N (QC bar)                  │
      Row 4  │ L (Myt1l violin, full width)                                 │

    Set include_MN=False to fall back to the original B/I/K-only row 1 and
    drop panel N (useful if you haven't run make_panel_M/N yet).

    Parameters
    ----------
    panel_dir : Path or None   Directory with panel_X.png files (default: FIG_DIR).
    out       : str            Output filename; relative paths resolve inside panel_dir.
    """
    pdir     = Path(panel_dir) if panel_dir else FIG_DIR
    out_path = Path(out) if Path(out).is_absolute() else pdir / out

    def _load(name):
        p = pdir / name
        if not p.exists():
            print(f"  WARNING: {p} not found — placeholder shown")
            return None
        return mpimg.imread(str(p))

    def _ax(fig, gs_slot, letter, img, lx=-0.06, ly=1.05):
        ax = fig.add_subplot(gs_slot)
        if img is not None:
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, f"[{letter}]\nnot found",
                    ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="#aaa")
        ax.axis("off")
        ax.text(lx, ly, letter, transform=ax.transAxes,
                fontsize=letter_fontsize, fontweight="bold",
                va="top", ha="left", clip_on=False)
        return ax

    fig = plt.figure(figsize=figsize)

    if include_MN:
        # ── 4-row layout ──────────────────────────────────────────────────────
        gs = GridSpec(4, 1, figure=fig,
                      height_ratios=[2.8, 2.2, 2.0, 1.8],
                      hspace=0.35)

        # Row 1: B, M, I, K
        gs1 = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], wspace=0.08)
        _ax(fig, gs1[0], "B", _load("panel_B.png"))
        _ax(fig, gs1[1], "M", _load("panel_M.png"))
        _ax(fig, gs1[2], "I", _load("panel_I.png"))
        _ax(fig, gs1[3], "K", _load("panel_K.png"))

        # Row 2: C-H (2 × 3 marker grid)
        gs2 = GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[1],
                                      wspace=0.04, hspace=0.06)
        for i, letter in enumerate("CDEFGH"):
            r, c = divmod(i, 3)
            _ax(fig, gs2[r, c], letter, _load(f"panel_{letter}.png"))

        # Row 3: J (wide, left) + N (narrow, right)
        gs3 = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2], wspace=0.08)
        ax_j = fig.add_subplot(gs3[0, :2])
        img_j = _load("panel_J.png")
        ax_j.imshow(img_j) if img_j is not None else ax_j.text(
            0.5, 0.5, "[J] not found", ha="center", va="center",
            transform=ax_j.transAxes, fontsize=9, color="#aaa")
        ax_j.axis("off")
        ax_j.text(-0.03, 1.05, "J", transform=ax_j.transAxes,
                  fontsize=letter_fontsize, fontweight="bold",
                  va="top", ha="left", clip_on=False)
        _ax(fig, gs3[0, 2], "N", _load("panel_N.png"))

        # Row 4: L full width
        gs4 = GridSpecFromSubplotSpec(1, 1, subplot_spec=gs[3])
        _ax(fig, gs4[0], "L", _load("panel_L.png"), lx=-0.02)

    else:
        # ── original 3-row layout (B/I/K only) ───────────────────────────────
        gs = GridSpec(3, 1, figure=fig,
                      height_ratios=[3.0, 2.2, 2.2],
                      hspace=0.32)
        gs1 = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.08)
        _ax(fig, gs1[0], "B", _load("panel_B.png"))
        _ax(fig, gs1[1], "I", _load("panel_I.png"))
        _ax(fig, gs1[2], "K", _load("panel_K.png"))

        gs2 = GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[1],
                                      wspace=0.04, hspace=0.06)
        for i, letter in enumerate("CDEFGH"):
            r, c = divmod(i, 3)
            _ax(fig, gs2[r, c], letter, _load(f"panel_{letter}.png"))

        gs3 = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2], wspace=0.06)
        ax_j = fig.add_subplot(gs3[0, :2])
        img_j = _load("panel_J.png")
        ax_j.imshow(img_j) if img_j is not None else ax_j.text(
            0.5, 0.5, "[J] not found", ha="center", va="center",
            transform=ax_j.transAxes, fontsize=9, color="#aaa")
        ax_j.axis("off")
        ax_j.text(-0.03, 1.05, "J", transform=ax_j.transAxes,
                  fontsize=letter_fontsize, fontweight="bold",
                  va="top", ha="left", clip_on=False)
        _ax(fig, gs3[0, 2], "L", _load("panel_L.png"))

    fig.savefig(str(out_path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 1 assembled → {out_path}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Run all  (comment out whatever you've already produced)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # adata_clean must be loaded before running:
    #   adata_clean = sc.read_h5ad("<path>/MYT1L_combined_soupX_final.h5ad")
    #   adata_clean.obs["class_name_clean"] = (
    #       adata_clean.obs["class_name"].astype(str).str[3:].astype("category"))

    print("Making panels…")
    make_panel_B(adata_clean)
    make_panels_CH(adata_clean)
    make_panel_I(adata_clean)
    make_panel_K(adata_clean)
    make_panel_J(adata_clean)
    make_panel_L(adata_clean)
    make_panel_M(adata_clean)   # region UMAP — pass region_col= if you have it
    make_panel_N(adata_clean)   # QC cell count bar
    print("Assembling figure 1…")
    assemble_figure1(include_MN=True)