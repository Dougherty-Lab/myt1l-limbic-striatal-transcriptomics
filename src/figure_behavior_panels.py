"""
figure_behavior_panels.py — behavior x snRNA-seq (within-genotype) figure panels (Figure 6).

Integrated results only; the behavior-only phenotype is in the collaborator's figure.
panel_a_behavior() is kept for a supplement or for checking the 20 mice, not used in assemble().

Same conventions as figure2_panels.py: every panel takes an optional `ax`, returns it,
reads colours from GENO_PAL, and is saved with save_panel() as editable SVG + PNG.

Model behind every panel (behavior_transcriptome_limma.R, `within`):
    expression ~ batch + sex + genotype + behavior      -> slope of `behavior`
i.e. does expression track behavior AMONG MICE OF THE SAME GENOTYPE.

"Robust" hit (defined once, in robust_hits()):
    significant (FDR < 0.1, per subclass x behavior) in BOTH the main run and the
    run adjusted for FR1 % grazing; optionally its family must also survive the
    leave-one-mouse-out check (loo_check.csv).

Expected inputs
---------------
sig_plain, sig_adj : significant_genes.csv from OUT/'snrna' and OUT/'snrna_grazing_adj'
geno_eff           : behavior_genotype_effects.csv   (behavior, HET_minus_WT_SD, P)
key                : behavior_key.csv                (behavior, label, sd_raw)
loo                : loo_check.csv (optional)
sn_de              : edgepy_HET_vs_WT_pseudobulk.csv (gene_symbol, cell_type, logFC, FDR)
counts_gxs, meta   : pseudobulk counts / metadata from notebook 01
beh                : MYT1L_metricsin.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats

# Every figure these modules write goes under <repo>/res/figures, wherever the code is run
# from. Nothing is written next to the source files.
FIG_ROOT = Path(__file__).resolve().parent.parent / "res" / "figures"

FDR_CUT = 0.10
GENO_PAL = {"WT": "#2A788E", "HET": "#7AD151"}

BEHAVIORS = ["BANDIT100_PeakAccuracy", "BANDIT80_PeakAccuracy", "PR1_Demand_alpha_FR",
             "FR1_%GrazingPellets", "BEAM_Mean_activity"]
BEH_SHORT = {"BANDIT100_PeakAccuracy": "Bandit 100-0\npeak accuracy",
             "BANDIT80_PeakAccuracy": "Bandit 80-20\npeak accuracy",
             "PR1_Demand_alpha_FR": "PR demand α",
             "FR1_%GrazingPellets": "FR1 % grazing\npellets",
             "BEAM_Mean_activity": "BEAM mean\nactivity"}
BEH_COLORS = {"BANDIT100_PeakAccuracy": "#B45F06", "BANDIT80_PeakAccuracy": "#7B3294",
              "PR1_Demand_alpha_FR": "#C2185B", "FR1_%GrazingPellets": "#1A1A1A",
              "BEAM_Mean_activity": "#8C8C8C"}

# Subclasses dropped up front, with the reason stated where it is decided.
EXCLUDE_SUBCLASSES = {
    "323 Ependymal NN": "tiny, dissection-dependent (ventricle lining); hit set jumps "
                        "between behaviors when one covariate is added",
}

# Behaviors left out of Figure 6, with the reason stated where it is decided.
EXCLUDE_BEHAVIORS = {
    "BANDIT80_PeakAccuracy": "within-genotype r ~ 0.6-0.7 with every snRNA quality score "
                             "(tech_pc1); its hits do not align with the genotype effect "
                             "(~54%, chance) — not separable from sample quality at n = 20",
}

# Direction of association: red = higher in mice scoring higher on the behavior.
ASSOC_CMAP = LinearSegmentedColormap.from_list("assoc", ["#2166AC", "#F2F2F2", "#B2182B"])


def _new_ax(ax, figsize):
    return ax if ax is not None else plt.subplots(figsize=figsize)[1]


def _blank(ax, msg):
    """Leave a visible note instead of empty axes when a panel cannot be drawn."""
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=6.5, color="#888888",
            transform=ax.transAxes, wrap=True)
    return ax


def _despine(ax):
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _short(ct):
    return ct.split(" ", 1)[-1] if ct[:3].isdigit() else ct


# ─────────────────────────────────────────────────────────────────────────────
# The robust set — defined once
# ─────────────────────────────────────────────────────────────────────────────
def robust_hits(sig_plain, sig_adj=None, loo=None, fdr=FDR_CUT, fdr_col="FDR",
                exclude=tuple(EXCLUDE_SUBCLASSES),
                exclude_behaviors=tuple(EXCLUDE_BEHAVIORS), min_loo_median_retained=0.5,
                loo_genes=None, verbose=True):
    """Within-genotype hits significant in the main run AND the grazing-adjusted run.

    Effect sizes and P values reported are from the main run. Grazing's own model
    is identical in both runs (the covariate drops out), so it passes trivially.
    With `loo`, a family (subclass x behavior) is kept only if dropping any single
    mouse never removes all its hits and the median retention is >= the cutoff.
    """
    k = ["cell_type", "behavior", "gene"]
    p = sig_plain[(sig_plain["model"] == "within") & (sig_plain[fdr_col] < fdr)].copy()
    n0 = len(p)
    p = p[~p["cell_type"].isin(exclude) & ~p["behavior"].isin(exclude_behaviors)]
    if sig_adj is not None:
        a = sig_adj[(sig_adj["model"] == "within") & (sig_adj[fdr_col] < fdr)]
        p = p.merge(a[k + ["logFC_perSD", fdr_col]].rename(columns={fdr_col: f"{fdr_col}_adj"}),
                    on=k, suffixes=("", "_adj"))
        flip = (np.sign(p["logFC_perSD"]) != np.sign(p["logFC_perSD_adj"])).sum()
        if flip:
            warnings.warn(f"{flip} hits change sign with grazing adjustment; dropped.")
            p = p[np.sign(p["logFC_perSD"]) == np.sign(p["logFC_perSD_adj"])]
    if loo_genes is not None and len(loo_genes):
        # per-gene jackknife (loo_gene_summary.csv): keep a checked gene only if it keeps its
        # sign and stays at P < 0.01 whichever mouse is left out. Supersedes the family rule.
        lg = loo_genes[["cell_type", "behavior", "gene", "jackknife_stable", "max_P_loo", "worst_drop"]]
        p = p.merge(lg, on=["cell_type", "behavior", "gene"], how="left")
        p["loo_checked"] = p["jackknife_stable"].notna()
        n_drop = int((p["loo_checked"] & ~p["jackknife_stable"].fillna(False).astype(bool)).sum())
        p = p[~p["loo_checked"] | p["jackknife_stable"].fillna(False).astype(bool)]
        if verbose:
            print(f"per-gene jackknife: dropped {n_drop} unstable genes; "
                  f"{int((~p['loo_checked']).sum())} kept genes were not in a checked family")
        loo = None
    if loo is not None and len(loo):
        fam = (loo.groupby(["cell_type", "behavior"])
                  .agg(min_hits=("n_hits", "min"), med=("frac_full_retained", "median"))
                  .reset_index())
        bad = fam[(fam["min_hits"] == 0) | (fam["med"] < min_loo_median_retained)]
        p = p.merge(bad[["cell_type", "behavior"]].assign(_bad=True),
                    on=["cell_type", "behavior"], how="left")
        if verbose and len(bad):
            print("Dropped by leave-one-mouse-out:")
            print(bad.to_string(index=False))
        p = p[p["_bad"].isna()].drop(columns="_bad")
    if verbose:
        if exclude_behaviors:
            print(f"excluded behaviors: {list(exclude_behaviors)}")
        print(f"[{fdr_col} < {fdr}] robust within-genotype hits: {len(p)} of {n0} "
              f"({p.groupby(['cell_type', 'behavior']).ngroups} subclass x behavior families)")
    return p.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Panel A — the behavioral phenotype in the mice that have transcriptomes
# ─────────────────────────────────────────────────────────────────────────────
def panel_a_behavior(beh, mice, geno_eff=None, behaviors=BEHAVIORS, axes=None,
                     id_col="Mouse_ID", genotype_col="Genotype", figsize_per=(1.05, 1.9)):
    """Per-mouse raw values, mean + 95% CI, one mini-panel per behavior.

    `mice` = IDs of the snRNA mice with behavior. P from geno_eff (lm with sex),
    not recomputed here.
    """
    d = beh[beh[id_col].astype(str).str.upper().isin({str(m).upper() for m in mice})]
    if axes is None:
        fig, axes = plt.subplots(1, len(behaviors), squeeze=False,
                                 figsize=(figsize_per[0] * len(behaviors), figsize_per[1]))
        axes = axes.ravel()
    rng = np.random.default_rng(0)
    for ax, b in zip(axes, behaviors):
        for i, gt in enumerate(("WT", "HET")):
            v = d.loc[d[genotype_col].str.upper() == gt, b].dropna().values
            col = GENO_PAL[gt]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=9, facecolors="none",
                       edgecolors=col, lw=0.7, zorder=2)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=col, lw=1.8, zorder=3)
            if len(v) > 1:
                ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                ax.vlines(i, v.mean() - ci, v.mean() + ci, color=col, lw=1.1, zorder=3)
        if geno_eff is not None and b in set(geno_eff["behavior"]):
            pv = float(geno_eff.loc[geno_eff["behavior"] == b, "P"].iloc[0])
            ax.set_title(f"{BEH_SHORT.get(b, b)}\np = {pv:.2g}", fontsize=6.5)
        else:
            ax.set_title(BEH_SHORT.get(b, b), fontsize=6.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["WT", "HET"], fontsize=6.5)
        ax.set_xlim(-0.6, 1.6); ax.tick_params(axis="y", labelsize=6)
        _despine(ax)
    print(f"panel A: {d[genotype_col].value_counts().to_dict()} mice")
    return axes


# ─────────────────────────────────────────────────────────────────────────────
# Panel B — where behavior-associated genes are (robust set only)
# ─────────────────────────────────────────────────────────────────────────────
def panel_b_burden(robust, behaviors=BEHAVIORS, n_subclasses=15, min_hits=3, ax=None):
    """Subclass x behavior dot plot. Size = robust genes; colour = fraction that are
    HIGHER in mice scoring higher on that behavior (within genotype)."""
    ax = _new_ax(ax, (3.6, 4.2))
    g = (robust.groupby(["cell_type", "behavior"])["logFC_perSD"]
               .agg(n="size", frac_up=lambda x: (x > 0).mean()).reset_index())
    g = g[g["n"] >= min_hits]
    if g.empty:
        warnings.warn("No family has >= min_hits robust genes.")
        return ax
    rows = g.groupby("cell_type")["n"].sum().nlargest(n_subclasses).index[::-1].tolist()
    g = g[g["cell_type"].isin(rows)]
    cols = [b for b in behaviors if b in set(g["behavior"])] or behaviors
    g["x"] = g["behavior"].map({b: i for i, b in enumerate(cols)})
    g["y"] = g["cell_type"].map({c: i for i, c in enumerate(rows)})
    smax = g["n"].max()
    sc = ax.scatter(g["x"], g["y"], s=12 + 160 * np.sqrt(g["n"] / smax), c=g["frac_up"],
                    cmap=ASSOC_CMAP, vmin=0, vmax=1, edgecolors="#444444", lw=0.4, zorder=3)
    for _, r in g.iterrows():
        ax.text(r["x"], r["y"], int(r["n"]), ha="center", va="center", fontsize=5,
                color="k", zorder=4)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([BEH_SHORT.get(b, b) for b in cols], rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([_short(c) for c in rows], fontsize=6.5)
    ax.set_xlim(-0.6, len(cols) - 0.4); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(color="#EEEEEE", lw=0.5, zorder=0); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(sc, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("fraction higher in\nhigher-scoring mice", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Panel C — does the within-genotype axis line up with the genotype axis?
# ─────────────────────────────────────────────────────────────────────────────
def alignment_table(robust, sn_de, geno_eff, behaviors=None, max_geno_p=0.10):
    """For each robust hit: genotype logFC (HET vs WT, same gene x subclass) against the
    behavior slope re-signed so positive = toward HET-like behavior.

    Same quadrant (both + or both -) = mice that behave more like HETs carry more of
    the HET expression change. Behaviors with no clear genotype effect (P > max_geno_p)
    are excluded: with no HET direction, 'HET-like' is undefined.
    The within-genotype slope and the genotype contrast are separate terms of the
    same model, so selecting on one does not by itself bias the other.
    """
    ge = geno_eff.set_index("behavior")
    ok = [b for b in ge.index if ge.loc[b, "P"] < max_geno_p]
    if behaviors is not None:
        ok = [b for b in ok if b in behaviors]
    r = robust[robust["behavior"].isin(ok)].merge(
        sn_de[["gene_symbol", "cell_type", "logFC", "FDR"]].rename(
            columns={"gene_symbol": "gene", "logFC": "logFC_geno", "FDR": "FDR_geno"}),
        on=["gene", "cell_type"], how="inner")
    r["het_dir"] = np.sign(r["behavior"].map(ge["HET_minus_WT_SD"]))
    r["slope_toward_HET"] = r["logFC_perSD"] * r["het_dir"]
    r["aligned"] = np.sign(r["slope_toward_HET"]) == np.sign(r["logFC_geno"])
    return r


def panel_c_alignment(align, ax=None, label_top=6):
    ax = _new_ax(ax, (3.0, 3.0))
    if align.empty:
        warnings.warn("Alignment table empty.")
        return ax
    for b, d in align.groupby("behavior"):
        ax.scatter(d["logFC_geno"], d["slope_toward_HET"], s=7, lw=0, alpha=0.75,
                   color=BEH_COLORS.get(b, "#555"), label=BEH_SHORT.get(b, b).replace("\n", " "))
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    n, k = len(align), int(align["aligned"].sum())
    p = stats.binomtest(k, n, 0.5).pvalue
    ax.text(0.02, 0.98, f"aligned {k}/{n} ({k/n:.0%})\nbinomial p = {p:.2g}",
            transform=ax.transAxes, va="top", fontsize=6.5)
    top = align.reindex(align["slope_toward_HET"].abs().sort_values(ascending=False).index).head(label_top)
    for _, r in top.iterrows():
        ax.annotate(r["gene"], (r["logFC_geno"], r["slope_toward_HET"]), fontsize=5.5,
                    style="italic", xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("log$_2$FC HET vs WT (snRNA DE)", fontsize=7)
    ax.set_ylabel("log$_2$ change per SD toward HET-like\nbehavior (within genotype)", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, fontsize=5.5, loc="lower right", markerscale=1.5)
    _despine(ax)
    print(f"alignment: {k}/{n} robust hits aligned with the genotype effect "
          f"({k/n:.1%}, binomial p = {p:.2g})")
    print(align.groupby("behavior")["aligned"].agg(["sum", "size", "mean"]).round(2))
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Panels D/E — per-mouse scatters (one gene, or a gene-set score)
# ─────────────────────────────────────────────────────────────────────────────
# Covariates of the tech-adjusted limma runs. tech_pc1 is read from the `scores` table a
# panel is given (the one written to tech_scores.csv for the R script), never from meta,
# whose tech_pc1 column is notebook 01's 32-mouse version. Without `scores` the display
# falls back to batch + sex, which is right for the runs that had no technical covariate.
MODEL_COVS = ("batch", "sex", "tech_pc1")
MODEL_MIN_CELLS = 20      # the R script's snRNA min_cells: smaller pseudosamples are not in the fit


def _remove_nuisance(Y, X, keep=("intercept", "HET", "x")):
    """Y (mice, or mice x features) with the covariate terms of design X subtracted.

    The fit uses every column of X, genotype and the behavior included, and only the
    covariate columns are removed, centered so the mean is unchanged. This is limma's
    removeBatchEffect(design=): a covariate that correlates with the behavior is not
    allowed to take part of the slope the panel is there to show."""
    Xv, Yv = X.values, np.asarray(Y, float)
    nuis = [i for i, c in enumerate(X.columns) if c not in keep]
    if not nuis:
        return Yv
    beta, *_ = np.linalg.lstsq(Xv, Yv, rcond=None)
    N = Xv[:, nuis] - Xv[:, nuis].mean(axis=0)
    return Yv - N @ beta[nuis]


def _complete_rows(df, covs, what=""):
    """Rows of a _mouse_table with every model term present; says so if any are dropped."""
    used = [c for c in covs if c in df.columns] + ["genotype", "x"]
    ok = df[used].notna().all(axis=1)
    if not ok.all():
        warnings.warn(f"{what}: {int((~ok).sum())} mice dropped from the display for "
                      f"missing {[c for c in used if df[c].isna().any()]}")
    return df[ok]


def _logcpm_adj(counts_gxs, meta, cell_type, df, covariates=MODEL_COVS,
                prior_count=1.0, min_cpm=1.0, min_frac=0.5, min_cells=MODEL_MIN_CELLS):
    """log2 CPM for one subclass with the limma covariates removed (genotype and the
    behavior kept). `df` is a _mouse_table: one row per mouse, with the behavior as `x`
    and, if it was built with `scores`, tech_pc1. Only mice the model used are returned
    (>= `min_cells` nuclei of this subclass). Returns (mice x genes, the rows used).
    An approximation of the voom/limma model for display; statistics come from limma."""
    m = meta[(meta["cell_type"] == cell_type) & (meta["n_cells"] >= min_cells)]
    m = m[m.index.isin(counts_gxs.columns)]
    ids = m["sample"].astype(str).str.upper()
    m = m[ids.isin(df.index).values]
    d = _complete_rows(df.loc[m["sample"].astype(str).str.upper()], covariates, cell_type)
    m = m[m["sample"].astype(str).str.upper().isin(d.index).values]
    C = counts_gxs[m.index].astype(float)
    lib = C.sum(axis=0)
    cpm = (C + prior_count) / (lib + 2 * prior_count) * 1e6
    keep = ((C / lib * 1e6) >= min_cpm).mean(axis=1) >= min_frac
    Y = np.log2(cpm[keep])
    adj = _remove_nuisance(Y.T.values, _design_matrix(d, covariates))
    return pd.DataFrame(adj, index=d.index, columns=Y.index), d


def _scatter(ax, x, y, geno):
    for gt in ("WT", "HET"):
        s = geno == gt
        ax.scatter(x[s], y[s], s=14, color=GENO_PAL[gt], lw=0, zorder=3, label=gt)
        if s.sum() > 2:
            b = np.polyfit(x[s], y[s], 1); xx = np.linspace(x[s].min(), x[s].max(), 10)
            ax.plot(xx, np.polyval(b, xx), color=GENO_PAL[gt], lw=1.0, zorder=2)


def panel_d_gene(counts_gxs, meta, beh, gene, cell_type, behavior, robust=None,
                 id_col="Mouse_ID", genotype_col="Genotype", ax=None,
                 scores=None, covs=MODEL_COVS):
    """One gene vs one behavior, per mouse. y is log2 CPM with `covs` removed. Pass
    `scores` (the per-mouse table holding the tech_pc1 the limma run used) when the
    figure is built from a tech-adjusted run, so the points match that model."""
    ax = _new_ax(ax, (2.2, 2.0))
    df = _mouse_table(meta, beh, behavior, scores, id_col=id_col)
    E, df = _logcpm_adj(counts_gxs, meta, cell_type, df, covs)
    if gene not in E.columns:
        warnings.warn(f"{gene} filtered out of {cell_type} for display.")
        return _blank(ax, f"{gene} not expressed enough\nin {_short(cell_type)} to display")
    b = beh.copy().assign(_id=beh[id_col].astype(str).str.upper()).set_index("_id")
    x = df["x"].values.astype(float)
    geno = b.loc[E.index, genotype_col].str.upper().values
    _scatter(ax, x, E[gene].values, geno)
    sub = ""
    if robust is not None:
        r = robust[(robust["gene"] == gene) & (robust["cell_type"] == cell_type)
                   & (robust["behavior"] == behavior)]
        if len(r):
            sub = f"\nFDR = {r['FDR'].iloc[0]:.2g}"
    ax.set_title(f"{_short(cell_type)}{sub}", fontsize=6.5)
    ax.set_xlabel(BEH_SHORT.get(behavior, behavior).replace("\n", " "), fontsize=7)
    ax.set_ylabel(f"$\\it{{{gene}}}$ adj. log$_2$ CPM", fontsize=7)
    ax.tick_params(labelsize=6)
    _despine(ax)
    return ax


def signature_genes(sn_de, direction="down", fdr=FDR_CUT, cell_type=None):
    """HET-up/-down set as the R script builds it: ALL_DEG = genes with a consistent sign
    across all subclasses where significant; own = that subclass only."""
    s = sn_de[sn_de["FDR"] < fdr]
    if cell_type is not None:
        s = s[s["cell_type"] == cell_type]
        return sorted(s.loc[(s["logFC"] < 0) if direction == "down" else (s["logFC"] > 0),
                            "gene_symbol"].unique())
    sg = s.groupby("gene_symbol")["logFC"].apply(lambda v: set(np.sign(v)))
    sg = sg[sg.map(len) == 1].map(lambda v: next(iter(v)))
    return sorted(sg[sg < 0].index if direction == "down" else sg[sg > 0].index)


def panel_e_signature(counts_gxs, meta, beh, genes, cell_type, behavior, fry_row=None,
                      set_label="HET-down genes", id_col="Mouse_ID",
                      genotype_col="Genotype", ax=None, scores=None, covs=MODEL_COVS):
    """Mean z-score of a gene set per mouse vs behavior. Statistics come from fry.
    `scores` / `covs` as in panel_d_gene."""
    ax = _new_ax(ax, (2.2, 2.0))
    df = _mouse_table(meta, beh, behavior, scores, id_col=id_col)
    E, df = _logcpm_adj(counts_gxs, meta, cell_type, df, covs)
    g = [x for x in genes if x in E.columns]
    if len(g) < 3:
        warnings.warn(f"only {len(g)} set genes expressed in {cell_type}")
        return _blank(ax, f"signature: only {len(g)} set genes\nexpressed in {_short(cell_type)}")
    Z = (E[g] - E[g].mean()) / E[g].std(ddof=1)
    score = Z.mean(axis=1).values
    b = beh.copy().assign(_id=beh[id_col].astype(str).str.upper()).set_index("_id")
    _scatter(ax, df["x"].values.astype(float), score,
             b.loc[E.index, genotype_col].str.upper().values)
    if fry_row is not None and "NGenes" in fry_row:
        # stats come from fry on its own filtered gene set; the display score uses the
        # set genes expressed here, which can be a slightly different number
        t = (f"{_short(cell_type)}: {set_label}\n"
             f"fry: {int(fry_row['NGenes'])} genes, FDR = {float(fry_row['FDR']):.2g}")
    else:
        t = f"{_short(cell_type)}: {len(g)} {set_label}"
    ax.set_title(t, fontsize=6.5)
    ax.set_xlabel(BEH_SHORT.get(behavior, behavior).replace("\n", " "), fontsize=7)
    ax.set_ylabel("signature score (mean z)", fontsize=7)
    ax.tick_params(labelsize=6)
    _despine(ax)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Subclass proportion vs behavior (panel E) and its checks
# ─────────────────────────────────────────────────────────────────────────────
CATEGORICAL_COVS = ("batch", "sex", "proc_group")


def _prop_table(cell_counts, cell_type, mice=None, denom=None, mouse_col="sample"):
    """Per-mouse proportion of `cell_type`, as the R script computes it:
    (n + 0.5) / sum over the denominator subclasses of (n + 0.5).
    denom=None -> all subclasses; otherwise a list of subclasses (must include cell_type)."""
    cc = cell_counts.assign(_id=cell_counts[mouse_col].astype(str).str.upper())
    W = cc.pivot_table(index="_id", columns="cell_type", values="n_cells",
                       aggfunc="sum", fill_value=0)
    if mice is not None:
        W = W.loc[W.index.isin({str(x).upper() for x in mice})]
    D = W[[c for c in denom if c in W.columns]] if denom is not None else W
    return (W[cell_type] + 0.5) / (D + 0.5).sum(axis=1)


def _mouse_table(meta, beh, behavior, scores=None, id_col="Mouse_ID", mouse_col="sample"):
    """One row per mouse with behavior: genotype, batch, sex (+ tech_pc1 if scores given)."""
    m = (meta.drop_duplicates(mouse_col)
             .assign(_id=lambda d: d[mouse_col].astype(str).str.upper()).set_index("_id"))
    b = beh.assign(_id=beh[id_col].astype(str).str.upper()).set_index("_id")
    out = m[[c for c in ("genotype",) + CATEGORICAL_COVS if c in m.columns]].copy()
    out["x"] = b[behavior].reindex(out.index)
    if scores is not None and "tech_pc1" in scores.columns:
        s = scores["tech_pc1"].copy(); s.index = s.index.astype(str).str.upper()
        out["tech_pc1"] = s.reindex(out.index)
    return out[out["x"].notna()]


def _design_matrix(df, covs):
    cat = [c for c in covs if c in df.columns and c in CATEGORICAL_COVS and df[c].nunique() > 1]
    num = [c for c in covs if c in df.columns and c not in CATEGORICAL_COVS]
    X = pd.get_dummies(df[cat].astype(str), drop_first=True).astype(float) if cat \
        else pd.DataFrame(index=df.index)
    for c in num:
        X[c] = df[c].astype(float)
    X.insert(0, "intercept", 1.0)
    X["HET"] = (df["genotype"].astype(str).str.upper() == "HET").astype(float)
    X["x"] = df["x"].astype(float)
    return X


def _ols_coef(y, X, col="x"):
    Xv, yv = X.values, np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    dof = len(yv) - np.linalg.matrix_rank(Xv)
    res = yv - Xv @ beta
    j = list(X.columns).index(col)
    se = np.sqrt((res @ res / dof) * np.linalg.pinv(Xv.T @ Xv)[j, j])
    t = beta[j] / se
    return beta[j], t, 2 * stats.t.sf(abs(t), dof)


def proportion_check(cell_counts, meta, beh, cell_type, behavior, scores=None,
                     covs=("batch", "sex", "tech_pc1"), denoms=None, id_col="Mouse_ID"):
    """Checks one proportion association before it goes in a figure.

    Same design as the limma model, fit by OLS on logit(proportion) — no eBayes
    moderation, so p differs a little from the R output. Returns
      fits: slope (logit per raw behavior unit), t, p for each denominator in `denoms`
            (dict name -> subclass list or None for all nuclei), e.g. thalamus-only,
            to separate "more of this subclass" from "more thalamus in the dissection";
      loo:  the all-nuclei fit with each mouse left out in turn.
    """
    df = _mouse_table(meta, beh, behavior, scores, id_col=id_col)
    df = df[df[[c for c in covs if c in df.columns] + ["genotype", "x"]].notna().all(axis=1)]
    denoms = denoms or {"all nuclei": None}
    rows = []
    for name, d in denoms.items():
        p = _prop_table(cell_counts, cell_type, df.index, denom=d).reindex(df.index)
        ok = p.notna()
        X = _design_matrix(df[ok], covs)
        b, t, pv = _ols_coef(np.log(p[ok] / (1 - p[ok])), X)
        rows.append(dict(denominator=name, n=int(ok.sum()), slope=b, t=t, p=pv,
                         mean_pct=100 * p[ok].mean()))
    fits = pd.DataFrame(rows)

    first = list(denoms.values())[0]
    p = _prop_table(cell_counts, cell_type, df.index, denom=first).reindex(df.index)
    y = np.log(p / (1 - p))
    X = _design_matrix(df, covs)
    loo = []
    for mouse in df.index:
        keep = df.index != mouse
        Xk = X.loc[keep]
        Xk = Xk.loc[:, (Xk != 0).any() | (Xk.columns == "intercept")]   # a batch level can vanish
        b, t, pv = _ols_coef(y[keep], Xk)
        loo.append(dict(dropped=mouse, genotype=df.loc[mouse, "genotype"], slope=b, t=t, p=pv))
    loo = pd.DataFrame(loo)
    full = fits.iloc[0]
    print(f"{cell_type} ~ {behavior}: full slope {full.slope:+.3g}, p = {full.p:.2g}; "
          f"LOO same sign {int((np.sign(loo.slope) == np.sign(full.slope)).sum())}/{len(loo)}, "
          f"max p {loo.p.max():.2g} (dropping {loo.loc[loo.p.idxmax(), 'dropped']})")
    return dict(fits=fits, loo=loo)


def panel_f_proportion(cell_counts, meta, beh, cell_type, behavior, prop_row=None,
                       covs=MODEL_COVS, id_col="Mouse_ID", genotype_col="Genotype",
                       ax=None, scores=None):
    """% of nuclei in one subclass per mouse vs behavior (raw units).
    Display only: logit proportion with `covs` removed (genotype and behavior kept), shown
    back on the % scale. `prop_row` = the limma row (FDR in the title); `scores` as in
    panel_d_gene."""
    ax = _new_ax(ax, (2.2, 2.0))
    df = _complete_rows(_mouse_table(meta, beh, behavior, scores, id_col=id_col), covs, cell_type)
    p = _prop_table(cell_counts, cell_type, df.index).reindex(df.index)
    df, p = df[p.notna().values], p[p.notna()]
    y = _remove_nuisance(np.log(p / (1 - p)).values, _design_matrix(df, covs))
    pct = 100 / (1 + np.exp(-y))
    b = beh.assign(_id=beh[id_col].astype(str).str.upper()).set_index("_id")
    _scatter(ax, df["x"].values.astype(float), pct,
             b.loc[df.index, genotype_col].str.upper().values)
    sub = ""
    if prop_row is not None and "FDR" in prop_row:
        sub = f"\nFDR = {float(prop_row['FDR']):.2g}"
    ax.set_title(f"{_short(cell_type)}{sub}", fontsize=6.5)
    ax.set_xlabel(BEH_SHORT.get(behavior, behavior).replace("\n", " "), fontsize=7)
    ax.set_ylabel("% of nuclei (adj.)", fontsize=7)
    ax.tick_params(labelsize=6)
    _despine(ax)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Supplement — why a behavior was excluded
# ─────────────────────────────────────────────────────────────────────────────
def supp_tech_confound(scores, beh, behavior, tech_col="tech_pc1", id_col="Mouse_ID",
                       genotype_col="Genotype", ax=None,
                       adjust=("genotype", "sex", "batch")):
    """Behavior vs the snRNA quality axis, both residualized for `adjust` (the limma
    model's categorical terms: genotype, sex, batch). A strong slope here means behavior
    and sample quality cannot be separated. P is from the partial correlation, so it
    spends the adjustment df."""
    ax = _new_ax(ax, (2.4, 2.2))
    sc = scores.copy(); sc["_id"] = sc.index.astype(str).str.upper()
    b = beh.copy(); b["_id"] = b[id_col].astype(str).str.upper()
    d = sc.merge(b[["_id", behavior, genotype_col]], on="_id").dropna(subset=[behavior, tech_col])
    adj = [a for a in adjust if a in d.columns and d[a].nunique() > 1]
    G = pd.get_dummies(d[adj].astype(str), drop_first=True).astype(float)
    G.insert(0, "i", 1.0)
    res = lambda v: v - G.values @ np.linalg.lstsq(G.values, v, rcond=None)[0]
    x, y = res(d[tech_col].values.astype(float)), res(d[behavior].values.astype(float))
    geno = d[genotype_col].str.upper().values
    for gt in ("WT", "HET"):
        ax.scatter(x[geno == gt], y[geno == gt], s=14, color=GENO_PAL[gt], lw=0, label=gt)
    r = float(np.corrcoef(x, y)[0, 1])
    dof = len(d) - np.linalg.matrix_rank(G.values) - 1
    p = float(2 * stats.t.sf(abs(r) * np.sqrt(dof / max(1 - r ** 2, 1e-12)), dof))
    bb = np.polyfit(x, y, 1); xx = np.linspace(x.min(), x.max(), 10)
    ax.plot(xx, np.polyval(bb, xx), color="k", lw=0.8)
    ax.set_title(f"r = {r:.2f}, p = {p:.2g} (n = {len(d)})", fontsize=6.5)
    ax.set_xlabel("snRNA quality axis (tech PC1), resid.", fontsize=7)
    ax.set_ylabel(f"{BEH_SHORT.get(behavior, behavior).replace(chr(10), ' ')}, resid.", fontsize=7)
    ax.legend(frameon=False, fontsize=6); ax.tick_params(labelsize=6)
    _despine(ax)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Supplement — robustness
# ─────────────────────────────────────────────────────────────────────────────
def supp_robustness(sig_plain, sig_adj, loo=None, fdr=FDR_CUT, ax=None, label_top=8):
    """Per family: hits in the main run vs hits surviving grazing adjustment.
    Points on the diagonal are unaffected; points near y = 0 depended on grazing.
    With `loo`, colour = median fraction of hits kept when one mouse is dropped."""
    ax = _new_ax(ax, (3.0, 3.0))
    k = ["cell_type", "behavior"]
    w = lambda d: d[(d["model"] == "within") & (d["FDR"] < fdr)]
    p, a = w(sig_plain), w(sig_adj)
    both = p.merge(a[k + ["gene"]], on=k + ["gene"])
    f = (p.groupby(k).size().rename("n_plain").to_frame()
          .join(both.groupby(k).size().rename("n_both")).fillna(0).reset_index())
    c = "#555555"
    if loo is not None and len(loo):
        med = loo.groupby(k)["frac_full_retained"].median().rename("loo_med").reset_index()
        f = f.merge(med, on=k, how="left")
        c = f["loo_med"].fillna(-1)
    sc = ax.scatter(f["n_plain"], f["n_both"], s=14, c=c, cmap="viridis" if loo is not None else None,
                    vmin=0 if loo is not None else None, vmax=1 if loo is not None else None, lw=0)
    lim = f["n_plain"].max() * 1.05
    ax.plot([0, lim], [0, lim], color="grey", lw=0.6, ls="--")
    for _, r in f.nlargest(label_top, "n_plain").iterrows():
        ax.annotate(f"{_short(r['cell_type'])} · {BEH_SHORT.get(r['behavior'], r['behavior']).split(chr(10))[0]}",
                    (r["n_plain"], r["n_both"]), fontsize=5, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("genes, main model", fontsize=7)
    ax.set_ylabel("also significant with\ngrazing adjustment", fontsize=7)
    ax.tick_params(labelsize=6.5)
    if loo is not None and len(loo):
        cb = ax.figure.colorbar(sc, ax=ax, fraction=0.04, pad=0.03)
        cb.set_label("leave-one-out\nmedian retained", fontsize=6); cb.ax.tick_params(labelsize=6)
    _despine(ax)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Export / assembly
# ─────────────────────────────────────────────────────────────────────────────
def set_publication_style(font="Helvetica", base_size=7):
    import matplotlib as mpl
    mpl.rcParams.update({
        "pdf.fonttype": 42, "svg.fonttype": "none", "ps.fonttype": 42,
        "font.family": "sans-serif", "font.sans-serif": [font, "Arial", "DejaVu Sans"],
        "font.size": base_size, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "savefig.transparent": True, "figure.dpi": 110,
    })


def save_panel(ax_or_fig, name, outdir=None, formats=("svg", "png"), dpi=600):
    """`outdir` defaults to res/figures/fig_behavior_panels."""
    fig = ax_or_fig.figure if hasattr(ax_or_fig, "figure") else ax_or_fig
    out = Path(outdir) if outdir is not None else FIG_ROOT / "fig_behavior_panels"
    out.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out / f"{name}.{fmt}", format=fmt, dpi=dpi, bbox_inches="tight",
                    pad_inches=0.02, transparent=True)
    print(f"  {out}/{name}.{{{','.join(formats)}}}")


def pick_examples(robust, n=2, behaviors=None):
    """Strongest gene in each of the n largest families (by robust hit count)."""
    r = robust if behaviors is None else robust[robust["behavior"].isin(behaviors)]
    fams = r.groupby(["cell_type", "behavior"]).size().nlargest(n).index
    out = []
    for ct, b in fams:
        top = r[(r["cell_type"] == ct) & (r["behavior"] == b)].nsmallest(1, "P.Value").iloc[0]
        out.append((top["gene"], ct, b))
    return out


def assemble(beh, robust, align, counts_gxs, meta, examples, signature=None,
             proportion=None, figsize=None, scores=None):
    """Integrated results only (behavior-only phenotype lives in Figures 1-2).

    A: where behavior-associated genes are   B: alignment with the genotype effect
    C: example genes (per mouse)             D: MYT1L signature vs behavior
    E: one subclass proportion vs behavior (optional)
    `signature` = dict(genes=..., cell_type=..., behavior=..., fry_row=...) or None.
    `proportion` = dict(cell_counts=..., cell_type=..., behavior=..., prop_row=...) or None.
    `scores` = per-mouse table with the tech_pc1 the limma run used; the per-mouse panels
    (C, D, E) then remove batch + sex + tech_pc1 instead of batch + sex.
    """
    nbot = 5 if proportion is not None else 4
    fig = plt.figure(figsize=figsize or (13.5 if proportion is not None else 11, 6.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.6)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.55)
    bot = outer[1].subgridspec(1, nbot, wspace=0.55)
    axA = fig.add_subplot(top[0]); panel_b_burden(robust, ax=axA)
    axB = fig.add_subplot(top[1]); panel_c_alignment(align, ax=axB)
    axC = []
    for i, (g, ct, b) in enumerate(examples[:3]):
        a = fig.add_subplot(bot[i]); axC.append(a)
        panel_d_gene(counts_gxs, meta, beh, g, ct, b, robust=robust, ax=a, scores=scores)
    axD = fig.add_subplot(bot[3])
    if signature is not None:
        panel_e_signature(counts_gxs, meta, beh, ax=axD, scores=scores, **signature)
    else:
        _blank(axD, "no within-genotype\nsignature result")
    extra = []
    if proportion is not None:
        axE = fig.add_subplot(bot[4]); extra = [axE]
        panel_f_proportion(meta=meta, beh=beh, ax=axE, scores=scores, **proportion)
    for ax, lab in zip([axA, axB] + axC[:1] + [axD] + extra, "ABCDE"):
        ax.text(-0.32, 1.22, lab, transform=ax.transAxes, fontsize=11, fontweight="bold",
                va="bottom", ha="left")
    if axC:
        axC[0].legend(frameon=False, fontsize=6, loc="best")
    return fig
