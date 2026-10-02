"""
figure3_panels.py — Figure 3: differential expression across snRNA-seq and Xenium.

Panels:
    AB panel_ab_butterfly           snRNA-seq | Xenium DEG burden
    C  panel_c_concordance_forest   per-subclass Spearman concordance
    D  sdf.plot_concordance         CA1-ProS concordance scatter
    E  sdf.plot_rank_comparison     rank agreement across cohorts / snRNA-seq
    F  panel_f_tf_paired            recurrent TFs, both assays
    S  sdf.plot_deg_heatmap         region x subclass heatmap (supplement)
save_fig3_panels writes every panel to its own SVG/PNG for Inkscape.

Inputs
------
sn_de   snRNA-seq pseudobulk DE: gene_symbol, logFC, FDR, PValue, cell_type
sp_de   spatial pseudobulk DE (neuronal, e.g. rsd.split_nn(res)[0]):
        gene_symbol, logFC, FDR, PValue, cell_type, region
sp_qc   matching qc table (region, cell_type, status, ...)
"""

from __future__ import annotations

import contextlib
import io
import warnings
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figure2_panels as f2
import spatial_de_figure as sdf

GENO_PAL = f2.GENO_PAL
UP_COLOR, DOWN_COLOR = f2.UP_COLOR, f2.DOWN_COLOR


def ensure_font(name: str = "Arial", font_dir: Optional[str] = None) -> None:
    """Fail loudly if `name` is not available to matplotlib.

    set_publication_style asks for Arial with DejaVu Sans as fallback, and
    matplotlib falls back silently, so panels can come out in DejaVu without any
    error. font_dir: a folder of .ttf files (e.g. arial.ttf) to register first.
    """
    from pathlib import Path
    from matplotlib import font_manager as fm
    if font_dir:
        d = Path(font_dir).expanduser()
        # .ttc collections: matplotlib registers only the first face, so bold or
        # italic would silently be missing. Split each into per-face .ttf first.
        ttc = list(d.glob("*.ttc"))
        if ttc:
            from fontTools.ttLib import TTCollection
            out = d / "_from_ttc"
            out.mkdir(exist_ok=True)
            for f in ttc:
                for i, face in enumerate(TTCollection(str(f)).fonts):
                    face.save(str(out / f"{f.stem}_{i}.ttf"))
        for f in list(d.glob("*.[ot]tf")) + list(d.glob("_from_ttc/*.ttf")):
            fm.fontManager.addfont(str(f))
    if name not in {f.name for f in fm.fontManager.ttflist}:
        raise RuntimeError(
            f"{name} is not installed for matplotlib, so panels would render in "
            f"DejaVu Sans. Pass font_dir= a folder containing {name} .ttf files.")
    faces = sorted({(f.style, f.weight) for f in fm.fontManager.ttflist if f.name == name})
    print(f"{name}: OK — faces (style, weight): {faces}")


def _bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Panel C — per-subclass Spearman concordance, forest plot
# ─────────────────────────────────────────────────────────────────────────────
def concordance_table(sp_de: pd.DataFrame, sn_de: pd.DataFrame,
                      regions: Sequence[str], min_genes: int = 30,
                      n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    """sdf.global_concordance run per region and stacked, with BH q and a CI.

    q is BH across every (region, subclass) row in the table, since the panel
    shows them together.

    ci_lo / ci_hi are an approximate 95% interval for Spearman rho
    (Fisher z with the Fieller variance 1.06 / (n - 3)). Like the permutation p,
    this treats genes as independent; co-regulated genes make both somewhat
    optimistic. Read the interval as a guide to precision across rows, not
    an exact coverage statement.
    """
    out = []
    for r in regions:
        with contextlib.redirect_stdout(io.StringIO()):   # silence per-region print
            c = sdf.global_concordance(sp_de, sn_de, region=r, min_genes=min_genes,
                                       n_perm=n_perm, seed=seed)
        if len(c):
            out.append(c.assign(region=r))
        else:
            print(f"  {r}: no subclass with >= {min_genes} shared genes")
    if not out:
        raise ValueError("No region produced a concordance estimate.")
    df = pd.concat(out, ignore_index=True)
    df["q_perm"] = _bh(df["p_perm"])
    z = np.arctanh(df["spearman_rho"].clip(-0.999, 0.999))
    se = np.sqrt(1.06 / (df["n_shared"] - 3))
    df["ci_lo"], df["ci_hi"] = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return df.sort_values("spearman_rho", ascending=False).reset_index(drop=True)


def panel_c_concordance_forest(conc: pd.DataFrame, fdr: float = 0.10,
                               cell_types: Optional[Sequence[str]] = None,
                               top_n: Optional[int] = None,
                               highlight: Sequence[str] = ("CA1-ProS Glut",),
                               ax=None):
    """Forest plot of snRNA-seq vs Xenium logFC concordance per subclass x region.

    Filled = permutation q < fdr. Gene count is printed at the right so a wide
    interval can be read as "few shared genes" rather than "inconsistent".
    """
    d = conc.copy()
    if cell_types is not None:
        d = d[d["cell_type"].isin(cell_types)]
    if top_n:
        d = d.head(top_n)
    d = d.sort_values("spearman_rho").reset_index(drop=True)

    ax = f2._new_ax(ax, (3.6, 0.2 * len(d) + 0.9))
    y = np.arange(len(d))
    sig = (d["q_perm"] < fdr).values
    hl = d["cell_type"].astype(str).apply(lambda s: any(h in s for h in highlight)).values

    ax.axvline(0, color="#999999", lw=0.6, zorder=1)
    ax.hlines(y, d["ci_lo"], d["ci_hi"], color="#9A9A9A", lw=0.9, zorder=2)
    ax.scatter(d["spearman_rho"], y, s=np.where(hl, 34, 22), zorder=3,
               facecolor=np.where(sig, GENO_PAL["WT"], "white"),
               edgecolor=GENO_PAL["WT"], linewidth=0.8)

    labels = [f"{sdf._strip_prefix(c)} · {r}" for c, r in zip(d["cell_type"], d["region"])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.5)
    for t, h in zip(ax.get_yticklabels(), hl):
        t.set_fontweight("bold" if h else "normal")

    xmax = max(1e-3, float(d["ci_hi"].max()))
    for yi, n in zip(y, d["n_shared"]):
        ax.text(1.02, yi, f"{int(n)}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=6, color="#777777")
    ax.text(1.02, len(d) - 0.2, "genes", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=6, color="#777777")

    ax.set_xlim(min(-0.1, float(d["ci_lo"].min()) - 0.05), xmax + 0.05)
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.set_xlabel("Spearman ρ, snRNA-seq vs Xenium log$_2$FC", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc=GENO_PAL["WT"],
                          mec=GENO_PAL["WT"], label=f"perm. q < {fdr:g}"),
               plt.Line2D([], [], marker="o", ls="", ms=4.5, mfc="white",
                          mec=GENO_PAL["WT"], label="n.s.")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              frameon=False, fontsize=6, handletextpad=0.2, columnspacing=1.0)
    f2._despine(ax)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Panel F — recurrent TFs, snRNA-seq and Xenium logFC side by side
# ─────────────────────────────────────────────────────────────────────────────
def panel_f_tf_paired(sn_de: pd.DataFrame, sp_de: pd.DataFrame,
                      genes: Sequence[str] = ("Cux2", "Rara"),
                      cell_types: Optional[dict] = None,
                      regions: Optional[dict] = None,
                      fdr: float = 0.10, lfc: float = f2.LFC_CUT,
                      label_regions: bool = True, ax=None):
    """Dumbbell: snRNA-seq logFC (circle) vs Xenium logFC (square) per subclass.

    Rows default to the subclasses where each gene is a snRNA-seq DEG
    (f2.sig_table), which is what "recurrent" means in Fig 2. Selecting on
    snRNA-seq significance is fine for asking whether Xenium agrees, but it
    means the snRNA-seq effect sizes carry winner's-curse inflation, so a
    smaller Xenium magnitude with the same sign is the expected agreement,
    not a weaker one.

    Every region where the (gene, subclass) pair was tested in Xenium is shown
    unless `regions` = {cell_type: [region, ...]} restricts it, so no region is
    picked after looking at the result. A gene absent from the panel, or a
    subclass not tested, is labelled as such rather than left blank.

    Filled = significant in that assay (snRNA-seq: FDR < fdr & |logFC| >= lfc,
    matching Fig 2; Xenium: FDR < fdr).
    """
    on_panel = set(sp_de["gene_symbol"].astype(str))
    sig_sn = f2.sig_table(sn_de, fdr, lfc)

    rows = []
    for g in genes:
        cts = (cell_types or {}).get(g)
        if cts is None:
            cts = sorted(sig_sn.loc[sig_sn["gene_symbol"] == g, "cell_type"].unique())
        if not len(cts):
            warnings.warn(f"{g}: not a snRNA-seq DEG in any subclass; pass cell_types.")
        rows += [(g, ct) for ct in cts]
    if not rows:
        raise ValueError("No (gene, subclass) rows to plot.")

    # y positions with a gap between genes
    ypos, y, prev = [], 0.0, None
    for g, _ in rows:
        if prev is not None and g != prev:
            y += 0.6
        ypos.append(y)
        y += 1
        prev = g
    ypos = np.array(ypos)
    ax = f2._new_ax(ax, (3.8, 0.32 * len(rows) + 1.0))

    sn_idx = sn_de.set_index(["gene_symbol", "cell_type"])
    xs_all = []
    for (g, ct), yi in zip(rows, ypos):
        snr = sn_idx.loc[(g, ct)] if (g, ct) in sn_idx.index else None
        if isinstance(snr, pd.DataFrame):
            snr = snr.iloc[0]
        sp = sp_de[(sp_de["gene_symbol"] == g) & (sp_de["cell_type"] == ct)]
        if regions and ct in regions:
            sp = sp[sp["region"].isin(regions[ct])]

        x_sn = None
        if snr is not None:
            x_sn = float(snr["logFC"])
            s = (snr["FDR"] < fdr) and abs(x_sn) >= lfc
            col = UP_COLOR if x_sn > 0 else DOWN_COLOR
            for _, r in sp.iterrows():
                ax.plot([x_sn, r["logFC"]], [yi, yi], color="#C8C8C8", lw=0.9, zorder=1)
            ax.scatter(x_sn, yi, s=34, marker="o", zorder=3,
                       facecolor=col if s else "white", edgecolor=col, linewidth=0.9)
            xs_all.append(x_sn)

        if sp.empty:
            note = "not on panel" if g not in on_panel else "not tested in Xenium"
            ax.text(1.0, yi, note, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=6, color="#999999", style="italic")
        for _, r in sp.iterrows():
            x = float(r["logFC"])
            col = UP_COLOR if x > 0 else DOWN_COLOR
            ax.scatter(x, yi, s=28, marker="s", zorder=4,
                       facecolor=col if r["FDR"] < fdr else "white",
                       edgecolor=col, linewidth=0.9)
            if label_regions and sp["region"].nunique() > 0:
                ax.annotate(r["region"], (x, yi), xytext=(0, 5),
                            textcoords="offset points", ha="center",
                            fontsize=5.5, color="#777777")
            xs_all.append(x)

    ax.axvline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_yticks(ypos)
    ax.set_yticklabels([sdf._strip_prefix(ct) for _, ct in rows], fontsize=6.5)
    # gene group labels
    for g in genes:
        ys = ypos[[i for i, (gg, _) in enumerate(rows) if gg == g]]
        if len(ys):
            ax.text(-0.02, ys.min() - 0.75, g, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=7.5, fontweight="bold",
                    style="italic")
    ax.set_ylim(ypos.max() + 0.7, ypos.min() - 1.2)

    lim = max(0.3, np.nanmax(np.abs(xs_all)) * 1.15) if xs_all else 1
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("log$_2$FC (HET/WT)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=5, mfc="#666666",
                          mec="#666666", label="snRNA-seq"),
               plt.Line2D([], [], marker="s", ls="", ms=4.5, mfc="#666666",
                          mec="#666666", label="Xenium"),
               plt.Line2D([], [], marker="o", ls="", ms=5, mfc="white",
                          mec="#666666", label="n.s. (hollow)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0),
              frameon=False, fontsize=6)
    f2._despine(ax)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# Write every panel
# ─────────────────────────────────────────────────────────────────────────────
def save_fig3_panels(sn_de, sp_de, sp_qc, de_pilot, de_prod, conc,
                     tf_genes=("Cux2", "Rara"),
                     focus_cell_type="016 CA1-ProS Glut", focus_region="HPF",
                     fdr=0.10, sn_lfc=f2.LFC_CUT,
                     cohort_labels=("Cohort 1", "Cohort 2"),
                     butterfly_top_n=15, font="Arial", font_dir=None,
                     outdir="figures/fig3_panels", formats=("svg", "png")):
    """One SVG/PNG per panel, for assembly in Inkscape.

    sn_lfc is applied to the snRNA-seq column of panel E so its counts match
    panel A (which uses FDR AND |logFC| >= LFC_CUT). plot_rank_comparison
    counts FDR only; without this the same subclass would show two different
    snRNA-seq DEG counts in one figure.
    """
    ensure_font(font, font_dir)
    f2.set_publication_style(font=font)

    f2.save_panel(panel_ab_butterfly(sn_de, sp_de, fdr=fdr, sn_lfc=sn_lfc,
                                     top_n=butterfly_top_n),
                  "AB_deg_burden_butterfly", outdir, formats)

    f2.save_panel(panel_c_concordance_forest(conc, fdr=fdr),
                  "C_concordance_forest", outdir, formats)

    fig, _, _ = sdf.plot_concordance(sp_de, sn_de, focus_cell_type,
                                     region=focus_region, fdr=fdr)
    f2.save_panel(fig, "D_concordance_scatter", outdir, formats)

    sn_for_rank = sn_de[sn_de["logFC"].abs() >= sn_lfc] if sn_lfc else sn_de
    fig, _, _ = sdf.plot_rank_comparison(de_pilot, de_prod, *cohort_labels,
                                         sn_de=sn_for_rank, fdr=fdr, max_label_len=30)
    f2.save_panel(fig, "E_rank_agreement", outdir, formats)

    f2.save_panel(panel_f_tf_paired(sn_de, sp_de, genes=tf_genes, fdr=fdr,
                                    lfc=sn_lfc),
                  "F_tf_paired", outdir, formats)

    # Supplement: full region x subclass record of what was testable
    fig, _, _ = sdf.plot_deg_heatmap(sp_de, sp_qc, fdr=fdr)
    f2.save_panel(fig, "S_spatial_deg_heatmap", outdir, formats)
    plt.close("all")


# ─────────────────────────────────────────────────────────────────────────────
# Panel B alternatives — region axis collapsed
# ─────────────────────────────────────────────────────────────────────────────
def _burden(de, fdr, lfc, keys):
    """Per-group DEG counts (up/down) and number of genes tested."""
    tested = de.groupby(keys).size().rename("n_tested")
    s = de[(de["FDR"] < fdr) & (de["logFC"].abs() >= lfc)]
    up = s[s["logFC"] > 0].groupby(keys).size().rename("up")
    dn = s[s["logFC"] < 0].groupby(keys).size().rename("down")
    out = pd.concat([tested, up, dn], axis=1).fillna(0)
    out[["up", "down"]] = out[["up", "down"]].astype(int)
    out["total"] = out["up"] + out["down"]
    out["pct"] = 100 * out["total"] / out["n_tested"]
    return out.reset_index()


def panel_b_spatial_burden(sp_de: pd.DataFrame, fdr: float = 0.10,
                           metric: str = "count", top_n: Optional[int] = 25,
                           ax=None):
    """Xenium DEG burden as stacked up/down bars, one row per subclass x region.

    Same results as plot_deg_heatmap with the empty region columns removed.
    Rows are labelled "subclass · region" like panel C, so a subclass tested in
    two regions appears twice rather than having its DEGs summed (the same gene
    could be counted in both). Only rows with >= 1 DEG are shown; the full
    heatmap stays in the supplement as the record of what was testable.

    metric="count" plots DEG numbers; "pct" plots DEGs as % of genes tested in
    that subclass x region.
    """
    b = _burden(sp_de, fdr, 0.0, ["cell_type", "region"])
    b = b[b["total"] > 0].sort_values("total", ascending=False)
    if top_n:
        b = b.head(top_n)
    b = b.iloc[::-1].reset_index(drop=True)
    scale = (b["pct"] / b["total"]).values if metric == "pct" else np.ones(len(b))
    up, dn = b["up"] * scale, b["down"] * scale

    ax = f2._new_ax(ax, (3.8, 0.17 * len(b) + 0.9))
    y = np.arange(len(b))
    ax.barh(y, up, color=UP_COLOR, height=0.72, label="Higher in HET")
    ax.barh(y, dn, left=up, color=DOWN_COLOR, height=0.72, label="Higher in WT")
    tot = up + dn
    for yi, t, n in zip(y, tot, b["total"]):
        ax.text(t + tot.max() * 0.015, yi, str(int(n)), va="center",
                fontsize=6, color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{sdf._strip_prefix(c)} · {r}"
                        for c, r in zip(b["cell_type"], b["region"])], fontsize=6.5)
    ax.set_ylim(-0.6, len(b) - 0.4)
    ax.set_xlabel(f"Xenium DEGs (FDR < {fdr:g})" if metric == "count"
                  else f"Xenium DEGs, % of genes tested (FDR < {fdr:g})", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.legend(loc="lower right", frameon=False, fontsize=6)
    f2._despine(ax)
    return ax


def panel_ab_butterfly(sn_de: pd.DataFrame, sp_de: pd.DataFrame,
                       fdr: float = 0.10, sn_lfc: float = f2.LFC_CUT,
                       metric: str = "pct", top_n: int = 20,
                       drop_pattern: str = sdf.NN_PATTERN, figsize=None):
    """snRNA-seq DEGs (left) and Xenium DEGs (right) on one subclass axis.

    The two assays test very different gene universes (genome-wide vs the
    panel), so metric="pct" (DEGs as % of genes tested) is the default and each
    side keeps its own x scale; raw counts on a shared axis would make Xenium
    look negligible for reasons that have nothing to do with biology.

    Rows: union of the top_n subclasses by burden in each assay, ordered by
    snRNA-seq burden, with Xenium-only subclasses after. For a subclass tested
    in more than one Xenium region, the region with the most genes tested is
    used (chosen on coverage, not on the result) and its code is printed by the
    bar. "n.t." marks subclasses not tested in Xenium.

    snRNA-seq uses FDR < fdr & |logFC| >= sn_lfc (as panel A); Xenium uses
    FDR < fdr only (as panel B and the spatial pipeline).
    """
    sn = sn_de[~sn_de["cell_type"].astype(str).str.contains(drop_pattern, regex=True)]
    bs = _burden(sn, fdr, sn_lfc, ["cell_type"]).set_index("cell_type")
    bx = _burden(sp_de, fdr, 0.0, ["cell_type", "region"])
    bx = (bx.sort_values("n_tested", ascending=False)
            .drop_duplicates("cell_type").set_index("cell_type"))

    top_s = bs[bs["total"] > 0].nlargest(top_n, "total").index
    top_x = bx[bx["total"] > 0].nlargest(top_n, "total").index
    rows = list(bs.loc[top_s].sort_values("total", ascending=False).index)
    rows += list(bx.loc[[c for c in top_x if c not in rows]]
                 .sort_values("total", ascending=False).index)
    rows = rows[::-1]                                   # largest at top
    y = np.arange(len(rows))

    if figsize is None:
        figsize = (6.6, 0.18 * len(rows) + 1.1)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.62, 1], wspace=0.02)
    axl, axm, axr = (fig.add_subplot(gs[0, i]) for i in range(3))

    def _side(ax, tab, sign):
        t = tab.reindex(rows)
        tested = t["n_tested"].notna().values
        t = t.fillna(0)
        scale = np.where(t["total"] > 0, t["pct"] / t["total"].replace(0, 1), 0) \
            if metric == "pct" else np.ones(len(t))
        up, dn = t["up"].values * scale, t["down"].values * scale
        ax.barh(y, sign * up, color=UP_COLOR, height=0.72)
        ax.barh(y, sign * dn, left=sign * up, color=DOWN_COLOR, height=0.72)
        tot = up + dn
        pad = max(tot.max(), 1e-9) * 0.03
        for yi, v, n, ok in zip(y, tot, t["total"].values, tested):
            lab = str(int(n)) if ok else "n.t."
            ax.text(sign * (v + pad), yi, lab, va="center",
                    ha="left" if sign > 0 else "right", fontsize=5.8,
                    color="#555555" if ok else "#AAAAAA",
                    style="normal" if ok else "italic")
        lim = max(tot.max(), 1e-9) * 1.25
        ax.set_xlim(*((0, lim) if sign > 0 else (-lim, 0)))
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=6)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):g}"))
        for s in ("top", "left", "right"):
            ax.spines[s].set_visible(False)
        return tested

    _side(axl, bs, -1)
    tested_x = _side(axr, bx, +1)
    # region code beside each Xenium bar
    for yi, ct, ok in zip(y, rows, tested_x):
        if ok:
            axr.text(0.995, yi, bx.loc[ct, "region"], transform=axr.get_yaxis_transform(),
                     ha="right", va="center", fontsize=5.5, color="#888888")

    axm.set_ylim(-0.6, len(rows) - 0.4)
    axm.axis("off")
    for yi, ct in zip(y, rows):
        axm.text(0.5, yi, sdf._strip_prefix(ct), ha="center", va="center", fontsize=6.3)

    unit = "% of genes tested" if metric == "pct" else "DEGs"
    axl.set_xlabel(f"snRNA-seq, {unit}", fontsize=7)
    axr.set_xlabel(f"Xenium, {unit}", fontsize=7)
    axl.set_title(f"FDR < {fdr:g}, |log$_2$FC| ≥ {sn_lfc:g}", fontsize=6, color="#777777")
    axr.set_title(f"FDR < {fdr:g}", fontsize=6, color="#777777")
    handles = [plt.Rectangle((0, 0), 1, 1, color=UP_COLOR, label="Higher in HET"),
               plt.Rectangle((0, 0), 1, 1, color=DOWN_COLOR, label="Higher in WT")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               fontsize=6, bbox_to_anchor=(0.5, 0.0))
    return fig
