"""
de_volcano_panels.py — single-subclass volcano panels for the DE figure
(snRNA-seq next to Xenium), written for 04-spatial-pseudobulk-de.

Conventions match spatial_de_figure (sdf): DIR_PAL colours (up in HET = green,
down = teal), ABCA numeric prefix stripped for display, every panel takes an
optional `ax` so it can sit in the same gridspec as the butterfly chart.

A gene is coloured when FDR < fdr. No |logFC| filter is applied unless you pass
lfc > 0, in which case it behaves like figure2_panels.panel_volcano (dotted
guides at +/-lfc, and hits must clear them).

Top DEGs are named in a strip either side of the points (down-genes left,
up-genes right) with hairline leaders, so labels never cover points.

Expected columns: gene_symbol, logFC, FDR, cell_type  (+ PValue, + region).
"""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DIR_PAL = {"up": "#7AD151", "down": "#2A788E"}      # same as sdf.DIR_PAL
NS_COLOR = "#D0D0D0"
REGION_LABEL = {"HPF": "Hippocampal form.", "ISO": "Isocortex", "TH": "Thalamus",
                "CP": "Caudoputamen", "CTXsp": "Cortical subplate",
                "OLF": "Olfactory", "PAL": "Pallidum",
                "sAMY": "Striatal amygdala", "HY": "Hypothalamus"}


def _strip_prefix(x: str) -> str:
    """'016 CA1-ProS Glut' -> 'CA1-ProS Glut'."""
    parts = str(x).split(" ", 1)
    return parts[1] if len(parts) == 2 and parts[0].isdigit() else str(x)


def resolve_cell_type(de: pd.DataFrame, pattern: str) -> str:
    """Full subclass name from an exact name or a case-insensitive fragment."""
    cts = [str(c) for c in pd.unique(de["cell_type"])]
    if pattern in cts:
        return pattern
    p = pattern.lower()
    exact = [c for c in cts if _strip_prefix(c).lower() == p]
    hits = exact or [c for c in cts if p in c.lower()]
    if len(hits) != 1:
        raise ValueError(f"'{pattern}' matched {len(hits)} subclasses: {hits[:8]}")
    return hits[0]


def volcano_table(de: pd.DataFrame, cell_type: str, region: Optional[str] = None,
                  fdr: float = 0.10, lfc: float = 0.0, y: str = "FDR"
                  ) -> pd.DataFrame:
    """One subclass's DE table with the plotting columns added.

    Adds `neglog` (-log10 of `y`), `sig` and `direction`; sorted best-first.
    This is also the table to read the DEGs off.
    """
    ct = resolve_cell_type(de, cell_type)
    d = de[de["cell_type"].astype(str) == ct]
    if region is not None and "region" in d.columns:
        d = d[d["region"] == region]
        if d.empty:
            have = sorted(de.loc[de["cell_type"].astype(str) == ct, "region"].unique())
            raise ValueError(f"{ct} was not tested in {region}; tested in {have}")
    if y not in d.columns:
        raise KeyError(f"no '{y}' column; have {list(d.columns)}")
    d = (d.dropna(subset=["logFC", "FDR", y])
          .drop_duplicates("gene_symbol").copy())
    d["neglog"] = -np.log10(d[y].clip(lower=1e-300))
    d["sig"] = (d["FDR"] < fdr) & (d["logFC"].abs() >= lfc)
    d["direction"] = np.where(d["logFC"] > 0, "up", "down")
    d["abs_lfc"] = d["logFC"].abs()
    keys = ["FDR"] + (["PValue"] if "PValue" in d.columns else []) + ["abs_lfc"]
    d = d.sort_values(keys, ascending=[True] * (len(keys) - 1) + [False])
    return d.drop(columns="abs_lfc").reset_index(drop=True)


def _pick_labels(d: pd.DataFrame, n_label: int, extra: Sequence[str]) -> pd.DataFrame:
    """Top DEGs split across the two lobes, so a lopsided subclass still gets
    both sides named. Unused slots on one side go to the other."""
    hits = d[d["sig"]]                                   # already best-first
    up, dn = hits[hits["direction"] == "up"], hits[hits["direction"] == "down"]
    half = n_label // 2
    n_up = min(len(up), max(half, n_label - len(dn)))
    n_dn = min(len(dn), n_label - n_up)
    chosen = pd.concat([up.head(n_up), dn.head(n_dn)])
    more = d[d["gene_symbol"].isin(extra) & ~d["gene_symbol"].isin(chosen["gene_symbol"])]
    return pd.concat([chosen, more])


def _spread(v: np.ndarray, gap: float, lo: float, hi: float) -> np.ndarray:
    """Push 1-D positions apart until neighbours are >= gap, inside [lo, hi]."""
    v = np.asarray(v, float).copy()
    if len(v) < 2:
        return np.clip(v, lo, hi)
    order = np.argsort(v, kind="mergesort")
    for _ in range(400):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            short = gap - (v[b] - v[a])
            if short > 1e-9:
                v[a] -= short / 2
                v[b] += short / 2
                moved = True
        v = np.clip(v, lo, hi)
        if not moved:
            break
    return v


def _label_width_frac(ax, labels: Sequence[str], fontsize: float) -> float:
    """Widest label as a fraction of the axes width (measured, not guessed)."""
    fig = ax.figure
    w_ax = max(ax.get_window_extent().width, 1.0)
    try:
        r = fig.canvas.get_renderer()
        w = 0.0
        for s in labels:
            t = fig.text(0, 0, s, fontsize=fontsize, style="italic",
                         fontweight="bold")
            w = max(w, t.get_window_extent(r).width)
            t.remove()
    except Exception:                       # backend without a renderer
        w = max(len(s) for s in labels) * 0.60 * fontsize / 72 * fig.dpi
    return min(0.32, 1.10 * w / w_ax + 0.02)


def _label_in_gutters(ax, lab: pd.DataFrame, inner: float, fontsize: float,
                      bold: Sequence[str]):
    """Name genes in a clear strip outside the points, with hairline leaders.

    Up-genes are listed down the right-hand strip and down-genes down the left,
    each at the height of its point and nudged apart where they would collide.
    Labels therefore never sit on top of points or cross the midline, which is
    what goes wrong when the top genes share one FDR value and stack up.
    Spacing uses the axes' size at call time: build the gridspec first.
    """
    if lab.empty:
        return
    gap = fontsize * 1.22 / 72 * ax.figure.dpi / max(ax.get_window_extent().height, 1)
    y0, y1 = ax.get_ylim()
    for side, sgn, ha, relpos in (("up", 1, "left", (0.0, 0.5)),
                                  ("down", -1, "right", (1.0, 0.5))):
        s = lab[lab["direction"] == side]
        if s.empty:
            continue
        ya = _spread((s["neglog"].values - y0) / (y1 - y0), gap, 0.02, 0.975)
        for (_, r), yf in zip(s.iterrows(), ya):
            ax.annotate(
                r["gene_symbol"], xy=(r["logFC"], r["neglog"]),
                xytext=(sgn * inner, y0 + yf * (y1 - y0)), ha=ha, va="center",
                fontsize=fontsize, style="italic", color="#222222",
                fontweight="bold" if r["gene_symbol"] in bold else "normal",
                arrowprops=dict(arrowstyle="-", lw=0.35, color="#9a9a9a",
                                shrinkA=1.0, shrinkB=2.0, relpos=relpos),
                annotation_clip=False, zorder=6)


def _auto_xlim(d: pd.DataFrame) -> float:
    """Half-width that holds every DEG and the bulk of the remaining genes.

    Non-DEGs with a larger |logFC| than any DEG are almost always barely
    detected genes; left in, they set the axis and squeeze the result into the
    middle. With no DEGs at all, everything is shown.
    """
    sig = d[d["sig"]]
    pct = 95 if len(sig) else 100
    return 1.08 * max(np.nanpercentile(d["logFC"].abs(), pct),
                      sig["logFC"].abs().max() if len(sig) else 0, 0.1)


def plot_volcano(de: pd.DataFrame, cell_type: str = "CA1-ProS Glut",
                 region: Optional[str] = None, fdr: float = 0.10,
                 lfc: float = 0.0, n_label: int = 10,
                 label_genes: Sequence[str] = (), y: str = "FDR",
                 title: Optional[str] = None, xlim: Optional[float] = None,
                 show_counts: bool = True, label_fontsize: float = 6.5,
                 figsize=(3.3, 3.1), ax=None):
    """One volcano for one subclass. Returns (fig, ax, table).

    de           snRNA-seq table (sn_de) or a spatial table (res_prod.de).
    cell_type    full name or a fragment, e.g. "CA1-ProS Glut".
    region       spatial tables only; ignored when there is no region column.
    n_label      number of top DEGs named, split between up and down.
    label_genes  extra genes to name (bold) whether or not they are DEGs.
    y            "FDR" (default, the axis the cutoff is defined on) or "PValue".
    xlim         half-width of the plotted logFC range (a label strip is added
                 outside it). Default covers every DEG and 95% of all genes;
                 non-DEGs beyond it are left out and counted in the printout.
    """
    d = volcano_table(de, cell_type, region=region, fdr=fdr, lfc=lfc, y=y)
    ct = resolve_cell_type(de, cell_type)
    owned = ax is None
    if owned:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    sig = d[d["sig"]]
    if xlim is None:
        xlim = _auto_xlim(d)
    ns = d[~d["sig"] & (d["logFC"].abs() <= xlim)]
    n_off = int((~d["sig"] & (d["logFC"].abs() > xlim)).sum())

    # Background cloud is rasterised only when it is large (snRNA-seq), which
    # keeps the SVG light; DEG points and all text stay vector.
    ax.scatter(ns["logFC"], ns["neglog"], s=3.5, c=NS_COLOR, lw=0, zorder=2,
               rasterized=len(ns) > 3000)
    ax.scatter(sig["logFC"], sig["neglog"], s=12, lw=0, zorder=3,
               c=sig["direction"].map(DIR_PAL).tolist())

    ax.axvline(0, color="#bbbbbb", lw=0.6, zorder=1)
    if lfc > 0:
        for v in (-lfc, lfc):
            ax.axvline(v, color="k", ls=":", lw=0.7, alpha=0.8, zorder=1)
    cut = None
    if y == "FDR":
        cut = -np.log10(fdr)
    elif (d["FDR"] < fdr).any():
        cut = -np.log10(d.loc[d["FDR"] < fdr, y].max())
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(0, max(d["neglog"].max(), cut or 0) * 1.06 or 1.0)
    if cut is not None:
        ax.axhline(cut, color="k", ls=":", lw=0.7, alpha=0.8, zorder=1)

    n_up = int((sig["direction"] == "up").sum())
    n_dn = len(sig) - n_up
    if show_counts:
        ax.text(0.0, 1.015, f"{n_dn} down", transform=ax.transAxes, ha="left",
                va="bottom", fontsize=7, color=DIR_PAL["down"])
        ax.text(1.0, 1.015, f"{n_up} up", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7, color=DIR_PAL["up"])
    if title is None:
        title = _strip_prefix(ct) + (
            f" — {REGION_LABEL.get(region, region)}"
            if region and "region" in de.columns else "")
    ax.set_title(title, fontsize=8, pad=13 if show_counts else 6)
    ax.set_xlabel("log$_2$FC (HET/WT)", fontsize=8)
    ax.set_ylabel(f"-log$_{{10}}$ {'FDR' if y == 'FDR' else 'P'}", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # Labels go on last: the strip they sit in is sized from the final axes.
    if owned:
        fig.tight_layout()
    lab = _pick_labels(d, n_label, label_genes)
    extra = lab[lab["gene_symbol"].isin(label_genes)]
    ax.scatter(extra["logFC"], extra["neglog"], s=34, facecolors="none",
               edgecolors="k", lw=0.9, zorder=5)
    if len(lab):
        w = _label_width_frac(ax, lab["gene_symbol"].tolist(), label_fontsize)
        full = xlim / (1 - 2 * w)                 # data range + a strip each side
        ax.set_xlim(-full, full)
        _label_in_gutters(ax, lab, 1.03 * xlim, label_fontsize, bold=label_genes)
    if cut is not None:
        ax.annotate(f"FDR {fdr:g}", xy=(0, cut), xycoords=("axes fraction", "data"),
                    xytext=(2, 1.5), textcoords="offset points", ha="left",
                    va="bottom", fontsize=5.5, color="#666666")

    msg = (f"{title}: {len(sig)} DEGs ({n_up} up / {n_dn} down in HET) "
           f"of {len(d)} genes tested, FDR<{fdr:g}"
           + (f", |log2FC|>={lfc:g}" if lfc > 0 else ""))
    if n_off:
        msg += f"; {n_off} non-DEG gene(s) beyond x-limits not drawn"
    print(msg)
    return fig, ax, d


def plot_volcano_pair(sn_de: pd.DataFrame, sp_de: pd.DataFrame,
                      cell_type: str = "CA1-ProS Glut", region: str = "HPF",
                      fdr: float = 0.10, sn_lfc: float = 0.0, sp_lfc: float = 0.0,
                      n_label: int = 10, share_x: bool = False,
                      figsize=(6.8, 3.2), axes=None, **kw):
    """snRNA-seq and Xenium volcanoes for one subclass. Returns (fig, axes, tabs).

    axes     two Axes from your figure's gridspec; omitted = a new 1x2 figure.
    share_x  same x range on both panels (off by default: the Xenium panel has
             far fewer genes and usually a narrower logFC range).
    tabs     {"snRNA": table, "Xenium": table, "both": genes tested in both}.
    """
    owned = axes is None
    if owned:
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        fig.tight_layout(w_pad=2.2, rect=(0, 0, 1, 0.94))
    else:
        fig = axes[0].figure
    name = _strip_prefix(resolve_cell_type(sn_de, cell_type))
    reg = REGION_LABEL.get(region, region)

    xlim = kw.pop("xlim", None)
    if share_x and xlim is None:
        xlim = max(
            _auto_xlim(volcano_table(sn_de, cell_type, fdr=fdr, lfc=sn_lfc)),
            _auto_xlim(volcano_table(sp_de, cell_type, region=region, fdr=fdr,
                                     lfc=sp_lfc)))

    _, _, sn = plot_volcano(sn_de, cell_type, fdr=fdr, lfc=sn_lfc, n_label=n_label,
                            title=f"snRNA-seq — {name}", xlim=xlim,
                            ax=axes[0], **kw)
    _, _, sp = plot_volcano(sp_de, cell_type, region=region, fdr=fdr, lfc=sp_lfc,
                            n_label=n_label, title=f"Xenium — {name} ({reg})",
                            xlim=xlim, ax=axes[1], **kw)

    if share_x:                                   # label strips can differ
        full = max(axes[0].get_xlim()[1], axes[1].get_xlim()[1])
        for a in axes[:2]:
            a.set_xlim(-full, full)

    both = sn.merge(sp, on="gene_symbol", suffixes=("_sn", "_sp"))
    both["same_sign"] = np.sign(both["logFC_sn"]) == np.sign(both["logFC_sp"])
    shared = both[both["sig_sn"] & both["sig_sp"]]
    print(f"{len(both)} genes tested in both assays; "
          f"{int(both['sig_sn'].sum())} snRNA DEGs are on the Xenium panel; "
          f"{len(shared)} DEG in both"
          + (f" ({int(shared['same_sign'].sum())} same direction): "
             f"{', '.join(shared['gene_symbol'])}" if len(shared) else ""))
    return fig, axes, {"snRNA": sn, "Xenium": sp, "both": both}
