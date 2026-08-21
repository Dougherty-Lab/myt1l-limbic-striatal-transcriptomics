"""Figure panels for the MYT1L Xenium spatial figure.

Panels
------
A/B  Whole-section class maps, one WT + one HET, shared CELL_TYPE_COLORS
C/D  ISO-cortex zoom, class or subclass
E    scCODA result: 001 CLA-EPd-CTX Car3 Glut depletion in ISO

Design mirrors sccoda_proportions.py: samples are a list of dicts
{"sample_id", "genotype", "batch", "sex", "path"}, region masks resolved
through boolean obs columns with .l/.r/.1/.2 auto-combination.
"""
from __future__ import annotations

import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------- #
# Palettes
# --------------------------------------------------------------------------- #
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

GREY = "#D9D9D9"


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _as_bool(values) -> np.ndarray:
    v = np.asarray(values)
    if v.dtype == bool:
        return v
    return (
        pd.Series(v).astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    )


def _resolve_region_mask(obs, region, region_combine=None, auto_combine=True):
    """Boolean mask for `region`, or None if this section lacks it."""
    cols = list(obs.columns)
    if region_combine and region in region_combine:
        use = [c for c in region_combine[region] if c in cols]
    elif region in cols:
        use = [region]
    elif auto_combine:
        pat = re.compile(rf"^{re.escape(region)}\.(l|r|left|right|\d+)$", re.I)
        use = [c for c in cols if pat.match(c)]
    else:
        use = []
    if not use:
        return None
    m = np.zeros(len(obs), bool)
    for c in use:
        m |= _as_bool(obs[c].to_numpy())
    return m


def _strip_prefix(labels: pd.Series) -> pd.Series:
    """'01 IT-ET Glut' -> 'IT-ET Glut'. Leaves unprefixed labels alone."""
    s = labels.astype(str)
    has_prefix = s.str.match(r"^\d+\s")
    return s.where(~has_prefix, s.str.replace(r"^\d+\s+", "", regex=True))


def load_section(
    sample: dict,
    cols: list[str],
    *,
    region: str | None = None,
    region_combine: dict | None = None,
    auto_combine: bool = True,
    spatial_key: str = "spatial",
    xy_cols: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """Read one section backed, return tidy DataFrame [x, y, *cols].

    Returns an empty frame if the section does not contain `region`.
    """
    a = sc.read_h5ad(sample["path"], backed="r")
    try:
        missing = [c for c in cols if c not in a.obs.columns]
        if missing:
            raise KeyError(
                f"{sample['sample_id']}: missing obs columns {missing}. "
                f"Available: {list(a.obs.columns)[:40]}"
            )
        if xy_cols is not None:
            xy = a.obs[list(xy_cols)].to_numpy(dtype=float)
        elif spatial_key in a.obsm:
            xy = np.asarray(a.obsm[spatial_key], dtype=float)
        elif {"x_centroid", "y_centroid"} <= set(a.obs.columns):
            xy = a.obs[["x_centroid", "y_centroid"]].to_numpy(dtype=float)
        else:
            raise KeyError(
                f"{sample['sample_id']}: no obsm['{spatial_key}'] and no "
                "x_centroid/y_centroid; pass xy_cols=(...)."
            )
        df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})
        for c in cols:
            df[c] = a.obs[c].astype(str).to_numpy()

        flip = str(sample.get("flip", "") or "").lower()
        if "x" in flip:
            df["x"] = -df["x"]
        if "y" in flip:
            df["y"] = -df["y"]

        if region is not None:
            mask = _resolve_region_mask(a.obs, region, region_combine, auto_combine)
            if mask is None:
                warnings.warn(
                    f"{sample['sample_id']}: region '{region}' not found - skipped."
                )
                return df.iloc[:0].copy()
            df = df.loc[mask].copy()
    finally:
        if a.isbacked:
            a.file.close()


    df["sample_id"] = sample["sample_id"]
    df["genotype"] = sample["genotype"]
    return df


# --------------------------------------------------------------------------- #
# Panels A-D: spatial class / subclass maps
# --------------------------------------------------------------------------- #
def _scatter_labeled(
    ax,
    df,
    label_col,
    palette,
    *,
    point_size=0.6,
    other_color=GREY,
    flip_y=False,
    equal=True,
    rasterized=True,
):
    """Draw one section. Labels absent from `palette` are drawn grey, underneath."""
    known = df[label_col].isin(palette)
    if (~known).any():
        sub = df.loc[~known]
        ax.scatter(
            sub["x"], sub["y"], s=point_size, c=other_color,
            linewidths=0, marker=".", rasterized=rasterized,
        )
    for lab, sub in df.loc[known].groupby(label_col, observed=True):
        ax.scatter(
            sub["x"], sub["y"], s=point_size, c=palette[lab],
            linewidths=0, marker=".", rasterized=rasterized, label=lab,
        )
    if equal:
        ax.set_aspect("equal")
    if flip_y:
        ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _scalebar(ax, length_um=1000, label=None, pad_frac=0.04, lw=2, color="k"):
    """Horizontal scale bar in data (micron) units, bottom-left."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xr, yr = abs(x1 - x0), abs(y1 - y0)
    xs = min(x0, x1) + pad_frac * xr
    ys = min(y0, y1) + pad_frac * yr
    ax.plot([xs, xs + length_um], [ys, ys], color=color, lw=lw,
            solid_capstyle="butt", clip_on=False)
    ax.text(xs + length_um / 2, ys - 0.015 * yr,
            label or f"{length_um:g} \u00b5m", ha="center", va="bottom",
            fontsize=6, color=color)


def panel_class_maps(
    wt_sample: dict,
    het_sample: dict,
    *,
    cell_type_col: str = "class_name",
    palette: dict = CELL_TYPE_COLORS,
    strip_prefix: bool = True,
    region: str | None = None,
    region_combine: dict | None = None,
    point_size: float = 0.9,
    figsize: tuple[float, float] = (9.5, 4.6),
    titles: tuple[str, str] | None = None,
    legend: bool = True,
    legend_ncol: int = 1,
    scalebar_um: float | None = 1000,
    flip_y: bool = False,
    xy_cols=None,
    spatial_key: str = "spatial",
    match_extent: bool = True,
):
    """Panels A/B (whole section) or C/D (region=..., zoomed).

    Returns (fig, axes, df) where df is the concatenated plotted data.
    """
    frames = []
    for s in (wt_sample, het_sample):
        d = load_section(
            s, [cell_type_col], region=region, region_combine=region_combine,
            xy_cols=xy_cols, spatial_key=spatial_key,
        )
        if d.empty:
            raise ValueError(
                f"{s['sample_id']} has no cells in region '{region}'. "
                "Pick a different representative section."
            )
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    lab = _strip_prefix(df[cell_type_col]) if strip_prefix else df[cell_type_col].astype(str)
    df["_label"] = lab

    unmatched = sorted(set(df["_label"]) - set(palette))
    if unmatched:
        warnings.warn(
            f"{len(unmatched)} label(s) not in palette, drawn grey: {unmatched[:8]}"
        )

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    order = [(wt_sample, "WT"), (het_sample, "HET")]
    for ax, (s, geno) in zip(axes, order):
        sub = df[df["sample_id"] == s["sample_id"]]
        _scatter_labeled(ax, sub, "_label", palette,
                         point_size=point_size, flip_y=flip_y)
        ttl = (titles[0] if geno == "WT" else titles[1]) if titles else \
            f"{geno}  ({s['sample_id']})"
        ax.set_title(ttl, fontsize=9, color=GENO_PAL[geno])

    if match_extent:
        xr = max(np.ptp(axes[0].get_xlim()), np.ptp(axes[1].get_xlim()))
        yr = max(np.ptp(axes[0].get_ylim()), np.ptp(axes[1].get_ylim()))
        for ax in axes:
            xc = np.mean(ax.get_xlim()); yc = np.mean(ax.get_ylim())
            ax.set_xlim(xc - xr / 2, xc + xr / 2)
            inv = ax.yaxis_inverted()
            ax.set_ylim(yc + yr / 2, yc - yr / 2) if inv else \
                ax.set_ylim(yc - yr / 2, yc + yr / 2)

    if scalebar_um:
        _scalebar(axes[0], scalebar_um)

    if legend:
        present = [k for k in palette if k in set(df["_label"])]
        handles = [
            Line2D([], [], marker="o", linestyle="", markersize=4,
                   markerfacecolor=palette[k], markeredgecolor="none", label=k)
            for k in present
        ]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.99, 0.5),
                   frameon=False, fontsize=6.5, ncol=legend_ncol,
                   handletextpad=0.4, labelspacing=0.35)
    fig.tight_layout()
    return fig, axes, df


def make_subclass_palette(
    df: pd.DataFrame,
    subclass_col: str,
    class_col: str,
    *,
    base: dict = CELL_TYPE_COLORS,
    strip_prefix: bool = True,
    lightness_range: tuple[float, float] = (-0.28, 0.28),
) -> dict:
    """Shade subclasses within their parent class colour.

    Each subclass is assigned its class colour blended toward white/black so
    that a class reads as one hue family across panels A-D while subclasses
    remain distinguishable.
    """
    sub = df[subclass_col].astype(str)
    cls = _strip_prefix(df[class_col]) if strip_prefix else df[class_col].astype(str)
    mapping = (
        pd.DataFrame({"sub": sub, "cls": cls})
        .groupby("sub")["cls"]
        .agg(lambda s: s.value_counts().index[0])
    )
    pal = {}
    lo, hi = lightness_range
    for parent, members in mapping.groupby(mapping):
        names = sorted(members.index)
        rgb = np.array(to_rgb(base.get(parent, "#999999")))
        n = len(names)
        offsets = np.linspace(lo, hi, n) if n > 1 else np.array([0.0])
        for name, off in zip(names, offsets):
            if off >= 0:
                c = rgb + (1.0 - rgb) * off
            else:
                c = rgb * (1.0 + off)
            pal[name] = tuple(np.clip(c, 0, 1))
    return pal

def supplement_class_grid(
    samples,
    *,
    cell_type_col: str = "class_name",
    palette: dict = CELL_TYPE_COLORS,
    strip_prefix: bool = True,
    region: str | None = None,
    region_combine: dict | None = None,
    ncols: int = 6,
    panel_size: float = 2.2,
    point_size: float = 0.6,
    flip_y: bool = False,
    group_by_genotype: bool = True,
    scalebar_um: float | None = 1000,
    legend: bool = True,
    xy_cols=None,
    spatial_key: str = "spatial",
):
    """All sections on one sheet, shared palette and one shared legend.

    Sections lacking `region` are skipped with a warning rather than drawn empty.
    """
    order = sorted(samples, key=lambda s: (s["genotype"] != "WT", s["sample_id"])) \
        if group_by_genotype else list(samples)

    frames = []
    for s in order:
        d = load_section(
            s, [cell_type_col], region=region, region_combine=region_combine,
            xy_cols=xy_cols, spatial_key=spatial_key,
        )
        if d.empty:
            warnings.warn(f"{s['sample_id']}: no cells in '{region}' - omitted.")
            continue

        d["_label"] = _strip_prefix(d[cell_type_col]) if strip_prefix \
            else d[cell_type_col].astype(str)
        frames.append((s, d))

    if not frames:
        raise ValueError(f"No section contributed cells to region '{region}'.")

    n = len(frames)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(panel_size * ncols, panel_size * nrows),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    for ax, (s, d) in zip(axes.flat, frames):
        ax.axis("on")
        _scatter_labeled(ax, d, "_label", palette,
                         point_size=point_size, flip_y=flip_y)
        ax.set_title(f"{s['sample_id']}\n{s['genotype']}  {s.get('sex','')}",
                     fontsize=6, color=GENO_PAL.get(s["genotype"], "k"))

    if scalebar_um:
        _scalebar(axes.flat[0], scalebar_um, lw=1.2)

    if legend:
        seen = set().union(*(set(d["_label"]) for _, d in frames))
        present = [k for k in palette if k in seen]
        handles = [
            Line2D([], [], marker="o", linestyle="", markersize=4,
                   markerfacecolor=palette[k], markeredgecolor="none", label=k)
            for k in present
        ]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
                   frameon=False, fontsize=6, handletextpad=0.4, labelspacing=0.35)

    fig.tight_layout()
    return fig, axes, frames

def panel_subclass_maps(
    wt_sample: dict,
    het_sample: dict,
    *,
    subclass_col: str = "subclass_name",
    class_col: str = "class_name",
    region: str = "ISO",
    region_combine: dict | None = None,
    palette: dict | None = None,
    highlight: str | list[str] | None = None,
    point_size: float = 0.8,
    highlight_size: float = 6.0,
    figsize: tuple[float, float] = (9.5, 4.6),
    legend: bool = True,
    legend_max: int = 30,
    flip_y: bool = False,
    xy_cols=None,
    spatial_key: str = "spatial",
    scalebar_um: float | None = 500,
):
    """ISO-cortex subclass panels; optionally highlight one subclass on grey.

    Pass highlight="001 CLA-EPd-CTX Car3 Glut" to make the depleted population
    the visual subject and everything else grey context.
    """
    frames = [
        load_section(s, [subclass_col, class_col], region=region,
                     region_combine=region_combine, xy_cols=xy_cols,
                     spatial_key=spatial_key)
        for s in (wt_sample, het_sample)
    ]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise ValueError(f"No cells in region '{region}' for either section.")

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    if highlight is not None:
        targets = [highlight] if isinstance(highlight, str) else list(highlight)
        missing = [t for t in targets if t not in set(df[subclass_col])]
        if missing:
            warnings.warn(f"highlight not present in {region}: {missing}")
        hl_pal = {t: GENO_PAL["WT"] if i == 0 else GENO_PAL["HET"]
                  for i, t in enumerate(targets)}
        if len(targets) == 1:
            hl_pal = {targets[0]: "#bd4055"}
        for ax, s in zip(axes, (wt_sample, het_sample)):
            sub = df[df["sample_id"] == s["sample_id"]]
            bg = sub[~sub[subclass_col].isin(targets)]
            ax.scatter(bg["x"], bg["y"], s=point_size, c=GREY, linewidths=0,
                       marker=".", rasterized=True)
            for t in targets:
                hit = sub[sub[subclass_col] == t]
                ax.scatter(hit["x"], hit["y"], s=highlight_size, c=hl_pal[t],
                           linewidths=0, marker=".", rasterized=True, label=t)
            n = int((sub[subclass_col].isin(targets)).sum())
            frac = n / max(len(sub), 1) * 100
            ax.set_title(
                f"{s['genotype']}  ({s['sample_id']})\n{n:,} cells, {frac:.2f}% of {region}",
                fontsize=8, color=GENO_PAL[s["genotype"]],
            )
            ax.set_aspect("equal")
            if flip_y:
                ax.invert_yaxis()
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        handles = [
            Line2D([], [], marker="o", linestyle="", markersize=5,
                   markerfacecolor=hl_pal[t], markeredgecolor="none", label=t)
            for t in targets
        ]
        if legend:
            fig.legend(handles=handles, loc="lower center", ncol=len(targets),
                       frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    else:
        pal = palette or make_subclass_palette(df, subclass_col, class_col)
        df["_label"] = df[subclass_col].astype(str)
        for ax, s in zip(axes, (wt_sample, het_sample)):
            sub = df[df["sample_id"] == s["sample_id"]]
            _scatter_labeled(ax, sub, "_label", pal,
                             point_size=point_size, flip_y=flip_y)
            ax.set_title(f"{s['genotype']}  ({s['sample_id']})", fontsize=9,
                         color=GENO_PAL[s["genotype"]])
        if legend:
            present = sorted(set(df["_label"]))
            if len(present) > legend_max:
                keep = (df["_label"].value_counts().head(legend_max).index)
                present = [p for p in present if p in set(keep)]
                warnings.warn(
                    f"Legend truncated to {legend_max} most abundant subclasses."
                )
            handles = [
                Line2D([], [], marker="o", linestyle="", markersize=4,
                       markerfacecolor=pal[k], markeredgecolor="none", label=k)
                for k in present
            ]
            fig.legend(handles=handles, loc="center left",
                       bbox_to_anchor=(0.99, 0.5), frameon=False, fontsize=6,
                       handletextpad=0.4, labelspacing=0.3)

    if scalebar_um:
        _scalebar(axes[0], scalebar_um)
    fig.tight_layout()
    return fig, axes, df


# --------------------------------------------------------------------------- #
# Panel E: scCODA result
# --------------------------------------------------------------------------- #
def compute_proportions(
    samples,
    cell_type: str,
    region: str = "ISO",
    *,
    cell_type_col: str = "subclass_name",
    region_combine: dict | None = None,
    auto_combine: bool = True,
) -> pd.DataFrame:
    """Per-section proportion of `cell_type` within `region`.

    Sections lacking the region are skipped with a warning (not counted as 0).
    """
    rows = []
    for s in samples:
        a = sc.read_h5ad(s["path"], backed="r")
        try:
            if cell_type_col not in a.obs.columns:
                raise KeyError(f"{s['sample_id']}: no obs['{cell_type_col}']")
            mask = _resolve_region_mask(a.obs, region, region_combine, auto_combine)
            if mask is None:
                warnings.warn(f"{s['sample_id']}: no '{region}' - skipped.")
                continue
            labels = a.obs[cell_type_col].astype(str).to_numpy()[mask]
        finally:
            if a.isbacked:
                a.file.close()
        total = labels.size
        if total == 0:
            warnings.warn(f"{s['sample_id']}: 0 cells in '{region}' - skipped.")
            continue
        n = int((labels == cell_type).sum())
        rows.append({
            "sample_id": s["sample_id"],
            "genotype": s["genotype"],
            "batch": s.get("batch"),
            "sex": s.get("sex"),
            "region": region,
            "cell_type": cell_type,
            "count": n,
            "total": total,
            "proportion": n / total,
        })
    if not rows:
        raise RuntimeError(f"No section contributed cells to region '{region}'.")
    return pd.DataFrame(rows)


def panel_sccoda_result(
    prop_df: pd.DataFrame,
    *,
    sccoda_res: pd.DataFrame | None = None,
    region: str = "ISO",
    cell_type: str = "001 CLA-EPd-CTX Car3 Glut",
    pal: dict = GENO_PAL,
    order: tuple[str, str] = ("WT", "HET"),
    as_percent: bool = True,
    figsize: tuple[float, float] = (2.6, 3.4),
    jitter: float = 0.09,
    marker_by_sex: bool = True,
    ax=None,
    seed: int = 0,
):
    """Per-section proportion dot plot with group mean +/- SEM.

    If `sccoda_res` (the saved scCODA_subclass.csv) is passed, the log2FC and
    credibility for this region x cell type are annotated above the groups.
    scCODA gives credible intervals, not p-values, so nothing is starred.
    """
    d = prop_df[
        (prop_df["region"] == region) & (prop_df["cell_type"] == cell_type)
    ].copy()
    if d.empty:
        raise ValueError(f"No rows for {cell_type} in {region}.")

    scale = 100.0 if as_percent else 1.0
    d["_y"] = d["proportion"] * scale

    rng = np.random.default_rng(seed)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    sex_marker = {"F": "o", "M": "^"}
    for i, geno in enumerate(order):
        g = d[d["genotype"] == geno]
        if g.empty:
            warnings.warn(f"No sections for genotype '{geno}'.")
            continue
        xs = i + rng.uniform(-jitter, jitter, len(g))
        if marker_by_sex and "sex" in g.columns and g["sex"].notna().any():
            for sx, sub in g.groupby(g["sex"].astype(str)):
                idx = g.index.get_indexer(sub.index)
                ax.scatter(xs[idx], sub["_y"], s=26,
                           facecolor=pal[geno], edgecolor="white", linewidth=0.5,
                           marker=sex_marker.get(sx, "o"), zorder=3)
        else:
            ax.scatter(xs, g["_y"], s=26, facecolor=pal[geno],
                       edgecolor="white", linewidth=0.5, zorder=3)
        m = g["_y"].mean()
        sem = g["_y"].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0.0
        ax.plot([i - 0.24, i + 0.24], [m, m], color=pal[geno], lw=2, zorder=4)
        ax.errorbar(i, m, yerr=sem, color=pal[geno], lw=1.2, capsize=3, zorder=4)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    for t, geno in zip(ax.get_xticklabels(), order):
        t.set_color(pal[geno])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel(f"% of {region} cells" if as_percent else f"fraction of {region}")
    ax.set_title(cell_type, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    if sccoda_res is not None:
        hit = _lookup_sccoda(sccoda_res, region, cell_type)
        if hit is not None:
            l2fc, credible = hit
            y0, y1 = ax.get_ylim()
            span = y1 - y0
            ybar = y1 + 0.04 * span
            ax.plot([0, 0, 1, 1],
                    [ybar, ybar + 0.02 * span, ybar + 0.02 * span, ybar],
                    lw=1, color="k", clip_on=False)
            txt = f"log2FC = {l2fc:.2f}"
            txt += "\ncredible (scCODA)" if credible else "\nnot credible"
            ax.text(0.5, ybar + 0.035 * span, txt, ha="center", va="bottom",
                    fontsize=7)
            ax.set_ylim(y0, y1 + 0.22 * span)
        else:
            warnings.warn(f"{cell_type} not found in sccoda_res for {region}.")

    if marker_by_sex and "sex" in d.columns and d["sex"].notna().any():
        handles = [
            Line2D([], [], marker=sex_marker.get(sx, "o"), linestyle="",
                   markerfacecolor="0.4", markeredgecolor="white", markersize=5,
                   label=sx)
            for sx in sorted(set(d["sex"].astype(str))) if sx in sex_marker
        ]
        if handles:
            ax.legend(handles=handles, frameon=False, fontsize=6,
                      loc="upper right", handletextpad=0.2)
    fig.tight_layout()
    return fig, ax, d


def _lookup_sccoda(res: pd.DataFrame, region: str, cell_type: str):
    """Return (log2fc, credible) from a saved scCODA results frame, or None."""
    df = res.copy()
    if "region" in df.columns:
        df = df[df["region"].astype(str) == region]
    ct_col = "cell_type" if "cell_type" in df.columns else df.columns[1]
    df = df[df[ct_col].astype(str) == cell_type]
    if df.empty:
        return None
    l2fc_col = next((c for c in df.columns if "log2" in c.lower()), None)
    if l2fc_col is None:
        return None
    row = df.iloc[0]
    credible = bool(row["credible"]) if "credible" in df.columns else False
    return float(row[l2fc_col]), credible


# --------------------------------------------------------------------------- #
# Convenience: build the whole figure
# --------------------------------------------------------------------------- #
def save(fig, stem, dpi=400, formats=("png", "pdf")):
    """Save a panel at publication settings; vector text, rasterized points."""
    for ext in formats:
        fig.savefig(f"{stem}.{ext}", dpi=dpi, bbox_inches="tight",
                    transparent=False)
    return [f"{stem}.{ext}" for ext in formats]
