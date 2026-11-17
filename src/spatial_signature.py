"""
spatial_signature.py — map a subclass's HET-vs-WT signature onto Xenium sections.

    sig    = signature_from_de(sn_de, "016 CA1-ProS Glut", panel_symbols)
    scores = score_sections(samples, "016 CA1-ProS Glut", sig, id_map=id_map)
    stats  = test_mouse_scores(scores)
    fig    = panel_signature_maps(scores, wt_id, het_id)

Design
------
* The signature comes from snRNA-seq DE by default. Scoring Xenium cells on
  Xenium-derived DEGs and then testing HET vs WT on that score is circular;
  with snRNA-seq genes the Xenium test is an independent replication.
* Expression is log1p(counts / cell total x 100) — no per-section scaling,
  which would erase the genotype difference being shown.
* score = mean(up genes) - mean(down genes): higher = more HET-like.
* Inference is per mouse (mean score of that subclass's cells), never per cell.
* Smoothing (k nearest same-subclass neighbours) is for the map only.

Sections follow the `samples` convention: dicts with sample_id (= mouse),
genotype, batch, sex, path, optional flip.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree

import spatial_figure_panels as sfp

GREY = sfp.GREY


# ─────────────────────────────────────────────────────────────────────────────
# Signature
# ─────────────────────────────────────────────────────────────────────────────
def signature_from_de(de: pd.DataFrame, cell_type: str, panel_symbols,
                      fdr: float = 0.10, lfc: float = 0.0,
                      min_genes: int = 3) -> Dict[str, list]:
    """Up/down DEGs for one subclass, restricted to genes on the Xenium panel."""
    panel = set(panel_symbols)
    d = de[(de["cell_type"] == cell_type) & (de["FDR"] < fdr)
           & (de["logFC"].abs() >= lfc) & de["gene_symbol"].isin(panel)]
    up = sorted(d.loc[d["logFC"] > 0, "gene_symbol"])
    down = sorted(d.loc[d["logFC"] < 0, "gene_symbol"])
    print(f"{cell_type}: {len(up)} up, {len(down)} down on panel")
    if len(up) + len(down) < min_genes:
        raise ValueError(f"Only {len(up) + len(down)} signature genes on the panel; "
                         "a score from so few genes is mostly noise.")
    return {"up": up, "down": down}


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────
def _read_section(sample, cell_type_col, region, region_combine, spatial_key):
    a = sc.read_h5ad(sample["path"], backed="r")
    obs = a.obs
    if spatial_key in a.obsm:
        xy = np.asarray(a.obsm[spatial_key], dtype=float)
    else:
        xy = obs[["x_centroid", "y_centroid"]].to_numpy(dtype=float)
    keep = np.ones(len(obs), bool)
    if region is not None:
        m = sfp._resolve_region_mask(obs, region, region_combine)
        if m is None:
            a.file.close()
            return None, None
        keep = m
    df = pd.DataFrame({"x": xy[keep, 0], "y": xy[keep, 1],
                       "cell_type": obs.loc[keep, cell_type_col].astype(str).values})
    flip = str(sample.get("flip", "") or "").lower()
    if "x" in flip:
        df["x"] = -df["x"]
    if "y" in flip:
        df["y"] = -df["y"]
    return a, (df, np.flatnonzero(keep))


def score_sections(samples: Sequence[dict], cell_type: str, signature: dict,
                   *, cell_type_col: str = "subclass_name",
                   id_map: Optional[Dict[str, str]] = None, layer: Optional[str] = None,
                   region: Optional[str] = None, region_combine: Optional[dict] = None,
                   target_region: Optional[str] = None,
                   k_smooth: int = 15, spatial_key: str = "spatial") -> pd.DataFrame:
    """Per-cell signature score for `cell_type` cells, every section.

    Returns one row per cell (all cell types, so maps have a grey background):
    sample_id, genotype, batch, sex, x, y, cell_type, is_target, score, score_smooth.
    `id_map` maps var_names (e.g. ENSMUSG accessions) to symbols when needed.

    region         crop everything (background included) to this region.
    target_region  keep the whole section as background, but only score target
                   cells inside this region (e.g. "HPF"). Matches the
                   region-restricted DE and drops off-region misassignments,
                   while the map keeps anatomical context for zooming.
    """
    up, down = set(signature["up"]), set(signature["down"])
    out = []
    for s in samples:
        a, res = _read_section(s, cell_type_col, region, region_combine, spatial_key)
        if a is None:
            print(f"  {s['sample_id']}: no '{region}' — skipped")
            continue
        df, rows = res
        try:
            sym = np.array([(id_map or {}).get(v, v) for v in a.var_names])
            target = (df["cell_type"] == cell_type).to_numpy().copy()
            if target_region is not None:
                tm = sfp._resolve_region_mask(a.obs, target_region, region_combine)
                if tm is None:
                    print(f"  {s['sample_id']}: no '{target_region}' — no targets")
                    tm = np.zeros(a.n_obs, bool)
                target &= tm[rows]
            df["is_target"] = target
            df["score"] = np.nan
            if target.any():
                X = (a.layers[layer] if layer else a.X)[rows[target], :]
                X = X.to_memory() if hasattr(X, "to_memory") else X
                X = sparse.csr_matrix(X, dtype=np.float32)
                tot = np.asarray(X.sum(1)).ravel()
                ok = tot > 0
                L = X.multiply(1.0 / np.where(ok, tot, 1)[:, None]).multiply(100).tocsr()
                L.data = np.log1p(L.data)

                def _mean(genes):
                    idx = np.flatnonzero(np.isin(sym, list(genes)))
                    return (np.asarray(L[:, idx].mean(1)).ravel() if len(idx)
                            else np.zeros(L.shape[0])), len(idx)

                mu, n_up = _mean(up)
                md, n_dn = _mean(down)
                if n_up + n_dn == 0:
                    raise ValueError(
                        f"{s['sample_id']}: none of the signature genes match "
                        f"var_names (first few: {list(a.var_names[:4])}). Pass "
                        "id_map={var_name: symbol}, e.g. from "
                        "spde.build_gene_id_map(samples).")
                sc_ = mu - md
                sc_[~ok] = np.nan
                df.loc[target, "score"] = sc_
                if n_up + n_dn < len(up) + len(down):
                    print(f"  {s['sample_id']}: {n_up + n_dn}/{len(up) + len(down)} "
                          "signature genes matched var_names (pass id_map?)")
        finally:
            a.file.close()

        # map-only smoothing among same-subclass neighbours
        df["score_smooth"] = np.nan
        t = df.index[df["is_target"] & df["score"].notna()]
        if len(t) > 1:
            k = min(k_smooth, len(t))
            tree = cKDTree(df.loc[t, ["x", "y"]].to_numpy())
            _, nn = tree.query(df.loc[t, ["x", "y"]].to_numpy(), k=k)
            v = df.loc[t, "score"].to_numpy()
            df.loc[t, "score_smooth"] = v[np.atleast_2d(nn)].mean(1)
        for c in ("sample_id", "genotype", "batch", "sex"):
            df[c] = s.get(c)
        out.append(df)
    return pd.concat(out, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Mouse-level test
# ─────────────────────────────────────────────────────────────────────────────
def test_mouse_scores(scores: pd.DataFrame, min_cells: int = 20,
                      covariates: Sequence[str] = ("batch", "sex")) -> dict:
    """Mean score per mouse, then OLS: score ~ genotype (+ covariates that vary).

    Sections sharing a sample_id are pooled into one mouse before testing.
    """
    t = scores[scores["is_target"] & scores["score"].notna()]
    m = (t.groupby(["sample_id", "genotype", *covariates], dropna=False)
           .agg(score=("score", "mean"), n_cells=("score", "size")).reset_index())
    dropped = m[m["n_cells"] < min_cells]
    m = m[m["n_cells"] >= min_cells]
    if len(dropped):
        print(f"dropped {len(dropped)} mice with < {min_cells} cells")
    cov = [c for c in covariates if m[c].nunique() > 1]
    import statsmodels.formula.api as smf
    f = "score ~ C(genotype, Treatment('WT'))" + "".join(f" + C({c})" for c in cov)
    fit = smf.ols(f, data=m).fit()
    term = [k for k in fit.params.index if "genotype" in k][0]
    res = {"n_WT": int((m.genotype == "WT").sum()), "n_HET": int((m.genotype == "HET").sum()),
           "diff_HET_minus_WT": fit.params[term], "se": fit.bse[term],
           "p": fit.pvalues[term], "formula": f}
    print(f"HET - WT = {res['diff_HET_minus_WT']:+.3f} (SE {res['se']:.3f}), "
          f"p = {res['p']:.2g} | {res['n_WT']} WT, {res['n_HET']} HET mice | {f}")
    return {"stats": res, "per_mouse": m}


# ─────────────────────────────────────────────────────────────────────────────
# Paired map
# ─────────────────────────────────────────────────────────────────────────────
def panel_signature_maps(scores: pd.DataFrame, wt_id: str, het_id: str,
                         per_mouse: Optional[pd.DataFrame] = None,
                         title: str = "", cmap: str = "RdBu_r", point_size: float = 0.6,
                         target_size: float = 2.0, clip: float = 98,
                         scalebar_um: float = 500, figsize=(6.4, 3.2),
                         zoom: bool = False, zoom_pad_um: float = 300):
    """One WT and one HET section; target-subclass cells coloured by smoothed score.

    Colours are centred on the WT mean across all WT target cells and share one
    scale across both sections. If per_mouse is given, a small strip of
    per-mouse means is drawn on the right so the map is read against the
    actual comparison, not the two sections chosen.

    zoom=True crops each section to its target cells plus zoom_pad_um, using
    the same window size in both so the two maps share a scale. Increase
    point_size / target_size when zoomed (e.g. 3 and 8).
    """
    t = scores[scores["is_target"] & scores["score_smooth"].notna()]
    center = t.loc[t["genotype"] == "WT", "score_smooth"].mean()
    half = np.nanpercentile(np.abs(t["score_smooth"] - center), clip)
    vmin, vmax = center - half, center + half

    ncol = 3 if per_mouse is not None else 2
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, ncol, width_ratios=[1, 1, 0.35][:ncol], wspace=0.05)
    win = None
    if zoom:
        boxes = []
        for sid in (wt_id, het_id):
            f = scores[(scores["sample_id"] == sid) & scores["is_target"]]
            boxes.append((f["x"].min(), f["x"].max(), f["y"].min(), f["y"].max()))
        w = max(b[1] - b[0] for b in boxes) + 2 * zoom_pad_um
        h = max(b[3] - b[2] for b in boxes) + 2 * zoom_pad_um
        win = {sid: ((b[0] + b[1]) / 2, (b[2] + b[3]) / 2)
               for sid, b in zip((wt_id, het_id), boxes)}
    sc_ = None
    for i, (sid, lab) in enumerate([(wt_id, "WT"), (het_id, "HET")]):
        ax = fig.add_subplot(gs[0, i])
        d = scores[scores["sample_id"] == sid]
        if win is not None:
            cx, cy = win[sid]
            d = d[(d["x"].between(cx - w / 2, cx + w / 2))
                  & (d["y"].between(cy - h / 2, cy + h / 2))]
        bg = d[~d["is_target"]]
        ax.scatter(bg["x"], bg["y"], s=point_size, c=GREY, lw=0, marker=".",
                   rasterized=True)
        fg = d[d["is_target"] & d["score_smooth"].notna()]
        sc_ = ax.scatter(fg["x"], fg["y"], s=target_size, c=fg["score_smooth"],
                         cmap=cmap, vmin=vmin, vmax=vmax, lw=0, marker=".",
                         rasterized=True)
        ax.set_aspect("equal")
        if win is not None:
            ax.set_xlim(cx - w / 2, cx + w / 2)
            ax.set_ylim(cy - h / 2, cy + h / 2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{lab}  ({sid})", fontsize=7, color=sfp.GENO_PAL[lab])
        if i == 0 and scalebar_um:
            sfp._scalebar(ax, scalebar_um)
    cb = fig.colorbar(sc_, ax=fig.axes[:2], shrink=0.5, pad=0.02, aspect=20)
    cb.set_label("signature score\n(higher = more HET-like)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)

    if per_mouse is not None:
        ax = fig.add_subplot(gs[0, 2])
        rng = np.random.default_rng(0)
        for j, g in enumerate(["WT", "HET"]):
            v = per_mouse.loc[per_mouse["genotype"] == g, "score"]
            ax.scatter(j + rng.uniform(-0.12, 0.12, len(v)), v, s=14,
                       color=sfp.GENO_PAL[g], lw=0, zorder=3)
            ax.hlines(v.mean(), j - 0.25, j + 0.25, color="black", lw=1, zorder=4)
        hl = per_mouse[per_mouse["sample_id"].isin([wt_id, het_id])]
        ax.scatter([0 if g == "WT" else 1 for g in hl["genotype"]], hl["score"],
                   s=30, facecolor="none", edgecolor="black", lw=0.7, zorder=5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["WT", "HET"], fontsize=6.5)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel("mean score per mouse", fontsize=6.5)
        ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
        ax.tick_params(axis="y", labelsize=6)
        for s in ("top", "left"):
            ax.spines[s].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=7.5)
    return fig
