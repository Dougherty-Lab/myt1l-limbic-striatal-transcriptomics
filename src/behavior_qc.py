"""
behavior_qc.py — is a behavior x expression hit list driven by per-mouse technical variation?

Two failure modes produce hits that look like "glial genes in neurons" and "mt- genes":

  1. Ambient / cross-cell-type RNA. Each mouse's nuclei carry a different amount of
     background RNA (dominated by abundant, high-expressing cells: oligodendrocytes,
     astrocytes). If that amount happens to correlate with a behavior across ~20 mice,
     every subclass shows the same foreign genes "tracking" the behavior.
  2. Prep quality. Mitochondrial reads in nuclei = cytoplasmic carry-over; they rise and
     fall with prep quality per mouse, and with it a broad swathe of genes.

Genotype DE is protected by balance (genotype is orthogonal to batch/prep); a continuous
behavior across 20 mice is not.

Functions
---------
specificity()        per gene x subclass: own CPM vs highest other subclass
foreign_enrichment() are hits enriched for genes the subclass does not "own"?
mouse_tech_scores()  per-mouse contamination / quality scores
tech_vs_behavior()   do those scores correlate with behavior WITHIN genotype?
tech_axis()          PC1 of the scores -> one covariate (center_by='batch' when batch is modelled)
tech_vs_design()     is a score associated with genotype? (run before adjusting genotype DE)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Marker panels for contamination scores. Neuronal pseudobulks should carry ~none of these.
MARKERS = {
    "oligo":  ["Plp1", "Mbp", "Mobp", "Mag", "Mog", "St18", "Ugt8a", "Cldn11", "Ermn", "Trf"],
    "astro":  ["Gja1", "Aqp4", "Slc1a2", "Slc1a3", "Gfap", "Aldh1l1", "Sparcl1", "Clu"],
    "micro":  ["Cx3cr1", "P2ry12", "Hexb", "Csf1r", "C1qa", "C1qb", "Tmem119"],
    "neuron": ["Snap25", "Syt1", "Rbfox3", "Stmn2", "Gap43", "Nrgn"],   # contamination INTO glia
}
NN_PATTERN = r"\bNN$"


def _cpm(counts, cols):
    C = counts[cols].astype(float)
    return C / C.sum(axis=0) * 1e6


def specificity(counts, meta, mice=None, min_mice=5):
    """genes x subclass mean CPM -> long table with own CPM, max other CPM, ratio.

    ratio < 1  : the gene is higher in some other subclass (a candidate foreign gene)
    ratio < 0.1: 10x higher elsewhere — in snRNA-seq almost always ambient for that subclass.
    """
    m = meta if mice is None else meta[meta["sample"].astype(str).str.upper()
                                       .isin({str(x).upper() for x in mice})]
    cols = [c for c in m.index if c in counts.columns]
    cpm = _cpm(counts, cols)
    ct = m.loc[cols, "cell_type"]
    keep = ct.value_counts()
    keep = keep[keep >= min_mice].index
    prof = cpm.T.groupby(ct.values).mean().T[keep]
    rows = []
    for c in prof.columns:
        others = prof.drop(columns=[c])
        rows.append(pd.DataFrame({"gene": prof.index, "cell_type": c,
                                  "cpm_self": prof[c].values,
                                  "cpm_max_other": others.max(axis=1).values,
                                  "top_other": others.idxmax(axis=1).values}))
    out = pd.concat(rows, ignore_index=True)
    out["ratio"] = out["cpm_self"] / out["cpm_max_other"].clip(lower=1e-6)
    return out


def foreign_enrichment(hits, spec, ratio_cut=0.1, min_cpm_self=1.0, verbose=True):
    """Fraction of hits that are foreign (ratio < cut) vs the same fraction among all
    expressed genes in the same subclasses (the background the test could have hit).
    Also reports the mt- fraction. Fisher exact per comparison."""
    s = spec[spec["cpm_self"] >= min_cpm_self].copy()
    s["foreign"] = s["ratio"] < ratio_cut
    s["mito"] = s["gene"].str.match(r"^mt-")
    h = hits.merge(s[["gene", "cell_type", "ratio", "top_other", "foreign", "mito"]],
                   on=["gene", "cell_type"], how="inner")
    bg = s[s["cell_type"].isin(h["cell_type"].unique())]
    out = []
    for lab in ("foreign", "mito"):
        a, b = int(h[lab].sum()), int((~h[lab]).sum())
        c, d = int(bg[lab].sum()) - a, int((~bg[lab]).sum()) - b
        orr, p = stats.fisher_exact([[a, b], [max(c, 0), max(d, 0)]])
        out.append(dict(kind=lab, hits=f"{a}/{a+b}", frac_hits=a / max(a + b, 1),
                        frac_background=(a + c) / max(len(bg), 1), odds_ratio=orr, p=p))
    res = pd.DataFrame(out)
    if verbose:
        print(f"foreign = >{1/ratio_cut:.0f}x higher in another subclass")
        print(res.round(4).to_string(index=False))
        top = (h[h["foreign"]].groupby("top_other").size().sort_values(ascending=False).head(8))
        if len(top):
            print("\nforeign hits come from (subclass where the gene is highest):")
            print(top.to_string())
    return res, h


def mouse_tech_scores(counts, meta, mice=None, markers=MARKERS, extra_cols=("n_cells",)):
    """One row per mouse. Contamination scores are log2(1 + summed marker CPM) in the
    pseudobulks where those markers do NOT belong (e.g. oligo markers in neurons),
    pooled across subclasses so a single noisy subclass cannot drive it."""
    m = meta if mice is None else meta[meta["sample"].astype(str).str.upper()
                                       .isin({str(x).upper() for x in mice})]
    cols = [c for c in m.index if c in counts.columns]
    m = m.loc[cols]
    is_nn = m["cell_type"].astype(str).str.contains(NN_PATTERN, regex=True)
    out = pd.DataFrame(index=sorted(m["sample"].astype(str).unique()))
    out.index.name = "sample"

    def pooled(sel, genes):
        cc = [c for c in m.index[sel]]
        g = [x for x in genes if x in counts.index]
        if not cc or not g:
            return pd.Series(np.nan, index=out.index)
        sub = counts[cc].astype(float)
        lib = sub.T.groupby(m.loc[cc, "sample"].astype(str).values).sum().T   # genes x mice
        return np.log2(1 + lib.loc[g].sum(axis=0) / lib.sum(axis=0) * 1e6).reindex(out.index)

    neur = ~is_nn
    out["oligo_in_neurons"] = pooled(neur, markers["oligo"])
    out["astro_in_neurons"] = pooled(neur, markers["astro"])
    out["micro_in_neurons"] = pooled(neur, markers["micro"])
    out["neuron_in_glia"] = pooled(is_nn, markers["neuron"])
    mt = [g for g in counts.index if str(g).startswith("mt-")]
    out["mito_all"] = pooled(pd.Series(True, index=m.index), mt) if mt else np.nan
    tot = counts[cols].astype(float).T.groupby(m["sample"].astype(str).values).sum().T.sum(axis=0)
    nc = m.groupby(m["sample"].astype(str))["n_cells"].sum()
    out["log_umi_per_nucleus"] = np.log10(tot / nc).reindex(out.index)
    for c in extra_cols:
        if c in m.columns and c != "n_cells":
            out[c] = m.groupby(m["sample"].astype(str))[c].first()
    out["log_n_nuclei"] = np.log10(nc).reindex(out.index)
    keep = m.drop_duplicates("sample").set_index(m.drop_duplicates("sample")["sample"].astype(str))
    for c in ("genotype", "sex", "batch"):
        if c in keep.columns:
            out[c] = keep[c].reindex(out.index)
    return out


def tech_vs_behavior(scores, beh, behaviors, id_col="Mouse_ID", score_cols=None,
                     adjust=("genotype", "sex")):
    """Partial correlation of each technical score with each behavior, controlling for
    `adjust` — pass the covariates of the model the hits came from, so 'within genotype'
    here means what it means there. With batch in the limma model that is
    adjust=('genotype', 'sex', 'batch'); leaving batch out lets a score that differs
    between batches correlate with any behavior that also does, which the batch term has
    already dealt with.

    P uses n - (adjustment df) - 2 degrees of freedom. At n = 20, |r| > ~0.47 is p < 0.05
    given genotype and sex, ~0.50 with a 3-level batch as well; with 7 scores x 5
    behaviors expect ~1-2 by chance."""
    adjust = [a for a in adjust if a in scores.columns]
    score_cols = score_cols or [c for c in scores.columns
                                if c not in ("genotype", "sex", "batch", "proc_group")
                                and c not in adjust and scores[c].notna().any()]
    b = beh.copy()
    b["_id"] = b[id_col].astype(str).str.upper()
    d = scores.copy(); d["_id"] = d.index.str.upper()
    d = d.merge(b[["_id"] + list(behaviors)], on="_id")
    adj = [a for a in adjust if d[a].nunique() > 1]
    G = (pd.get_dummies(d[adj].astype(str), drop_first=True).astype(float) if adj
         else pd.DataFrame(index=d.index))
    G.insert(0, "i", 1.0)

    def resid(v, ok):
        beta, *_ = np.linalg.lstsq(G.values[ok], v.values[ok], rcond=None)
        return v.values[ok] - G.values[ok] @ beta

    rows = []
    for s in score_cols:
        for bh in behaviors:
            ok = (d[s].notna() & d[bh].notna()).values       # same mice on both sides
            df = int(ok.sum()) - np.linalg.matrix_rank(G.values[ok]) - 1
            if df < 2:
                rows.append(dict(score=s, behavior=bh, n=int(ok.sum()), r=np.nan, p=np.nan))
                continue
            r = float(np.corrcoef(resid(d[s].astype(float), ok),
                                  resid(d[bh].astype(float), ok))[0, 1])
            t = r * np.sqrt(df / max(1 - r ** 2, 1e-12))
            rows.append(dict(score=s, behavior=bh, n=int(ok.sum()), r=r,
                             p=float(2 * stats.t.sf(abs(t), df))))
    out = pd.DataFrame(rows)
    return out.pivot(index="score", columns="behavior", values="r"), out


NON_SCORE_COLS = ("genotype", "sex", "batch", "proc_group", "tech_pc1")


def _center_within(X, groups):
    """Center each column within `groups` and scale by the pooled within-group SD.
    Returns (Z, between) where `between` is the share of each column's variance that sat
    between groups, i.e. what the centering removed."""
    g = pd.Series(np.asarray(groups).astype(str), index=X.index)
    if g.str.lower().isin(["nan", "none", ""]).any():
        raise ValueError("center_by has missing values; every mouse needs a level.")
    W = X - X.groupby(g).transform("mean")
    df = len(X) - g.nunique()
    if df < 2:
        raise ValueError("center_by leaves < 2 within-group df; nothing to take a PC of.")
    ss_w, ss_t = (W ** 2).sum(), ((X - X.mean()) ** 2).sum()
    sd = np.sqrt(ss_w / df)
    if (sd == 0).any():
        raise ValueError(f"no within-group variance in: {list(sd.index[sd == 0])}")
    return W / sd, 1 - ss_w / ss_t


def tech_axis(scores, score_cols=None, sign_by="oligo_in_neurons", verbose=True,
              center_by=None):
    """PC1 of the technical scores, z-scored; positive = more ambient/contamination.

    When the scores move together (one quality axis), one covariate captures it without
    spending a df per score — and choosing PC1 is defined before looking at which choice
    removes the most hits.

    center_by : column of `scores` (or a list of them, or an aligned Series), e.g. 'batch'.
        Use it whenever that factor is already a term in the model the PC is going into.
        Scores are centered within each level and scaled by the pooled within-level SD
        before the PCA, so PC1 is the main axis of variation *among mice of the same
        batch*. Without it, any score that differs between batches (UMI per nucleus is the
        obvious one) defines PC1, the PC is close to a recoding of batch, and the part of
        it the model can actually use (what is left after the batch term) is whatever the
        loadings happened to leave over, not a quality axis. A level with a single mouse
        gets tech_pc1 = 0.
    """
    by_cols = [center_by] if isinstance(center_by, str) else (
        list(center_by) if isinstance(center_by, (list, tuple)) else [])
    score_cols = score_cols or [c for c in scores.columns
                                if c not in NON_SCORE_COLS and c not in by_cols
                                and pd.api.types.is_numeric_dtype(scores[c])
                                and scores[c].notna().all()]
    X = scores[score_cols].astype(float)
    between = None
    if center_by is None:
        Z = (X - X.mean()) / X.std(ddof=1)
    else:
        groups = (scores[by_cols].astype(str).agg("|".join, axis=1) if by_cols
                  else pd.Series(center_by, index=scores.index))
        Z, between = _center_within(X, groups)
    u, s, vt = np.linalg.svd(Z.values, full_matrices=False)
    pc = u[:, 0] * s[0]
    load = pd.Series(vt[0], index=score_cols)
    if sign_by in load.index and load[sign_by] < 0:
        pc, load = -pc, -load
    ve = s[0] ** 2 / (s ** 2).sum()
    if verbose:
        where = f" within {'+'.join(by_cols) or 'group'}" if center_by is not None else ""
        print(f"tech_pc1 explains {ve:.0%} of variance{where} across {len(score_cols)} scores; "
              "loadings:")
        tab = load.round(2).rename("loading").to_frame()
        if between is not None:
            tab["between_group_var_removed"] = between.round(2)
        print(tab.sort_values("loading").to_string())
    return pd.Series((pc - pc.mean()) / pc.std(ddof=1), index=scores.index, name="tech_pc1"), load


def tech_vs_design(scores, cols=None, test="genotype", adjust=("batch", "sex"),
                   warn_p=0.05, verbose=True):
    """Is a technical score associated with the variable the DE model tests?

    OLS  score ~ adjust + test,  one row per score: the `test` effect in residual-SD
    units, its partial r, and P. Run this before putting tech_pc1 into a genotype model:

      * not associated -> the covariate cannot move the genotype estimate, it can only
        soak up residual variance. Adding it is a variance-vs-df trade, like batch.
      * associated     -> the model splits the genotype effect between the two terms.
        That is only correct if the score is purely technical. Here that is not a given:
        MYT1L represses non-neuronal programs, so 'glial markers in neurons' rising in
        HET mice could be the phenotype itself, and adjusting for it would remove it.
    """
    cols = cols or [c for c in scores.columns
                    if c not in ("genotype", "sex", "batch", "proc_group")
                    and pd.api.types.is_numeric_dtype(scores[c]) and scores[c].notna().all()]
    adjust = [a for a in adjust if a in scores.columns and scores[a].nunique() > 1]
    lv = sorted(scores[test].astype(str).unique())
    if len(lv) != 2:
        raise ValueError(f"'{test}' needs exactly 2 levels, found {lv}")
    A = pd.get_dummies(scores[adjust].astype(str), drop_first=True).astype(float)
    A.insert(0, "i", 1.0)
    t = (scores[test].astype(str) == lv[0]).astype(float).values     # 'HET' sorts before 'WT'
    X = np.column_stack([A.values, t])
    df = len(scores) - np.linalg.matrix_rank(X)
    xtx_inv = np.linalg.pinv(X.T @ X)
    rows = []
    for c in cols:
        y = scores[c].astype(float).values
        beta = xtx_inv @ X.T @ y
        res = y - X @ beta
        s2 = res @ res / df
        tt = beta[-1] / np.sqrt(s2 * xtx_inv[-1, -1])
        rows.append({"score": c, f"{lv[0]}_minus_{lv[1]}_SD": beta[-1] / np.sqrt(s2),
                     "partial_r": tt / np.sqrt(tt ** 2 + df), "t": tt,
                     "p": 2 * stats.t.sf(abs(tt), df), "resid_df": df})
    out = pd.DataFrame(rows).set_index("score")
    if verbose:
        print(f"score ~ {' + '.join(adjust + [test])}   ({len(scores)} mice)")
        print(out.round(3).to_string())
        hit = out.index[out["p"] < warn_p].tolist()
        if "tech_pc1" in hit:
            print(f"\nWARNING: tech_pc1 differs by {test} (p = {out.loc['tech_pc1', 'p']:.3g}). "
                  f"With it in the model the {test} effect is shared between the two terms; "
                  "treat the adjusted run as a sensitivity analysis, not the primary one.")
        elif hit:
            print(f"\nnote: {hit} differ by {test} at p < {warn_p} "
                  f"(expect ~{warn_p * len(out):.1f} of {len(out)} by chance); tech_pc1 does not.")
        else:
            print(f"\nno score differs by {test} at p < {warn_p}.")
    return out


def processing_vs_behavior(meta, beh, behaviors, mice=None, id_col="Mouse_ID",
                           cols=("proc_group", "storage_days", "Nuclei_Prep_Date", "pool", "batch")):
    """Do known processing variables differ with behavior, within genotype?
    Categorical: ANOVA of genotype/sex-residualized behavior across levels.
    Numeric: partial correlation. A hit here names the cause of the technical axis."""
    m = meta.drop_duplicates("sample").copy()
    if mice is not None:
        m = m[m["sample"].astype(str).str.upper().isin({str(x).upper() for x in mice})]
    m["_id"] = m["sample"].astype(str).str.upper()
    b = beh.copy(); b["_id"] = b[id_col].astype(str).str.upper()
    d = m.merge(b[["_id"] + list(behaviors)], on="_id")
    G = pd.get_dummies(d[["genotype", "sex"]].astype(str), drop_first=True).astype(float)
    G.insert(0, "i", 1.0)
    rows = []
    for c in [c for c in cols if c in d.columns and d[c].nunique() > 1]:
        for bh in behaviors:
            ok = d[bh].notna().values
            beta, *_ = np.linalg.lstsq(G.values[ok], d.loc[ok, bh].values.astype(float), rcond=None)
            r = d.loc[ok, bh].values - G.values[ok] @ beta
            v = d.loc[ok, c]
            if pd.api.types.is_numeric_dtype(v) and v.nunique() > 4:
                stat, p = stats.pearsonr(v.astype(float), r); kind = "r"
            else:
                groups = [r[(v == lv).values] for lv in v.unique() if (v == lv).sum() > 1]
                stat, p = stats.f_oneway(*groups) if len(groups) > 1 else (np.nan, np.nan); kind = "F"
            rows.append(dict(variable=c, behavior=bh, stat=kind, value=stat, p=p,
                             levels=v.nunique()))
    out = pd.DataFrame(rows)
    if len(out):
        print(out.pivot(index="variable", columns="behavior", values="p").round(3).to_string())
    else:
        print("no processing columns with >1 level among these mice: "
              f"looked for {list(cols)} in pseudobulk meta")
    return out


def load_assoc(path, cell_types=None, behaviors=None, model="within", chunksize=2_000_000):
    """Read expression_behavior_assoc.csv.gz filtered to what you need (the full file is large)."""
    keep = []
    for ch in pd.read_csv(path, chunksize=chunksize,
                          usecols=["region", "cell_type", "behavior", "model", "gene",
                                   "logFC_perSD", "t", "P.Value", "FDR", "FDR_global"]):
        m = ch["model"] == model
        if cell_types is not None:
            m &= ch["cell_type"].isin(cell_types)
        if behaviors is not None:
            m &= ch["behavior"].isin(behaviors)
        keep.append(ch[m])
    return pd.concat(keep, ignore_index=True)


def _resid_logcpm(counts, meta, cell_type, mice, covs=("genotype", "sex"), prior=1.0):
    m = meta[(meta["cell_type"] == cell_type)
             & meta["sample"].astype(str).str.upper().isin({str(x).upper() for x in mice})]
    C = counts[[c for c in m.index if c in counts.columns]].astype(float)
    m = m.loc[C.columns]
    lib = C.sum(axis=0)
    Y = np.log2((C + prior) / (lib + 2 * prior) * 1e6)
    Y = Y[((C / lib * 1e6) >= 1).mean(axis=1) >= 0.5]
    X = pd.get_dummies(m[[c for c in covs if m[c].nunique() > 1]].astype(str), drop_first=True).astype(float)
    X.insert(0, "i", 1.0)
    beta, *_ = np.linalg.lstsq(X.values, Y.T.values, rcond=None)
    R = pd.DataFrame(Y.T.values - X.values @ beta, index=m["sample"].astype(str).str.upper().values,
                     columns=Y.index)
    return R


def compare_adjustment(before, after, cell_type, behavior, counts, meta, scores, mice,
                       fdr=0.10, fdr_col="FDR", tech_col="tech_pc1"):
    """Did the technical covariate unmask real signal, or does the behavior term now pick up
    leftover technical variation? For one subclass x behavior:

      t_before_vs_after : correlation of gene t-statistics across all tested genes
      after-hit sign agreement with the unadjusted run, and how strong they were before
      |r(gene, tech_pc1)| for after-hits vs all genes (within genotype and sex)

    Reassuring : high t correlation, after-hits agree in sign and were already trending,
                 after-hits NOT more tech-associated than background.
    Worrying   : new genes, sign flips, or after-hits strongly tied to tech_pc1 — the
                 behavior term is absorbing the part of the technical axis tech_pc1 missed.
    """
    sel = lambda d: d[(d["cell_type"] == cell_type) & (d["behavior"] == behavior)
                      & (d["model"] == "within")].drop_duplicates("gene").set_index("gene")
    b, a = sel(before), sel(after)
    g = b.index.intersection(a.index)
    hb, ha = set(b.index[b[fdr_col] < fdr]), set(a.index[a[fdr_col] < fdr])
    ha_g = sorted(ha & set(g))
    out = dict(cell_type=cell_type, behavior=behavior, n_genes=len(g),
               t_before_vs_after=float(np.corrcoef(b.loc[g, "t"], a.loc[g, "t"])[0, 1]),
               hits_before=len(hb), hits_after=len(ha), hits_both=len(hb & ha))
    if ha_g:
        out["after_hits_same_sign"] = float((np.sign(a.loc[ha_g, "logFC_perSD"])
                                             == np.sign(b.loc[ha_g, "logFC_perSD"])).mean())
        out["after_hits_median_P_before"] = float(b.loc[ha_g, "P.Value"].median())
    R = _resid_logcpm(counts, meta, cell_type, mice)
    sc = scores.copy(); sc.index = sc.index.astype(str).str.upper()
    tech = sc.loc[R.index, tech_col].astype(float)
    tech = (tech - tech.mean()) / tech.std(ddof=1)
    Rz = (R - R.mean()) / R.std(ddof=1)
    r_tech = (Rz.mul(tech.values, axis=0).sum() / (len(tech) - 1)).abs()
    hits_in = [x for x in ha_g if x in r_tech.index]
    if hits_in:
        out["median_abs_r_tech_hits"] = float(r_tech[hits_in].median())
        out["median_abs_r_tech_all"] = float(r_tech.median())
        out["p_hits_more_tech"] = float(stats.mannwhitneyu(r_tech[hits_in], r_tech,
                                                           alternative="greater").pvalue)
    return pd.Series(out)
