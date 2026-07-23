# DEG × SFARI × MYT1L CUT&RUN promoter target overlap

## Inputs
- **DEGs**: `edgepy_HET_vs_WT_pseudobulk.csv` — pseudobulk edgeR HET-vs-WT results across 88 cell types, 16,584 genes tested.
- **CUT&RUN targets**: `cr_pfc_overlapped_peaks_annotated_1.bed` — HOMER `annotatePeaks.pl` output (mm10) for MYT1L CUT&RUN peaks in PFC. Filtered to the `promoter-TSS` annotation category only (HOMER's definition of direct promoter-proximal binding, roughly -1kb to +900bp of a TSS in this dataset) — 4,188 peaks / 4,107 unique genes. Intronic, intergenic, exonic, UTR, and TTS peaks were excluded since they don't represent direct promoter binding.
- **SFARI genes**: `SFARI-Gene_genes_05-01-2026release_06-17-2026export.csv` — 1,277 human autism risk genes with gene-score (1 = high confidence, 2 = strong candidate, 3 = suggestive evidence) and syndromic flag.
- **Mouse↔human ortholog map**: built from the Allen Institute `GeneOrthology` snapshot (https://github.com/AllenInstitute/GeneOrthology), itself derived from NCBI Gene orthologs. 16,762 1:1 mouse–human symbol pairs; 1,217 of the 1,277 SFARI genes have a mapped mouse ortholog.

## DEG significance threshold
FDR ≤ 0.1 and |logFC| ≥ 0.25 (your pipeline default) → **509 unique significant genes** across 66 cell types (643 gene × cell-type rows).

## Method notes
- CUT&RUN targets are matched to DEGs directly by mouse gene symbol (no ortholog step needed — both mouse).
- SFARI genes are matched to DEGs via the mouse→human ortholog map (rigorous 1:1 mapping rather than case-folding).
- A caught-and-fixed bug is worth flagging for your own QC habits: an early version of the ortholog dict built from two independently-`.dropna()`'d pandas columns desynced row alignment (different NaN counts in each column → positional zip mismatch), silently producing wrong pairs (e.g. mouse `Il1rapl2` → human `ACAP2` instead of `IL1RAPL2`). Fixed by filtering both columns with one shared boolean mask before zipping. The final numbers below reflect the corrected mapping.

## Headline result
Of the 509 significant DEGs, **5 are both SFARI autism genes and direct MYT1L CUT&RUN promoter targets**:

| gene | cell type (sig.) | logFC | FDR | SFARI score | SFARI category | CUT&RUN distance to TSS |
|---|---|---|---|---|---|---|
| Myt1l | DG Glut | −0.26 | 0.013 | 1 (high confidence) | Rare/Syndromic/Genetic Association/Functional | +94 bp |
| Cdh8 | L6 CT CTX Glut | −0.33 | 0.038 | 2 (strong candidate) | Rare Single Gene Mutation | +50 bp |
| Dpp6 | CA1-ProS Glut | +0.27 | 0.072 | 2 (strong candidate) | Rare/Genetic Association/Functional | −373 bp |
| Htr1b | CLA-EPd-CTX Car3 Glut | −0.35 | 0.062 | 2 (strong candidate) | Rare/Genetic Association | −475 bp |
| Rph3a | STR D1 Gaba | +0.35 | 0.017 | 3 (suggestive evidence) | Rare/Functional | −519 bp |

`Myt1l` showing up here is an expected positive control: it's down in HET (consistent with haploinsufficiency) and MYT1L binds its own promoter directly, consistent with autoregulation. The other four are candidate direct transcriptional targets that are independently established autism risk genes — `Htr1b` (serotonin signaling) and `Rph3a` (synaptic vesicle release) are particularly notable given your behavioral focus on impulsivity/reinforcement learning circuits.

## Pairwise overlaps (full gene universes, not just the triple intersection)
- Significant DEGs: 509
- MYT1L CUT&RUN promoter targets (all): 4,107
- SFARI genes mapped to mouse: 1,217
- DEG ∩ CUT&RUN target: 35
- DEG ∩ SFARI: 36
- CUT&RUN target ∩ SFARI: 326
- DEG ∩ CUT&RUN ∩ SFARI: 5

See `deg_sfari_crtarget_venn.png` for the 3-way Venn (drawn from the true gene sets, not manually-entered counts).

## Output files
- `deg_sfari_crtarget_overlap.py` — importable module; re-run with `run_overlap_analysis(...)`.
- `combined_overlap.csv` — one row per significant gene, collapsed across cell types, with all annotation columns (509 rows).
- `percelltype_overlap.csv` — one row per significant (gene, cell type) pair, same annotations (643 rows).
- `mouse_human_orthologs.csv` — the ortholog table used, for reproducibility/citation.
- `deg_sfari_crtarget_venn.png` — 3-way Venn figure.

## Caveats
- `promoter-TSS` is HOMER's automatic call based on distance to the nearest annotated TSS; it doesn't confirm a functional regulatory interaction, just proximity.
- 90.4% of tested mouse genes had a mapped human ortholog; the rest (mostly predicted `Gm-` genes, multi-copy gene families like `Zfp`/`Pcdhg`, and mouse-specific expansions like `Ly6a`/`Ifna15`) are excluded from the SFARI comparison rather than silently mismatched.
- This was run at FDR≤0.1/|logFC|≥0.25 per your pipeline default; rerunning at FDR≤0.05 will shrink the 509 and likely the triple-overlap count too — happy to regenerate at any threshold.
