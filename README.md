# Transcriptomic features of limbic/striatal circuits associate with learning in hyperactive *Myt1l* haploinsufficient mice

Analysis code for the snRNA-seq, Xenium spatial transcriptomics, and behavior–transcriptome analyses of *Myt1l* heterozygous mice.

## Authors
Emma F. Jones, Chantelle L. Murrell, Katherine B. McCullough, Monsurat Nasiru, Andrew Nwacha, Kelli McFarland White, Mati Nemera, Anjee Feng, Kim Boua, Rinaldo D’Souza, Jungeun Ji, Travis Law, Rebecca Mellor, Weiqing Ji, Sneha Chaturvedi, Catrina Fronick, Jennifer Ponce, Rebecca Chase, Matt Gaidica, Hysell V. Oviedo, Robert Fulton, Robi D. Mitra, Harrison W. Gabel, Alexxai V. Kravitz, Susan E. Maloney, Joseph D. Dougherty

<img width="2400" height="1800" alt="updated wusmac myt1l paper abstract" src="https://github.com/user-attachments/assets/dd7f02cc-d509-48e1-8511-7eb59c539397" />

## Abstract

*MYT1L* haploinsufficiency causes MYT1L Syndrome, characterized by broad neurodevelopmental delays and significant challenges for patients/families due to emotional dysregulation, inattention, hyperactivity, and impulsivity. Here, using a comprehensive activity and learning pipeline on MYT1L Syndrome model mice and littermate controls, we demonstrate that individual mice exhibit stable, trait-like behavioral patterns across multiple tasks, revealing an interconnected axis of activity, learning, and behavioral regulation. Further, Myt1l haploinsufficiency profoundly impacts this trait, driving substantial home-cage hyperactivity and deficits in accuracy on learning tasks – tasks thought to be associated with limbic function. To understand the links between behavior and brain development, we collected >2 million single-cell and spatial transcriptomic profiles across >30 mice comparing limbic and non-limbic regions, and related molecular features to individualistic behavior in a substantial subset of these mice. We found that the hippocampus, not cortex, carries the largest transcriptional burden in this model. Further, integrated analysis of transcriptomics and behavioral outcomes revealed strong disruptions of gene expression across specific limbic and striatal cells in both wild-type and *Myt1l* haploinsufficient mice, and enabled association of specific genes and cell types with learning and feeding behaviors across typical and atypical development of the brain. 

## Overview

The repository covers four analyses:

1. **snRNA-seq differential expression**: pseudobulk HET vs WT per cell subclass, with pathway enrichment.
2. **Spatial differential expression**: pseudobulk HET vs WT per brain region and subclass on Xenium sections, cross-validated against snRNA-seq.
3. **Spatial cell type composition**: scCODA compositional analysis per brain region.
4. **Behavior–transcriptome association**: gene expression and subclass proportions against behavioral metrics, discovered in snRNA-seq and replicated in Xenium.

## Dataset

| Feature | snRNA-seq | Spatial |
|---|---|---|
| Technology | 10x Genomics FLEX | 10x Genomics Xenium |
| Cohorts | Pilots 1–3 + WU-SMAC production run | Pilot + production (~480-gene panels, ~198 genes shared), plus a 5,000-gene panel run |
| Samples | 32 mice (balanced HET / WT, male / female) | 24 sections in the pilot and production cohorts |
| Cells (post-QC) | 506,745 nuclei | 1,694,044 cells |
| Genes | 16,571 | ~480 per panel |
| Regions | Hippocampus, cortex, amygdala, hypothalamus, thalamus, striatum | ISO, HPF, CTXsp, OLF, CP, PAL, sAMY, TH, HY |
| Annotation | Allen Brain Cell Atlas (WMB-10X) via MapMyCells, subclass level | Same taxonomy |

## Repository layout

```
bin/   upstream pipeline config and cluster job script
doc/   small reference inputs (sample information sheet, mouse TF list)
src/   analysis notebooks and the modules they import
src/spatial_preprocessing/   Xenium preprocessing run before the notebooks (QC, cell typing, region assignment)
res/   pseudobulk count matrices, result tables, and figure panels (res/figures/)
```

Result tables (`*.csv`) under 20 MB are tracked. Git cannot ignore by file size, so larger ones are listed in `.gitignore` by `bin/ignore_large_csv.sh`; run it before `git add` whenever new tables are written. Running the notebooks regenerates every table.

The full snRNA-seq DE table, `res/edgepy_HET_vs_WT_pseudobulk.csv`, and its `batch + sex` sensitivity version exceed GitHub's 100 MB file limit and are not in the repository. They are distributed with the processed data (see [Data availability](#data-availability)). Notebook 01 writes both; notebooks 04 and 06 and the figure modules read the first.

## Analyses

Notebooks in `src/` are numbered in run order. Each imports the modules listed next to it; the modules hold the methods and the notebooks hold the run and its checks.

### 1. snRNA-seq pseudobulk differential expression

`01-all-flex-pseudo-de.ipynb`

Loads the merged, SoupX-corrected object from the upstream pipeline, aggregates raw counts to mouse × subclass pseudobulk, and tests HET vs WT per subclass with an edgeR quasi-likelihood model (`~ batch + sex + tech_pc1 + genotype`, per-cell-type BH FDR). The notebook also checks genotype confounding, calibrates the model with a within-batch permutation null, verifies positive controls (Y-linked genes, *Myt1l*), runs pathway enrichment, and builds the per-subclass summary table.

| Module | Role |
|---|---|
| `pseudobulk_de.py` | Covariate derivation, pseudobulk aggregation, gene filtering, edgeR QL fits (via edgePython), permutation null, diagnostic plots |
| `behavior_qc.py` | Per-mouse ambient-RNA and prep-quality scores, collapsed to the `tech_pc1` covariate |
| `pathway_analysis.py` | Preranked GSEA (primary) and g:Profiler ORA with a per-cell-type background (cross-check) |
| `subclass_summary_table.py` | One row per neuronal subclass: region, DEG counts, top DEGs, top pathways |

### 2. snRNA-seq figure panels

`02-publication-figure-panels.ipynb`

Builds the dataset overview panels (cell class, marker gene, genotype and *Myt1l* UMAPs; class proportions per sample; *Myt1l* by class and genotype) and the differential expression panels. Output goes to `res/figures/snRNA_panels/`.

| Module | Role |
|---|---|
| `figure2_panels.py` | Differential expression panels, shared palettes and publication style |
| `figure3_panels.py` | snRNA-seq vs Xenium panels: DEG burden, concordance, rank agreement, TF scatter |

### 3. Spatial maps and composition

`03-spatial-plots.ipynb`, `05-Myt1l-xenium-sccoda-plots.ipynb`

Notebook 03 defines the Xenium sample sheet and draws whole-section and region-zoom cell type maps, subclass highlight panels, per-section proportions, and *Myt1l* expression panels (`res/figures/spatial_panels/`). Composition is tested with scCODA, run on the cluster with one job per region; notebook 05 plots the results as per-subclass and heatmap summaries.

| File | Role |
|---|---|
| `spatial_figure_panels.py` | Section loading, region masks, and spatial map panels |
| `run_sccoda_genotype_pilotProd.py` | scCODA genotype comparison (pertpy), driven by a metadata CSV, with sex and slide as covariates |
| `bin/generate_submit_sccoda_jobs.sh` | Writes and submits one LSF job per region, with per-region section exclusions for tissue damage |

### 4. Spatial pseudobulk differential expression

`04-spatial-pseudobulk-de.ipynb`

Tests HET vs WT per region × subclass on Xenium sections, summing sections to the mouse. Pilot and production cohorts are run separately because their panels share only ~198 genes; the shared genes give a between-cohort replication check. The notebook covers identifier harmonisation, confounding and damage exclusions, calibration by permutation, concordance with snRNA-seq, the 5,000-gene panel, MSN-like and *Ppp1r1b*+ (DARPP-32) cells in cortex, and the QC supplementary figures.

| Module | Role |
|---|---|
| `spatial_pseudobulk_de.py` | Panel handling (control codewords removed), region masks, per-mouse aggregation, DE, concordance with snRNA-seq |
| `run_spatial_de.py` | Single entry point and `CONFIG` for one cohort; region tiers and damage exclusions |
| `spatial_de_figure.py` | Region × subclass DE panels, calibration report, concordance plots |
| `spatial_signature.py` | Scores Xenium cells on a snRNA-seq-derived HET signature and tests it per mouse |
| `msn_darpp32_cortex.py` | MSN-labelled and *Ppp1r1b*+ neurons in isocortex, with border-distance and depth controls |
| `de_volcano_panels.py` | Single-subclass volcano panels, snRNA-seq next to Xenium |
| `qc_supp_figures.py` | Per-sample QC supplementary figures for snRNA-seq and Xenium |

### 5. Behavior–transcriptome association

`06-behavior-simple.ipynb`

Asks whether gene expression or subclass proportion tracks a behavior across mice. Each behavior is z-scored and fit with limma (`expression ~ behavior + covariates` with voom; `logit(proportion) ~ behavior + covariates`), with batch and sex as covariates for snRNA-seq and slide and sex for Xenium. Hits are discovered in snRNA-seq and replicated in Xenium (same direction, FDR < 0.1). Post-hoc models test whether hits hold with genotype in the model and within each genotype, and a permutation null tests whether the number of replicated hits exceeds chance. Output goes to `res/behavior_simple_cov/`.

Behaviors: progressive ratio demand α, bandit 100-0 and 80-20 peak accuracy, BEAM mean activity, and FR1 % grazing pellets.

| File | Role |
|---|---|
| `export_for_limma.py` | Writes mouse × subclass pseudobulk counts and metadata for R |
| `behavior_simple_limma.R` | Expression and proportion models, one fit per subclass × behavior |
| `behavior_posthoc_limma.R` | Within-genotype follow-up (`mode=within`) and permutation null (`mode=perm`) |

## Inputs

**Upstream processing.** snRNA-seq data were preprocessed with the [`sspsygene-single-cell`](https://github.com/Dougherty-Lab/sspsygene-single-cell) Snakemake pipeline using the configuration in `bin/myt1l_snRNA_2026.yaml`. Only its early preprocessing and QC steps are used here; the pipeline's downstream outputs are not. The notebooks start from its merged, annotated object, `MYT1L_combined_soupX_final.h5ad`, and all differential expression, pathway, and behavior analyses are done in this repository.

**Spatial preprocessing.** The Xenium section `.h5ad` files read by notebooks 03–06 are built from the Xenium Onboard Analysis output by the code in `src/spatial_preprocessing/` (written by Travis Law and Mati Nemera). The steps run in this order, once per run directory:

| Step | File | What it does |
|---|---|---|
| 1. QC and export | `spatialPreProcessing_preAnnot.py` | Builds an AnnData per section from `cells.csv.gz` and the cell-feature matrix, keeps cells whose centroid lies inside the section's tissue ROI, then keeps cells with ≥ 100 transcripts and cell area ≥ 20 µm². Writes `<section>.tmp.MapMyCells.h5ad` as the MapMyCells input. |
| 2. Cell typing | MapMyCells (run outside this repository) | Maps each section to the Allen Brain Cell Atlas whole-mouse-brain taxonomy (CCN20230722). The CSV and JSON reports go in `typecalling/mapmycells/`. |
| 3. Annotation and embedding | `spatialPreProcessing_postAnnot.py` | Repeats the loading and filtering of step 1, joins the MapMyCells class, subclass, supertype and cluster labels with their correlation and bootstrap-probability scores, stores raw counts in `.raw`, then normalizes to 10,000 counts per cell, log-transforms, and computes PCA, neighbors, UMAP and Leiden clusters. Writes `<section>.h5ad` and a gzipped MTX export (`mtx/`). |
| 4. Region assignment | `region_integration_anndata_reduced.ipynb` | Reads the brain-region polygons in `regions/merged.regions.geojson`, merges regions drawn in several pieces (`name.1`, `name.2`, … → `name`), and adds one boolean column per region to `.obs` marking the cells whose centroid falls inside it. Overwrites `<section>.h5ad`. |

The two scripts are the same file with a different half of `processSample` active, and each takes the run directory as its only argument:

```
python src/spatial_preprocessing/spatialPreProcessing_preAnnot.py  /path/to/run_dir
python src/spatial_preprocessing/spatialPreProcessing_postAnnot.py /path/to/run_dir
```

The notebook's run directory is set in `BASE_DIR` at the top of its main cell. Every subdirectory of the run directory is treated as one section and is expected to look like this:

```
<run_dir>/<section>/
  data/cells.csv.gz
  data/cell_feature_matrix/{matrix.mtx.gz, features.tsv.gz, barcodes.tsv.gz}
  data/roi.geojson  or  data/roi.csv         tissue outline (step 1)
  typecalling/mapmycells/<section>_mmc.{csv,json}   MapMyCells reports (step 3)
  regions/merged.regions.geojson             brain-region polygons (step 4)
```

GeoJSON coordinates are in pixels and are multiplied by 0.2125 (the Xenium pixel size in µm) to match the cell centroids; an ROI supplied as CSV is taken to be in µm already. Negative-control probes and unassigned codewords are flagged in `.var` but kept in the matrix; they are removed later by `spatial_pseudobulk_de.py`.

**Files not in this repository.** These are read by the notebooks and must be supplied or regenerated:

| File | Used by |
|---|---|
| `MYT1L_combined_soupX_final.h5ad`, `MYT1L_combined_soupX_merged_raw.h5ad` | notebooks 01, 02, 03, 04 |
| Xenium section `.h5ad` files (pilot, production, 5,000-gene panel), written by the spatial preprocessing above | notebooks 03, 04, 05, 06 |
| `res/edgepy_HET_vs_WT_pseudobulk.csv` (written by notebook 01) | notebooks 04, 06 |

The sample sheets and behavior metrics are included: `bin/myt1l_snRNA_2026_merged.csv` (snRNA-seq sample sheet), `doc/Myt1l_pilotProd_sample_meta.csv` (Xenium slide per section), and `doc/MYT1L_metrics_12-10-2026.csv` (behavior metrics, one row per mouse).

Input paths are set at the top of each notebook and point to the lab's compute cluster; edit them to match your system.

## Software

Python: `scanpy`, `anndata`, `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`, `edgepython`, `gseapy`, `gprofiler-official`, `adjustText`, `shapely` (spatial preprocessing), and `pertpy` (scCODA, run in a separate environment).

R: `limma`, `edgeR`, `data.table`.

Most of the analysis was run in the [`kenjikamimoto126/celloracle_ubuntu:0.18.0`](https://hub.docker.com/r/kenjikamimoto126/celloracle_ubuntu) Docker image (Python 3.10); the exact package versions in that environment are listed in `requirements.txt`. The scCODA analysis was run in the `matinem/pertpy_sccoda` Docker image, as set in `bin/generate_submit_sccoda_jobs.sh`.

## Data availability

This study is part of the SSPsyGene consortium. Raw and processed data are submitted through the SSPsyGene Data Resource and Administrative Coordination Center (DRACC) and deposited in the Neuroscience Multi-omic Archive (NeMO). The full differential expression tables are included in that submission and will be available through the DRACC data portal hosted at UCSC. Accession numbers and links will be added here on publication.

## Citation

> Manuscript in preparation.

## License

MIT. See `LICENSE`.

## Contact

Emma F Jones, Ph.D. · Dougherty Lab · Washington University in St. Louis
