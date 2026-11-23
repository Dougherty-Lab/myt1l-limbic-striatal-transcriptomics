# -*- coding: utf-8 -*-
"""
Created on Sat Oct 10 2026

@author: Mati Nemera and ChatGPT

"""

# =====================================================================
# run_sccoda_genotype_production.py
#
# Run scCODA genotype comparisons for spatial transcriptomics.
#
# The analysis is driven by an external metadata CSV rather than
# hard-coded sample definitions.
#
# Required metadata columns:
#
#     sample_name
#     h5ad_path
#     genotype
#     slide_id
#     sex
#     cohort
#
# Optional metadata column:
#
#     bregma
#
# Sex reference:
#
#     F is explicitly used as the reference.
#
# Slide reference:
#
#     Determined automatically from the slides present in the
#     comparison. The reference is selected deterministically from
#     the observed slide IDs, so the code does not need to be edited
#     between experiments.
#
# =====================================================================


import argparse
import hashlib
import os
import sys
import re

import scanpy
import anndata
import numpy
import pandas
import pertpy


# =====================================================================
# FIXED INPUT / OUTPUT LOCATIONS
# =====================================================================

OUTPUT_BASE = (
    "/storage2/fs1/hwgabel/Active/mnemera/"
    "spatial_transcriptomics/compositionAnalysis/"
    "Myt1l_manuscript/"
)


# =====================================================================
# TAXONOMY ANNOTATION INFORMATION
# =====================================================================

CLUSTER_ANNOTATION_FILE = (
    "/storage2/fs1/hwgabel/Active/mnemera/storage1_copy/"
    "RNAseq/Yao2023_mouse/Supplementary_tables/"
    "WMB-tax-20231215/"
    "cluster_annotation_full_with_colors_and_accession_20231215.csv"
)


# =====================================================================
# OUTPUT DIRECTORIES
# =====================================================================

TABLE_DIR = os.path.join(
    OUTPUT_BASE,
    "sccoda_result_tables"
)

ANNDATA_DIR = os.path.join(
    OUTPUT_BASE,
    "sccoda_anndatas"
)


# =====================================================================
# FIXED MODEL REFERENCE
# =====================================================================

SEX_REFERENCE = "F"


# =====================================================================
# HELPER FUNCTIONS
# =====================================================================

def format_string(text):
    """
    Convert a string into a filesystem-friendly name.
    """

    text = str(text)

    text = text.replace("/", ".")
    text = text.replace(" ", "_")
    text = text.replace("\\", ".")
    text = text.replace(":", "-")
    text = text.replace(",", "")
    text = text.replace("(", "")
    text = text.replace(")", "")
    text = text.replace("[", "")
    text = text.replace("]", "")

    return text


def make_output_directories():
    """
    Create all output directories.
    """

    directories = [
        TABLE_DIR,
        ANNDATA_DIR
    ]

    for directory in directories:

        os.makedirs(
            directory,
            exist_ok=True
        )


# =====================================================================
# READ EXCLUSION FILE
# =====================================================================

def read_excluded_annotations(filename):
    """
    Read annotations to exclude from a plain text file.

    One annotation per line.

    Blank lines and lines beginning with '#' are ignored.
    """

    if filename is None:

        return []

    if not os.path.exists(filename):

        raise FileNotFoundError(
            f"Exclusion file does not exist:\n"
            f"{filename}"
        )

    excluded = []

    with open(filename, "r") as handle:

        for line in handle:

            line = line.strip()

            if not line:
                continue

            if line.startswith("#"):
                continue

            excluded.append(line)

    return excluded


# =====================================================================
# READ METADATA
# =====================================================================

def read_metadata(
    metadata_file,
    use_bregma
):
    """
    Read and validate the sample metadata CSV.
    """

    if not os.path.exists(metadata_file):

        raise FileNotFoundError(
            f"Metadata file does not exist:\n"
            f"{metadata_file}"
        )

    metadata = pandas.read_csv(
        metadata_file
    )

    required_columns = [
        "sample_name",
        "h5ad_path",
        "genotype",
        "slide_id",
        "sex",
        "cohort"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing_columns:

        raise ValueError(
            "The metadata CSV is missing required columns:\n"
            + "\n".join(
                f"    {column}"
                for column in missing_columns
            )
        )

    if use_bregma and "bregma" not in metadata.columns:

        raise ValueError(
            "--bregma was supplied, but the metadata CSV "
            "does not contain a 'bregma' column."
        )

    # ---------------------------------------------------------------
    # Check duplicate sample names
    # ---------------------------------------------------------------

    duplicated_samples = (
        metadata.loc[
            metadata["sample_name"].duplicated(
                keep=False
            ),
            "sample_name"
        ]
        .unique()
        .tolist()
    )

    if duplicated_samples:

        raise ValueError(
            "Duplicate sample_name values were found "
            "in the metadata CSV:\n"
            + "\n".join(
                f"    {sample}"
                for sample in duplicated_samples
            )
        )

    # ---------------------------------------------------------------
    # Check missing required metadata values
    # ---------------------------------------------------------------

    for column in required_columns:

        missing_mask = (
            metadata[column]
            .isna()
        )

        if missing_mask.any():

            missing_samples = (
                metadata.loc[
                    missing_mask,
                    "sample_name"
                ]
                .astype(str)
                .tolist()
            )

            raise ValueError(
                f"Metadata column '{column}' contains "
                f"missing values for:\n"
                + "\n".join(
                    f"    {sample}"
                    for sample in missing_samples
                )
            )

    # ---------------------------------------------------------------
    # Bregma validation
    # ---------------------------------------------------------------

    if use_bregma:

        metadata["bregma"] = pandas.to_numeric(
            metadata["bregma"],
            errors="coerce"
        )

        if metadata["bregma"].isna().any():

            missing_samples = (
                metadata.loc[
                    metadata["bregma"].isna(),
                    "sample_name"
                ]
                .astype(str)
                .tolist()
            )

            raise ValueError(
                "The 'bregma' column contains missing or "
                "non-numeric values for:\n"
                + "\n".join(
                    f"    {sample}"
                    for sample in missing_samples
                )
            )

    # ---------------------------------------------------------------
    # Convert metadata identifiers to strings
    # ---------------------------------------------------------------

    for column in [
        "sample_name",
        "h5ad_path",
        "genotype",
        "slide_id",
        "sex",
        "cohort"
    ]:

        metadata[column] = (
            metadata[column]
            .astype(str)
        )

    # ---------------------------------------------------------------
    # Validate sex values
    # ---------------------------------------------------------------

    available_sexes = sorted(
        metadata["sex"]
        .unique()
        .tolist()
    )

    if SEX_REFERENCE not in available_sexes:

        raise ValueError(
            f"Sex reference '{SEX_REFERENCE}' was not found "
            "in the metadata.\n\n"
            "Available sex values:\n"
            + "\n".join(
                f"    {value}"
                for value in available_sexes
            )
        )

    return metadata


# =====================================================================
# LOAD TAXONOMY ANNOTATIONS
# =====================================================================

def load_taxonomy_annotations():

    if not os.path.exists(
        CLUSTER_ANNOTATION_FILE
    ):

        raise FileNotFoundError(
            "Taxonomy annotation file does not exist:\n"
            f"{CLUSTER_ANNOTATION_FILE}"
        )

    clust_annot = pandas.read_csv(
        CLUSTER_ANNOTATION_FILE
    )

    supertype_access_dict = (
        clust_annot
        .loc[
            :,
            (
                "cell_set_accession.supertype",
                "supertype"
            )
        ]
        .drop_duplicates()
        .set_index(
            "cell_set_accession.supertype"
        )["supertype"]
        .to_dict()
    )

    clust_annot_reduced = (
        clust_annot
        .loc[
            :,
            (
                "cluster",
                "supertype",
                "subclass",
                "class",
                "neurotransmitter",
                "cluster_color",
                "supertype_color",
                "subclass_color",
                "class_color",
                "neurotransmitter_color"
            )
        ]
    )

    return (
        supertype_access_dict,
        clust_annot_reduced
    )


# =====================================================================
# READ H5AD FILE
# =====================================================================

def read_h5ad(
    sample_h5ad_path,
    sample_name,
    supertype_access_dict,
    clust_annot_reduced
):
    """
    Read one H5AD and add the taxonomy annotations.
    """

    if not os.path.exists(
        sample_h5ad_path
    ):

        raise FileNotFoundError(
            f"H5AD file does not exist for sample "
            f"'{sample_name}':\n"
            f"{sample_h5ad_path}"
        )

    adata = scanpy.read_h5ad(
        sample_h5ad_path
    )

    if "supertype_label" in adata.obs.columns:

        adata.obs["supertype_name"] = (
            adata.obs["supertype_label"]
            .map(supertype_access_dict)
        )

    if "cluster_name" not in adata.obs.columns:

        raise KeyError(
            f"{sample_name}: expected "
            "'cluster_name' in adata.obs, but it was not found."
        )

    adata.obs = (
        pandas.merge(
            adata.obs.reset_index(),
            clust_annot_reduced,
            left_on="cluster_name",
            right_on="cluster",
            how="left"
        )
        .set_index("index")
    )

    return adata


# =====================================================================
# ANNOTATION COUNTING
# =====================================================================

def annotCount_summary_func(
    adatas,
    metadata,
    scope,
    region
):
    """Count cells per annotation and sample for a coarse region.

    Region columns such as ISO, ISO.1, ISO.2, ISO.l, ISO.r, etc. are
    combined using a logical OR. Each cell therefore contributes at most
    once to a coarse region, even if it is marked in multiple subregions.

    For region="hemi", preserve the legacy behavior of treating hemi,
    hemi.l, and hemi.r as separate region entries if present.
    """
    summary_list = []

    for _, metadata_row in metadata.iterrows():
        sample_name = str(metadata_row["sample_name"])
        genotype = metadata_row["genotype"]
        slide_id = metadata_row["slide_id"]
        sex = metadata_row["sex"]
        cohort = metadata_row["cohort"]

        if sample_name not in adatas:
            raise KeyError(
                f"Sample '{sample_name}' is present in metadata "
                "but was not loaded into the AnnData dictionary."
            )

        adata = adatas[sample_name]
        if scope not in adata.obs.columns:
            raise KeyError(
                f"{sample_name}: annotation column '{scope}' not found in adata.obs."
            )

        if region == "hemi":
            region_cols = [c for c in [region, f"{region}.l", f"{region}.r"]
                           if c in adata.obs.columns]
            region_masks = [(c, adata.obs[c].fillna(False).astype(bool))
                            for c in region_cols]
        else:
            # Match exact coarse region or numbered subregions, optionally
            # followed by hemisphere suffixes, e.g. ISO, ISO.1, ISO.2,
            # ISO.l, ISO.r, ISO.1.l. Anchoring avoids matching ISO to ISO2.
            pattern = re.compile(
                rf"^{re.escape(region)}(?:\.\d+)?(?:\.[lr])?$"
            )
            region_cols = [c for c in adata.obs.columns if pattern.fullmatch(str(c))]
            if not region_cols:
                print(f"{sample_name}: no region columns matching coarse region '{region}', skipping.")
                continue
            union_mask = pandas.Series(False, index=adata.obs.index)
            for c in region_cols:
                union_mask |= adata.obs[c].fillna(False).astype(bool)
            region_masks = [(region, union_mask)]

        if not region_masks:
            print(f"{sample_name}: no region columns matching '{region}', skipping.")
            continue

        sample_name_adata = str(adata.uns.get("sample", sample_name))

        for region_label, mask in region_masks:
            n_cells = int(mask.sum())
            if n_cells == 0:
                print(f"{sample_name}: region '{region_label}' contains zero cells, skipping.")
                continue

            adata_region = adata[mask.to_numpy()]
            total_cells = adata_region.n_obs
            counts = (
                adata_region.obs[scope]
                .value_counts()
                .rename_axis(scope)
                .reset_index(name="annotation_total_sample")
            )
            counts["sample_name"] = sample_name
            counts["adata_sample_name"] = sample_name_adata
            counts["region"] = region_label
            counts["genotype"] = genotype
            counts["slide_id"] = slide_id
            counts["sex"] = sex
            counts["cohort"] = cohort
            if "bregma" in metadata_row.index:
                counts["bregma"] = metadata_row["bregma"]
            counts["total_sample"] = total_cells
            counts["annotation_proportion_sample"] = (
                counts["annotation_total_sample"] / total_cells
            )
            counts["sample_name_region"] = sample_name + "_" + str(region_label)
            summary_list.append(counts)

    if not summary_list:
        raise ValueError(f"No cells were found for region '{region}'.")

    count_summary_all = pandas.concat(summary_list, ignore_index=True)
    sample_order = count_summary_all["sample_name_region"].drop_duplicates().tolist()

    metadata_columns = [
        "sample_name_region", "genotype", "sample_name", "adata_sample_name",
        "region", "slide_id", "sex", "cohort"
    ]
    if "bregma" in count_summary_all.columns:
        metadata_columns.append("bregma")

    meta = (
        count_summary_all[metadata_columns]
        .drop_duplicates()
        .set_index("sample_name_region")
        .reindex(sample_order)
    )
    counts_wide = (
        count_summary_all.pivot(index="sample_name_region", columns=scope,
                                values="annotation_total_sample")
        .fillna(0).reindex(sample_order)
    )
    prop_wide = (
        count_summary_all.pivot(index="sample_name_region", columns=scope,
                                values="annotation_proportion_sample")
        .fillna(0).reindex(sample_order)
    )
    if not counts_wide.index.equals(prop_wide.index) or not counts_wide.index.equals(meta.index):
        raise AssertionError("Counts, proportions, and metadata do not have identical sample indices.")

    return counts_wide, prop_wide, meta


# =====================================================================
# REFERENCE ANNOTATION SELECTION
# =====================================================================

def annot_choose(
    counts_wide,
    prop_wide,
    min_mean_prop=0.01
):
    """
    Choose a reference annotation using:

        CV / mean proportion

    Lower values are preferred.
    """

    mean_prop = (
        prop_wide.mean(
            axis=0
        )
    )

    sd_prop = (
        prop_wide.std(
            axis=0,
            ddof=1
        )
    )

    cv = (
        sd_prop
        / mean_prop.replace(
            0,
            numpy.nan
        )
    )

    ref_score = (
        cv
        / mean_prop.replace(
            0,
            numpy.nan
        )
    )

    stats = pandas.DataFrame({

        "mean_proportion":
            mean_prop,

        "sd_proportion":
            sd_prop,

        "CV":
            cv,

        "ref_score":
            ref_score,
    })

    stats = stats[
        stats[
            "mean_proportion"
        ]
        >= min_mean_prop
    ]

    stats = stats.replace(
        [numpy.inf, -numpy.inf],
        numpy.nan
    )

    stats = stats.dropna(
        subset=[
            "ref_score"
        ]
    )

    stats = stats.sort_values(
        "ref_score",
        ascending=True
    )

    return stats


# =====================================================================
# REMOVE EXCLUDED ANNOTATIONS
# =====================================================================

def exclude_annotations(
    counts_wide,
    prop_wide,
    meta,
    excluded_annotations
):
    """
    Remove selected annotation columns.
    """

    if len(excluded_annotations) == 0:

        return (
            counts_wide,
            prop_wide,
            meta
        )

    print(
        "\nExcluding annotations:"
    )

    for annotation in excluded_annotations:

        print(
            f"    {annotation}"
        )

    missing = [
        annotation
        for annotation in excluded_annotations
        if annotation not in counts_wide.columns
    ]

    if missing:

        print(
            "\nWARNING: requested exclusions were not "
            "found in the data:"
        )

        for annotation in missing:

            print(
                f"    {annotation}"
            )

    annotations_to_remove = [
        annotation
        for annotation in excluded_annotations
        if annotation in counts_wide.columns
    ]

    counts_wide = counts_wide.drop(
        columns=annotations_to_remove
    )

    prop_wide = prop_wide.drop(
        columns=annotations_to_remove
    )

    return (
        counts_wide,
        prop_wide,
        meta
    )


# =====================================================================
# VALIDATE COMPARISON
# =====================================================================

def validate_comparison(
    meta,
    baseline,
    target
):
    """
    Verify that both requested groups are present.
    """

    available_genotypes = sorted(
        meta["genotype"]
        .unique()
        .tolist()
    )

    if baseline == target:

        raise ValueError(
            "Baseline and target cannot be the same group."
        )

    if baseline not in available_genotypes:

        raise ValueError(
            f"Baseline genotype '{baseline}' was not found "
            "in the metadata/data.\n\n"
            "Available genotype values:\n"
            + "\n".join(
                f"    {value}"
                for value in available_genotypes
            )
        )

    if target not in available_genotypes:

        raise ValueError(
            f"Target genotype '{target}' was not found "
            "in the metadata/data.\n\n"
            "Available genotype values:\n"
            + "\n".join(
                f"    {value}"
                for value in available_genotypes
            )
        )


# =====================================================================
# DETERMINE SLIDE REFERENCE
# =====================================================================

def determine_slide_reference(meta_sub):
    """
    Determine the slide reference automatically.

    The reference is the first slide after deterministic sorting.

    This means the user does not need to edit the script when the
    experiment contains a different set of slide IDs.

    Returns
    -------
    slide_reference : str
        The reference slide.

    slide_levels : list
        All slide IDs in deterministic order.
    """

    slide_levels = sorted(
        meta_sub["slide_id"]
        .astype(str)
        .unique()
        .tolist()
    )

    if len(slide_levels) == 0:

        raise ValueError(
            "No slide IDs were found in the selected comparison."
        )

    slide_reference = (
        slide_levels[0]
    )

    return (
        slide_reference,
        slide_levels
    )


# =====================================================================
# BUILD scCODA FORMULA
# =====================================================================

def build_formula(
    use_bregma,
    slide_reference
):
    """
    Construct the scCODA formula.

    Condition:
        0 = baseline
        1 = target

    Sex:
        F = reference
        M = comparison against F

    Slide:
        Automatically determined reference slide.
    """

    formula_terms = [

        "C(condition, Treatment(0))",

        "C(sex, Treatment('F'))",

        (
            "C(slide_id, "
            f"Treatment('{slide_reference}'))"
        ),
    ]

    if use_bregma:

        formula_terms.append(
            "bregma"
        )

    formula = (
        " + ".join(
            formula_terms
        )
    )

    return formula


# =====================================================================
# RUN scCODA
# =====================================================================

def run_sccoda(
    counts_wide,
    meta,
    baseline,
    target,
    ref_cell_type,
    output_prefix,
    region,
    fdr,
    use_bregma
):
    """
    Run one scCODA genotype comparison.
    """

    print("\n")
    print("=" * 80)

    print(
        f"Running comparison: "
        f"{target} vs {baseline}"
    )

    print(
        f"Reference cell type: "
        f"{ref_cell_type}"
    )

    print(
        f"FDR: {fdr}"
    )

    print("=" * 80)

    # ===============================================================
    # SELECT THE TWO GENOTYPES
    # ===============================================================

    keep_idx = (
        meta["genotype"]
        .isin(
            [
                baseline,
                target
            ]
        )
    )

    counts_sub = (
        counts_wide
        .loc[keep_idx]
        .copy()
    )

    meta_sub = (
        meta
        .loc[keep_idx]
        .copy()
    )

    if counts_sub.shape[0] == 0:

        raise ValueError(
            f"No samples found for comparison "
            f"{target} vs {baseline}."
        )

    # ===============================================================
    # CHECK BOTH GROUPS
    # ===============================================================

    genotypes_present = (
        meta_sub["genotype"]
        .unique()
        .tolist()
    )

    if baseline not in genotypes_present:

        raise ValueError(
            f"Baseline genotype '{baseline}' "
            "is absent from the selected data."
        )

    if target not in genotypes_present:

        raise ValueError(
            f"Target genotype '{target}' "
            "is absent from the selected data."
        )

    # ===============================================================
    # CONDITION
    # ===============================================================

    meta_sub["condition"] = (
        meta_sub["genotype"]
        == target
    ).astype(int)

    # ===============================================================
    # VALIDATE SEX
    # ===============================================================

    available_sexes = sorted(
        meta_sub["sex"]
        .astype(str)
        .unique()
        .tolist()
    )

    if SEX_REFERENCE not in available_sexes:

        raise ValueError(
            f"Sex reference '{SEX_REFERENCE}' is not present "
            "in the selected comparison.\n\n"
            "Available sex values:\n"
            + "\n".join(
                f"    {value}"
                for value in available_sexes
            )
        )

    # ===============================================================
    # DETERMINE SLIDE REFERENCE
    # ===============================================================

    (
        slide_reference,
        slide_levels
    ) = determine_slide_reference(
        meta_sub
    )

    slide_comparisons = [
        f"{slide} vs {slide_reference}"
        for slide in slide_levels
        if slide != slide_reference
    ]

    # ===============================================================
    # VALIDATE COVARIATES
    # ===============================================================

    required_model_columns = [
        "slide_id",
        "sex",
    ]

    if use_bregma:

        required_model_columns.append(
            "bregma"
        )

    for column in required_model_columns:

        if column not in meta_sub.columns:

            raise KeyError(
                f"Required model covariate '{column}' "
                "is missing from the selected metadata."
            )

        if meta_sub[column].isna().any():

            missing_samples = (
                meta_sub.loc[
                    meta_sub[column].isna()
                ]
                .index
                .astype(str)
                .tolist()
            )

            raise ValueError(
                f"Covariate '{column}' contains missing "
                "values for:\n"
                + "\n".join(
                    f"    {sample}"
                    for sample in missing_samples
                )
            )

    # ===============================================================
    # BUILD FORMULA
    # ===============================================================

    formula = build_formula(
        use_bregma=use_bregma,
        slide_reference=slide_reference
    )

    print(
        "\nscCODA formula:"
    )

    print(
        f"    {formula}"
    )

    # ===============================================================
    # PRINT GROUP / COVARIATE INFORMATION
    # ===============================================================

    print(
        "\nCondition encoding:"
    )

    print(
        f"    0 = baseline = {baseline}"
    )

    print(
        f"    1 = target   = {target}"
    )

    print(
        "\nSex reference:"
    )

    print(
        f"    {SEX_REFERENCE}"
    )

    nonreference_sexes = [
        sex
        for sex in available_sexes
        if sex != SEX_REFERENCE
    ]

    if nonreference_sexes:

        print(
            "\nSex comparisons:"
        )

        for sex in nonreference_sexes:

            print(
                f"    {sex} vs {SEX_REFERENCE}"
            )

    print(
        "\nSlide reference:"
    )

    print(
        f"    {slide_reference}"
    )

    if slide_comparisons:

        print(
            "\nSlide comparisons:"
        )

        for comparison in slide_comparisons:

            print(
                f"    {comparison}"
            )

    print(
        "\nSlide IDs:"
    )

    print(
        meta_sub[
            "slide_id"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nSex:"
    )

    print(
        meta_sub[
            "sex"
        ]
        .value_counts()
        .to_string()
    )

    if use_bregma:

        print(
            "\nBregma:"
        )

        print(
            meta_sub[
                "bregma"
            ]
            .describe()
            .to_string()
        )

    # ===============================================================
    # BUILD AnnData
    # ===============================================================

    adata = anndata.AnnData(
        X=counts_sub.values
    )

    adata.obs = (
        meta_sub.copy()
    )

    adata.var_names = (
        counts_sub.columns
        .astype(str)
    )

    # ===============================================================
    # CREATE scCODA MODEL
    # ===============================================================

    sccoda_model = pertpy.tl.Sccoda()

    sccoda_model.prepare(
        adata,
        formula=formula,
        reference_cell_type=ref_cell_type
    )

    # ===============================================================
    # NUTS
    # ===============================================================

    print(
        "\nRunning NUTS..."
    )

    sccoda_model.run_nuts(
        adata,
        num_samples=10000,
        num_warmup=5000
    )

    # ===============================================================
    # SAVE FITTED ANNData
    # ===============================================================

    adata_filename = (
    f"{output_prefix}_sccoda_adata.h5ad"
    )   

    adata_path = os.path.join(
        ANNDATA_DIR,
        adata_filename
    )

    adata.write_h5ad(
        adata_path
    )

    print(
        "\nSaved fitted AnnData:"
    )

    print(
        f"    {adata_path}"
    )

    # ===============================================================
    # FIND CONDITION EFFECT TABLE
    # ===============================================================

    condition_key = (
        "effect_df_C(condition, Treatment(0))[T.1]"
    )

    if condition_key not in adata.varm:

        raise KeyError(
            "Could not find expected scCODA effect "
            f"table '{condition_key}'.\n\n"
            "Available varm keys:\n"
            f"{list(adata.varm.keys())}"
        )

    condition_df = (
        adata.varm[
            condition_key
        ]
        .copy()
    )

    # ===============================================================
    # APPLY FDR
    # ===============================================================

    print("\n")
    print("-" * 80)

    print(
        f"Applying scCODA FDR = {fdr}"
    )

    print("-" * 80)

    sccoda_model.set_fdr(
        adata,
        est_fdr=fdr
    )

    threshold_prob = (
        adata.uns[
            "scCODA_params"
        ]["threshold_prob"]
    )

    print(
        "Inclusion probability threshold = "
        f"{threshold_prob}"
    )

    # ===============================================================
    # NATIVE scCODA CREDIBLE EFFECTS
    # ===============================================================

    credible_effects = (
        sccoda_model.credible_effects(
            adata,
            est_fdr=fdr
        )
    )

    if not isinstance(
        credible_effects.index,
        pandas.MultiIndex
    ):

        raise TypeError(
            "Expected scCODA credible_effects() "
            "to return a pandas Series with "
            "a MultiIndex."
        )

    covariate_key = (
        "C(condition, Treatment(0))[T.1]"
    )

    available_covariates = (
        credible_effects
        .index
        .get_level_values(0)
        .unique()
        .tolist()
    )

    if covariate_key not in available_covariates:

        raise KeyError(
            "Could not find condition covariate "
            f"'{covariate_key}' in credible_effects().\n\n"
            "Available covariates:\n"
            + "\n".join(
                f"    {covariate}"
                for covariate in available_covariates
            )
        )

    condition_credible = (
        credible_effects
        .loc[
            covariate_key
        ]
        .reindex(
            condition_df.index
        )
    )

    if condition_credible.isna().any():

        missing = (
            condition_credible[
                condition_credible.isna()
            ]
            .index
            .tolist()
        )

        raise ValueError(
            "Could not match credible-effect calls "
            "for cell types:\n"
            + "\n".join(
                f"    {annotation}"
                for annotation in missing
            )
        )

    # ===============================================================
    # CONSTRUCT RESULT TABLE
    # ===============================================================

    result_df = (
        condition_df.copy()
    )

    result_df["annotation"] = (
        result_df.index
    )

    result_df["effect_type"] = (
        "condition"
    )

    result_df["covariate"] = (
        "condition"
    )

    result_df["comparison"] = (
        f"{target} vs {baseline}"
    )

    result_df[
        "condition_reference"
    ] = baseline

    result_df[
        "condition_target"
    ] = target

    result_df[
        "condition_reference_code"
    ] = 0

    result_df[
        "condition_target_code"
    ] = 1

    # ---------------------------------------------------------------
    # SEX REFERENCE INFORMATION
    # ---------------------------------------------------------------

    result_df[
        "sex_reference"
    ] = SEX_REFERENCE

    result_df[
        "sex_comparison"
    ] = (
        ", ".join(
            f"{sex} vs {SEX_REFERENCE}"
            for sex in nonreference_sexes
        )
        if nonreference_sexes
        else ""
    )

    # ---------------------------------------------------------------
    # SLIDE REFERENCE INFORMATION
    # ---------------------------------------------------------------

    result_df[
        "slide_reference"
    ] = slide_reference

    result_df[
        "slide_comparisons"
    ] = (
        ", ".join(
            slide_comparisons
        )
    )

    result_df[
        "slide_levels"
    ] = (
        ", ".join(
            slide_levels
        )
    )

    result_df[
        "ref_annotation"
    ] = ref_cell_type

    result_df[
        "FDR_threshold"
    ] = fdr

    result_df[
        "inclusion_probability_threshold"
    ] = threshold_prob

    result_df[
        "credible_effect"
    ] = (
        condition_credible
        .astype(bool)
        .values
    )

    result_df[
        "region"
    ] = region

    result_df[
        "model_formula"
    ] = formula

    result_df[
        "bregma_in_model"
    ] = use_bregma

    result_df[
        "samples_used"
    ] = ", ".join(
        counts_sub.index
        .astype(str)
    )

    # ===============================================================
    # PRINT CREDIBLE EFFECTS
    # ===============================================================

    credible_annotations = (
        result_df.loc[
            result_df[
                "credible_effect"
            ],
            "annotation"
        ]
        .astype(str)
        .tolist()
    )

    print(
        "\nAnnotations with credible effects:"
    )

    if credible_annotations:

        for annotation in credible_annotations:

            print(
                f"    {annotation}"
            )

    else:

        print(
            "    None"
        )

    return result_df


# =====================================================================
# MAIN
# =====================================================================

def main():

    # =================================================================
    # COMMAND-LINE ARGUMENTS
    # =================================================================

    parser = argparse.ArgumentParser(
        description=(
            "Run a single scCODA genotype comparison using "
            "sample metadata from an external CSV."
        )
    )

    parser.add_argument(
        "--metadata",
        required=True,
        type=str,
        help="CSV file containing sample metadata."
    )

    parser.add_argument(
        "--scope",
        required=True,
        type=str,
        help=(
            "Annotation level to analyze, e.g. "
            "cluster, subclass, supertype."
        )
    )

    parser.add_argument(
        "--region",
        required=True,
        type=str,
        help=(
            "Region prefix. For example SSp will search "
            "for SSp, SSp.l, and SSp.r."
        )
    )

    parser.add_argument(
        "--baseline",
        required=True,
        type=str,
        help=(
            "Metadata genotype/group value to use as the "
            "baseline/reference condition."
        )
    )

    parser.add_argument(
        "--target",
        required=True,
        type=str,
        help=(
            "Metadata genotype/group value to use as the "
            "target condition."
        )
    )

    parser.add_argument(
        "--exclude",
        required=False,
        default=None,
        type=str,
        help=(
            "Optional text file containing annotations to "
            "exclude, one per line."
        )
    )

    parser.add_argument(
        "--reference_annotations",
        required=True,
        type=str,
        help=(
            "CSV with a 'region' column and one column per annotation scope "
            "(e.g. subclass); the matching region/scope value is the scCODA reference."
        )
    )

    parser.add_argument(
        "--exclude_samples",
        required=False,
        default="",
        type=str,
        help=(
            "Optional comma-separated sample_name values to exclude, e.g. "
            "sampleA,sampleB. Exclusions are applied before H5AD files are loaded."
        )
    )

    parser.add_argument(
        "--fdr",
        required=True,
        type=float,
        help=(
            "Single scCODA FDR threshold to use, e.g. 0.05."
        )
    )

    parser.add_argument(
        "--bregma",
        action="store_true",
        help=(
            "Include continuous bregma as a model covariate. "
            "The metadata CSV must contain a numeric 'bregma' column."
        )
    )

    args = parser.parse_args()

    # =================================================================
    # VALIDATE FDR
    # =================================================================

    if args.fdr <= 0 or args.fdr >= 1:

        raise ValueError(
            f"FDR must be > 0 and < 1. Received: "
            f"{args.fdr}"
        )

    # =================================================================
    # CREATE OUTPUT DIRECTORIES
    # =================================================================

    make_output_directories()

    # =================================================================
    # PRINT SETTINGS
    # =================================================================

    print("\n")
    print("=" * 80)
    print("scCODA genotype composition analysis")
    print("=" * 80)

    print(
        f"Metadata:   {args.metadata}"
    )

    print(
        f"Scope:      {args.scope}"
    )

    print(
        f"Region:     {args.region}"
    )

    print(
        f"Baseline:   {args.baseline}"
    )

    print(
        f"Target:     {args.target}"
    )

    print(
        f"Reference annotations: {args.reference_annotations}"
    )

    print(
        f"FDR:        {args.fdr}"
    )

    print(
        f"Sex reference: {SEX_REFERENCE}"
    )

    print(
        f"Bregma:     {args.bregma}"
    )

    print(
        f"Annotation exclusions file: {args.exclude}"
    )
    print(
        f"Excluded samples: {args.exclude_samples or '(none)'}"
    )

    print(
        f"Output:     {OUTPUT_BASE}"
    )

    print("=" * 80)

    # =================================================================
    # READ METADATA
    # =================================================================

    print("\n")
    print("=" * 80)
    print("Reading sample metadata")
    print("=" * 80)

    metadata = read_metadata(
        metadata_file=args.metadata,
        use_bregma=args.bregma
    )

    excluded_samples = [x.strip() for x in args.exclude_samples.split(",") if x.strip()]
    if excluded_samples:
        unknown_samples = sorted(set(excluded_samples) - set(metadata["sample_name"].astype(str)))
        if unknown_samples:
            raise ValueError(
                "These --exclude_samples values were not found in metadata sample_name:\n"
                + "\n".join(f"    {x}" for x in unknown_samples)
            )
        print("\nExcluding samples before loading H5ADs:")
        for sample in excluded_samples:
            print(f"    {sample}")
        metadata = metadata.loc[~metadata["sample_name"].isin(excluded_samples)].copy()
        if metadata.empty:
            raise ValueError("All metadata samples were removed by --exclude_samples.")

    print(
        f"\nNumber of samples remaining after sample exclusions: "
        f"{len(metadata)}"
    )

    print(
        "\nAvailable genotype values:"
    )

    for genotype in sorted(
        metadata["genotype"].unique()
    ):

        n = (
            metadata["genotype"]
            == genotype
        ).sum()

        print(
            f"    {genotype}: {n}"
        )

    print(
        "\nAvailable sex values:"
    )

    for sex in sorted(
        metadata["sex"].unique()
    ):

        n = (
            metadata["sex"]
            == sex
        ).sum()

        print(
            f"    {sex}: {n}"
        )

    # =================================================================
    # VALIDATE REQUESTED COMPARISON
    # =================================================================

    available_genotypes = (
        metadata["genotype"]
        .unique()
        .tolist()
    )

    if args.baseline not in available_genotypes:

        raise ValueError(
            f"Baseline '{args.baseline}' was not found "
            "in the metadata CSV.\n\n"
            "Available values:\n"
            + "\n".join(
                f"    {value}"
                for value in sorted(
                    available_genotypes
                )
            )
        )

    if args.target not in available_genotypes:

        raise ValueError(
            f"Target '{args.target}' was not found "
            "in the metadata CSV.\n\n"
            "Available values:\n"
            + "\n".join(
                f"    {value}"
                for value in sorted(
                    available_genotypes
                )
            )
        )

    if args.baseline == args.target:

        raise ValueError(
            "Baseline and target cannot be the same value."
        )

    # =================================================================
    # READ TAXONOMY
    # =================================================================

    print("\n")
    print("=" * 80)
    print("Reading taxonomy annotation information")
    print("=" * 80)

    (
        supertype_access_dict,
        clust_annot_reduced
    ) = load_taxonomy_annotations()

    # =================================================================
    # READ H5AD FILES
    # =================================================================

    print("\n")
    print("=" * 80)
    print("Reading AnnData files")
    print("=" * 80)

    adatas = {}

    for _, metadata_row in metadata.iterrows():

        sample_name = (
            metadata_row["sample_name"]
        )

        h5ad_path = (
            metadata_row["h5ad_path"]
        )

        genotype = (
            metadata_row["genotype"]
        )

        print(
            f"\nReading:\n"
            f"    Sample:   {sample_name}\n"
            f"    Genotype: {genotype}\n"
            f"    H5AD:     {h5ad_path}"
        )

        adatas[sample_name] = (
            read_h5ad(
                sample_h5ad_path=h5ad_path,
                sample_name=sample_name,
                supertype_access_dict=(
                    supertype_access_dict
                ),
                clust_annot_reduced=(
                    clust_annot_reduced
                )
            )
        )

        print(
            f"    cells = "
            f"{adatas[sample_name].n_obs}"
        )

    # =================================================================
    # READ EXCLUSIONS
    # =================================================================

    excluded_annotations = (
        read_excluded_annotations(
            args.exclude
        )
    )

    # =================================================================
    # COUNT ANNOTATIONS
    # =================================================================

    print("\n")
    print("=" * 80)
    print("Counting annotations")
    print("=" * 80)

    (
        counts_wide,
        prop_wide,
        meta
    ) = annotCount_summary_func(
        adatas=adatas,
        metadata=metadata,
        scope=args.scope,
        region=args.region
    )

    print(
        f"\nSamples/regions: "
        f"{counts_wide.shape[0]}"
    )

    print(
        f"Annotations: "
        f"{counts_wide.shape[1]}"
    )

    print(
        "\nSamples included:"
    )

    display_columns = [
        "sample_name",
        "region",
        "genotype",
        "slide_id",
        "sex",
    ]

    if args.bregma:

        display_columns.append(
            "bregma"
        )

    print(
        meta[
            display_columns
        ]
        .to_string()
    )

    # =================================================================
    # RESTRICT TO REQUESTED COMPARISON
    # =================================================================

    comparison_keep_idx = (
        meta["genotype"]
        .isin(
            [
                args.baseline,
                args.target
            ]
        )
    )

    comparison_counts = (
        counts_wide
        .loc[
            comparison_keep_idx
        ]
        .copy()
    )

    comparison_props = (
        prop_wide
        .loc[
            comparison_keep_idx
        ]
        .copy()
    )

    comparison_meta = (
        meta
        .loc[
            comparison_keep_idx
        ]
        .copy()
    )

    # =================================================================
    # CHECK COHORT
    # =================================================================

    cohorts = (
        comparison_meta["cohort"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if len(cohorts) != 1:

        raise ValueError(
            "Expected exactly one cohort for this analysis, "
            f"but found: {cohorts}"
        )

    cohort_name = format_string(
        cohorts[0]
    )

    # =================================================================
    # VALIDATE COMPARISON
    # =================================================================

    validate_comparison(
        meta=comparison_meta,
        baseline=args.baseline,
        target=args.target
    )

    # =================================================================
    # EXCLUDE ANNOTATIONS
    # =================================================================

    (
        comparison_counts,
        comparison_props,
        comparison_meta
    ) = exclude_annotations(
        counts_wide=comparison_counts,
        prop_wide=comparison_props,
        meta=comparison_meta,
        excluded_annotations=(
            excluded_annotations
        )
    )

    if comparison_counts.shape[1] == 0:

        raise ValueError(
            "No annotations remain after exclusions."
        )

    # =================================================================
    # CHOOSE REFERENCE FROM USER-SUPPLIED REGION ANNOTATIONS CSV
    # =================================================================

    if not os.path.exists(args.reference_annotations):
        raise FileNotFoundError(
            f"Reference annotations file does not exist:\n{args.reference_annotations}"
        )

    reference_table = pandas.read_csv(args.reference_annotations, dtype=str)
    if "region" not in reference_table.columns:
        raise ValueError("Reference annotations CSV must contain a 'region' column.")
    if args.scope not in reference_table.columns:
        raise ValueError(
            f"Reference annotations CSV has no column for scope '{args.scope}'. "
            f"Available columns: {list(reference_table.columns)}"
        )

    region_rows = reference_table.loc[
        reference_table["region"].astype(str).str.strip() == args.region
    ]
    if len(region_rows) == 0:
        raise ValueError(
            f"No row with region == '{args.region}' in {args.reference_annotations}."
        )
    if len(region_rows) > 1:
        raise ValueError(
            f"Multiple rows with region == '{args.region}' in {args.reference_annotations}; "
            "expected exactly one."
        )

    reference_cell_type = str(region_rows.iloc[0][args.scope]).strip()
    if not reference_cell_type or reference_cell_type.lower() in {"nan", "none", "na"}:
        raise ValueError(
            f"Reference annotation for region '{args.region}', scope '{args.scope}' is empty."
        )
    if reference_cell_type not in comparison_counts.columns:
        raise ValueError(
            f"Reference cell type '{reference_cell_type}' from the reference annotations CSV "
            f"is not present among the remaining '{args.scope}' annotations for region '{args.region}'."
        )

    print("\nReference cell type read from supplied annotations file:")
    print(f"    file:  {args.reference_annotations}")
    print(f"    region: {args.region}")
    print(f"    scope:  {args.scope}")
    print(f"    value:  {reference_cell_type}")

    # =================================================================
    # DETERMINE SLIDE REFERENCE FOR OUTPUT
    # =================================================================

    (
        slide_reference,
        slide_levels
    ) = determine_slide_reference(
        comparison_meta
    )

    slide_comparisons = [
        f"{slide} vs {slide_reference}"
        for slide in slide_levels
        if slide != slide_reference
    ]

    print(
        "\nAutomatically selected slide reference:"
    )

    print(
        f"    {slide_reference}"
    )

    if slide_comparisons:

        print(
            "\nSlide comparisons:"
        )

        for comparison in slide_comparisons:

            print(
                f"    {comparison}"
            )

    # =================================================================
    # OUTPUT PREFIX
    # =================================================================

    baseline_string = format_string(
        args.baseline
    )

    target_string = format_string(
        args.target
    )

    region_string = format_string(
        args.region
    )

    scope_string = format_string(
        args.scope
    )

    ref_string = format_string(
        reference_cell_type
    )

    bregma_string = (
        "_bregma"
        if args.bregma
        else ""
    )

    exclusion_string = ""

    if excluded_annotations:
        exclusion_string += "_annotationExcluded"

    if excluded_samples:
        exclusion_signature = hashlib.md5(
            ",".join(sorted(excluded_samples)).encode("utf-8")
        ).hexdigest()[:8]
        exclusion_string += "_sampleExcluded"

    output_prefix = (
        f"{cohort_name}_"
        f"{target_string}_vs_{baseline_string}_"
        f"{region_string}_"
        f"{scope_string}_"
        f"ref_{ref_string}"
        f"{bregma_string}"
        f"{exclusion_string}"
    )

    # =================================================================
    # RUN scCODA
    # =================================================================

    final_df = run_sccoda(
        counts_wide=comparison_counts,
        meta=comparison_meta,
        baseline=args.baseline,
        target=args.target,
        ref_cell_type=reference_cell_type,
        output_prefix=output_prefix,
        region=args.region,
        fdr=args.fdr,
        use_bregma=args.bregma
    )

    # =================================================================
    # SAVE MASTER RESULT TABLE
    # =================================================================

    preferred_columns = [

        "annotation",

        "comparison",

        "effect_type",

        "covariate",

        "condition_reference",

        "condition_target",

        "condition_reference_code",

        "condition_target_code",

        "sex_reference",

        "sex_comparison",

        "slide_reference",

        "slide_comparisons",

        "slide_levels",

        "FDR_threshold",

        "Inclusion probability",

        "inclusion_probability_threshold",

        "credible_effect",

        "Final Parameter",

        "HDI 3%",

        "HDI 97%",

        "SD",

        "Expected Sample",

        "log2-fold change",

        "ref_annotation",

        "region",

        "model_formula",

        "bregma_in_model",

        "samples_used",
    ]

    preferred_columns = [
        column
        for column in preferred_columns
        if column in final_df.columns
    ]

    remaining_columns = [
        column
        for column in final_df.columns
        if column not in preferred_columns
    ]

    final_df = final_df[
        preferred_columns
        + remaining_columns
    ]

    master_filename = (
        f"{output_prefix}_"
        f"sccoda_results_"
        f"FDR{args.fdr}.csv"
    )

    master_path = os.path.join(
        TABLE_DIR,
        master_filename
    )

    final_df.to_csv(
        master_path,
        index=False
    )

    print("\n")
    print("=" * 80)

    print(
        "Saved consolidated scCODA results:"
    )

    print(
        f"    {master_path}"
    )

    print("=" * 80)

    # =================================================================
    # FINAL SUMMARY
    # =================================================================

    print("\n")
    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

    print(
        f"Scope:       {args.scope}"
    )

    print(
        f"Region:      {args.region}"
    )

    print(
        f"Baseline:    {args.baseline}"
    )

    print(
        f"Target:      {args.target}"
    )

    print(
        f"Reference:   {reference_cell_type}"
    )

    print(
        f"Reference source: {args.reference_annotations}"
    )

    print(
        f"FDR:         {args.fdr}"
    )

    print(
        f"Sex reference: {SEX_REFERENCE}"
    )

    print(
        f"Slide reference: {slide_reference}"
    )

    print(
        f"Bregma:      {args.bregma}"
    )

    print(
        f"Formula:     "
        f"{build_formula(args.bregma, slide_reference)}"
    )

    print(
        f"Number of result rows: "
        f"{len(final_df)}"
    )

    print(
        f"Credible effects: "
        f"{final_df['credible_effect'].sum()}"
    )

    print(
        "\nOutput base:"
    )

    print(
        f"    {OUTPUT_BASE}"
    )

    print("=" * 80)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()
