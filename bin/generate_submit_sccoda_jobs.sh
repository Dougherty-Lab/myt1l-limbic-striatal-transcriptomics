#!/usr/bin/env bash
set -euo pipefail

BASE="/storage2/fs1/hwgabel/Active/mnemera/spatial_transcriptomics/compositionAnalysis/Myt1l_manuscript"
SCRIPT="${BASE}/run_sccoda_genotype_pilotProd.py"
METADATA="${BASE}/file_metadata/Myt1l_pilotProd_sample_meta.csv"
REFERENCE_ANNOTATIONS="/storage2/fs1/hwgabel/Active/mnemera/spatial_transcriptomics/compositionAnalysis/multiTesting/neuronal_reference_annotations_by_region.csv"
PYTHON="/opt/conda/envs/pertpy_py11/bin/python3"
JOB_DIR="${BASE}/job_scripts"
LOG_DIR="${BASE}/logs"

# Set to 1 after reviewing the exclusion lists and generated .lsf files
# if you want this script to submit all 16 jobs with bsub.
SUBMIT_JOBS="${SUBMIT_JOBS:-0}"

mkdir -p "$JOB_DIR" "$LOG_DIR"

coarse_regions=(ISO OLF CTXsp sAMY HPF V3 VL PAL CP TH HY dft lft opt)

# Add comma-separated sample_name values for regions that need exclusions.
# Example:
# EXCLUDE_SAMPLES[ISO]="Myt1l_001_1_1,Myt1l_001_10_44"
declare -A EXCLUDE_SAMPLES
EXCLUDE_SAMPLES[ISO]="ExpX4_R1_WT_29110-15_sec04,ExpX4_R2_Myt1L_Het_29044-3_sec05"
EXCLUDE_SAMPLES[OLF]=""
EXCLUDE_SAMPLES[CTXsp]=""
EXCLUDE_SAMPLES[sAMY]="ExpX4_R1_WT_29110-13_sec01,ExpX4_R1_Myt1L_Het_29110-11_sec02,ExpX2_R2_Myt1L_Het_29110-12_sec03,ExpX2_R3_Myt1L_Het_29110-18_sec05,ExpX2_R3_WT_29110-17_sec06,MYT1L_001_1_1_Wt_F,MYT1L_001_10_44_Wt_M,MYT1L_001_3_19_Wt_M,MYT1L_001_12_47_Het_M"
EXCLUDE_SAMPLES[HPF]=""
EXCLUDE_SAMPLES[V3]=""
EXCLUDE_SAMPLES[VL]=""
EXCLUDE_SAMPLES[PAL]=""
EXCLUDE_SAMPLES[CP]=""
EXCLUDE_SAMPLES[TH]=""
EXCLUDE_SAMPLES[HY]="ExpX4_R1_WT_29110-13_sec01,ExpX4_R1_Myt1L_Het_29110-11_sec02,ExpX2_R2_Myt1L_Het_29110-12_sec03,MYT1L_001_1_1_Wt_F,MYT1L_001_10_44_Wt_M,MYT1L_001_5_22_Wt_M,MYT1L_001_3_19_Wt_M,MYT1L_001_12_47_Het_M"
EXCLUDE_SAMPLES[dft]=""
EXCLUDE_SAMPLES[lft]=""
EXCLUDE_SAMPLES[opt]=""
#EXCLUDE_SAMPLES[SSp]=""
#EXCLUDE_SAMPLES[RSP]=""

for region in "${coarse_regions[@]}"; do
    job_name="Myt1l_pilotProd_sex_slideID_subclass_${region}"
    job_file="${JOB_DIR}/${job_name}.lsf"
    exclude_samples="${EXCLUDE_SAMPLES[$region]:-}"

    cat > "$job_file" <<EOF
#BSUB -J ${job_name}
#BSUB -n 4
#BSUB -q general
#BSUB -G compute-hwgabel
#BSUB -a 'docker(matinem/pertpy_sccoda)'
#BSUB -R 'select[mem>64000 && tmp>2] rusage[mem=64000, tmp=2] span[hosts=1]'
#BSUB -oo ${LOG_DIR}/${job_name}.log

EOF

    {
        printf '%q ' "$PYTHON" "$SCRIPT"
        printf '\\\n  --metadata %q \\\n' "$METADATA"
        printf '  --scope subclass \\\n'
        printf '  --region %q \\\n' "$region"
        printf '  --baseline WT \\\n'
        printf '  --target Het \\\n'
        printf '  --reference_annotations %q \\\n' "$REFERENCE_ANNOTATIONS"
        printf '  --fdr 0.01'
        if [[ -n "$exclude_samples" ]]; then
            printf ' \\\n  --exclude_samples %q' "$exclude_samples"
        fi
        printf '\n'
    } >> "$job_file"

    echo "Created: $job_file"
    if [[ "$SUBMIT_JOBS" == "1" ]]; then
        bsub < "$job_file"
    fi
done

if [[ "$SUBMIT_JOBS" != "1" ]]; then
    echo
    echo "No jobs were submitted. Review/edit the sample exclusions and .lsf files in: $JOB_DIR"
    echo "Then submit all jobs with: SUBMIT_JOBS=1 bash $0"
fi
