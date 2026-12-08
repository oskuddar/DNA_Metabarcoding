#!/usr/bin/env bash
set -euo pipefail

script_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_directory="${script_directory}/../Chapter4_Zenodo"
sample_reads_dir="${data_directory}/inputs/feature_tables"
soil_file="${data_directory}/inputs/ALL_Sample_Soil_Features_cleaned_distance_prec_temp_KG_raw_rc_and_nonchim_Aug26.csv"
cohort_file="${data_directory}/inputs/cohorts/main_175_samples.csv"
output_root="${data_directory}/outputs/sensitivity_family"

for threshold in 0.001 0.01; do
  python "${script_directory}/run_cross_validation.py" \
    --its2 "${sample_reads_dir}/Samples_its2_family_${threshold}.feather" \
    --trnl "${sample_reads_dir}/Samples_trnl_family_${threshold}.feather" \
    --trnl-its2 "${sample_reads_dir}/Samples_trnl_its2_family_${threshold}.feather" \
    --soil "${soil_file}" \
    --methods trnl its2 trnl_its2 \
    --cohort-file "${cohort_file}" \
    --threshold "${threshold}" \
    --taxonomic-level Family \
    --configuration binary:bernoulli_nb:none \
    --configuration proportion:logistic_l2:none \
    --folds 5 \
    --repeats 20 \
    --inner-folds 5 \
    --seed 1881 \
    --c-values 0.0001 0.001 0.01 0.1 1 10 100 1000 10000 \
    --tuning-metric recall_macro \
    --l2-solver newton-cg \
    --class-weight none \
    --nb-alpha 0.5 \
    --l2-max-iter 1000 \
    --jobs -1 \
    --output "${output_root}/threshold_${threshold}"
done
