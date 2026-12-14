#!/bin/bash
# Image-based profiling of the z-step ZEDProfiler warehouse. See README.md.
#
# Usage: bash run_ibp_zstep.sh [warehouse directory]

# this is a bash script: start it again in bash if another shell runs it
if [ -z "$BASH_VERSION" ]; then
    exec bash "$0" "$@"
fi

module_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 1
git_root=$(git -C "$module_dir" rev-parse --show-toplevel) || exit 1

if [ -d "/scratch/alpine" ]; then
    echo "Using Alpine environment"
    ENV_PATH="/projects/mlippincott@xsede.org/software/uv/envs/nf1_uv_env/.venv"
elif [ -d "/anvil" ]; then
    ENV_PATH="/anvil/projects/x-bio260064/software/uv/envs/nf1_uv_env/.venv"
else
    ENV_PATH="$git_root/.venv"
fi
PYTHON_BIN="$ENV_PATH/bin/python3"

warehouse_dir="${1:-$HOME/mnt/bandicoot/NF1_organoid_data/data/zstep_zedprofiler_results/nf1-zstep-run-1/warehouse}"
if [ ! -d "$warehouse_dir/profiles" ]; then
    echo "Not a warehouse: $warehouse_dir" >&2
    exit 1
fi
warehouse_dir=$(cd "$warehouse_dir" && pwd) || exit 1

data_dir="$HOME/mnt/bandicoot/NF1_organoid_data/data"
image_sets_index="$module_dir/manifest/image_sets_index.csv" # patient,well_fov,mask_group,z_step
if [ ! -f "$image_sets_index" ]; then
    echo "Missing $image_sets_index" >&2
    # exit 1
fi
# the NF0037 stacks must have the corrected first Mito slice (see README.md); check before any work
mito_check='
import sys, numpy as np, tifffile
wrong = [p for p in sys.argv[1:] if (tifffile.imread(p, key=0) % 257).any()]
print("\n".join(wrong))
sys.exit(1 if wrong else 0)'
mapfile -t mito_stacks < <(tail -n +2 "$image_sets_index" | tr -d '\r' | awk -F, -v d="$data_dir" '$1 ~ /^NF0037/ {print d "/" $1 "/zstack_images/" $2 "/" $2 "_640.tif"}' | sort -u)
if [ ${#mito_stacks[@]} -gt 0 ] && ! "$PYTHON_BIN" -c "$mito_check" "${mito_stacks[@]}"; then
    echo "The first Mito slice of the stacks above is wrong. Run this first:" >&2
    echo "  (cd $git_root/5.technical_analysis/scripts && $PYTHON_BIN fix_zstep_mito_first_slice.py)" >&2
    # exit 1
fi
mapfile -t patient_array < <(tail -n +2 "$image_sets_index" | tr -d '\r' | cut -d, -f1 | sort -u)

log_dir="$module_dir/logs/$(date +%Y%m%d_%H%M%S)" # one folder per run
mkdir -p "$log_dir"
cd "$module_dir/scripts" || exit 1 # the scripts find the repository from here

failed=()
# run_step <log file> <script> [arguments]: run one step and record a failure
run_step() {
    local log_file=$1 script=$2
    shift 2
    if ! "$PYTHON_BIN" "$script.py" "$@" >> "$log_file" 2>&1 < /dev/null; then
        echo "FAILED: $script $* (see $log_file)" >&2
        failed+=("$script $*")
        return 1
    fi
}

for mask_group in native from_0_1um; do
    ibp_name="image_based_profiles_${mask_group}"
    failed_before=${#failed[@]}

    while IFS=, read -r patient well_fov source_mask_group z_step; do
        # every image set of this mask group, plus the 0.1 um reference (native only)
        if [ "$source_mask_group" != "$mask_group" ] && [ "$z_step" != "0.1" ]; then
            continue
        fi
        echo "$mask_group: $patient - $well_fov"
        log_file="$log_dir/${mask_group}_${patient}_${well_fov}.log"
        args=(--patient "$patient" --well_fov "$well_fov" --image_based_profiles_subparent_name "$ibp_name")
        # NF0037 needs new Mito features; they are kept, so a second run does not repeat this
        mito_dir="$data_dir/$patient/recomputed_mito/$source_mask_group/$well_fov"
        if [[ "$patient" == NF0037* ]] && [ ! -f "$mito_dir/organoid.parquet" ]; then
            OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 run_step "$log_file" 1.recompute_mito \
                --patient "$patient" --well_fov "$well_fov" --mask_group "$source_mask_group" || continue
        fi
        run_step "$log_file" 2a.write_warehouse_views_to_parquet "${args[@]}" --warehouse_dir "$warehouse_dir" --mask_group "$source_mask_group" &&
            run_step "$log_file" 3.organoid_cell_relationship "${args[@]}"
    done < <(tail -n +2 "$image_sets_index" | tr -d '\r')

    for patient in "${patient_array[@]}"; do
        echo "$mask_group: $patient"
        log_file="$log_dir/${mask_group}_${patient}.log"
        args=(--patient "$patient" --image_based_profiles_subparent_name "$ibp_name")
        for step in 5.combining_profiles 6.annotation 8.normalization 9.feature_selection 10.aggregation; do
            run_step "$log_file" "$step" "${args[@]}" || break
        done
    done

    # do not combine an incomplete set of profiles
    if [ ${#failed[@]} -gt "$failed_before" ]; then
        echo "Skipping steps 11 and 12 for $mask_group because a step failed" >&2
        continue
    fi
    log_file="$log_dir/${mask_group}_combined.log"
    args=(--image_based_profiles_subparent_name "$ibp_name" --output_subdir "all_zstep_profiles_${mask_group}")
    run_step "$log_file" 11.combine_patients "${args[@]}" &&
        run_step "$log_file" 12.validate_profiles "${args[@]}"
done

if [ ${#failed[@]} -gt 0 ]; then
    printf '%s step(s) failed:\n' "${#failed[@]}" >&2
    printf '  %s\n' "${failed[@]}" >&2
    # exit 1
fi
echo "z-step profiles finished for: ${patient_array[*]}"
