#!/usr/bin/env python
# coding: utf-8

# # 12. Validate profiles
#
# Log the shape, missing values, infinite values, duplicates and very large values of every
# z-step profile in one mask group, and of the combined profiles.
#
# Copied from `4.processing_image_based_profiles`, without the deep-learning profiles.
#
# Output: `logs/profile_validation/<output_subdir>.log`

# In[ ]:


import argparse
import os
import pathlib

import numpy as np
import pandas as pd
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)

root_dir, in_notebook = init_notebook()

profile_base_dir = bandicoot_check(
    pathlib.Path(os.path.expanduser("~/mnt/bandicoot")).resolve(), root_dir
)

# In[ ]:


if not in_notebook:
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--image_based_profiles_subparent_name", required=True)
    arg_parser.add_argument("--output_subdir", required=True)
    args = arg_parser.parse_args()
    image_based_profiles_subparent_name = args.image_based_profiles_subparent_name
    output_subdir = args.output_subdir
else:
    image_based_profiles_subparent_name = "image_based_profiles_native"
    output_subdir = "all_zstep_profiles_native"

image_sets_index = pd.read_csv(
    pathlib.Path(
        f"{root_dir}/4c.image_based_profiles_zstep/manifest/image_sets_index.csv"
    ).resolve(strict=True)
)
patients = sorted(image_sets_index["patient"].unique())

threshold = 1e3

# In[ ]:


# set up log file
log_dir = pathlib.Path(
    f"{root_dir}/4c.image_based_profiles_zstep/logs/profile_validation"
).resolve()
log_dir.mkdir(parents=True, exist_ok=True)
log_path = log_dir / f"{output_subdir}.log"


def log(msg, log_file):
    """Print to stdout and write to the log file."""
    print(msg)
    log_file.write(msg + "\n")


with open(log_path, "w") as log_file:
    for patient in patients:
        profile_path_dict = {
            "sc_normalized": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/sc_norm.parquet"
            ).resolve(strict=True),
            "organoid_normalized": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/organoid_norm.parquet"
            ).resolve(strict=True),
            "sc_fs": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/6.feature_selected_profiles/sc_fs.parquet"
            ).resolve(strict=True),
            "organoid_fs": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/6.feature_selected_profiles/organoid_fs.parquet"
            ).resolve(strict=True),
            "sc_agg_well_from_norm": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/7.aggregated_profiles/sc_agg_from_norm.parquet"
            ).resolve(strict=True),
            "organoid_agg_well_from_norm": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/7.aggregated_profiles/organoid_agg_from_norm.parquet"
            ).resolve(strict=True),
            "sc_agg_well_from_fs": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/7.aggregated_profiles/sc_agg_from_fs.parquet"
            ).resolve(strict=True),
            "organoid_agg_well_from_fs": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/7.aggregated_profiles/organoid_agg_from_fs.parquet"
            ).resolve(strict=True),
            "sc_agg_treatment_from_norm": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/8.consensus_profiles/sc_consensus_from_norm.parquet"
            ).resolve(strict=True),
            "organoid_agg_treatment_from_norm": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/8.consensus_profiles/organoid_consensus_from_norm.parquet"
            ).resolve(strict=True),
            "sc_agg_treatment_from_fs": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/8.consensus_profiles/sc_consensus_from_fs.parquet"
            ).resolve(strict=True),
            "organoid_agg_treatment_from_fs": pathlib.Path(
                f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/8.consensus_profiles/organoid_consensus_from_fs.parquet"
            ).resolve(strict=True),
        }
        log(f"\n{'=' * 60}", log_file)
        log(f"Processing patient: {patient}", log_file)
        log(f"{'=' * 60}", log_file)

        log(
            f"{'name':40} | {'shape':>15} | {'nans':>8} | {'infs':>8} | {'dupes':>8} | {'values_above_threshold':>8} | {'all_nan_rows':>12} | {'all_nan_cols':>12} | {'drop?':>6}",
            log_file,
        )
        log(
            f"{'-' * 40} | {'-' * 15} | {'-' * 8} | {'-' * 8} | {'-' * 8} | {'-' * 8} | {'-' * 12} | {'-' * 12} | {'-' * 6}",
            log_file,
        )

        for name, path in profile_path_dict.items():
            df = pd.read_parquet(path)
            nas = df.isna().sum().sum()
            infs = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
            duplicates = df.duplicated().sum()
            values_above_threshold = (
                (df.select_dtypes(include=[np.number]) > threshold).sum().sum()
            )
            shape = df.shape
            # rows/columns that are entirely NaN are candidates to drop
            all_nan_rows = int(
                df[[c for c in df.columns if not c.startswith("Metadata_")]]
                .isna()
                .all(axis=1)
                .sum()
            )
            all_nan_cols = int(df.isna().all(axis=0).sum())
            drop_flag = "YES" if (all_nan_rows or all_nan_cols) else "no"

            log(
                f"{name:40} | {str(shape):>15} | {nas:>8} | {infs:>8} | {duplicates:>8} | {values_above_threshold:>8} | {all_nan_rows:>12} | {all_nan_cols:>12} | {drop_flag:>6}",
                log_file,
            )

print(f"\nLog written to: {log_path}")

# In[ ]:


combined_patient_profiles_path = pathlib.Path(
    f"{profile_base_dir}/data/{output_subdir}/"
).resolve(strict=True)
with open(log_path, "a") as log_file:
    log("= " * 30, log_file)
    log("Processing combined patient profiles", log_file)
    log("= " * 30, log_file)
    # log(f"\n{'=' * 60}", log_file)
    # log(f"Processing patient: {name}", log_file)
    # log(f"{'=' * 60}", log_file)
    log(
        f"{'name':40} | {'shape':>15} | {'nans':>8} | {'infs':>8} | {'dupes':>8} | {'values_above_threshold':>8} | {'all_nan_rows':>12} | {'all_nan_cols':>12} | {'drop?':>6}",
        log_file,
    )
    log(
        f"{'-' * 40} | {'-' * 15} | {'-' * 8} | {'-' * 8} | {'-' * 8} | {'-' * 8} | {'-' * 12} | {'-' * 12} | {'-' * 6}",
        log_file,
    )

    for profile_level in combined_patient_profiles_path.iterdir():
        for profile_file in profile_level.glob("*.parquet"):
            name = profile_file.stem

            df = pd.read_parquet(profile_file)
            nas = df.isna().sum().sum()
            infs = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
            duplicates = df.duplicated().sum()
            values_above_threshold = (
                (df.select_dtypes(include=[np.number]) > threshold).sum().sum()
            )
            shape = df.shape
            # rows/columns that are entirely NaN are candidates to drop
            all_nan_rows = int(
                df[[c for c in df.columns if not c.startswith("Metadata_")]]
                .isna()
                .all(axis=1)
                .sum()
            )
            all_nan_cols = int(df.isna().all(axis=0).sum())
            drop_flag = "YES" if (all_nan_rows or all_nan_cols) else "no"

            log(
                f"{name:40} | {str(shape):>15} | {nas:>8} | {infs:>8} | {duplicates:>8} | {values_above_threshold:>8} | {all_nan_rows:>12} | {all_nan_cols:>12} | {drop_flag:>6}",
                log_file,
            )
