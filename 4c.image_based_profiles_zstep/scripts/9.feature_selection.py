#!/usr/bin/env python
# coding: utf-8

# # 9. Feature Selection
#
# ## Purpose
# Select features for the normalized single-cell and organoid profiles of one z-step dataset.
#
# Copied from `4.processing_image_based_profiles`, without the deep-learning profiles.
#
# ## Inputs
# `5.normalized_profiles/sc_norm.parquet` and `5.normalized_profiles/organoid_norm.parquet`
#
# ## Outputs
# `6.feature_selected_profiles/sc_fs.parquet` and `6.feature_selected_profiles/organoid_fs.parquet`
#
# ## Notes
# Features are selected on the DMSO rows and then applied to every row. Module 4 also uses
# Staurosporine, but no z-step well has it.

# In[ ]:


import os
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from image_analysis_3D.file_utils.arg_parsing_utils import parse_args
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from pycytominer import feature_select

root_dir, in_notebook = init_notebook()


profile_base_dir = bandicoot_check(
    pathlib.Path(os.path.expanduser("~/mnt/bandicoot/NF1_organoid_data")).resolve(),
    root_dir,
)

# In[ ]:


if not in_notebook:
    args = parse_args()
    patient = args["patient"]
    image_based_profiles_subparent_name = args["image_based_profiles_subparent_name"]

else:
    patient = "NF0037_T1-Z-0.5"
    image_based_profiles_subparent_name = "image_based_profiles_native"

# In[ ]:


## Pathing
sc_normalized_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/sc_norm.parquet"
).resolve(strict=True)
organoid_normalized_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/organoid_norm.parquet"
).resolve(strict=True)
# output path
sc_fs_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/6.feature_selected_profiles/sc_fs.parquet"
).resolve()
organoid_fs_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/6.feature_selected_profiles/organoid_fs.parquet"
).resolve()
organoid_fs_output_path.parent.mkdir(parents=True, exist_ok=True)

# In[ ]:


# read in the data
sc_normalized = pd.read_parquet(sc_normalized_path)
organoid_normalized = pd.read_parquet(organoid_normalized_path)
print(f"SC normalized loaded. Shape: {sc_normalized.shape}")
print(f"Organoid normalized loaded. Shape: {organoid_normalized.shape}")

run_dict = {
    "sc_normalized": {
        "df": sc_normalized,
        "output_path": sc_fs_output_path,
    },
    "organoid_normalized": {
        "df": organoid_normalized,
        "output_path": organoid_fs_output_path,
    },
}

# In[ ]:


# Feature selection operations applied in order:
#   drop_na_columns       — remove features with >na_cutoff fraction of NaN values
#   drop_outliers         — remove features whose min or max absolute value exceeds
#                         outlier_cutoff (see WayScience/NF1_3D_organoid_profiling_pipeline#163)
#   blocklist             — remove features on the pycytominer blocklist (known noisy/artifactual)
#   variance_threshold    — remove near-constant features (variance below pycytominer's
#                         own min_variance default; not overridden here)
#   frequency_threshold   — remove features with a large most-common/second-most-common
#                         value gap (freq_cut) or too few unique values relative to
#                         sample count (unique_cut, left at pycytominer's own default)
#   correlation_threshold — remove one feature from each pair with Pearson r > corr_threshold
feature_select_ops = [
    "drop_na_columns",
    "drop_outliers",
    "blocklist",
    "variance_threshold",
    "frequency_threshold",
    "correlation_threshold",  # comment out to remove correlation thresholding
]
na_cutoff = 0.05  # drop features with >5% NaN
outlier_cutoff = 100  # drop features whose min/max absolute value exceeds this
corr_threshold = 0.90  # drop one of any pair with Pearson r >= 0.90
freq_cut = 0.05  # frequency threshold: most-common / second-most-common value ratio
# unique_cut (frequency_threshold) and min_variance (variance_threshold) are
# intentionally left at pycytominer's own defaults (0.01 and 1e-6) -- not overridden.


# ## Feature select the profiles
#
# For each profile type:
# 1. Feature selection is **fit** on DMSO and Staurosporine rows only — a controlled
#    reference that avoids biasing feature selection on the full treatment distribution.
# 2. The retained feature set is applied back to the **full dataset** (all treatments),
#    so no treatment rows are dropped from the output.

# In[ ]:


for profile_name in run_dict.keys():
    print(f"Running feature selection for {profile_name} profiles...")
    df = run_dict[profile_name]["df"]
    output_path = run_dict[profile_name]["output_path"]
    # prep profiles for feature selection
    # grab feature columns
    features_columns = [col for col in df.columns if not col.startswith("Metadata_")]
    df[features_columns] = df[features_columns].replace([np.inf, -np.inf], np.nan)
    # Phase 1: fit feature selection on reference treatments only.
    # select DMSO 1% and Staurosporine 10 nM conditions for feature selection
    # run feature selection
    fs_profiles = feature_select(
        df,
        operation=feature_select_ops,
        features=features_columns,
        na_cutoff=na_cutoff,
        outlier_cutoff=outlier_cutoff,
        corr_threshold=corr_threshold,
        freq_cut=freq_cut,
        samples="(Metadata_Experiment_Treatment == 'DMSO' and Metadata_Experiment_Dose == 1) or (Metadata_Experiment_Treatment == 'Staurosporine' and Metadata_Experiment_Dose == 10)",
        output_file=output_path,
        output_type="parquet",
    )

    original_data_shape = df.shape
    parquet_file = pq.ParquetFile(fs_profiles)
    num_rows = parquet_file.metadata.num_rows
    num_columns = len(parquet_file.schema.names)
    fs_shape = (num_rows, num_columns)
    print("The number features before feature selection:", original_data_shape[1])
    print("The number features after feature selection:", fs_shape[1])
