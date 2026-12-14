#!/usr/bin/env python
# coding: utf-8

# # 11. Combine z-step datasets
#
# ## Purpose
# Combine the normalized profiles of every z-step dataset in one mask group, then select features
# and aggregate across all of them. Runs once per mask group.
#
# Copied from `4.processing_image_based_profiles`, without the deep-learning profiles. The datasets
# come from `manifest/image_sets_index.csv`.
#
# ## Inputs
# `5.normalized_profiles/` of every dataset
#
# ## Outputs
# In `data/{output_subdir}/`:
#
# | Directory | File pattern |
# |---|---|
# | `0.normalized_profiles/` | `{profile_type}_norm_profile.parquet` |
# | `1.feature_selected_profiles/` | `{profile_type}_fs_profiles.parquet` |
# | `2.aggregated_profiles/` | `{profile_type}_agg_from_norm.parquet`, `{profile_type}_agg_from_fs.parquet` |
# | `3.consensus_profiles/` | `{profile_type}_consensus_from_norm.parquet`, `{profile_type}_consensus_from_fs.parquet` |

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
from pycytominer import aggregate, feature_select
from pycytominer.cyto_utils import infer_cp_features

root_dir, in_notebook = init_notebook()

profile_base_dir = bandicoot_check(
    pathlib.Path(os.path.expanduser("~/mnt/bandicoot/NF1_organoid_data")).resolve(),
    root_dir,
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

all_patients_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{output_subdir}"
).resolve()
for _subdir in (
    "0.normalized_profiles",
    "1.feature_selected_profiles",
    "2.aggregated_profiles",
    "3.consensus_profiles",
):
    (all_patients_output_path / _subdir).mkdir(parents=True, exist_ok=True)

# In[ ]:


# every dataset must have both profiles
levels_to_merge_dict = {
    level: [
        pathlib.Path(
            f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/{level}.parquet"
        ).resolve(strict=True)
        for patient in patients
    ]
    for level in ("sc_norm", "organoid_norm")
}

# In[ ]:


# Feature selection operations applied in order:
#   drop_na_columns      — remove features with >na_cutoff fraction of NaN values
#   blocklist            — remove features on the pycytominer blocklist (known noisy/artifactual)
#   variance_threshold   — remove near-constant features (low frequency or unique value ratio)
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

# In[ ]:


aggregate_strata = [
    "Metadata_Biology_PatientTumor",
    "Metadata_Experiment_Well",
    "Metadata_Experiment_Class",
    "Metadata_Experiment_Dose",
    "Metadata_Experiment_Target",
    "Metadata_Experiment_TherapeuticCategories",
    "Metadata_Experiment_Treatment",
    "Metadata_Experiment_Unit",
    "Metadata_Experiment_ViabilityPercentage",
    "Metadata_Experiment_ZStep",
    "Metadata_Segmentation_MaskGroup",
]
consensus_strata = [
    "Metadata_Biology_PatientTumor",
    "Metadata_Experiment_Treatment",
    "Metadata_Experiment_Dose",
    "Metadata_Experiment_Class",
    "Metadata_Experiment_Target",
    "Metadata_Experiment_TherapeuticCategories",
    "Metadata_Experiment_Unit",
    "Metadata_Experiment_ViabilityPercentage",
    "Metadata_Experiment_ZStep",
    "Metadata_Segmentation_MaskGroup",
]
potential_compartments = ["Cell", "Cytoplasm", "Nuclei", "Organoid"]

# In[ ]:


for profile_type, files in levels_to_merge_dict.items():
    print(f"Found {len(files)} files for {profile_type} level.")
    list_of_dfs = []
    for file in files:
        df = pd.read_parquet(file)
        list_of_dfs.append(df)
    norm_df = pd.concat(list_of_dfs, ignore_index=True)

    print(f"Concatenated DataFrame for {profile_type} has the shape: {norm_df.shape}")
    normalized_profiles_path = pathlib.Path(
        f"{all_patients_output_path}/0.normalized_profiles/{profile_type}_norm_profile.parquet"
    )
    norm_df.to_parquet(
        normalized_profiles_path,
        index=False,
    )
    ###############################################
    # Feature selection
    ###############################################
    feature_columns = infer_cp_features(
        norm_df, metadata=False, compartments=potential_compartments
    )
    norm_df[feature_columns] = norm_df[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    fs_profile_path = feature_select(
        norm_df,
        operation=feature_select_ops,
        features=infer_cp_features(
            norm_df, metadata=False, compartments=potential_compartments
        ),
        na_cutoff=na_cutoff,
        outlier_cutoff=outlier_cutoff,
        corr_threshold=corr_threshold,  # comment out to use default value
        freq_cut=freq_cut,  # comment out to use default value
        samples="(Metadata_Experiment_Treatment == 'DMSO' and Metadata_Experiment_Dose == 1) or (Metadata_Experiment_Treatment == 'Staurosporine' and Metadata_Experiment_Dose == 10)",
        output_file=f"{all_patients_output_path}/1.feature_selected_profiles/{profile_type}_fs_profiles.parquet",
        output_type="parquet",
    )
    fs_df = pd.read_parquet(fs_profile_path)
    print(f"  Feature-selected profile shape: {fs_df.shape}")

    ###############################################
    # Aggregation + consensus — "from norm" and "from fs" variants
    ###############################################
    agg_output_dir = all_patients_output_path / "2.aggregated_profiles"
    consensus_output_dir = all_patients_output_path / "3.consensus_profiles"

    for source_name, df in (("norm", norm_df), ("fs", fs_df)):
        features_columns = infer_cp_features(
            df, metadata=False, compartments=potential_compartments
        )
        agg_path = agg_output_dir / f"{profile_type}_agg_from_{source_name}.parquet"
        consensus_path = (
            consensus_output_dir
            / f"{profile_type}_consensus_from_{source_name}.parquet"
        )

        agg_df = aggregate(
            population_df=df,
            strata=aggregate_strata,
            features=features_columns,
            operation="median",
            output_file=agg_path,
            output_type="parquet",
        )
        consensus_df = aggregate(
            population_df=df,
            strata=consensus_strata,
            features=features_columns,
            operation="median",
            output_file=consensus_path,
            output_type="parquet",
        )
        print(
            f"  agg_from_{source_name} profile shape: {pd.read_parquet(agg_path).shape}"
        )
        print(
            f"  consensus_from_{source_name} profile shape: {pd.read_parquet(consensus_path).shape}"
        )
