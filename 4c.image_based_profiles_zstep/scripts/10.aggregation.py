#!/usr/bin/env python
# coding: utf-8

# # 10. Aggregation
#
# ## Purpose
# Aggregate the single-cell and organoid profiles of one z-step dataset to one row per well and
# one row per treatment (consensus), with the median. Both are made from the normalized and from
# the feature-selected profiles.
#
# Copied from `4.processing_image_based_profiles`, without the deep-learning profiles. The z-step
# size and mask group stay in the aggregated profiles.
#
# ## Inputs
# `5.normalized_profiles/` and `6.feature_selected_profiles/`
#
# ## Outputs
# | Directory | File pattern |
# |---|---|
# | `7.aggregated_profiles/` | `{profile}_agg_from_norm.parquet`, `{profile}_agg_from_fs.parquet` |
# | `8.consensus_profiles/` | `{profile}_consensus_from_norm.parquet`, `{profile}_consensus_from_fs.parquet` |

# In[ ]:


import os
import pathlib

import pandas as pd
from image_analysis_3D.file_utils.arg_parsing_utils import parse_args
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from pycytominer import aggregate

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
profile_dir = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}"
)
normalized_dir = profile_dir / "5.normalized_profiles"
feature_selected_dir = profile_dir / "6.feature_selected_profiles"
agg_output_dir = profile_dir / "7.aggregated_profiles"
consensus_output_dir = profile_dir / "8.consensus_profiles"
agg_output_dir.mkdir(parents=True, exist_ok=True)
consensus_output_dir.mkdir(parents=True, exist_ok=True)

profile_names = ["sc", "organoid"]


# ## Aggregate the profiles
#
# For each profile type, both the normalized and feature-selected input are
# aggregated at two levels:
# 1. **Well-level** (`aggregate_strata`): median across all objects in a well,
#    grouped by `PatientTumor x Well`. Preserves within-patient well-to-well variation.
# 2. **Consensus** (`consensus_strata`): median across all objects sharing a treatment,
#    grouped by `PatientTumor x Treatment`. Collapses replicates for treatment-level
#    comparisons.

# In[ ]:


# Well-level strata: one row per (patient, well) combination. Kept identical
# (by hand) to 11.combine_patients.ipynb's cross-patient strata.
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
# Consensus strata: one row per (patient, treatment) combination.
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

# In[ ]:


for profile_name in profile_names:
    print(f"Processing {profile_name} profiles...")
    norm_path = (normalized_dir / f"{profile_name}_norm.parquet").resolve(strict=True)
    fs_path = (feature_selected_dir / f"{profile_name}_fs.parquet").resolve(strict=True)
    norm_df = pd.read_parquet(norm_path)
    fs_df = pd.read_parquet(fs_path)
    print(f"  Normalized loaded. Shape: {norm_df.shape}")
    print(f"  Feature-selected loaded. Shape: {fs_df.shape}")

    # Produce the 4 standard outputs for this profile type: well-level
    # aggregation and treatment-level consensus, from both the normalized
    # and the feature-selected input.
    for source_name, df in (("norm", norm_df), ("fs", fs_df)):
        features_columns = [
            col for col in df.columns if not col.startswith("Metadata_")
        ]
        agg_path = agg_output_dir / f"{profile_name}_agg_from_{source_name}.parquet"
        consensus_path = (
            consensus_output_dir
            / f"{profile_name}_consensus_from_{source_name}.parquet"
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
            f"  agg_from_{source_name} aggregated. Shape: {pd.read_parquet(agg_path).shape}"
        )
        print(
            f"  consensus_from_{source_name} aggregated. Shape: {pd.read_parquet(consensus_path).shape}"
        )
