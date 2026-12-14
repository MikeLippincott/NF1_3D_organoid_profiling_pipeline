#!/usr/bin/env python
# coding: utf-8

# # 8. Normalization
#
# ## Purpose
# Standardize the single-cell and organoid profiles of one z-step dataset.
#
# Copied from `4.processing_image_based_profiles`, without the deep-learning profiles and
# without QC: the input is the annotated profiles from step 6, and no object is dropped for a QC flag.
#
# ## Inputs
# `3.annotated_profiles/sc_anno.parquet` and `3.annotated_profiles/organoid_anno.parquet`
#
# ## Outputs
# `5.normalized_profiles/sc_norm.parquet` and `5.normalized_profiles/organoid_norm.parquet`
#
# ## Notes
# - Single cells are standardized to all DMSO cells of the same patient, z-step and mask group.
#   This removes average shifts between z-steps.
# - Organoids are standardized to every organoid in the dataset, because there are few DMSO organoids.
# - Objects with more than 20% missing features are dropped, as in module 4. This is not a QC flag,
#   but it removes many organoids (no texture features). It also removes the empty
#   placeholder row that step 3 adds for a well-FOV with no cells.

# In[ ]:


import os
import pathlib

import numpy as np
import pandas as pd
from image_analysis_3D.file_utils.arg_parsing_utils import parse_args
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from pycytominer import normalize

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


# ## Functions

# In[ ]:


ROW_NA_CUTOFF = 0.20  # drop rows with >20% NaN across feature columns


def infs_to_nans(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Replace infinite values with NaN in the specified feature columns."""
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def drop_high_na_rows(
    df: pd.DataFrame, feature_cols: list[str], cutoff: float = ROW_NA_CUTOFF
) -> pd.DataFrame:
    """Drop rows where the fraction of NaN feature values exceeds cutoff."""
    row_na_frac = df[feature_cols].isnull().mean(axis=1)
    mask = row_na_frac <= cutoff
    n_dropped = (~mask).sum()
    if n_dropped > 0:
        print(
            f"  Dropped {n_dropped} rows ({n_dropped / len(df):.1%}) with >{cutoff:.0%} NaN features"
        )
    else:
        print(f"  No rows dropped (all rows have <={cutoff:.0%} NaN features)")
    return df.loc[mask].reset_index(drop=True)


def call_both_na_filters(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Apply both metadata and feature NaN filters."""
    df = infs_to_nans(df, feature_cols)
    df = drop_high_na_rows(df, feature_cols)
    return df


# In[ ]:


## Pathing
sc_annotated_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/3.annotated_profiles/sc_anno.parquet"
).resolve(strict=True)
organoid_annotated_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/3.annotated_profiles/organoid_anno.parquet"
).resolve(strict=True)

# output path
sc_normalized_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/sc_norm.parquet"
).resolve()
organoid_normalized_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/organoid_norm.parquet"
).resolve()
sc_normalized_output_path.parent.mkdir(parents=True, exist_ok=True)

# In[ ]:


sc_annotated_profiles = pd.read_parquet(sc_annotated_path)
organoid_annotated_profiles = pd.read_parquet(organoid_annotated_path)

# In[ ]:


sc_metadata_cols = [
    col for col in sc_annotated_profiles.columns if col.startswith("Metadata_")
]
organoid_metadata_cols = [
    col for col in organoid_annotated_profiles.columns if col.startswith("Metadata_")
]

# get the feature columns by excluding the metadata columns
sc_feature_cols = [
    col for col in sc_annotated_profiles.columns if col not in sc_metadata_cols
]
organoid_feature_cols = [
    col
    for col in organoid_annotated_profiles.columns
    if col not in organoid_metadata_cols
]

# In[ ]:


print(f"Row-level NaN filter (cutoff: >{ROW_NA_CUTOFF:.0%} NaN per row)")
sc_annotated_profiles = call_both_na_filters(sc_annotated_profiles, sc_feature_cols)
print(f"  SC handcrafted: {len(sc_annotated_profiles)} rows remaining")
print("  --------------")
organoid_annotated_profiles = call_both_na_filters(
    organoid_annotated_profiles, organoid_feature_cols
)
print(f"  Organoid handcrafted: {len(organoid_annotated_profiles)} rows remaining")
print("  --------------")


# ## Run normalization

# In[ ]:


normalize(
    profiles=sc_annotated_profiles,
    features=sc_feature_cols,
    meta_features=sc_metadata_cols,
    method="standardize",
    samples="Metadata_Experiment_Treatment == 'DMSO'",
    output_file=sc_normalized_output_path,
    output_type="parquet",
)

# type cast to all float64 so numpy and scipy can properly handle the data during normalization
organoid_annotated_profiles[organoid_feature_cols] = organoid_annotated_profiles[
    organoid_feature_cols
].astype("float64")
normalize(
    profiles=organoid_annotated_profiles,
    features=organoid_feature_cols,
    meta_features=organoid_metadata_cols,
    method="standardize",
    output_file=organoid_normalized_output_path,
    output_type="parquet",
)
