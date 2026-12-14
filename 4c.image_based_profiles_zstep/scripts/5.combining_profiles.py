#!/usr/bin/env python
# coding: utf-8

# # 5. Combining Profiles
#
# ## Purpose
# Concatenate the per-well-FOV single-cell and organoid profiles of one z-step dataset, and
# remove the brightfield (BF) features.
#
# Copied from `4.processing_image_based_profiles`, without the deep-learning profiles.
#
# ## Inputs
# `1.related_profiles/{well_fov}/*.parquet` from step 3
#
# ## Outputs
# `2.combined_profiles/sc.parquet` and `2.combined_profiles/organoid.parquet`

# In[ ]:


import os
import pathlib

import duckdb
from image_analysis_3D.file_utils.arg_parsing_utils import parse_args
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)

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


# set paths
profiles_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/1.related_profiles"
).resolve(strict=True)
# output_paths
sc_merged_handcrafted_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/2.combined_profiles/sc.parquet"
).resolve()
organoid_merged_handcrafted_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/2.combined_profiles/organoid.parquet"
).resolve()
organoid_merged_handcrafted_output_path.parent.mkdir(parents=True, exist_ok=True)

# In[ ]:


# Discover all per-FOV parquet files under 1.related_profiles/.
# The directory structure is 1.related_profiles/{well_fov}/*.parquet,
# so one wildcard level is sufficient.
profiles = list(profiles_path.rglob("*/*.parquet"))

# In[ ]:


# Split files by profile type using filename prefix
sc_profiles = [str(x) for x in profiles if x.name.startswith("sc_")]
organoid_profiles = [str(x) for x in profiles if x.name.startswith("organoid_")]
print(len(sc_profiles), len(organoid_profiles))

# In[ ]:


# union_by_name=true aligns columns by name rather than position, so missing columns
# are filled with NULL rather than causing an error.
with duckdb.connect() as conn:
    sc_profile = conn.execute(
        f"SELECT * FROM read_parquet({sc_profiles}, union_by_name=true)"
    ).df()
    organoid_profile = conn.execute(
        f"SELECT * FROM read_parquet({organoid_profiles}, union_by_name=true)"
    ).df()

print(f"Single-cell profiles concatenated. Shape: {sc_profile.shape}")
print(f"Organoid profiles concatenated. Shape: {organoid_profile.shape}")


# ## Remove all BF channels
#

# In[ ]:


# Remove brightfield (BF) channel features from both profile types.
# BF is a transmitted-light channel not part of the fluorescent cell painting
# panel; its features are may not meaningful for morphological profiling.
# and are interpreted differently
# Note: if no BF columns exist in the data, these drops are no-ops.

bf_cols_sc = [col for col in sc_profile.columns if "BF" in col]
sc_profile = sc_profile.drop(columns=bf_cols_sc)
print(f"SC: dropped {len(bf_cols_sc)} BF columns. Shape: {sc_profile.shape}")

bf_cols_organoid = [col for col in organoid_profile.columns if "BF" in col]
organoid_profile = organoid_profile.drop(columns=bf_cols_organoid)
print(
    f"Organoid: dropped {len(bf_cols_organoid)} BF columns. Shape: {organoid_profile.shape}"
)

# In[ ]:


sc_profile.to_parquet(sc_merged_handcrafted_output_path, index=False)
organoid_profile.to_parquet(organoid_merged_handcrafted_output_path, index=False)
